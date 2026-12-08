#!/usr/bin/env python3
"""
Chessbot League 2026 - play against your own bot in the browser.

Put this file next to your bot.py and run:

    python play_ui.py                 # uses ./bot.py, opens the browser
    python play_ui.py path/to/bot.py  # any other bot file
    python play_ui.py --port 8123 --no-browser

Needs only the standard library and python-chess (already required by the league).
This is a local practice tool: do NOT include it in your submission zip.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import random
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import chess.pgn
import chess.svg

TOLERANCE = 0.05   # arena: 50 ms tolerance on top of the per-move limit
MAX_PLIES = 200    # arena: draw after 200 half-moves
STANDARD_POS = 518


class Tee(io.TextIOBase):
    """Send bot print() output to the terminal and keep a copy for the UI."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
            except Exception:
                pass
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def sq(s):
    return chess.square_name(s)


def king_castle_dest(board, move):
    """Square the king lands on for a castling move (python-chess stores king->rook in 960)."""
    rank = chess.square_rank(move.from_square)
    if board.is_kingside_castling(move):
        return chess.square(6, rank)
    if board.is_queenside_castling(move):
        return chess.square(2, rank)
    return None


class Game:
    def __init__(self, bot_path):
        self.bot_path = os.path.abspath(bot_path)
        self.lock = threading.Lock()
        self.busy = False
        self.bot = None
        self.bot_error = None
        self.load_ms = 0.0
        self.load_log = ""
        self.load_counter = 0
        self.new_game({})

    # ---------- bot loading (fresh module per game, like a fresh process in the arena) ----------
    def load_bot(self):
        self.load_counter += 1
        self.bot, self.bot_error, self.load_log = None, None, ""
        if not os.path.isfile(self.bot_path):
            self.bot_error = f"Bot file not found: {self.bot_path}"
            return
        bot_dir = os.path.dirname(self.bot_path)
        if bot_dir not in sys.path:
            sys.path.insert(0, bot_dir)
        name = f"_league_bot_{self.load_counter}"
        buf = io.StringIO()
        t0 = time.perf_counter()
        try:
            spec = importlib.util.spec_from_file_location(name, self.bot_path)
            module = importlib.util.module_from_spec(spec)
            with contextlib.redirect_stdout(Tee(buf, sys.__stdout__)):
                spec.loader.exec_module(module)
            if not callable(getattr(module, "get_move", None)):
                raise AttributeError("bot.py does not define get_move(board, time_limit)")
            self.bot = module
        except Exception:
            self.bot_error = traceback.format_exc()
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.load_log = buf.getvalue()

    # ---------- game setup ----------
    def new_game(self, opts):
        color = opts.get("color", "white")
        if color == "random":
            color = random.choice(["white", "black"])
        self.human = chess.WHITE if color == "white" else chess.BLACK
        self.time_limit = max(0.01, float(opts.get("time", 0.5)))
        self.strict = bool(opts.get("strict", False))

        mode = opts.get("start", "random960")
        fen = (opts.get("fen") or "").strip()
        if mode == "fen" and fen:
            board = chess.Board(fen, chess960=True)   # raises ValueError on bad FEN
            if not board.is_valid():
                raise ValueError("That FEN is not a legal position.")
            self.pos_label = "Custom FEN"
        else:
            if mode == "standard":
                n = STANDARD_POS
            elif mode == "number":
                n = int(opts.get("number", STANDARD_POS))
                if not 0 <= n <= 959:
                    raise ValueError("Chess960 position number must be 0-959.")
            else:
                n = random.randint(0, 959)
            board = chess.Board.from_chess960_pos(n)
            self.pos_label = f"Chess960 #{n}" + (" (standard)" if n == STANDARD_POS else "")
        self.start_fen = board.fen()
        self.board = board
        self.history = []      # dicts: san, uci, by, ms, over, from, to, fen, log
        self.forced = None     # result decided by a rule break (crash, illegal, timeout)
        self.load_bot()

    def fresh_board(self):
        """Rebuild the position with full move history, as the arena does for every move."""
        b = chess.Board(self.start_fen, chess960=True)
        for h in self.history:
            b.push(chess.Move.from_uci(h["uci"]))
        return b

    def push(self, move, by, ms=None, over=False, log=""):
        b = self.board
        san = b.san(move)
        dest = king_castle_dest(b, move)
        entry = {
            "san": san, "uci": move.uci(), "by": by, "ms": ms, "over": over, "log": log,
            "from": sq(move.from_square), "to": sq(dest if dest is not None else move.to_square),
            "num": b.fullmove_number, "color": "w" if b.turn == chess.WHITE else "b",
        }
        b.push(move)
        entry["fen"] = b.fen()
        self.history.append(entry)

    def result(self):
        if self.forced:
            return self.forced
        o = self.board.outcome(claim_draw=True)
        if o is not None:
            reason = o.termination.name.replace("_", " ").lower()
            if o.winner is None:
                return {"score": o.result(), "winner": None, "reason": reason}
            return {"score": o.result(), "winner": "you" if o.winner == self.human else "bot", "reason": reason}
        if len(self.history) >= MAX_PLIES:
            return {"score": "1/2-1/2", "winner": None, "reason": "200-ply limit"}
        return None

    def forfeit_bot(self, reason):
        score = "1-0" if self.human == chess.WHITE else "0-1"
        self.forced = {"score": score, "winner": "you", "reason": reason}

    # ---------- moves ----------
    def human_move(self, uci):
        if self.result():
            raise ValueError("The game is over.")
        if self.board.turn != self.human:
            raise ValueError("It is the bot's turn.")
        move = chess.Move.from_uci(uci)
        if move not in self.board.legal_moves:
            raise ValueError(f"Illegal move: {uci}")
        self.push(move, "you")

    def bot_move(self):
        if self.result():
            return
        if self.board.turn == self.human:
            raise ValueError("It is your turn.")
        if self.bot is None:
            raise ValueError("Bot is not loaded:\n" + (self.bot_error or "unknown error"))
        board_for_bot = self.fresh_board()
        buf = io.StringIO()
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(Tee(buf, sys.__stdout__)):
                move = self.bot.get_move(board_for_bot, self.time_limit)
        except Exception:
            ms = (time.perf_counter() - t0) * 1000
            self.bot_crash = traceback.format_exc()
            self.forfeit_bot("bot crashed")
            self.last_error = self.bot_crash
            return
        ms = (time.perf_counter() - t0) * 1000
        log = buf.getvalue()
        if not isinstance(move, chess.Move):
            self.forfeit_bot(f"bot returned {type(move).__name__}, not a chess.Move")
            return
        if move not in self.board.legal_moves:
            self.forfeit_bot(f"bot played illegal move {move.uci()}")
            return
        over = ms > (self.time_limit + TOLERANCE) * 1000
        self.push(move, "bot", ms=round(ms, 1), over=over, log=log)
        if over and self.strict:
            self.forfeit_bot(f"bot over time ({ms:.0f} ms > {self.time_limit * 1000 + TOLERANCE * 1000:.0f} ms)")

    def undo(self):
        """Take back to the previous position where it was your turn."""
        if not any(h["by"] == "you" for h in self.history):
            raise ValueError("Nothing to undo yet.")
        self.forced = None
        while self.history:
            h = self.history.pop()
            if h["by"] == "you":
                break
        self.board = self.fresh_board()

    # ---------- state for the browser ----------
    def pgn(self):
        game = chess.pgn.Game.from_board(self.board)
        game.headers["Event"] = "Chessbot League practice"
        game.headers["White"] = "You" if self.human == chess.WHITE else "Bot"
        game.headers["Black"] = "You" if self.human == chess.BLACK else "Bot"
        game.headers["Date"] = time.strftime("%Y.%m.%d")
        res = self.result()
        game.headers["Result"] = res["score"] if res else "*"
        return str(game)

    def state(self, error=None):
        b = self.board
        res = self.result()
        legal = []
        if res is None and b.turn == self.human:
            for m in b.legal_moves:
                dest = king_castle_dest(b, m) if b.is_castling(m) else None
                legal.append({
                    "uci": m.uci(), "from": sq(m.from_square), "to": sq(m.to_square),
                    "promo": chess.piece_symbol(m.promotion) if m.promotion else None,
                    "castle": sq(dest) if dest is not None else None,
                })
        king = b.king(b.turn)
        bot_times = [h["ms"] for h in self.history if h["by"] == "bot" and h["ms"] is not None]
        return {
            "startFen": self.start_fen,
            "fen": b.fen(),
            "human": "white" if self.human == chess.WHITE else "black",
            "humanToMove": res is None and b.turn == self.human,
            "legal": legal,
            "history": self.history,
            "check": sq(king) if (b.is_check() and king is not None) else None,
            "result": res,
            "plies": len(self.history),
            "maxPlies": MAX_PLIES,
            "timeLimit": self.time_limit,
            "tolerance": TOLERANCE,
            "strict": self.strict,
            "posLabel": self.pos_label,
            "pgn": self.pgn(),
            "bot": {
                "file": os.path.basename(self.bot_path),
                "path": self.bot_path,
                "loaded": self.bot is not None,
                "error": self.bot_error,
                "loadMs": round(self.load_ms, 1),
                "loadLog": self.load_log,
                "avgMs": round(sum(bot_times) / len(bot_times), 1) if bot_times else None,
                "maxMs": round(max(bot_times), 1) if bot_times else None,
            },
            "error": error,
        }


GAME = None
PIECE_CACHE = {}


def piece_svg(symbol):
    if symbol not in PIECE_CACHE:
        PIECE_CACHE[symbol] = chess.svg.piece(chess.Piece.from_symbol(symbol)).encode()
    return PIECE_CACHE[symbol]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep the terminal for the bot's own print() output

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code=200):
        self.send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif path.startswith("/piece/") and path.endswith(".svg"):
            sym = path[len("/piece/"):-4]
            if len(sym) == 1 and sym in "KQRBNPkqrbnp":
                self.send(200, piece_svg(sym), "image/svg+xml")
            else:
                self.send(404, b"no such piece", "text/plain")
        elif path == "/api/state":
            with GAME.lock:
                self.json(GAME.state())
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            data = {}
        path = self.path.split("?")[0]
        if GAME.busy and path != "/api/state":
            return self.json({"error": "The bot is still thinking."}, 409)
        try:
            with GAME.lock:
                GAME.busy = path == "/api/bot"
                try:
                    if path == "/api/new":
                        GAME.new_game(data)
                    elif path == "/api/move":
                        GAME.human_move(data.get("uci", ""))
                    elif path == "/api/bot":
                        GAME.last_error = None
                        GAME.bot_move()
                    elif path == "/api/undo":
                        GAME.undo()
                    else:
                        return self.json({"error": "unknown endpoint"}, 404)
                finally:
                    GAME.busy = False
                st = GAME.state()
                if path == "/api/bot" and getattr(GAME, "last_error", None):
                    st["botTrace"] = GAME.last_error
                self.json(st)
        except ValueError as e:
            with GAME.lock:
                self.json(GAME.state(error=str(e)), 400)
        except Exception:
            with GAME.lock:
                self.json(GAME.state(error=traceback.format_exc()), 500)


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chessbot League · Sparring</title>
<style>
:root{
  --bg:#14161b; --panel:#1d2027; --panel2:#252933; --line:#2f3440;
  --text:#e8e6e1; --muted:#9aa1ad; --accent:#e2b552; --accent2:#f3cf7a;
  --good:#6cc28a; --bad:#e26b5d;
  --light:#ecdcbd; --dark:#ad8865;
  --sz:min(88vh, 92vw);
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
  font:14px/1.45 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
button,input,select,textarea{font:inherit;color:inherit}
.app{display:flex;gap:22px;padding:22px;justify-content:center;align-items:flex-start;flex-wrap:wrap;min-height:100%}
@media (min-width:1000px){:root{--sz:min(90vh, calc(100vw - 470px))}}

/* ---------- board ---------- */
.boardwrap{position:relative;width:var(--sz);height:var(--sz);flex:none;border-radius:6px;
  box-shadow:0 18px 50px rgba(0,0,0,.45),0 0 0 1px rgba(255,255,255,.04)}
#board{display:grid;grid-template-columns:repeat(8,1fr);grid-template-rows:repeat(8,1fr);
  width:100%;height:100%;border-radius:6px;overflow:hidden;user-select:none;touch-action:none}
.sq{position:relative}
.sq.l{background:var(--light)} .sq.d{background:var(--dark)}
.sq.last::before,.sq.sel::before{content:"";position:absolute;inset:0;pointer-events:none}
.sq.last::before{background:rgba(232,190,60,.42)}
.sq.sel::before{background:rgba(120,170,90,.55)}
.sq.check{background-image:radial-gradient(circle,rgba(255,40,30,.95) 0%,rgba(230,30,20,.55) 35%,rgba(200,0,0,0) 70%)}
.sq.hover::after{content:"";position:absolute;inset:0;box-shadow:inset 0 0 0 4px rgba(255,255,255,.55)}
.dot{position:absolute;left:50%;top:50%;width:28%;height:28%;transform:translate(-50%,-50%);
  border-radius:50%;background:rgba(20,30,20,.28);pointer-events:none;z-index:2}
.ring{position:absolute;inset:3%;border-radius:50%;border:calc(var(--sz)/110) solid rgba(20,30,20,.3);pointer-events:none;z-index:2}
.castle-hint{position:absolute;inset:6%;border-radius:12%;border:2px dashed rgba(20,30,20,.45);pointer-events:none;z-index:2}
.pc{position:absolute;inset:0;width:100%;height:100%;z-index:1;pointer-events:none;
  -webkit-user-drag:none;transition:opacity .1s}
.pc.ghosted{opacity:.3}
.coord{position:absolute;font-size:calc(var(--sz)/52);font-weight:700;pointer-events:none;z-index:3}
.coord.f{right:4%;bottom:2%} .coord.r{left:4%;top:2%}
.sq.l .coord{color:var(--dark)} .sq.d .coord{color:var(--light)}
#drag{position:fixed;width:calc(var(--sz)/8);height:calc(var(--sz)/8);pointer-events:none;z-index:50;
  transform:translate(-50%,-50%) scale(1.08);filter:drop-shadow(0 6px 8px rgba(0,0,0,.4));display:none}
.viewing-note{position:absolute;left:50%;top:-14px;transform:translate(-50%,-100%);font-size:12px;
  background:var(--panel2);border:1px solid var(--line);color:var(--accent2);padding:3px 10px;border-radius:99px;white-space:nowrap;display:none}
.boardwrap.past .viewing-note{display:block}
.boardwrap.past #board{filter:saturate(.75)}

/* promotion picker */
#promo{position:absolute;inset:0;background:rgba(10,12,16,.6);display:none;align-items:center;justify-content:center;z-index:20;border-radius:6px}
#promo .box{display:flex;gap:10px;background:var(--panel);padding:14px;border-radius:12px;border:1px solid var(--line)}
#promo button{width:calc(var(--sz)/8);height:calc(var(--sz)/8);border-radius:10px;border:1px solid var(--line);
  background:var(--light);cursor:pointer;padding:4px}
#promo button:hover{background:var(--accent2)}
#promo img{width:100%;height:100%}

/* ---------- side panel ---------- */
.side{width:400px;max-width:92vw;display:flex;flex-direction:column;gap:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.brand{display:flex;align-items:baseline;justify-content:space-between;gap:10px}
.brand h1{font-size:17px;margin:0;letter-spacing:.2px}
.brand h1 span{color:var(--accent)}
.brand small{color:var(--muted)}
.meta{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{background:var(--panel2);border:1px solid var(--line);border-radius:99px;padding:2px 9px;font-size:12px;color:var(--muted)}
.chip b{color:var(--text);font-weight:600}
.chip.bad{color:#ffd3cd;border-color:#7a3a33;background:#3a2020}

.status{display:flex;align-items:center;gap:12px;min-height:46px}
.status .icon{width:30px;height:30px;flex:none;border-radius:50%;display:grid;place-items:center;font-size:15px;background:var(--panel2)}
.status .main{font-size:16px;font-weight:600}
.status .sub{color:var(--muted);font-size:12.5px}
.spin{width:18px;height:18px;border:2.5px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:sp .7s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
.timebar{height:5px;border-radius:9px;background:var(--panel2);margin-top:10px;overflow:hidden;position:relative}
.timebar i{position:absolute;left:0;top:0;bottom:0;background:var(--accent);border-radius:9px;width:0}
.timebar.over i{background:var(--bad)}
.result-win .icon{background:#1f3a2a;color:var(--good)}
.result-loss .icon{background:#3a2020;color:var(--bad)}
.result-draw .icon{background:#33302a;color:var(--accent2)}

.btns{display:flex;gap:8px;flex-wrap:wrap}
.btn{background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:7px 12px;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.btn:hover:not(:disabled){border-color:#4a5162;background:#2c313c}
.btn:disabled{opacity:.4;cursor:default}
.btn.primary{background:var(--accent);color:#1a1405;border-color:var(--accent);font-weight:650}
.btn.primary:hover:not(:disabled){background:var(--accent2);border-color:var(--accent2)}
.btn.icon{padding:7px 10px}
kbd{font:11px ui-monospace,monospace;background:var(--bg);border:1px solid var(--line);border-radius:4px;padding:0 4px;color:var(--muted)}

/* move list */
.moves-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.moves-head h2,.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.9px;color:var(--muted);margin:0;font-weight:650}
#moves{max-height:min(34vh,330px);overflow:auto;border-radius:8px;background:var(--bg);border:1px solid var(--line)}
#moves table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
#moves td{padding:4px 8px}
#moves td.n{color:var(--muted);width:38px;text-align:right;padding-right:4px}
#moves tr:nth-child(even){background:rgba(255,255,255,.02)}
.mv{cursor:pointer;border-radius:5px;padding:2px 6px;display:inline-flex;gap:6px;align-items:baseline}
.mv:hover{background:var(--panel2)}
.mv.cur{background:var(--accent);color:#1a1405}
.mv.cur .t{color:#3d300c}
.mv .t{font-size:11px;color:var(--muted)}
.mv .t.over{color:var(--bad);font-weight:700}
.mv.bot::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--accent);display:inline-block;align-self:center}
.mv.cur.bot::before{background:#1a1405}
.empty{color:var(--muted);padding:14px;text-align:center;font-size:13px}
.nav{display:flex;gap:6px;margin-top:8px;justify-content:center}

pre.log{margin:8px 0 0;max-height:170px;overflow:auto;background:var(--bg);border:1px solid var(--line);border-radius:8px;
  padding:8px 10px;font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;color:#cfd3da;white-space:pre-wrap;word-break:break-word}
details summary{cursor:pointer;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.9px;font-weight:650}
.err{color:#ffd3cd;background:#3a2020;border-color:#7a3a33}

/* dialog */
dialog{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:16px;padding:0;width:min(460px,94vw);
  box-shadow:0 30px 80px rgba(0,0,0,.6)}
dialog::backdrop{background:rgba(5,6,9,.65);backdrop-filter:blur(2px)}
.dlg{padding:20px 22px;display:flex;flex-direction:column;gap:16px}
.dlg h3{margin:0;font-size:18px}
.field label.lab{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.8px;color:var(--muted);margin-bottom:6px;font-weight:650}
.seg{display:flex;background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:3px;gap:3px}
.seg input{display:none}
.seg label{flex:1;text-align:center;padding:7px 6px;border-radius:7px;cursor:pointer;color:var(--muted);user-select:none}
.seg input:checked+label{background:var(--panel2);color:var(--text);box-shadow:0 0 0 1px var(--line)}
.row{display:flex;gap:8px;align-items:center;margin-top:8px}
.inp{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:7px 10px;width:100%}
textarea.inp{resize:vertical;min-height:56px;font:12px ui-monospace,monospace}
.check{display:flex;gap:10px;align-items:flex-start;cursor:pointer}
.check input{margin-top:3px;accent-color:var(--accent)}
.check small{color:var(--muted);display:block}
.hidden{display:none!important}
#toast{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);background:var(--panel2);border:1px solid var(--line);
  padding:9px 16px;border-radius:10px;opacity:0;transition:opacity .2s;pointer-events:none;z-index:99;max-width:80vw}
#toast.show{opacity:1}
.help{color:var(--muted);font-size:12.5px}
</style>
</head>
<body>
<div class="app">
  <div class="boardwrap" id="boardwrap">
    <div class="viewing-note" id="viewingNote">Viewing an earlier position · press <kbd>End</kbd> to return</div>
    <div id="board"></div>
    <div id="promo"><div class="box" id="promoBox"></div></div>
  </div>

  <div class="side">
    <div class="card">
      <div class="brand"><h1>Chessbot League <span>Sparring</span></h1><small id="botfile"></small></div>
      <div class="meta" id="meta"></div>
    </div>

    <div class="card" id="statusCard">
      <div class="status">
        <div class="icon" id="sIcon"></div>
        <div><div class="main" id="sMain">Loading…</div><div class="sub" id="sSub"></div></div>
      </div>
      <div class="timebar" id="timebar"><i id="timefill"></i></div>
    </div>

    <div class="card">
      <div class="btns">
        <button class="btn primary" id="bNew" title="New game (N)">New game</button>
        <button class="btn" id="bRematch" title="Same settings and start position, colours swapped (R)">Rematch ⇄</button>
        <button class="btn" id="bUndo" title="Take back your last move (U)">↶ Undo</button>
        <button class="btn" id="bFlip" title="Flip board (F)">⇅ Flip</button>
      </div>
    </div>

    <div class="card">
      <div class="moves-head"><h2>Moves</h2><span class="help" id="plyInfo"></span></div>
      <div id="moves"></div>
      <div class="nav">
        <button class="btn icon" id="nFirst" title="Start (Home)">⏮</button>
        <button class="btn icon" id="nPrev" title="Back (←)">◀</button>
        <button class="btn icon" id="nNext" title="Forward (→)">▶</button>
        <button class="btn icon" id="nLast" title="Live position (End)">⏭</button>
      </div>
    </div>

    <div class="card">
      <div class="btns">
        <button class="btn" id="bFen">Copy FEN</button>
        <button class="btn" id="bPgn">Copy PGN</button>
        <button class="btn" id="bDl">Download PGN</button>
      </div>
      <details id="logBox" style="margin-top:12px">
        <summary>Bot output</summary>
        <pre class="log" id="log"></pre>
      </details>
    </div>
  </div>
</div>
<img id="drag" alt="">
<div id="toast"></div>

<dialog id="dlg">
  <form method="dialog" class="dlg" id="newForm">
    <h3>New game</h3>
    <div class="field">
      <label class="lab">You play</label>
      <div class="seg">
        <input type="radio" name="color" id="cW" value="white" checked><label for="cW">White</label>
        <input type="radio" name="color" id="cB" value="black"><label for="cB">Black</label>
        <input type="radio" name="color" id="cR" value="random"><label for="cR">Random</label>
      </div>
    </div>
    <div class="field">
      <label class="lab">Start position</label>
      <div class="seg">
        <input type="radio" name="start" id="sR" value="random960" checked><label for="sR">Random 960</label>
        <input type="radio" name="start" id="sS" value="standard"><label for="sS">Standard</label>
        <input type="radio" name="start" id="sN" value="number"><label for="sN">Number</label>
        <input type="radio" name="start" id="sF" value="fen"><label for="sF">FEN</label>
      </div>
      <div class="row hidden" id="numRow"><input class="inp" type="number" min="0" max="959" id="posNum" value="518" placeholder="0 – 959"></div>
      <div class="row hidden" id="fenRow"><textarea class="inp" id="fenIn" placeholder="Paste a FEN (Chess960 castling like HAha is fine)"></textarea></div>
    </div>
    <div class="field">
      <label class="lab">Bot time per move</label>
      <div class="seg">
        <input type="radio" name="time" id="t1" value="0.25"><label for="t1">0.25 s<br><small class="help">Round 1</small></label>
        <input type="radio" name="time" id="t2" value="0.5" checked><label for="t2">0.5 s<br><small class="help">Round 2</small></label>
        <input type="radio" name="time" id="t3" value="1"><label for="t3">1 s<br><small class="help">Round 3</small></label>
        <input type="radio" name="time" id="t4" value="custom"><label for="t4">Custom<br><small class="help">&nbsp;</small></label>
      </div>
      <div class="row hidden" id="customRow"><input class="inp" type="number" step="0.05" min="0.05" id="customT" value="2" placeholder="seconds"><span class="help">seconds</span></div>
    </div>
    <label class="check"><input type="checkbox" id="strict">
      <span>Arena timing<small>Bot forfeits if a move takes longer than the limit + 50 ms. Off: over-time moves are only flagged in red.</small></span></label>
    <div class="btns" style="justify-content:flex-end">
      <button class="btn" value="cancel" formnovalidate>Cancel</button>
      <button class="btn primary" id="startBtn" value="start">Start game</button>
    </div>
  </form>
</dialog>

<script>
const $ = id => document.getElementById(id);
const FILES = "abcdefgh";
let S = null;            // server state
let view = null;         // null = live, otherwise ply index (0 = start position)
let flipped = false;     // extra flip on top of colour orientation
let sel = null;          // selected square (live only)
let thinking = false, thinkT0 = 0, thinkTimer = null;
let drag = null;
let lastSettings = null;

// ---------- helpers ----------
function toast(msg, ms=1800){ const t=$("toast"); t.textContent=msg; t.classList.add("show"); clearTimeout(t._h); t._h=setTimeout(()=>t.classList.remove("show"), ms); }
function store(k,v){ try{ localStorage.setItem(k, JSON.stringify(v)); }catch(e){} }
function load(k){ try{ return JSON.parse(localStorage.getItem(k)); }catch(e){ return null; } }
async function api(path, body){
  const r = await fetch(path, {method: body===undefined ? "GET":"POST", headers:{"Content-Type":"application/json"}, body: body===undefined?undefined:JSON.stringify(body)});
  return r.json();
}
function parseFen(fen){
  const map = {}; const rows = fen.split(" ")[0].split("/");
  rows.forEach((row, i) => { let f = 0; for (const ch of row){ if (/\d/.test(ch)) f += +ch; else { map[FILES[f] + (8-i)] = ch; f++; } } });
  return map;
}
const isWhite = p => p === p.toUpperCase();
const orientBlack = () => (S && S.human === "black") !== flipped;
const liveView = () => view === null || (S && view === S.history.length);
function viewFen(){ if (liveView()) return S.fen; return view === 0 ? S.startFen : S.history[view-1].fen; }
function viewLast(){ const n = liveView() ? S.history.length : view; return n>0 ? S.history[n-1] : null; }
function pieceUrl(p){ return "/piece/" + p + ".svg"; }

// ---------- board rendering ----------
function render(){
  if (!S) return;
  const board = $("board"); board.innerHTML = "";
  const pos = parseFen(viewFen());
  const last = viewLast();
  const live = liveView();
  const targets = live && sel ? targetsFrom(sel) : new Map();
  const checkSq = live ? S.check : null;
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++){
    const file = orientBlack() ? 7-c : c, rank = orientBlack() ? r+1 : 8-r;
    const name = FILES[file] + rank;
    const d = document.createElement("div");
    d.className = "sq " + ((file + rank) % 2 === 0 ? "l" : "d");
    d.dataset.sq = name;
    if (last && (last.from === name || last.to === name)) d.classList.add("last");
    if (sel === name && live) d.classList.add("sel");
    if (checkSq === name) d.classList.add("check");
    const p = pos[name];
    if (p){ const img = document.createElement("img"); img.className="pc"; img.src=pieceUrl(p); img.alt=p; img.draggable=false;
            if (drag && drag.from===name) img.classList.add("ghosted"); d.appendChild(img); }
    if (targets.has(name)){
      const kind = targets.get(name);
      const m = document.createElement("div");
      m.className = kind === "castle" ? "castle-hint" : (p ? "ring" : "dot");
      d.appendChild(m);
    }
    if (r === 7){ const s=document.createElement("span"); s.className="coord f"; s.textContent=FILES[file]; d.appendChild(s); }
    if (c === 0){ const s=document.createElement("span"); s.className="coord r"; s.textContent=rank; d.appendChild(s); }
    board.appendChild(d);
  }
  $("boardwrap").classList.toggle("past", !live);
  renderSide();
}

function renderSide(){
  // header
  $("botfile").textContent = S.bot.file;
  const meta = [];
  meta.push(`<span class="chip">Start <b>${S.posLabel}</b></span>`);
  meta.push(`<span class="chip">You <b>${S.human}</b></span>`);
  meta.push(`<span class="chip">Bot limit <b>${S.timeLimit}s</b>${S.strict?" · strict":""}</span>`);
  if (S.bot.loaded) meta.push(`<span class="chip">Load <b>${S.bot.loadMs} ms</b></span>`);
  else meta.push(`<span class="chip bad">Bot failed to load</span>`);
  if (S.bot.avgMs !== null) meta.push(`<span class="chip">Avg <b>${Math.round(S.bot.avgMs)} ms</b> · max <b>${Math.round(S.bot.maxMs)} ms</b></span>`);
  $("meta").innerHTML = meta.join("");

  // status
  const card = $("statusCard"); card.className = "card";
  const icon = $("sIcon"), main = $("sMain"), sub = $("sSub");
  $("timebar").classList.toggle("hidden", !thinking);
  if (!S.bot.loaded){
    card.classList.add("result-loss"); icon.textContent = "!"; main.textContent = "Bot could not be loaded";
    sub.textContent = "See Bot output below for the error.";
  } else if (S.result){
    const w = S.result.winner;
    card.classList.add(w === "you" ? "result-win" : w === "bot" ? "result-loss" : "result-draw");
    icon.textContent = w === "you" ? "★" : w === "bot" ? "✕" : "½";
    main.textContent = (w === "you" ? "You won" : w === "bot" ? "Your bot won" : "Draw") + "  " + S.result.score;
    sub.textContent = S.result.reason.charAt(0).toUpperCase() + S.result.reason.slice(1) + " · " + S.plies + " plies";
  } else if (thinking){
    icon.innerHTML = '<div class="spin"></div>'; main.textContent = "Bot is thinking…";
    sub.textContent = `Limit ${Math.round(S.timeLimit*1000)} ms (+${Math.round(S.tolerance*1000)} ms tolerance)`;
  } else if (S.humanToMove){
    icon.textContent = S.human === "white" ? "♔" : "♚";
    main.textContent = S.check ? "Your move — you're in check" : "Your move";
    const lb = [...S.history].reverse().find(h => h.by === "bot");
    sub.innerHTML = lb ? `Bot played <b>${lb.san}</b> in ${Math.round(lb.ms)} ms${lb.over?' <span style="color:var(--bad)">· over time</span>':""}` : "Click or drag a piece. Castle by moving the king onto its rook.";
  } else {
    icon.textContent = "…"; main.textContent = "Waiting for the bot"; sub.textContent = "";
  }

  // moves
  const H = S.history;
  $("plyInfo").textContent = `${S.plies} / ${S.maxPlies} plies`;
  if (!H.length){ $("moves").innerHTML = '<div class="empty">No moves yet</div>'; }
  else {
    const rows = []; let row = null;
    H.forEach((h, i) => {
      if (h.color === "w" || !row){ row = {n:h.num, w:null, b:null}; rows.push(row); }
      row[h.color] = i;
    });
    const cur = liveView() ? H.length : view;
    const cell = i => {
      if (i === null) return "<td></td>";
      const h = H[i];
      const t = h.by === "bot" ? `<span class="t ${h.over?"over":""}">${Math.round(h.ms)}ms</span>` : "";
      return `<td><span class="mv ${h.by} ${i+1===cur?"cur":""}" data-ply="${i+1}" title="${h.by==="bot"?"Bot":"You"} · ${h.uci}">${h.san}${t}</span></td>`;
    };
    $("moves").innerHTML = "<table>" + rows.map(r => `<tr><td class="n">${r.n}.</td>${r.w===null?'<td><span class="help">…</span></td>':cell(r.w)}${cell(r.b)}</tr>`).join("") + "</table>";
    const curEl = $("moves").querySelector(".cur"); if (curEl) curEl.scrollIntoView({block:"nearest"});
  }
  const n = S.history.length, at = liveView() ? n : view;
  $("nFirst").disabled = $("nPrev").disabled = at === 0;
  $("nNext").disabled = $("nLast").disabled = at === n;
  $("bUndo").disabled = thinking || !S.history.some(h => h.by === "you");
  $("bNew").disabled = $("bRematch").disabled = thinking;

  // log
  let log = "";
  if (S.bot.error) log += S.bot.error + "\n";
  if (S.bot.loadLog) log += "[import]\n" + S.bot.loadLog + "\n";
  S.history.forEach((h, i) => { if (h.by === "bot" && h.log) log += `[${h.num}${h.color==="w"?".":"..."} ${h.san}]\n${h.log}\n`; });
  if (S.botTrace) log += S.botTrace;
  $("log").textContent = log.trim() || "(nothing printed)";
  $("log").classList.toggle("err", !!(S.bot.error || S.botTrace));
  if (S.bot.error || S.botTrace) $("logBox").open = true;
  $("log").scrollTop = $("log").scrollHeight;
}

// ---------- moves ----------
function targetsFrom(from){
  const t = new Map();
  for (const m of S.legal) if (m.from === from){
    if (m.castle){ if (!t.has(m.castle)) t.set(m.castle, "move"); t.set(m.to, "castle"); }
    else t.set(m.to, "move");
  }
  return t;
}
function candidates(from, to){
  let c = S.legal.filter(m => m.from === from && m.to === to && !m.castle);
  if (!c.length) c = S.legal.filter(m => m.from === from && m.castle && (m.castle === to || m.to === to));
  return c;
}
function canMove(){ return S && S.humanToMove && !thinking && liveView(); }
function ownPiece(name){ const p = parseFen(S.fen)[name]; return p && (isWhite(p) === (S.human === "white")); }

async function attempt(from, to){
  const c = candidates(from, to);
  if (!c.length) return false;
  let move = c[0];
  if (c.some(m => m.promo)){
    const choice = await pickPromotion();
    if (!choice) { sel = null; render(); return true; }
    move = c.find(m => m.promo === choice);
  }
  sel = null;
  await play(move.uci);
  return true;
}

function pickPromotion(){
  return new Promise(res => {
    const box = $("promoBox"); box.innerHTML = "";
    const white = S.human === "white";
    for (const p of ["q","r","b","n"]){
      const b = document.createElement("button"); const img = document.createElement("img");
      img.src = pieceUrl(white ? p.toUpperCase() : p); b.appendChild(img);
      b.onclick = e => { e.stopPropagation(); $("promo").style.display = "none"; res(p); };
      box.appendChild(b);
    }
    $("promo").style.display = "flex";
    $("promo").onclick = () => { $("promo").style.display = "none"; res(null); };
  });
}

async function play(uci){
  const st = await api("/api/move", {uci});
  if (st.error){ S = st; render(); toast(st.error); return; }
  S = st; view = null; render();
  await botTurn();
}

async function botTurn(){
  if (!S || S.result || S.humanToMove || !S.bot.loaded) return;
  thinking = true; thinkT0 = performance.now(); render(); tickBar();
  const st = await api("/api/bot", {});
  thinking = false; cancelAnimationFrame(thinkTimer);
  S = st; view = null; render();
  if (st.error) toast(st.error.split("\n")[0], 3500);
}
function tickBar(){
  if (!thinking) return;
  const el = (performance.now() - thinkT0) / 1000;
  const lim = S.timeLimit + S.tolerance;
  $("timefill").style.width = Math.min(100, el / lim * 100) + "%";
  $("timebar").classList.toggle("over", el > lim);
  thinkTimer = requestAnimationFrame(tickBar);
}

// ---------- pointer interaction (click or drag) ----------
function sqAt(x, y){ const el = document.elementFromPoint(x, y); const s = el && el.closest(".sq"); return s ? s.dataset.sq : null; }

$("board").addEventListener("pointerdown", e => {
  if (!canMove()) { if (!liveView()) toast("Press End (or ⏭) to return to the live position"); return; }
  const name = sqAt(e.clientX, e.clientY); if (!name) return;
  // king selected + clicking own rook = castle (Chess960 style)
  if (sel && sel !== name && candidates(sel, name).length){ attempt(sel, name); return; }
  if (ownPiece(name)){
    sel = name;
    drag = {from: name, x0: e.clientX, y0: e.clientY, moved: false, over: null};
    const img = $("drag"); img.src = pieceUrl(parseFen(S.fen)[name]);
    $("board").setPointerCapture(e.pointerId);
    render();
  } else { sel = null; render(); }
});
$("board").addEventListener("pointermove", e => {
  if (!drag) return;
  if (!drag.moved && Math.hypot(e.clientX-drag.x0, e.clientY-drag.y0) > 4){
    drag.moved = true; $("drag").style.display = "block";
    const pc = $("board").querySelector(`[data-sq="${drag.from}"] .pc`); if (pc) pc.classList.add("ghosted");
  }
  if (drag.moved){
    const img = $("drag"); img.style.left = e.clientX + "px"; img.style.top = e.clientY + "px";
    const over = sqAt(e.clientX, e.clientY);
    if (over !== drag.over){
      document.querySelectorAll(".sq.hover").forEach(x => x.classList.remove("hover"));
      if (over && candidates(drag.from, over).length) document.querySelector(`[data-sq="${over}"]`).classList.add("hover");
      drag.over = over;
    }
  }
});
$("board").addEventListener("pointerup", async e => {
  if (!drag) return;
  const d = drag; drag = null; $("drag").style.display = "none";
  document.querySelectorAll(".sq.hover").forEach(x => x.classList.remove("hover"));
  if (d.moved){
    const to = sqAt(e.clientX, e.clientY);
    if (to && to !== d.from && await attempt(d.from, to)) return;
  }
  render();
});
$("board").addEventListener("pointercancel", () => { drag = null; $("drag").style.display = "none"; render(); });

// ---------- navigation ----------
function goto(ply){
  const n = S.history.length;
  ply = Math.max(0, Math.min(n, ply));
  view = ply === n ? null : ply; sel = null; render();
}
const curPly = () => liveView() ? S.history.length : view;
$("nFirst").onclick = () => goto(0);
$("nPrev").onclick = () => goto(curPly()-1);
$("nNext").onclick = () => goto(curPly()+1);
$("nLast").onclick = () => goto(S.history.length);
$("moves").addEventListener("click", e => { const m = e.target.closest(".mv"); if (m) goto(+m.dataset.ply); });

// ---------- buttons ----------
$("bFlip").onclick = () => { flipped = !flipped; render(); };
$("bUndo").onclick = async () => {
  if (thinking) return;
  const st = await api("/api/undo", {}); S = st; view = null; sel = null; render();
  if (st.error) toast(st.error);
};
$("bFen").onclick = () => copy(viewFen(), "FEN copied");
$("bPgn").onclick = () => copy(S.pgn, "PGN copied");
$("bDl").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([S.pgn], {type:"application/x-chess-pgn"}));
  a.download = "practice-" + new Date().toISOString().slice(0,16).replace(/[:T]/g,"-") + ".pgn"; a.click();
};
async function copy(text, msg){
  try { await navigator.clipboard.writeText(text); toast(msg); }
  catch(e){ const t = document.createElement("textarea"); t.value = text; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove(); toast(msg); }
}

// ---------- new game dialog ----------
function syncDialog(){
  const start = document.querySelector('input[name="start"]:checked').value;
  $("numRow").classList.toggle("hidden", start !== "number");
  $("fenRow").classList.toggle("hidden", start !== "fen");
  $("customRow").classList.toggle("hidden", document.querySelector('input[name="time"]:checked').value !== "custom");
}
document.querySelectorAll('#newForm input[type="radio"]').forEach(r => r.addEventListener("change", syncDialog));
function openDialog(){
  const s = load("cbl-settings");
  if (s){
    const set = (n, v) => { const el = document.querySelector(`input[name="${n}"][value="${v}"]`); if (el) el.checked = true; };
    set("color", s.colorPick); set("start", s.start); set("time", s.timePick);
    if (s.number !== undefined) $("posNum").value = s.number;
    if (s.fen) $("fenIn").value = s.fen;
    if (s.custom) $("customT").value = s.custom;
    $("strict").checked = !!s.strict;
  }
  syncDialog(); $("dlg").showModal();
}
$("bNew").onclick = openDialog;
$("dlg").addEventListener("close", async () => {
  if ($("dlg").returnValue !== "start") return;
  const v = n => document.querySelector(`input[name="${n}"]:checked`).value;
  const timePick = v("time");
  const settings = {
    colorPick: v("color"), color: v("color"), start: v("start"), number: +$("posNum").value,
    fen: $("fenIn").value, timePick, custom: +$("customT").value,
    time: timePick === "custom" ? +$("customT").value : +timePick, strict: $("strict").checked,
  };
  store("cbl-settings", settings);
  await newGame(settings);
});
async function newGame(settings){
  lastSettings = settings;
  const st = await api("/api/new", settings);
  S = st; view = null; sel = null; flipped = false; render();
  if (st.error){ toast(st.error, 3500); return; }
  toast(`${st.posLabel} · you are ${st.human}`);
  await botTurn();
}
$("bRematch").onclick = () => {
  if (!S) return;
  const base = lastSettings || load("cbl-settings") || {time: S.timeLimit, strict: S.strict};
  newGame({...base, color: S.human === "white" ? "black" : "white", start: "fen", fen: S.startFen});
};

// ---------- keyboard ----------
document.addEventListener("keydown", e => {
  if ($("dlg").open || e.target.matches("input,textarea")) return;
  if (e.key === "ArrowLeft"){ goto(curPly()-1); e.preventDefault(); }
  else if (e.key === "ArrowRight"){ goto(curPly()+1); e.preventDefault(); }
  else if (e.key === "Home") goto(0);
  else if (e.key === "End") goto(S.history.length);
  else if (e.key === "f" || e.key === "F") $("bFlip").click();
  else if (e.key === "u" || e.key === "U") $("bUndo").click();
  else if (e.key === "n" || e.key === "N") openDialog();
  else if (e.key === "r" || e.key === "R") $("bRematch").click();
  else if (e.key === "Escape"){ sel = null; render(); }
});

// ---------- boot ----------
(async () => {
  for (const p of "KQRBNPkqrbnp") { const i = new Image(); i.src = pieceUrl(p); }  // warm cache
  S = await api("/api/state"); render();
  if (!S.history.length) openDialog();
})();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Play against your Chessbot League bot in the browser.")
    ap.add_argument("bot", nargs="?", default="bot.py", help="path to your bot file (default: ./bot.py)")
    ap.add_argument("--port", type=int, default=8960)
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()

    global GAME
    GAME = Game(args.bot)
    if GAME.bot_error:
        print("!! Could not load the bot:\n" + GAME.bot_error)
    else:
        print(f"Loaded {GAME.bot_path} in {GAME.load_ms:.0f} ms")

    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit("No free port found.")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Open {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()