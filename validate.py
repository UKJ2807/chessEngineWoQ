#!/usr/bin/env python3
"""
Checks your submission EXACTLY the way the arena will run it.
You only get one submission, so run this on your final zip before uploading.

  python validate.py                      # checks submission.zip
  python validate.py my_submission.zip
  python validate.py my_bot               # checks a folder (before zipping)
  python validate.py --round 3 --variant threecheck finals.zip   # finals resubmission

What it checks
  1. Structure   finds bot.py exactly as the arena does (only bot.py is used; <= 100 KB),
                 and your README.md
  2. Code        only allowed imports and calls (static scan, nothing is run)
  3. Loading     bot.py imports within 5 s and defines get_move
  4. Edge cases  legal moves in tricky positions (check, promotion, en passant,
                 Chess960 castling) within the time limit
  5. Full games  2 complete Chess960 games vs house level 1 at the round's time limit
                 (Round 1 unless --round is given), under --variant rules if given
  6. Rules       short games under every rule variant in core/variants.py, to check
                 your bot never hard-codes the rules (warning only)
  7. Memory      peak memory use (warning only; not measured on Windows)
"""

import argparse
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

if sys.version_info < (3, 10):
    sys.exit("Please use Python 3.10 or newer (the arena runs Python 3.14).")

import chess

from core import checks, config, variants
from core.extract import SKIP, BadZip, extract_bot, extract_readme
from core.bot_runner import BotFailure, BotProcess
from core.positions import pick_positions
from core.referee import play_game

KIT = Path(__file__).resolve().parent
TIME = config.TIME_PER_MOVE["round1"]

TRICKY = [
    ("only one legal move (in check)", "7k/8/8/8/8/8/6q1/7K w - - 0 1"),
    ("pawn promotion", "8/P6k/8/8/8/8/8/K7 w - - 0 1"),
    ("en passant", "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"),
    ("Chess960 castling", "1r3k1r/pppppppp/8/8/8/8/PPPPPPPP/1R3K1R w HBhb - 0 1"),
    ("Black to move, mate in one available", "6k1/8/8/8/8/8/q4PPP/6K1 b - - 0 1"),
]
VARIANTS = [v for v in variants.available() if v != "standard"]

errors, warnings = [], []


def header(n, title):
    print(f"\n[{n}/7] {title}")


def ok(msg):
    print(f"   OK    {msg}")


def fail(msg):
    errors.append(msg)
    print(f"   FAIL  {msg}")


def warn(msg):
    warnings.append(msg)
    print(f"   WARN  {msg}")


# ---------------------------------------------------------------------------
def prepare(path, workdir):
    """Takes bot.py out of the submission exactly as the arena does. Returns its folder, or None."""
    sub = workdir / "sub"
    sub.mkdir()
    path = Path(path)
    limit = f"{config.MAX_SUBMISSION_BYTES // 1024} KB"

    if path.is_dir():
        if not (path / "bot.py").is_file():
            fail(f"no bot.py in {path}")
            return None
        shutil.copy2(path / "bot.py", sub / "bot.py")
        others = sorted(p.relative_to(path).as_posix() for p in path.rglob("*")
                        if p.is_file() and not SKIP & set(p.relative_to(path).parts)
                        and p.name not in ("bot.py", "README.md") and p.suffix != ".pyc")
        has_readme = (path / "README.md").is_file()
    elif path.is_file():
        try:
            src, others = extract_bot(path, sub / "bot.py")
        except BadZip as e:
            fail(str(e))
            return None
        if src != "bot.py":
            warn(f"used '{src}' as your bot; name it bot.py")
        has_readme = extract_readme(path, workdir / "README.md")
    else:
        fail(f"{path} does not exist")
        return None

    size = (sub / "bot.py").stat().st_size
    if size > config.MAX_SUBMISSION_BYTES:
        fail(f"bot.py is {size / 1024:.0f} KB; the limit is {limit}")
    else:
        ok(f"bot.py found, {size / 1024:.0f} KB (limit {limit})")
    if others:
        warn("only bot.py runs in the arena; these files are NOT used: " + ", ".join(others[:5])
             + (" ..." if len(others) > 5 else "") + ". Anything your bot needs must be inside bot.py.")
    if not has_readme:
        warn("no README.md describing your approach (required by the rules)")
    else:
        ok("README.md found")
    return sub


# ---------------------------------------------------------------------------
def single_move_test(sub, label, fen, variant="standard"):
    bot = BotProcess(sub, name="your bot", stderr=None)
    board = chess.Board(fen, chess960=True)
    try:
        bot.start()
        ans = bot.request_move(board.fen(), [], TIME, variant)
        move = chess.Move.from_uci(ans.uci)
        if move in board.legal_moves:
            ok(f"{label}: played {board.san(move)} in {ans.seconds:.3f}s")
        else:
            fail(f"{label}: returned {ans.uci}, which is ILLEGAL here ({fen})")
    except BotFailure as e:
        fail(f"{label}: {e.reason}: {e.message.strip()}")
    finally:
        bot.close()


def main():
    ap = argparse.ArgumentParser(description="Validate your Chessbot League submission.")
    ap.add_argument("submission", nargs="?", default="submission.zip", help="zip file or bot folder (default: submission.zip)")
    ap.add_argument("--quick", action="store_true", help="skip the full games (not recommended before submitting)")
    ap.add_argument("--round", type=int, choices=[1, 2, 3], default=1,
                    help="use this round's time limit (default 1: the strictest)")
    ap.add_argument("--variant", default="standard",
                    help="play the full games under this rule variant (finals), e.g. threecheck")
    args = ap.parse_args()
    global TIME
    TIME = config.TIME_PER_MOVE[f"round{args.round}"]
    try:
        variants.find(args.variant)
    except ValueError as e:
        sys.exit(str(e))

    print("=" * 64)
    print(" Chessbot League submission validator")
    print("=" * 64)
    t_start = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        header(1, "Structure")
        sub = prepare(args.submission, Path(tmp))
        if sub is None:
            return report(t_start)

        header(2, "Code scan")
        errs, warns = checks.scan(sub)
        for e in errs:
            fail(e)
        for w in warns:
            warn(w)
        if not errs:
            ok("only allowed imports and calls")

        header(3, "Loading bot.py")
        bot = BotProcess(sub, name="your bot")
        t0 = time.perf_counter()
        try:
            bot.start()
            ok(f"imported in {time.perf_counter() - t0:.2f}s (limit {config.IMPORT_TIMEOUT:.0f}s), get_move found")
        except BotFailure as e:
            fail(e.message.strip())
            return report(t_start)
        finally:
            bot.close()

        header(4, f"Edge cases ({TIME}s per move)")
        for label, fen in TRICKY:
            single_move_test(sub, label, fen)

        rules = "" if args.variant == "standard" else f", {args.variant} rules"
        header(5, f"Full games vs house level 1 ({TIME}s per move{rules})")
        if args.quick:
            warn("skipped (--quick)")
        else:
            pid = pick_positions(1, int(time.time()))[0]
            for me_white in (True, False):
                me = BotProcess(sub, name="your bot")
                house = BotProcess(KIT / "house_bots" / "level1.py", name="level1")
                w, b = (me, house) if me_white else (house, me)
                r = play_game(w, b, pid, TIME, variant=args.variant)
                colour = "White" if me_white else "Black"
                times = r.think_times.get("your bot", [])
                tmax = max(times) if times else 0.0
                line = f"as {colour}, position #{pid}: {r.result} ({r.reason}, {r.plies} plies), max think {tmax:.3f}s"
                if any(k in r.reason for k in ("illegal", "timeout", "crash", "invalid", "failed")) \
                        and r.score_for(me_white) == 0.0:
                    fail(line + "\n         " + r.error.strip().replace("\n", "\n         "))
                else:
                    ok(line)
                    if tmax > 0.85 * TIME:
                        warn(f"your slowest move took {tmax:.3f}s of {TIME}s. The arena laptop may be "
                             f"slower than yours; keep a bigger safety margin")

        header(6, "Rule-agnostic check (warning only)")
        rnd = KIT / "examples" / "random_bot.py"
        bad = []
        for v in VARIANTS:
            me = BotProcess(sub, name="your bot", stderr=None)
            r = play_game(me, BotProcess(rnd, name="random"), 518, TIME, variant=v, max_plies=30)
            if r.score_for(True) == 0.0 and any(k in r.reason for k in ("illegal", "crash", "invalid", "timeout")):
                bad.append(f"{v}: {r.reason}: {r.error.strip().splitlines()[-1] if r.error else ''}")
        if bad:
            warn("your bot failed when the rules changed. Make sure it only uses board.legal_moves, "
                 "push/pop and is_game_over(), and never hard-codes chess rules:\n         " + "\n         ".join(bad))
        else:
            ok(f"played legal moves under {len(VARIANTS)} different rule sets")

        header(7, "Memory")
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            peak_mb = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
            msg = f"peak memory of a bot process: {peak_mb:.0f} MB (limit {config.MEMORY_LIMIT_MB} MB)"
            if peak_mb > config.MEMORY_LIMIT_MB:
                fail(msg)
            elif peak_mb > 0.8 * config.MEMORY_LIMIT_MB:
                warn(msg + ", close to the limit")
            else:
                ok(msg)
        except ImportError:
            warn("memory can't be measured on Windows. Keep big tables well under 256 MB")

    return report(t_start)


def report(t_start):
    print("\n" + "=" * 64)
    if errors:
        print(f" FAILED: {len(errors)} problem(s). Fix them before submitting:")
        for e in errors:
            print("   *", e.splitlines()[0])
    else:
        print(" PASSED: this submission will run in the arena.")
        if warnings:
            print(f" ({len(warnings)} warning(s) above, worth a look.)")
    print(f" ({time.time() - t_start:.0f}s)")
    print("=" * 64)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
