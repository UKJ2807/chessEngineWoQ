"""
NeuralGambit - Chessbot League 2026 (Chess960)

Python port of the NeuralGambit C++ engine ("Week 4 and 5/updated chess engine").
The opening book is removed: Chess960 shuffles the back rank, so book lines
never apply (and opening books are banned).

Search : iterative deepening, aspiration windows, principal variation search,
         transposition table, null-move pruning, late move reductions,
         check extensions, killer + history move ordering, quiescence search.
Eval   : material, piece-square tables (middlegame / endgame king blended by
         game phase), passed pawns, doubled / isolated pawns, rooks on open
         files, bishop pair.

Rules  : every legal move and every game result comes from python-chess.
         If the board is a rule variant (a chess.Board subclass, as in the
         finals), wins / losses / draws are read from python-chess's variant
         methods instead of assuming normal checkmate and stalemate.
"""

import gc
import time

import chess
from chess import WHITE, BLACK, scan_forward

# Python's cycle collector can pause for tens of milliseconds once the
# transposition table is large. Nothing here creates reference cycles, so
# plain reference counting frees everything and the pauses are avoided.
gc.disable()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MATE = 100000
MATE_BOUND = MATE - 1000          # scores beyond this are "mate in N"
MAX_PLY = 64
INF = 10 ** 9
EXACT, LOWER, UPPER = 0, 1, 2
TT_MAX = 300000                   # entries; about 80 MB at most

PIECE_VAL = [0, 100, 320, 330, 500, 900, 20000]   # by python-chess piece type

# ---------------------------------------------------------------------------
# Piece-square tables, as in the C++ engine. Written as you see the board
# from White's side: the first row is rank 8, the last row is rank 1.
# ---------------------------------------------------------------------------
PAWN_T = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
KNIGHT_T = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
BISHOP_T = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
ROOK_T = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
]
QUEEN_T = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]
KING_MID_T = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]
KING_END_T = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]


def _tables(table, value):
    """Material + table bonus, indexed by python-chess square (a1 = 0, h8 = 63).

    For White, square s sits on row (7 - rank) of the visual table, which is
    index s ^ 56. Black sees the board mirrored, so it uses index s directly.
    """
    white = [value + table[s ^ 56] for s in range(64)]
    black = [value + table[s] for s in range(64)]
    return white, black


PAWN_W, PAWN_B = _tables(PAWN_T, 100)
KNIGHT_W, KNIGHT_B = _tables(KNIGHT_T, 320)
BISHOP_W, BISHOP_B = _tables(BISHOP_T, 330)
ROOK_W, ROOK_B = _tables(ROOK_T, 500)
QUEEN_W, QUEEN_B = _tables(QUEEN_T, 900)
KMID_W, KMID_B = _tables(KING_MID_T, 0)
KEND_W, KEND_B = _tables(KING_END_T, 0)

PASSED_BONUS = [0, 10, 20, 35, 55, 80, 110, 0]   # by rank, from the pawn's side
DOUBLED_PEN = 15
ISOLATED_PEN = 15
BISHOP_PAIR = 30
ROOK_OPEN = 20
ROOK_HALF_OPEN = 10

# Bitboard masks, built once at import.
FILE_BB = [chess.BB_FILES[f] for f in range(8)]
ADJ_FILES = [(FILE_BB[f - 1] if f > 0 else 0) | (FILE_BB[f + 1] if f < 7 else 0)
             for f in range(8)]
# Squares that must hold no enemy pawn for a pawn on `sq` to be passed.
PASSED_MASK_W = [0] * 64
PASSED_MASK_B = [0] * 64
for _sq in range(64):
    _f, _r = _sq & 7, _sq >> 3
    _cols = FILE_BB[_f] | ADJ_FILES[_f]
    _ahead_w = 0
    for _rr in range(_r + 1, 8):
        _ahead_w |= chess.BB_RANKS[_rr]
    _ahead_b = 0
    for _rr in range(0, _r):
        _ahead_b |= chess.BB_RANKS[_rr]
    PASSED_MASK_W[_sq] = _cols & _ahead_w
    PASSED_MASK_B[_sq] = _cols & _ahead_b

BACK_RANKS = chess.BB_RANK_1 | chess.BB_RANK_8

# King safety: the squares just in front of the king (its file and the two
# next to it, one and two ranks ahead) where its own pawns form a shield.
SHIELD_W = [0] * 64
SHIELD_B = [0] * 64
for _sq in range(64):
    _f, _r = _sq & 7, _sq >> 3
    _cols = FILE_BB[_f] | ADJ_FILES[_f]
    _w = 0
    for _rr in (_r + 1, _r + 2):
        if _rr < 8:
            _w |= chess.BB_RANKS[_rr]
    _b = 0
    for _rr in (_r - 1, _r - 2):
        if _rr >= 0:
            _b |= chess.BB_RANKS[_rr]
    SHIELD_W[_sq] = _cols & _w
    SHIELD_B[_sq] = _cols & _b
SHIELD_PAWN = 12                  # per shield pawn, scaled down as pieces leave
OPEN_KING_FILE = 20               # no own pawn on the king's file

# Pawn-structure scores depend only on where the pawns are, which changes
# rarely, so they are cached by (white pawns, black pawns).
PAWN_CACHE = {}
PAWN_CACHE_MAX = 100000


def pawn_score(wp, bp):
    """Pawn material, table, passed, doubled and isolated terms, for White."""
    s = 0
    for sq in scan_forward(wp):
        s += PAWN_W[sq]
        if not (bp & PASSED_MASK_W[sq]):
            s += PASSED_BONUS[sq >> 3]
    for sq in scan_forward(bp):
        s -= PAWN_B[sq]
        if not (wp & PASSED_MASK_B[sq]):
            s -= PASSED_BONUS[7 - (sq >> 3)]
    for f in range(8):
        wf = wp & FILE_BB[f]
        bf = bp & FILE_BB[f]
        if wf:
            if wf & (wf - 1):
                s -= DOUBLED_PEN * (wf.bit_count() - 1)
            if not (wp & ADJ_FILES[f]):
                s -= ISOLATED_PEN
        if bf:
            if bf & (bf - 1):
                s += DOUBLED_PEN * (bf.bit_count() - 1)
            if not (bp & ADJ_FILES[f]):
                s += ISOLATED_PEN
    return s


# ---------------------------------------------------------------------------
# Evaluation: centipawns from the point of view of the side to move
# ---------------------------------------------------------------------------
def evaluate(board):
    ow = board.occupied_co[WHITE]
    ob = board.occupied_co[BLACK]
    P, N, B, R, Q = board.pawns, board.knights, board.bishops, board.rooks, board.queens
    wp = P & ow
    bp = P & ob

    # game phase: 24 = all pieces on the board (opening), 0 = bare endgame
    phase = N.bit_count() + B.bit_count() + 2 * R.bit_count() + 4 * Q.bit_count()
    if phase > 24:
        phase = 24

    # pawns: material, tables, passed / doubled / isolated (cached)
    pk = (wp, bp)
    s = PAWN_CACHE.get(pk)
    if s is None:
        s = pawn_score(wp, bp)
        if len(PAWN_CACHE) >= PAWN_CACHE_MAX:
            PAWN_CACHE.clear()
        PAWN_CACHE[pk] = s

    for sq in scan_forward(N & ow):
        s += KNIGHT_W[sq]
    for sq in scan_forward(N & ob):
        s -= KNIGHT_B[sq]

    for sq in scan_forward(B & ow):
        s += BISHOP_W[sq]
    for sq in scan_forward(B & ob):
        s -= BISHOP_B[sq]
    if (B & ow).bit_count() >= 2:
        s += BISHOP_PAIR
    if (B & ob).bit_count() >= 2:
        s -= BISHOP_PAIR

    # rooks, with a bonus on open / half-open files
    for sq in scan_forward(R & ow):
        s += ROOK_W[sq]
        fm = FILE_BB[sq & 7]
        if not (wp & fm):
            s += ROOK_HALF_OPEN if (bp & fm) else ROOK_OPEN
    for sq in scan_forward(R & ob):
        s -= ROOK_B[sq]
        fm = FILE_BB[sq & 7]
        if not (bp & fm):
            s -= ROOK_HALF_OPEN if (wp & fm) else ROOK_OPEN

    for sq in scan_forward(Q & ow):
        s += QUEEN_W[sq]
    for sq in scan_forward(Q & ob):
        s -= QUEEN_B[sq]

    # king: blend middlegame and endgame tables by phase
    wk = board.kings & ow
    bk = board.kings & ob
    # king safety (pawn shield, open king file) matters while queens and
    # pieces are still on, so it is scaled by phase
    ks = 0
    if wk:
        sq = wk.bit_length() - 1
        s += (KMID_W[sq] * phase + KEND_W[sq] * (24 - phase)) // 24
        ks += SHIELD_PAWN * min(3, (wp & SHIELD_W[sq]).bit_count())
        if not (wp & FILE_BB[sq & 7]):
            ks -= OPEN_KING_FILE
    if bk:
        sq = bk.bit_length() - 1
        s -= (KMID_B[sq] * phase + KEND_B[sq] * (24 - phase)) // 24
        ks -= SHIELD_PAWN * min(3, (bp & SHIELD_B[sq]).bit_count())
        if not (bp & FILE_BB[sq & 7]):
            ks += OPEN_KING_FILE
    s += ks * phase // 24

    return s if board.turn else -s


# ---------------------------------------------------------------------------
# Search state. The bot stays loaded for a whole game, so the transposition
# table carries over from move to move; each new game is a fresh process.
# ---------------------------------------------------------------------------
TT = {}
killers = [[None, None] for _ in range(MAX_PLY + 4)]
history = [0] * 8192              # [side][from][to] flattened
rep = {}                          # positions on the current game + search path
nodes = 0
deadline = 0.0
start_plies = 0
VARIANT = False                   # True when the board is a rule variant
NULL_OK = True                    # null-move pruning allowed for these rules
root_best = None                  # best move found so far in the current iteration


class TimeUp(Exception):
    pass


def position_key(b):
    if VARIANT:
        # includes variant state such as checks given or crazyhouse pockets
        return hash(b._transposition_key())
    return hash((b.occupied_co[True], b.occupied_co[False], b.pawns, b.knights,
                 b.bishops, b.rooks, b.queens, b.turn, b.castling_rights, b.ep_square))


def score_to_tt(score, ply):
    """Mate scores are stored relative to this node, not to the root."""
    if score > MATE_BOUND:
        return score + ply
    if score < -MATE_BOUND:
        return score - ply
    return score


def score_from_tt(score, ply):
    if score > MATE_BOUND:
        return score - ply
    if score < -MATE_BOUND:
        return score + ply
    return score


def variant_result(board, ply):
    """Score of a position the variant's own rules have ended, else None."""
    if board.is_variant_end():
        if board.is_variant_win():
            return MATE - ply
        if board.is_variant_loss():
            return -(MATE - ply)
        return 0
    return None


def no_moves_result(board, ply, in_check):
    """Score when the side to move has no legal move."""
    if VARIANT:
        outcome = board.outcome()
        if outcome is None or outcome.winner is None:
            return 0
        return MATE - ply if outcome.winner == board.turn else -(MATE - ply)
    return -(MATE - ply) if in_check else 0          # checkmate / stalemate


# ---------------------------------------------------------------------------
# Move ordering: TT move, captures (MVV-LVA), promotions, killers, history
# ---------------------------------------------------------------------------
def order_moves(board, moves, tt_move, ply):
    opp = board.occupied_co[not board.turn]
    ep = board.ep_square
    k0, k1 = killers[ply]
    side = 4096 if board.turn else 0
    scored = []
    for m in moves:
        to = m.to_square
        if m == tt_move:
            sc = 1000000
        elif (opp >> to) & 1:
            attacker = board.piece_type_at(m.from_square) or chess.PAWN
            sc = 100000 + 10 * PIECE_VAL[board.piece_type_at(to)] - PIECE_VAL[attacker]
        elif m.promotion:
            sc = 90000 + PIECE_VAL[m.promotion]
        elif ep is not None and to == ep and board.piece_type_at(m.from_square) == chess.PAWN:
            sc = 100900                                # en passant: pawn takes pawn
        elif m == k0:
            sc = 80000
        elif m == k1:
            sc = 79000
        else:
            sc = history[side + m.from_square * 64 + to]
        scored.append((sc, m))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored]


def record_cutoff(board, move, ply, depth):
    """A quiet move caused a beta cutoff: try it earlier next time."""
    kp = killers[ply]
    if move != kp[0]:
        kp[1] = kp[0]
        kp[0] = move
    side = 4096 if board.turn else 0
    history[side + move.from_square * 64 + move.to_square] += depth * depth


# ---------------------------------------------------------------------------
# Quiescence search: only captures and promotions (every move when in check)
# ---------------------------------------------------------------------------
def quiescence(board, alpha, beta, ply):
    global nodes
    nodes += 1
    if (nodes & 31) == 0 and time.perf_counter() > deadline:
        raise TimeUp

    if VARIANT:
        r = variant_result(board, ply)
        if r is not None:
            return r

    in_check = board.is_check()
    if in_check:
        moves = list(board.legal_moves)
        if not moves:
            return no_moves_result(board, ply, True)
        stand_pat = None
    else:
        stand_pat = evaluate(board)
        if ply >= MAX_PLY:
            return stand_pat
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
        moves = list(board.generate_legal_captures())
        # quiet promotions too, but only if we have a pawn about to promote
        if board.pawns & board.occupied_co[board.turn] & (
                chess.BB_RANK_7 if board.turn else chess.BB_RANK_2):
            opp = board.occupied_co[not board.turn]
            for m in board.generate_legal_moves(chess.BB_ALL, BACK_RANKS):
                if m.promotion and not (opp >> m.to_square) & 1:
                    moves.append(m)
        if not moves:
            return alpha

    moves = order_moves(board, moves, None, min(ply, MAX_PLY))
    best = -INF
    for m in moves:
        # delta pruning: skip captures that cannot lift us back to alpha
        if stand_pat is not None and not m.promotion:
            victim = board.piece_type_at(m.to_square) or chess.PAWN
            if stand_pat + PIECE_VAL[victim] + 200 < alpha:
                continue
            # losing capture: a bigger piece takes a smaller, defended one
            # (e.g. queen takes a pawn the opponent can retake): skip it
            attacker = board.piece_type_at(m.from_square)
            if (PIECE_VAL[attacker] > PIECE_VAL[victim]
                    and board.is_attacked_by(not board.turn, m.to_square)):
                continue
        board.push(m)
        sc = -quiescence(board, -beta, -alpha, ply + 1)
        board.pop()
        if sc > best:
            best = sc
        if sc > alpha:
            alpha = sc
        if alpha >= beta:
            return beta
    return best if in_check else alpha


# ---------------------------------------------------------------------------
# Alpha-beta (negamax, PVS) with transposition table
# ---------------------------------------------------------------------------
def alpha_beta(board, depth, alpha, beta, ply, allow_null):
    global nodes
    nodes += 1
    if (nodes & 31) == 0 and time.perf_counter() > deadline:
        raise TimeUp

    # draws and game ends, all decided by python-chess
    if VARIANT:
        r = variant_result(board, ply)
        if r is not None:
            return r
    if ply + start_plies >= 200:                    # league's 200-ply limit
        return 0
    if board.halfmove_clock >= 100 and board.is_fifty_moves():
        return 0
    if not (board.pawns | board.rooks | board.queens) and board.is_insufficient_material():
        return 0

    key = position_key(board)
    if rep.get(key, 0) > 0:                        # repetition: treat as a draw
        return 0

    tt_move = None
    entry = TT.get(key)
    if entry is not None:
        tt_move = entry[3]
        if entry[0] >= depth:
            s = score_from_tt(entry[1], ply)
            flag = entry[2]
            if flag == EXACT or (flag == LOWER and s >= beta) or (flag == UPPER and s <= alpha):
                return s

    if depth <= 0:
        return quiescence(board, alpha, beta, ply)

    in_check = board.is_check()
    rep[key] = rep.get(key, 0) + 1

    # Null-move pruning: give the opponent a free move; if we are still above
    # beta, this position is good enough to cut. Not in check, not twice in a
    # row, and not with only king and pawns (zugzwang).
    if (allow_null and NULL_OK and depth >= 3 and not in_check and ply > 0
            and board.occupied_co[board.turn] & ~(board.pawns | board.kings)):
        board.push(chess.Move.null())
        try:
            null_score = -alpha_beta(board, depth - 3, -beta, -beta + 1, ply + 1, False)
        finally:
            board.pop()
        if null_score >= beta:
            rep[key] -= 1
            return beta

    moves = list(board.legal_moves)
    if not moves:
        rep[key] -= 1
        return no_moves_result(board, ply, in_check)
    moves = order_moves(board, moves, tt_move, min(ply, MAX_PLY))

    opp = board.occupied_co[not board.turn]
    ep = board.ep_square
    extension = 1 if (in_check and ply < MAX_PLY - 2) else 0   # check extension
    orig_alpha = alpha
    best = -INF
    best_move = None

    try:
        for i, m in enumerate(moves):
            to = m.to_square
            is_capture = bool((opp >> to) & 1) or (ep is not None and to == ep
                                                    and board.is_en_passant(m))
            is_promo = bool(m.promotion)
            new_depth = depth - 1 + extension
            board.push(m)
            try:
                if i == 0:
                    sc = -alpha_beta(board, new_depth, -beta, -alpha, ply + 1, True)
                else:
                    # late move reduction for quiet moves late in the list
                    red = 0
                    if (i >= 3 and depth >= 3 and not in_check and not extension
                            and not is_capture and not is_promo):
                        red = 2 if i > 6 else 1
                    sc = -alpha_beta(board, new_depth - red, -alpha - 1, -alpha, ply + 1, True)
                    if red and sc > alpha:
                        sc = -alpha_beta(board, new_depth, -alpha - 1, -alpha, ply + 1, True)
                    if alpha < sc < beta:
                        sc = -alpha_beta(board, new_depth, -beta, -alpha, ply + 1, True)
            finally:
                board.pop()

            if sc > best:
                best = sc
                best_move = m
            if sc > alpha:
                alpha = sc
            if alpha >= beta:
                if not is_capture and not is_promo:
                    record_cutoff(board, m, min(ply, MAX_PLY), depth)
                break
    finally:
        rep[key] -= 1

    if best <= orig_alpha:
        flag = UPPER
    elif best >= beta:
        flag = LOWER
    else:
        flag = EXACT
    if len(TT) >= TT_MAX:
        TT.clear()
    TT[key] = (depth, score_to_tt(best, ply), flag, best_move)
    return best


def search_root(board, depth, moves, prev_score):
    """One iteration at `depth`, with an aspiration window around the last score.

    Returns (best_move, best_score, moves re-ordered best first).
    """
    global root_best
    if depth >= 4 and prev_score is not None and abs(prev_score) < MATE_BOUND:
        lo, hi = prev_score - 50, prev_score + 50
    else:
        lo, hi = -INF, INF
    while True:
        alpha, beta = lo, hi
        best = -INF
        best_move = None
        results = []
        for i, m in enumerate(moves):
            board.push(m)
            try:
                if i == 0:
                    sc = -alpha_beta(board, depth - 1, -beta, -alpha, 1, True)
                else:
                    sc = -alpha_beta(board, depth - 1, -alpha - 1, -alpha, 1, True)
                    if alpha < sc < beta:
                        sc = -alpha_beta(board, depth - 1, -beta, -alpha, 1, True)
            finally:
                board.pop()
            results.append((sc, m))
            if sc > best:
                best, best_move = sc, m
            if sc > alpha:
                alpha = sc
                if i > 0:
                    root_best = m      # beat the previous best: keep it even if time runs out
            if alpha >= beta:
                break
        if lo != -INF and (best <= lo or best >= hi):
            lo, hi = -INF, INF         # outside the window: search again with a full window
            continue
        results.sort(key=lambda x: x[0], reverse=True)
        ordered = [m for _, m in results]
        ordered += [m for m in moves if m not in ordered]
        return best_move, best, ordered


# ---------------------------------------------------------------------------
# Entry point called by the arena
# ---------------------------------------------------------------------------
def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global nodes, deadline, start_plies, VARIANT, NULL_OK, root_best
    start = time.perf_counter()
    legal = list(board.legal_moves)
    if len(legal) == 1:
        return legal[0]
    fallback = legal[0]
    try:
        # The arena's clock also covers rebuilding the board and sending the
        # move back, so stop thinking well before time_limit.
        deadline = start + max(0.02, time_limit * 0.80 - 0.01)
        nodes = 0
        start_plies = len(board.move_stack)
        VARIANT = type(board) is not chess.Board
        NULL_OK = getattr(board, "uci_variant", "chess") != "antichess"

        # killers belong to this position's plies; history stays useful from
        # move to move, so it is only aged (halved) instead of wiped
        for k in killers:
            k[0] = k[1] = None
        for i in range(len(history)):
            history[i] >>= 1

        # positions already played this game (only since the last capture or
        # pawn move, since nothing earlier can repeat)
        rep.clear()
        n = min(board.halfmove_clock, len(board.move_stack))
        past = board.copy(stack=n)
        for _ in range(n):
            past.pop()
            k = position_key(past)
            rep[k] = rep.get(k, 0) + 1
        root_key = position_key(board)
        rep[root_key] = rep.get(root_key, 0) + 1

        work = board.copy(stack=False)
        tt_entry = TT.get(root_key)
        moves = order_moves(work, legal, tt_entry[3] if tt_entry else None, 0)
        best_move = moves[0]
        fallback = best_move
        prev = None
        for depth in range(1, MAX_PLY - 1):
            root_best = None
            try:
                bm, sc, moves = search_root(work, depth, moves, prev)
            except TimeUp:
                if root_best is not None:
                    best_move = root_best
                break
            if bm is not None:
                best_move = bm
                prev = sc
            if abs(sc) > MATE_BOUND:      # forced mate found: no need to go deeper
                break
            if time.perf_counter() > deadline:
                break
        return best_move if best_move in legal else fallback
    except Exception:
        return fallback