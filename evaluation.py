"""Classical node-labelling heuristics (static evaluation functions).

Every evaluator returns centipawns from the SIDE TO MOVE's perspective, which is
what negamax wants. Heuristics are deliberately layered so they can be compared
as ablations:

    material   : piece values only
    pst        : material + piece-square tables that depend on the game phase
                 (opening / middlegame / endgame tables)
    hand       : H1 = pst + mobility (+ bishop pair) + king safety (pawn shield)
                 + pawn structure (+ rook files). No lone-king mop-up term.
    hand-mopup : H1 + a mop-up term (needed to mate in KQK/KRK without a tablebase)
    hand-nomob / hand-noksafe / hand-nostruct : H1 with one component removed (ablations)
    noisy      : material + deterministic pseudo-random noise (a "bad estimator" baseline)
"""
import chess
from chess import PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, WHITE, BLACK

PIECE_VALUE = {PAWN: 100, KNIGHT: 320, BISHOP: 330, ROOK: 500, QUEEN: 900, KING: 0}
MAX_EVAL = 9000


class Evaluator:
    """Interface shared by classical and LLM evaluators."""
    name = "base"
    uses_qsearch = True  # classical evals are cheap, so quiescence is fine

    def evaluate(self, board: chess.Board) -> int:
        raise NotImplementedError

    # --- hooks used by the search / engine (no-ops for classical evals) ---
    def begin_move(self, budget=None):
        pass

    @property
    def exhausted(self) -> bool:
        return False

    def new_game(self):
        pass

    def reset_stats(self):
        pass

    def stats(self) -> dict:
        return {}


# ----------------------------------------------------------------- tables
# Written from White's point of view, a8 first (Michniewski's layout).
_PST = {
    PAWN: [0, 0, 0, 0, 0, 0, 0, 0,
           50, 50, 50, 50, 50, 50, 50, 50,
           10, 10, 20, 30, 30, 20, 10, 10,
           5, 5, 10, 25, 25, 10, 5, 5,
           0, 0, 0, 20, 20, 0, 0, 0,
           5, -5, -10, 0, 0, -10, -5, 5,
           5, 10, 10, -20, -20, 10, 10, 5,
           0, 0, 0, 0, 0, 0, 0, 0],
    KNIGHT: [-50, -40, -30, -30, -30, -30, -40, -50,
             -40, -20, 0, 0, 0, 0, -20, -40,
             -30, 0, 10, 15, 15, 10, 0, -30,
             -30, 5, 15, 20, 20, 15, 5, -30,
             -30, 0, 15, 20, 20, 15, 0, -30,
             -30, 5, 10, 15, 15, 10, 5, -30,
             -40, -20, 0, 5, 5, 0, -20, -40,
             -50, -40, -30, -30, -30, -30, -40, -50],
    BISHOP: [-20, -10, -10, -10, -10, -10, -10, -20,
             -10, 0, 0, 0, 0, 0, 0, -10,
             -10, 0, 5, 10, 10, 5, 0, -10,
             -10, 5, 5, 10, 10, 5, 5, -10,
             -10, 0, 10, 10, 10, 10, 0, -10,
             -10, 10, 10, 10, 10, 10, 10, -10,
             -10, 5, 0, 0, 0, 0, 5, -10,
             -20, -10, -10, -10, -10, -10, -10, -20],
    ROOK: [0, 0, 0, 0, 0, 0, 0, 0,
           5, 10, 10, 10, 10, 10, 10, 5,
           -5, 0, 0, 0, 0, 0, 0, -5,
           -5, 0, 0, 0, 0, 0, 0, -5,
           -5, 0, 0, 0, 0, 0, 0, -5,
           -5, 0, 0, 0, 0, 0, 0, -5,
           -5, 0, 0, 0, 0, 0, 0, -5,
           0, 0, 0, 5, 5, 0, 0, 0],
    QUEEN: [-20, -10, -10, -5, -5, -10, -10, -20,
            -10, 0, 0, 0, 0, 0, 0, -10,
            -10, 0, 5, 5, 5, 5, 0, -10,
            -5, 0, 5, 5, 5, 5, 0, -5,
            0, 0, 5, 5, 5, 5, 0, -5,
            -10, 5, 5, 5, 5, 5, 0, -10,
            -10, 0, 5, 0, 0, 0, 0, -10,
            -20, -10, -10, -5, -5, -10, -10, -20],
}
_KING_MID = [-30, -40, -40, -50, -50, -40, -40, -30,
             -30, -40, -40, -50, -50, -40, -40, -30,
             -30, -40, -40, -50, -50, -40, -40, -30,
             -30, -40, -40, -50, -50, -40, -40, -30,
             -20, -30, -30, -40, -40, -30, -30, -20,
             -10, -20, -20, -20, -20, -20, -20, -10,
             20, 20, 0, 0, 0, 0, 20, 20,
             20, 30, 10, 0, 0, 10, 30, 20]
_KING_END = [-50, -40, -30, -20, -20, -30, -40, -50,
             -30, -20, -10, 0, 0, -10, -20, -30,
             -30, -10, 20, 30, 30, 20, -10, -30,
             -30, -10, 30, 40, 40, 30, -10, -30,
             -30, -10, 30, 40, 40, 30, -10, -30,
             -30, -10, 20, 30, 30, 20, -10, -30,
             -30, -30, 0, 0, 0, 0, -30, -30,
             -50, -30, -30, -30, -30, -30, -30, -50]

_MOB_W = {KNIGHT: 4, BISHOP: 5, ROOK: 2, QUEEN: 1}
_PASSED = [0, 0, 10, 20, 35, 60, 100, 0]  # by relative rank


def _derive(base, fn):
    return [base[i] + fn(i // 8, i % 8) for i in range(64)]     # i // 8 = row counted from rank 8


# Phase-specific tables (rows listed from rank 8 down to rank 1, as above).
_PAWN_OPEN = _derive(_PST[PAWN], lambda r, f: 10 if (f in (3, 4) and r in (4, 5)) else (-5 if f in (0, 7) else 0))
_PAWN_END = [[0, 0, 5, 12, 25, 45, 80, 0][7 - i // 8] for i in range(64)]       # reward pushing passed pawns
_KNIGHT_OPEN = _derive(_PST[KNIGHT], lambda r, f: -10 if f in (0, 7) else 0)    # develop, avoid the rim
_KNIGHT_END = [v // 2 for v in _PST[KNIGHT]]
_PHASE_TABLES = {"open": {PAWN: _PAWN_OPEN, KNIGHT: _KNIGHT_OPEN}, "mid": {},
                 "end": {PAWN: _PAWN_END, KNIGHT: _KNIGHT_END}}


def game_phase(board: chess.Board, npm: int) -> str:
    """'end' once little non-pawn material is left, 'open' for the first 10 moves, else 'mid'."""
    if npm <= 2600:
        return "end"
    return "open" if board.fullmove_number <= 10 else "mid"


def _pst(pt, color, sq, phase):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    idx = (7 - r) * 8 + f if color == WHITE else r * 8 + f
    if pt == KING:
        return (_KING_END if phase == "end" else _KING_MID)[idx]
    return _PHASE_TABLES[phase].get(pt, _PST[pt])[idx]


class ClassicEval(Evaluator):
    def __init__(self, name="hand", pst=True, mobility=True, structure=True,
                 king_safety=True, mopup=True):
        self.name = name
        self.pst, self.mobility, self.structure = pst, mobility, structure
        self.king_safety, self.mopup = king_safety, mopup

    # White-perspective score
    def white_score(self, board: chess.Board) -> int:
        pm = board.piece_map()
        npm = sum(PIECE_VALUE[p.piece_type] for p in pm.values()
                  if p.piece_type not in (PAWN, KING))
        phase = game_phase(board, npm)
        endgame = phase == "end"
        score = 0
        pawns = {WHITE: [], BLACK: []}
        bishops = {WHITE: 0, BLACK: 0}
        for sq, p in pm.items():
            sign = 1 if p.color == WHITE else -1
            v = PIECE_VALUE[p.piece_type]
            if self.pst:
                v += _pst(p.piece_type, p.color, sq, phase)
            if self.mobility and p.piece_type in _MOB_W:
                mob = chess.popcount(board.attacks_mask(sq) & ~board.occupied_co[p.color])
                v += _MOB_W[p.piece_type] * mob
            if p.piece_type == PAWN:
                pawns[p.color].append(sq)
            elif p.piece_type == BISHOP:
                bishops[p.color] += 1
            score += sign * v
        if self.mobility:
            if bishops[WHITE] >= 2:
                score += 30
            if bishops[BLACK] >= 2:
                score -= 30
        if self.structure:
            score += self._structure(board, pawns, pm)
        if self.king_safety and not endgame:
            score += self._shield(board, WHITE, pawns) - self._shield(board, BLACK, pawns)
        if self.mopup:
            score += self._mopup(board, pm)
        return max(-MAX_EVAL, min(MAX_EVAL, score))

    def _structure(self, board, pawns, pm):
        s = 0
        for color in (WHITE, BLACK):
            sign = 1 if color == WHITE else -1
            mine, theirs = pawns[color], pawns[not color]
            files = [chess.square_file(q) for q in mine]
            for q in mine:
                f, r = chess.square_file(q), chess.square_rank(q)
                if files.count(f) > 1:
                    s -= sign * 6
                if (f - 1) not in files and (f + 1) not in files:
                    s -= sign * 10
                ahead = (lambda rr: rr > r) if color == WHITE else (lambda rr: rr < r)
                if not any(abs(chess.square_file(e) - f) <= 1 and ahead(chess.square_rank(e))
                           for e in theirs):
                    rel = r if color == WHITE else 7 - r
                    s += sign * _PASSED[rel]
            # rooks on open / semi-open files
            for sq in board.pieces(ROOK, color):
                f = chess.square_file(sq)
                if f not in files:
                    s += sign * (15 if f not in [chess.square_file(e) for e in theirs] else 8)
        return s

    def _shield(self, board, color, pawns):
        ksq = board.king(color)
        if ksq is None:
            return 0
        kf, kr = chess.square_file(ksq), chess.square_rank(ksq)
        step = 1 if color == WHITE else -1
        n = 0
        for df in (-1, 0, 1):
            f = kf + df
            if 0 <= f < 8:
                for dr in (1, 2):
                    r = kr + step * dr
                    if 0 <= r < 8 and chess.square(f, r) in pawns[color]:
                        n += 1
                        break
        return 10 * n

    def _mopup(self, board, pm):
        """Drive a lone enemy king to the edge and bring our king close. Without this
        a pure material/PST eval cannot make progress in KQK / KRK."""
        s = 0
        for strong in (WHITE, BLACK):
            weak = not strong
            if board.occupied_co[weak] != board.kings & board.occupied_co[weak]:
                continue
            strong_np = sum(PIECE_VALUE[p.piece_type] for p in pm.values()
                            if p.color == strong and p.piece_type not in (PAWN, KING))
            if strong_np < 500:
                continue
            wk, sk = board.king(weak), board.king(strong)
            if wk is None or sk is None:
                continue
            cmd = (min(abs(chess.square_file(wk) - 3), abs(chess.square_file(wk) - 4)) +
                   min(abs(chess.square_rank(wk) - 3), abs(chess.square_rank(wk) - 4)))
            dist = (abs(chess.square_file(wk) - chess.square_file(sk)) +
                    abs(chess.square_rank(wk) - chess.square_rank(sk)))
            bonus = 10 * cmd + 4 * (14 - dist)
            s += bonus if strong == WHITE else -bonus
        return s

    def evaluate(self, board):
        w = self.white_score(board)
        return w if board.turn == WHITE else -w


class NoisyMaterialEval(Evaluator):
    """Material + deterministic noise keyed on the position (so the search is
    self-consistent). Noise std ~ `sigma` centipawns."""
    def __init__(self, sigma=150, name="noisy"):
        self.sigma = sigma
        self.name = name
        self._mat = ClassicEval("material", pst=False, mobility=False, structure=False,
                                king_safety=False, mopup=False)

    def evaluate(self, board):
        import random
        rng = random.Random(hash(board._transposition_key()) & 0xFFFFFFFF)
        return int(self._mat.evaluate(board) + rng.gauss(0, self.sigma))


def make_evaluator(name: str) -> Evaluator:
    if name == "material":
        return ClassicEval("material", pst=False, mobility=False, structure=False,
                           king_safety=False, mopup=False)
    if name == "pst":
        return ClassicEval("pst", pst=True, mobility=False, structure=False,
                           king_safety=False, mopup=False)
    if name == "hand":                       # H1 (the report's handcrafted evaluator)
        return ClassicEval("hand", mopup=False)
    if name == "hand-mopup":
        return ClassicEval("hand-mopup", mopup=True)
    if name == "hand-nomob":
        return ClassicEval("hand-nomob", mobility=False, mopup=False)
    if name == "hand-noksafe":
        return ClassicEval("hand-noksafe", king_safety=False, mopup=False)
    if name == "hand-nostruct":
        return ClassicEval("hand-nostruct", structure=False, mopup=False)
    if name == "noisy":
        return NoisyMaterialEval()
    raise ValueError(f"unknown evaluator {name!r}")