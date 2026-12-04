"""Endgame table.

Built-in: exact retrograde-analysis tables (win/draw/loss + distance-to-mate in
plies) for KQvK and KRvK, generated from scratch with D4-symmetry reduction and
cached to disk. These are the *ground truth* used to check heuristics.

Optional: real Syzygy files via python-chess (`syzygy_path=...`) for up to 7
pieces, if you download them (the built-in tables need no downloads).

Interface used by the search:  tb.probe(board) -> TBResult(wdl, dtm) | None
    wdl: +1 side-to-move wins, 0 draw, -1 side-to-move loses
    dtm: plies to mate (0 = checkmated now)
"""
import os
import pickle
import time
from typing import NamedTuple, Optional

import chess
from chess import KING, QUEEN, ROOK, WHITE

from config import CACHE_DIR

TB_WIN = 20000  # any tablebase win outranks every heuristic score

_FUNCS = [lambda f, r: (f, r), lambda f, r: (7 - f, r), lambda f, r: (f, 7 - r),
          lambda f, r: (7 - f, 7 - r), lambda f, r: (r, f), lambda f, r: (7 - r, f),
          lambda f, r: (r, 7 - f), lambda f, r: (7 - r, 7 - f)]
_T = [[chess.square(*fn(chess.square_file(s), chess.square_rank(s))) for s in range(64)]
      for fn in _FUNCS]


class TBResult(NamedTuple):
    wdl: int
    dtm: int


def canon(key):
    ak, p, dk, t = key
    return min((tr[ak], tr[p], tr[dk], t) for tr in _T)


def board_from_key(key, attacker_color=WHITE, piece_type=QUEEN) -> chess.Board:
    ak, p, dk, t = key
    b = chess.Board(None)
    b.set_piece_at(ak, chess.Piece(KING, attacker_color))
    b.set_piece_at(p, chess.Piece(piece_type, attacker_color))
    b.set_piece_at(dk, chess.Piece(KING, not attacker_color))
    b.turn = attacker_color if t == 0 else (not attacker_color)
    return b


class PawnlessTB:
    """K + one piece vs K, attacker = the side owning the extra piece."""

    def __init__(self, piece_type, verbose=True):
        self.pt = piece_type
        self.verbose = verbose
        self.table = None
        self.path = os.path.join(CACHE_DIR, f"tb_K{chess.piece_symbol(piece_type).upper()}K.pkl")

    def load_or_build(self):
        if self.table is not None:
            return
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                self.table = pickle.load(f)
            return
        self.build()
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.path, "wb") as f:
            pickle.dump(self.table, f)

    def build(self):
        t0 = time.time()
        if self.verbose:
            print(f"[tablebase] building K{chess.piece_symbol(self.pt).upper()}K "
                  f"by retrograde analysis ...", flush=True)
        tri = [s for s in range(64)
               if chess.square_file(s) <= 3 and chess.square_rank(s) <= chess.square_file(s)]
        keys = set()
        for ak in tri:
            for p in range(64):
                if p == ak:
                    continue
                for dk in range(64):
                    if dk in (ak, p):
                        continue
                    for t in (0, 1):
                        keys.add(canon((ak, p, dk, t)))
        valid, boards = [], []
        for key in sorted(keys):
            b = board_from_key(key, WHITE, self.pt)
            if b.is_valid():
                valid.append(key)
                boards.append(b)
        index = {k: i for i, k in enumerate(valid)}
        n = len(valid)
        res = [0] * n   # 0 unknown/draw, 1 win, -1 loss (side to move)
        dtm = [0] * n
        children = [None] * n
        unknown = []
        for i, (key, b) in enumerate(zip(valid, boards)):
            ak, p, dk, t = key
            moves = list(b.legal_moves)
            if not moves:
                if b.is_check():
                    res[i], dtm[i] = -1, 0   # checkmated
                continue                     # stalemate -> draw
            ch = []
            for m in moves:
                a2, p2, d2 = ak, p, dk
                if t == 0:   # attacker moves
                    if m.from_square == ak:
                        a2 = m.to_square
                    else:
                        p2 = m.to_square
                else:        # defender moves
                    d2 = m.to_square
                    if m.to_square == p:
                        ch.append(-1)        # piece captured -> bare kings -> draw
                        continue
                ch.append(index[canon((a2, p2, d2, 1 - t))])
            children[i] = ch
            unknown.append(i)
        k = 1
        while unknown:
            newly = []
            for i in unknown:
                win, allwin, maxd = False, True, 0
                for c in children[i]:
                    if c < 0:
                        allwin = False
                        continue
                    r = res[c]
                    if r == -1 and dtm[c] == k - 1:
                        win = True
                        break
                    if r == 1:
                        if dtm[c] > maxd:
                            maxd = dtm[c]
                    else:
                        allwin = False
                if win:
                    newly.append((i, 1))
                elif allwin and maxd == k - 1:
                    newly.append((i, -1))
            if not newly:
                break
            for i, r in newly:
                res[i], dtm[i] = r, k
            done = {i for i, _ in newly}
            unknown = [i for i in unknown if i not in done]
            k += 1
        self.table = {key: (res[i], dtm[i]) for key, i in index.items()}
        if self.verbose:
            print(f"[tablebase] done: {n} canonical positions, max DTM {k - 1} plies, "
                  f"{time.time() - t0:.0f}s", flush=True)

    def probe(self, board: chess.Board) -> Optional[TBResult]:
        pm = board.piece_map()
        if len(pm) != 3:
            return None
        att = None
        for sq, p in pm.items():
            if p.piece_type == self.pt:
                att = p.color
        if att is None:
            return None
        ak, dk = board.king(att), board.king(not att)
        psq = next(sq for sq, p in pm.items() if p.piece_type == self.pt)
        self.load_or_build()
        r = self.table.get(canon((ak, psq, dk, 0 if board.turn == att else 1)))
        return None if r is None else TBResult(*r)

    def sample(self, rng, attacker_to_move_wins_only=False):
        """Random board from the table (random attacker colour)."""
        self.load_or_build()
        keys = list(self.table.keys())
        while True:
            key = rng.choice(keys)
            res, _ = self.table[key]
            if attacker_to_move_wins_only and not (key[3] == 0 and res == 1):
                continue
            color = rng.choice([WHITE, not WHITE])
            return board_from_key(key, color, self.pt), key


class Tablebase:
    """Facade combining the built-in KQK/KRK tables and optional Syzygy files."""

    def __init__(self, pieces=("Q", "R"), syzygy_path=None, verbose=True, syzygy_max=5):
        self.parts = [PawnlessTB({"Q": QUEEN, "R": ROOK}[p], verbose) for p in pieces]
        self.syzygy = None
        self.source = "builtin KQvK/KRvK"
        if syzygy_path:
            import chess.syzygy
            self.syzygy = chess.syzygy.open_tablebase(syzygy_path)
            self.source = f"syzygy ({syzygy_path})"
        self.syzygy_max = syzygy_max
        self.probes = 0

    @property
    def max_pieces(self):
        """Largest position (piece count) this table can answer."""
        return self.syzygy_max if self.syzygy is not None else 3

    def ensure_built(self):
        for p in self.parts:
            p.load_or_build()

    def by_piece(self, pt):
        for p in self.parts:
            if p.pt == pt:
                return p
        raise KeyError(pt)

    def probe(self, board: chess.Board) -> Optional[TBResult]:
        n = chess.popcount(board.occupied)
        if n > self.max_pieces:
            return None
        self.probes += 1
        if n == 3:
            for part in self.parts:
                r = part.probe(board)
                if r is not None:
                    return r
        if self.syzygy is not None and n <= self.syzygy_max:
            try:
                wdl = self.syzygy.probe_wdl(board)
            except Exception:       # missing table, or castling rights
                return None
            try:
                dtz = abs(self.syzygy.probe_dtz(board))
            except Exception:
                dtz = 0
            return TBResult((wdl > 0) - (wdl < 0) if abs(wdl) == 2 else 0, dtz)
        return None

    @staticmethod
    def score(r: TBResult, ply: int) -> int:
        if r.wdl > 0:
            return TB_WIN - ply - r.dtm
        if r.wdl < 0:
            return -(TB_WIN - ply - r.dtm)
        return 0


def make_tablebase(verbose=True) -> "Tablebase":
    """Syzygy 3-4-5 if SYZYGY_PATH points at the table files, else the built-in KQvK/KRvK tables."""
    path = os.getenv("SYZYGY_PATH")
    if path and os.path.isdir(path):
        tb = Tablebase(syzygy_path=path, verbose=verbose, syzygy_max=int(os.getenv("SYZYGY_MAX_PIECES", "5")))
    else:
        if verbose:
            print("[tablebase] SYZYGY_PATH not set (or not a folder): using the built-in KQvK/KRvK tables only. "
                  "Download the Syzygy 3-4-5 files and set SYZYGY_PATH for the full ground-truth set.")
        tb = Tablebase(verbose=verbose)
    tb.ensure_built()
    return tb


if __name__ == "__main__":
    tb = Tablebase()
    tb.ensure_built()
    b = chess.Board("8/8/8/8/8/2k5/8/K6Q w - - 0 1")
    print("KQK sample", b.fen(), tb.probe(b))