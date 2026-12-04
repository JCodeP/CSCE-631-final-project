"""Opening book.

BuiltinBook: a small repertoire of mainline SAN sequences, merged into a
position -> weighted-moves map (so transpositions are handled).
PolyglotBook: optional wrapper for a real .bin book file.
Also provides `opening_positions()` to build a varied, balanced opening suite
for matches.
"""
import random
from collections import defaultdict
from typing import List, Optional

import chess
import chess.polyglot

LINES = [
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O",
    "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O O-O",
    "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7",
    "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 d4 Nd6 Bxc6 dxc6 dxe5 Nf5",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e6",
    "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6 Nc3 Bg7",
    "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7",
    "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6",
    "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6",
    "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7",
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5",
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5",
    "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5 Nf3 c5",
    "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7 Bg2 Be7 O-O O-O",
    "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5 cxd5 Nxd5",
    "c4 c5 Nf3 Nf6 Nc3 Nc6 g3 g6 Bg2 Bg7",
    "Nf3 d5 g3 Nf6 Bg2 e6 O-O Be7 d3 O-O",
]


def _parse_lines():
    parsed = []
    for line in LINES:
        b = chess.Board()
        moves = []
        try:
            for san in line.split():
                m = b.parse_san(san)
                moves.append(m)
                b.push(m)
        except ValueError:
            continue
        parsed.append(moves)
    return parsed


class BuiltinBook:
    def __init__(self, max_ply=16):
        self.max_ply = max_ply
        self.lines = _parse_lines()
        self.map = defaultdict(lambda: defaultdict(int))
        for moves in self.lines:
            b = chess.Board()
            for m in moves:
                self.map[b._transposition_key()][m] += 1
                b.push(m)

    def choose(self, board: chess.Board, rng: random.Random) -> Optional[chess.Move]:
        if board.ply() >= self.max_ply:
            return None
        entry = self.map.get(board._transposition_key())
        if not entry:
            return None
        moves = [m for m in entry if m in board.legal_moves]
        if not moves:
            return None
        return rng.choices(moves, weights=[entry[m] for m in moves])[0]


class PolyglotBook:
    def __init__(self, path, max_ply=24):
        self.path, self.max_ply = path, max_ply

    def choose(self, board, rng):
        if board.ply() >= self.max_ply:
            return None
        try:
            with chess.polyglot.open_reader(self.path) as r:
                e = r.weighted_choice(board, random=rng)
                return e.move
        except (IndexError, KeyError, FileNotFoundError):
            return None


OPENING_PLIES = 6
FIXED_SET_SIZE = 50


EXTRA_SIX_PLY = [      # more named openings (3 moves each side), used only to build the fixed opening set
    "e4 e5 Nf3 Nf6 Nxe5 d6", "e4 e5 Nf3 Nc6 Nc3 Nf6", "e4 e5 Nc3 Nf6 f4 d5", "e4 e5 f4 exf4 Nf3 g5",
    "e4 e5 Nf3 d6 d4 Nf6", "e4 e5 Nf3 Nc6 Bc4 Nf6", "e4 e5 Nf3 Nc6 Nc3 Bc5",
    "e4 e5 Bc4 Nf6 d3 c6", "e4 e5 Nf3 Nc6 Bb5 f5", "e4 e5 Nf3 Nc6 Bb5 Nd4", "e4 e5 Nf3 Nc6 Bb5 Bc5",
    "e4 e5 Nf3 Nc6 Bb5 Nge7", "e4 e5 Nc3 Nc6 f4 exf4",
    "e4 c5 Nf3 e6 d4 cxd4", "e4 c5 Nc3 Nc6 g3 g6", "e4 c5 c3 Nf6 e5 Nd5", "e4 c5 Nf3 d6 Bb5 Bd7",
    "e4 c5 Nf3 Nc6 Bb5 g6", "e4 c5 d4 cxd4 c3 dxc3", "e4 c5 Nf3 Nc6 Nc3 e5",
    "e4 e6 d4 d5 e5 c5", "e4 e6 d4 d5 Nd2 Nf6", "e4 e6 d4 d5 Nc3 Bb4", "e4 c6 d4 d5 e5 Bf5",
    "e4 c6 Nc3 d5 Nf3 dxe4", "e4 d6 d4 Nf6 Nc3 g6", "e4 g6 d4 Bg7 Nc3 d6", "e4 Nf6 e5 Nd5 d4 d6",
    "e4 d5 exd5 Nf6 d4 Nxd5",
    "d4 d5 c4 dxc4 Nf3 Nf6", "d4 d5 Nf3 Nf6 c4 e6", "d4 d5 Bf4 Nf6 e3 c5", "d4 Nf6 Nf3 g6 g3 Bg7",
    "d4 Nf6 c4 e6 g3 d5", "d4 Nf6 c4 c5 d5 e6", "d4 Nf6 c4 g6 Nc3 d5", "d4 Nf6 Bg5 Ne4 Bf4 c5",
    "d4 f5 g3 Nf6 Bg2 e6", "d4 d6 Nf3 Nf6 c4 Nbd7", "d4 e6 c4 Nf6 Nf3 d5",
    "c4 e6 Nc3 d5 d4 Nf6", "c4 Nf6 Nc3 e6 e4 d5", "Nf3 Nf6 c4 g6 Nc3 Bg7", "Nf3 Nf6 g3 g6 Bg2 Bg7",
    "Nf3 c5 c4 Nc6 Nc3 Nf6", "Nf3 d5 d4 Nf6 c4 e6", "b3 e5 Bb2 Nc6 e3 d5", "g3 d5 Bg2 Nf6 Nf3 c6",
    "f4 d5 Nf3 Nf6 e3 g6", "c4 c6 Nf3 d5 e3 Nf6", "e4 e5 Nf3 Nc6 Bc4 Be7", "d4 Nf6 c4 e6 Nf3 Bb4",
    "e4 c5 Nf3 d6 d4 Nf6", "d4 d5 c4 e5 dxe5 d4",
]


def _build_fixed_openings(size: int = FIXED_SET_SIZE, plies: int = OPENING_PLIES) -> List[str]:
    """The fixed set of six-ply opening positions (FENs): identical on every run and machine.
    First the distinct six-ply positions of the built-in book lines, then of EXTRA_SIX_PLY, in list order,
    until `size` distinct positions exist. The first 15 are therefore the LLM-match set."""
    out, seen = [], set()
    for line in LINES + EXTRA_SIX_PLY:
        b = chess.Board()
        try:
            for san in line.split()[:plies]:
                b.push(b.parse_san(san))
        except ValueError:
            continue
        if b.ply() == plies and b.epd() not in seen:
            seen.add(b.epd())
            out.append(b.fen())
        if len(out) >= size:
            break
    return out


_FIXED_CACHE: List[str] = []


def fixed_openings(n: int) -> List[str]:
    """First n of the fixed six-ply opening set (n <= 15 for LLM matches, 50 for classical ones)."""
    if not _FIXED_CACHE:
        _FIXED_CACHE.extend(_build_fixed_openings())
    base = _FIXED_CACHE
    return [base[i % len(base)] for i in range(n)]


def opening_positions(n: int, seed: int = 0, min_plies: int = 3, max_plies: int = 8) -> List[str]:
    """The match opening suite: the first n positions of the FIXED six-ply set (seed is ignored, so every
    run and every match uses the same openings; each is played twice with colours swapped)."""
    return fixed_openings(n)


def _old_opening_positions(n: int, seed: int = 0, min_plies: int = 3, max_plies: int = 8) -> List[str]:
    """(legacy, unused) random truncations of book lines."""
    rng = random.Random(seed)
    lines = _parse_lines()
    out, seen = [], set()
    attempts = 0
    while len(out) < n and attempts < 50 * n:
        attempts += 1
        moves = rng.choice(lines)
        k = rng.randint(min_plies, min(max_plies, len(moves)))
        b = chess.Board()
        for m in moves[:k]:
            b.push(m)
        fen = b.fen()
        if fen in seen and len(seen) < 60:
            continue
        seen.add(fen)
        out.append(fen)
    while len(out) < n:  # more games than distinct openings: allow repeats
        out.append(rng.choice(out))
    return out


if __name__ == "__main__":
    import json
    import os
    bk = BuiltinBook()
    print(f"{len(bk.lines)}/{len(LINES)} lines parsed, {len(bk.map)} book positions")
    fx = fixed_openings(FIXED_SET_SIZE)
    os.makedirs("data", exist_ok=True)
    with open(os.path.join("data", "openings_6ply.json"), "w") as f:
        json.dump({"plies": OPENING_PLIES, "llm_matches_use_first": 15, "classical_matches_use": FIXED_SET_SIZE,
                   "fens": fx}, f, indent=1)
    print(f"{len(set(fx))} distinct six-ply openings written to data/openings_6ply.json")