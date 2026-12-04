"""Ground-truth checks of heuristics against the exact endgame table (KQvK, KRvK).

Three tests, in increasing order of "how much search is involved":

1. static_agreement : does the raw evaluation score have the right SIGN on won/lost
                      positions, and how rank-correlated is it with the true value?
                      (pure node-labelling quality, no search)
2. first_move_quality: from won positions, does the engine (search, tablebase OFF)
                      play a move that keeps the win / the fastest win?
3. conversion       : play out from won positions against a perfect (tablebase)
                      defender: does the engine actually deliver checkmate?
"""
import random
from typing import Dict

import chess

from tablebase import Tablebase


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def _true_value(r):
    """Signed value for side to move: wins positive (faster = larger)."""
    if r.wdl == 0:
        return 0
    return (100 - r.dtm) * r.wdl


def static_agreement(evaluator, tb: Tablebase, n=200, seed=0) -> Dict:
    rng = random.Random(seed)
    xs, ys, decisive, correct, draws, draws_ok = [], [], 0, 0, 0, 0
    for i in range(n):
        part = rng.choice(tb.parts)
        board, _ = part.sample(rng)
        r = tb.probe(board)
        if board.is_game_over():
            continue
        evaluator.begin_move(None)
        s = evaluator.evaluate(board)
        xs.append(s)
        ys.append(_true_value(r))
        if r.wdl != 0:
            decisive += 1
            correct += (s > 0) == (r.wdl > 0) and s != 0
        else:
            draws += 1
            draws_ok += abs(s) < 150
    return {"n": len(xs), "sign_accuracy": correct / max(1, decisive),
            "draw_recognised": draws_ok / max(1, draws),
            "spearman_vs_true_value": spearman(xs, ys) if len(xs) > 2 else float("nan"),
            "points": [[int(a), int(b)] for a, b in zip(xs, ys)]}   # (score, true value) for figures


def tb_defender_move(board: chess.Board, tb: Tablebase) -> chess.Move:
    """Best defence: capture/draw if possible, else maximise distance to mate."""
    best, best_key = None, None
    for m in board.legal_moves:
        board.push(m)
        r = tb.probe(board)           # None => piece captured => bare kings => draw
        board.pop()
        if r is None or r.wdl == 0:
            key = (2, 0)
        else:                          # attacker to move; wdl>0 means attacker wins
            key = (1, r.dtm) if r.wdl > 0 else (0, 0)
        if best_key is None or key > best_key:
            best, best_key = m, key
    return best


def first_move_quality(engine, tb: Tablebase, n=30, seed=0) -> Dict:
    """engine must have tablebase=None."""
    rng = random.Random(seed)
    kept = fastest = tried = 0
    for _ in range(n):
        part = rng.choice(tb.parts)
        board, _ = part.sample(rng, attacker_to_move_wins_only=True)
        r0 = tb.probe(board)
        if board.is_game_over() or r0.wdl <= 0:
            continue
        engine.new_game()
        mv = engine.choose_move(board)
        board.push(mv)
        r1 = tb.probe(board)          # defender to move
        tried += 1
        if r1 is not None and r1.wdl < 0:
            kept += 1
            fastest += r1.dtm == r0.dtm - 1
    return {"n": tried, "win_kept": kept / max(1, tried), "fastest_move": fastest / max(1, tried)}


def conversion(engine, tb: Tablebase, n=10, max_moves=50, seed=0) -> Dict:
    """Attacker = engine (tablebase OFF) vs perfect defender; 50-move budget."""
    rng = random.Random(seed)
    mates, plies_used = 0, []
    tried = 0
    for _ in range(n):
        part = rng.choice(tb.parts)
        board, _ = part.sample(rng, attacker_to_move_wins_only=True)
        if board.is_game_over() or tb.probe(board).wdl <= 0:
            continue
        tried += 1
        attacker = board.turn
        engine.new_game()
        for _ply in range(2 * max_moves):
            if board.is_game_over(claim_draw=True):
                break
            mv = engine.choose_move(board) if board.turn == attacker else tb_defender_move(board, tb)
            board.push(mv)
        if board.is_checkmate() and board.turn != attacker:
            mates += 1
            plies_used.append(board.ply())
    return {"n": tried, "mate_rate": mates / max(1, tried),
            "avg_plies_when_mated": sum(plies_used) / len(plies_used) if plies_used else None}