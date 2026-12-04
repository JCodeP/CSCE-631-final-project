"""Fixed evaluation sets and the ground-truth tests of the node-labelling heuristics.

Two position sets (saved under data/ so every run uses exactly the same positions):

  data/ground_truth_2000.json  2000 endgame positions with EXACT labels from the tablebase
                               (Syzygy 3-4-5 if SYZYGY_PATH is set, else the built-in KQvK / KRvK tables).
  data/ablation_200.json       200 middlegame positions reached AFTER the opening book ends (ply >= 17),
                               with a reference label (deeper search; see below).

Two tests built on them:

  E1  (tablebase ranking)      each heuristic's STATIC score on the ground-truth positions is compared with
                               the exact tablebase value (Spearman rank correlation, 95% bootstrap interval,
                               sign accuracy). The resulting ranking is the "E1 tablebase ranking" that
                               ranking.py correlates (Kendall) with the ranking from match play.
  ablation                     H1 with one term removed (mobility / king safety / pawn structure), PST-only and
                               material-only, scored on the 200 post-book positions against the reference label.
                               The reference is a depth-3 + quiescence search with the full H1. It is a PROXY, not
                               ground truth, and it favours H1 by construction: read it as "how much does each
                               term matter", not as an independent ranking.
"""
import json
import os
import random

import chess
import numpy as np

from book import fixed_openings
from config import FALLBACK_LIMIT
from evaluation import ClassicEval, make_evaluator
from llm_budget import BudgetStop

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GT_FILE = "ground_truth_2000.json"
ABL_FILE = "ablation_200.json"


# ------------------------------------------------------------------ statistics
def true_value(wdl: int, dtm: int) -> int:
    """Exact value for the side to move: wins positive (faster = larger), losses negative, draws 0."""
    return wdl * (1000 - dtm) if wdl else 0


def avg_rank(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return ranks


def _pearson_rows(A, B):
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    den = np.sqrt((A * A).sum(axis=1) * (B * B).sum(axis=1))
    return np.where(den > 0, (A * B).sum(axis=1) / np.where(den > 0, den, 1), 0.0)


def spearman_ci(x, y, n_boot=1000, seed=0):
    """Spearman correlation with a 95% bootstrap interval (positions are resampled)."""
    n = len(x)
    if n < 3:
        return {"rho": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": n}
    rx, ry = avg_rank(x), avg_rank(y)
    rho = float(_pearson_rows(rx[None, :], ry[None, :])[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    r = _pearson_rows(rx[idx], ry[idx])
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"rho": rho, "lo": float(lo), "hi": float(hi), "n": n}


def sign_stats(scores, wdls, draw_band=150):
    dec = [(s, w) for s, w in zip(scores, wdls) if w != 0]
    dr = [s for s, w in zip(scores, wdls) if w == 0]
    return {"sign_accuracy": (sum(1 for s, w in dec if s != 0 and (s > 0) == (w > 0)) / len(dec)) if dec else float("nan"),
            "draw_recognised": (sum(1 for s in dr if abs(s) < draw_band) / len(dr)) if dr else float("nan"),
            "n_decisive": len(dec), "n_draws": len(dr)}


# ------------------------------------------------------------------ ground-truth set (tablebase)
def _random_syzygy_position(rng, n_pieces):
    b = chess.Board(None)
    squares = rng.sample(range(64), n_pieces)
    wk, bk = squares[0], squares[1]
    if chess.square_distance(wk, bk) < 2:
        return None
    b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    for sq in squares[2:]:
        pt = rng.choice([chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN])
        if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
            return None
        b.set_piece_at(sq, chess.Piece(pt, rng.choice([chess.WHITE, chess.BLACK])))
    b.turn = rng.choice([chess.WHITE, chess.BLACK])
    return b if b.is_valid() else None


def build_ground_truth(tb, n=2000, seed=11, rebuild=False, verbose=True):
    """The fixed ground-truth set: n distinct non-terminal positions with exact tablebase labels
    (value for the side to move). Re-used from disk unless rebuild=True or the tablebase source changed."""
    path = os.path.join(DATA_DIR, GT_FILE)
    if os.path.exists(path) and not rebuild:
        with open(path) as f:
            d = json.load(f)
        if d.get("source") == tb.source and len(d["positions"]) >= n:
            if verbose:
                print(f"[ground truth] using {path}: {len(d['positions'])} positions, source: {d['source']}")
            return d
        if verbose:
            print(f"[ground truth] {path} was built from '{d.get('source')}' (now '{tb.source}') or is too small: rebuilding")
    rng = random.Random(seed)
    seen, recs, attempts = set(), [], 0
    while len(recs) < n and attempts < 400 * n:
        attempts += 1
        if tb.syzygy is not None:
            board = _random_syzygy_position(rng, rng.choices([3, 4, 5], [1, 2, 3])[0])
        else:
            board, _ = rng.choice(tb.parts).sample(rng)
        if board is None or board.is_game_over():
            continue
        key = board.epd()
        if key in seen:
            continue
        r = tb.probe(board)
        if r is None:
            continue
        seen.add(key)
        recs.append({"fen": board.fen(), "wdl": int(r.wdl), "dtm": int(r.dtm),
                     "pieces": chess.popcount(board.occupied)})
    if len(recs) < n:
        print(f"[ground truth] WARNING: only {len(recs)} of {n} positions could be generated "
              f"(missing Syzygy files? check SYZYGY_PATH)")
    d = {"source": tb.source, "seed": seed, "positions": recs}
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(d, f)
    if verbose:
        wins = sum(1 for r in recs if r["wdl"] > 0)
        losses = sum(1 for r in recs if r["wdl"] < 0)
        print(f"[ground truth] saved {len(recs)} positions to {path} "
              f"({wins} side-to-move wins, {losses} losses, {len(recs) - wins - losses} draws; source: {tb.source})")
    return d


def score_positions(evaluator, fens, progress=None):
    """Static score (centipawns, side to move) of every position."""
    out = []
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        evaluator.begin_move(None)
        out.append(int(evaluator.evaluate(board)))
        if progress and (i + 1) % 100 == 0:
            progress(i + 1, len(fens))
    return out


def run_e1(gt, evaluators, n_llm=200, seed=0, save_path=None, llm_names=(), progress=None):
    """E1: static score vs exact tablebase value. `evaluators` maps name -> evaluator; names in `llm_names` are
    only scored on the first n_llm positions (API budget). The ranking uses the largest set that every
    heuristic was scored on (`ranking_n`)."""
    recs = gt["positions"]
    fens = [r["fen"] for r in recs]
    wdls = [r["wdl"] for r in recs]
    ys = [true_value(r["wdl"], r["dtm"]) for r in recs]
    llm_in = [nm for nm in evaluators if nm in llm_names]
    ranking_n = min(n_llm, len(recs)) if llm_in else len(recs)
    res = {"source": gt["source"], "n_positions": len(recs), "n_llm": min(n_llm, len(recs)),
           "ranking_n": ranking_n, "heuristics": {}}
    for name, ev in evaluators.items():
        n = min(n_llm, len(recs)) if name in llm_names else len(recs)
        if hasattr(ev, "reset_stats"):
            ev.reset_stats()
        scores = score_positions(ev, fens[:n], progress and (lambda i, t, nm=name: progress(nm, i, t)))
        fb = float(getattr(ev, "fallback_rate", 0.0) or 0.0)
        row = {"n_scored": n, "fallback_rate": fb, "invalid": fb > FALLBACK_LIMIT}
        row["full"] = spearman_ci(scores, ys[:n], seed=seed) | sign_stats(scores, wdls[:n])
        row["common"] = (spearman_ci(scores[:ranking_n], ys[:ranking_n], seed=seed)
                         | sign_stats(scores[:ranking_n], wdls[:ranking_n]))
        res["heuristics"][name] = row
        flag = "  [INVALID: >5% fallbacks]" if row["invalid"] else ""
        print(f"  {name:<10} n={n:<5} Spearman {row['common']['rho']:+.3f} "
              f"[{row['common']['lo']:+.3f}, {row['common']['hi']:+.3f}]  sign acc {row['common']['sign_accuracy']:.2f}  "
              f"fallback {fb:.1%}{flag}")
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(res, f, indent=1)
        print(f"[saved] {save_path}")
    return res


# ------------------------------------------------------------------ ablation set (after the book)
def build_ablation_set(n=200, seed=7, rebuild=False, verbose=True):
    """200 distinct middlegame positions after the opening book ends: self-play from the 50 fixed openings
    (hand-crafted eval, one of the 3 best moves at random), positions taken at plies 17 / 22 / 29 / 36."""
    path = os.path.join(DATA_DIR, ABL_FILE)
    if os.path.exists(path) and not rebuild:
        with open(path) as f:
            d = json.load(f)
        if len(d["positions"]) >= n:
            if verbose:
                print(f"[ablation set] using {path}: {len(d['positions'])} positions")
            return d
    ev = make_evaluator("hand")
    rng = random.Random(seed)
    take = (17, 22, 29, 36)
    seen, fens, passes = set(), [], 0
    while len(fens) < n and passes < 20:
        passes += 1
        for fen in fixed_openings(50):
            b = chess.Board(fen)
            while b.ply() <= take[-1] and not b.is_game_over() and len(fens) < n:
                if b.ply() in take and chess.popcount(b.occupied) >= 8 and b.epd() not in seen:
                    seen.add(b.epd())
                    fens.append(b.fen())
                scored = []
                for m in b.legal_moves:
                    b.push(m)
                    scored.append((ev.evaluate(b), m.uci(), m))     # side to move is the opponent: lower is better for us
                    b.pop()
                scored.sort(key=lambda t: (t[0], t[1]))
                b.push(rng.choice(scored[:3])[2])
    d = {"seed": seed, "ref": None, "positions": [{"fen": f} for f in fens]}
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(d, f)
    if verbose:
        print(f"[ablation set] saved {len(fens)} positions to {path}")
    return d


def label_ablation_set(d, ref_depth=3, verbose=True):
    """Reference label = score (cp, side to move) of a depth-`ref_depth` + quiescence search with the full H1."""
    if d.get("ref") == f"hand-d{ref_depth}-qs" and all("ref" in p for p in d["positions"]):
        return d
    from engine import ChessEngine
    eng = ChessEngine("ref", make_evaluator("hand"), depth=ref_depth, iterative=False)
    for i, p in enumerate(d["positions"]):
        eng.new_game()
        eng.choose_move(chess.Board(p["fen"]))
        p["ref"] = int(eng.last_info["score"])
        if verbose and (i + 1) % 50 == 0:
            print(f"   reference labels {i + 1}/{len(d['positions'])}")
    d["ref"] = f"hand-d{ref_depth}-qs"
    with open(os.path.join(DATA_DIR, ABL_FILE), "w") as f:
        json.dump(d, f)
    return d


ABLATION_EVALUATORS = ["hand", "hand-nomob", "hand-noksafe", "hand-nostruct", "pst", "material"]


def run_ablation(d, save_path=None, seed=0):
    fens = [p["fen"] for p in d["positions"]]
    refs = [p["ref"] for p in d["positions"]]
    res = {"reference": d["ref"], "n": len(fens), "evaluators": {}}
    for name in ABLATION_EVALUATORS:
        ev = make_evaluator(name)
        sc = score_positions(ev, fens)
        row = spearman_ci(sc, refs, seed=seed)
        big = [(s, r) for s, r in zip(sc, refs) if abs(r) >= 50]
        row["sign_agreement"] = (sum(1 for s, r in big if s != 0 and (s > 0) == (r > 0)) / len(big)) if big else float("nan")
        row["n_sign"] = len(big)
        res["evaluators"][name] = row
        print(f"  {name:<14} Spearman {row['rho']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]  "
              f"sign agreement {row['sign_agreement']:.2f} (n={row['n_sign']})")
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(res, f, indent=1)
        print(f"[saved] {save_path}")
    return res