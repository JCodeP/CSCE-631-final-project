"""Game + match runner.

* Score per pairing = (wins + 0.5 * draws) / games, with W/D/L counts.
* Elo difference = 400 * log10(score / (1 - score)); 95% interval from a bootstrap that resamples
  OPENINGS (each opening's two colour-swapped games stay together), 10,000 resamples.
  A score of exactly 0 or 1 is reported as censored (Elo stored as +/-1200, `censored` = True).
* Matches checkpoint after every game, so a run stopped by the budget (BudgetStop) resumes where it left off.
"""
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import chess
import chess.pgn
import numpy as np

from llm_budget import BudgetStop
from config import ADJUDICATE_CP, ADJUDICATE_PLIES, DEFAULT_MAX_PLIES, RESULTS_DIR
from evaluation import PIECE_VALUE
from tablebase import Tablebase

CENSOR_ELO = 1200.0
N_BOOT = 10_000


def material_cp(board: chess.Board) -> int:
    s = 0
    for p in board.piece_map().values():
        s += PIECE_VALUE[p.piece_type] * (1 if p.color == chess.WHITE else -1)
    return s


@dataclass
class GameRecord:
    white: str
    black: str
    result: str          # '1-0', '0-1', '1/2-1/2'
    termination: str
    plies: int
    start_fen: str
    moves: List[str] = field(default_factory=list)


def play_game(white, black, start_fen=chess.STARTING_FEN, max_plies=DEFAULT_MAX_PLIES,
              tb: Optional[Tablebase] = None, adjudicate_cp=ADJUDICATE_CP,
              adjudicate_plies=ADJUDICATE_PLIES, verbose=False) -> GameRecord:
    board = chess.Board(start_fen)
    white.new_game()
    black.new_game()
    players = {chess.WHITE: white, chess.BLACK: black}
    sans, streak, streak_sign = [], 0, 0
    term, result = "", "1/2-1/2"
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result = outcome.result()
            term = outcome.termination.name.lower()
            break
        if tb is not None and chess.popcount(board.occupied) <= tb.max_pieces:
            r = tb.probe(board)
            if r is not None:   # exact adjudication of covered endgames
                if r.wdl == 0:
                    result = "1/2-1/2"
                else:
                    win = board.turn if r.wdl > 0 else (not board.turn)
                    result = "1-0" if win == chess.WHITE else "0-1"
                term = "tablebase"
                break
        if board.ply() >= max_plies:
            result, term = "1/2-1/2", "max_plies"
            break
        if adjudicate_cp:
            d = material_cp(board)
            sign = 1 if d >= adjudicate_cp else (-1 if d <= -adjudicate_cp else 0)
            streak = streak + 1 if (sign != 0 and sign == streak_sign) else (1 if sign else 0)
            streak_sign = sign
            if streak >= adjudicate_plies:
                result, term = ("1-0" if sign > 0 else "0-1"), "material_adjudication"
                break
        mv = players[board.turn].choose_move(board)
        if mv not in board.legal_moves:   # should not happen; forfeit
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            term = "illegal_move"
            break
        sans.append(board.san(mv))
        board.push(mv)
        if verbose:
            print(sans[-1], end=" ", flush=True)
    return GameRecord(white.name, black.name, result, term, board.ply(), start_fen, sans)


# ------------------------------------------------------------------ statistics
def score_to_elo(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return 400 * math.log10(p / (1 - p))


def elo_from_score(p: float) -> float:       # kept for older code
    return score_to_elo(min(max(p, 1e-3), 1 - 1e-3))


def bootstrap_elo(opening_pts, opening_games, n_boot=N_BOOT, seed=0) -> dict:
    """opening_pts[i] = points the first player scored in opening i; opening_games[i] = games played in it."""
    pts = np.asarray(opening_pts, float)
    ng = np.asarray(opening_games, float)
    nan = float("nan")
    if len(pts) == 0 or ng.sum() == 0:
        return {"score": nan, "elo": nan, "lo": nan, "hi": nan, "censored": False}
    s = float(pts.sum() / ng.sum())
    censored = s in (0.0, 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pts), size=(n_boot, len(pts)))
    sb = pts[idx].sum(axis=1) / np.maximum(ng[idx].sum(axis=1), 1e-9)
    e = np.array([score_to_elo(x) for x in np.clip(sb, 0, 1)])
    lo, hi = np.percentile(e, [2.5, 97.5])
    elo = (CENSOR_ELO if s == 1.0 else -CENSOR_ELO) if censored else score_to_elo(s)
    clip = lambda x: float(max(-CENSOR_ELO, min(CENSOR_ELO, x)))
    return {"score": s, "elo": float(elo), "lo": clip(lo), "hi": clip(hi),
            "censored": censored}


ADDITIVE = ("moves_searched", "book_moves", "moves", "api_calls", "illegal_answers", "random_fallbacks",
            "eval_api_calls", "eval_cache_hits", "eval_answered", "eval_fallbacks", "eval_parse_failures",
            "eval_errors")


def merge_stats(base: dict, cur: dict) -> dict:
    """Counters from an earlier (checkpointed) session + this session's."""
    out = dict(cur)
    for k in ADDITIVE:
        if k in cur or k in base:
            out[k] = (base.get(k, 0) or 0) + (cur.get(k, 0) or 0)
    if "eval_fallbacks" in out:
        tot = out.get("eval_answered", 0) + out.get("eval_cache_hits", 0) + out.get("eval_fallbacks", 0)
        out["eval_fallback_rate"] = out["eval_fallbacks"] / tot if tot else 0.0
    if "random_fallbacks" in out and "moves" in out:
        out["fallback_rate"] = out["random_fallbacks"] / out["moves"] if out["moves"] else 0.0
    return out


def fallback_rate(stats: dict) -> float:
    """Share of positions/moves where the LLM could not answer and a fallback was used."""
    return max(stats.get("eval_fallback_rate", 0.0) or 0.0, stats.get("fallback_rate", 0.0) or 0.0)


@dataclass
class MatchResult:
    a: str
    b: str
    wins: int = 0     # of A
    draws: int = 0
    losses: int = 0
    games: List[GameRecord] = field(default_factory=list)
    a_stats: dict = field(default_factory=dict)
    b_stats: dict = field(default_factory=dict)
    target_openings: int = 0
    interrupted: bool = False
    invalid_stop: bool = False    # stopped early because the LLM fallback rate was far above the 5% limit
    per_opening: Dict[int, List[float]] = field(default_factory=dict)   # opening index -> A's points per game

    @property
    def n(self):
        return self.wins + self.draws + self.losses

    @property
    def target_games(self):
        return 2 * self.target_openings

    @property
    def complete(self):
        return self.target_openings > 0 and self.n >= self.target_games

    @property
    def score(self):
        return (self.wins + 0.5 * self.draws) / self.n if self.n else float("nan")

    def boot(self, seed=0):
        keys = sorted(self.per_opening)
        return bootstrap_elo([sum(self.per_opening[k]) for k in keys], [len(self.per_opening[k]) for k in keys],
                             seed=seed)

    def elo(self):
        """(elo of A over B, 95% CI low, high); +/-1200 when censored."""
        b = self.boot()
        return b["elo"], b["lo"], b["hi"]

    def add_game(self, opening_idx: int, a_white: bool, g: GameRecord):
        a_pts = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[g.result]
        if not a_white:
            a_pts = 1.0 - a_pts
        self.games.append(g)
        self.per_opening.setdefault(opening_idx, []).append(a_pts)
        if a_pts == 1:
            self.wins += 1
        elif a_pts == 0:
            self.losses += 1
        else:
            self.draws += 1

    def summary(self) -> str:
        b = self.boot()
        tag = " (censored)" if b["censored"] else ""
        return (f"{self.a} vs {self.b}: +{self.wins} ={self.draws} -{self.losses} "
                f"score {self.score:.3f}  Elo {b['elo']:+.0f}{tag} [{b['lo']:+.0f}, {b['hi']:+.0f}]  "
                f"({self.n}/{self.target_games or self.n} games)")

    def to_dict(self):
        b = self.boot()
        return {"a": self.a, "b": self.b, "wins": self.wins, "draws": self.draws,
                "losses": self.losses, "score": self.score, "elo": b["elo"], "elo_lo": b["lo"],
                "elo_hi": b["hi"], "censored": b["censored"], "n_games": self.n,
                "target_games": self.target_games, "complete": self.complete,
                "a_stats": self.a_stats, "b_stats": self.b_stats,
                "fallback_rate_a": fallback_rate(self.a_stats), "fallback_rate_b": fallback_rate(self.b_stats),
                "games": [asdict(g) for g in self.games]}


# ------------------------------------------------------------------ running
def _save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def run_match(a, b, openings: List[str], max_plies=DEFAULT_MAX_PLIES, tb=None,
              adjudicate_cp=ADJUDICATE_CP, verbose=True, checkpoint: Optional[str] = None,
              abort_fallback: Optional[float] = None) -> MatchResult:
    """Every opening is played twice (colours swapped). With `checkpoint`, finished games are saved and
    skipped on re-run; a BudgetStop ends the match early (res.interrupted = True) without losing anything."""
    res = MatchResult(a.name, b.name, target_openings=len(openings))
    done = set()
    base_a, base_b = {}, {}
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint) as f:
            data = json.load(f)
        for g in data.get("games", []):
            res.add_game(g["i"], g["a_white"], GameRecord(**g["rec"]))
            done.add((g["i"], g["a_white"]))
        base_a, base_b = data.get("a_stats", {}), data.get("b_stats", {})
    for p in (a, b):
        if hasattr(p, "reset_stats"):
            p.reset_stats()
    gate = []   # (opening, colour) of games played in this session

    def stats_now():
        return merge_stats(base_a, a.stats()), merge_stats(base_b, b.stats())

    def save():
        if checkpoint:
            sa, sb_ = stats_now()
            _save_json(checkpoint, {"a": a.name, "b": b.name, "target_openings": len(openings),
                                    "games": [{"i": i, "a_white": w, "rec": asdict(r)} for (i, w), r in gate_all()],
                                    "a_stats": sa, "b_stats": sb_})

    prior = []
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint) as f:
            prior = [((g["i"], g["a_white"]), GameRecord(**g["rec"])) for g in json.load(f).get("games", [])]

    def gate_all():
        return prior + gate

    for i, fen in enumerate(openings):
        for a_white in (True, False):
            if (i, a_white) in done:
                continue
            w, bl = (a, b) if a_white else (b, a)
            t0 = time.time()
            try:
                g = play_game(w, bl, fen, max_plies, tb, adjudicate_cp)
            except BudgetStop as e:
                res.interrupted = True
                if verbose:
                    print(f"  [budget] {e}")
                break
            res.add_game(i, a_white, g)
            gate.append(((i, a_white), g))
            save()
            if verbose:
                print(f"  game {len(res.games):>3}/{res.target_games} [{g.white} - {g.black}] {g.result} "
                      f"({g.termination}, {g.plies} plies, {time.time() - t0:.0f}s)  "
                      f"running: +{res.wins} ={res.draws} -{res.losses}", flush=True)
            if abort_fallback and res.n >= 2:
                sa_, sb2_ = stats_now()
                if max(fallback_rate(sa_), fallback_rate(sb2_)) > abort_fallback:
                    res.interrupted = res.invalid_stop = True    # clearly invalid: do not burn more budget
                    break
        if res.interrupted:
            break
    res.a_stats, res.b_stats = stats_now()
    if res.interrupted:
        save()
    return res


def save_match(res: MatchResult, tag: str, outdir: str = None):
    outdir = outdir or RESULTS_DIR
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{tag}_{res.a}_vs_{res.b}".replace(" ", "_"))
    with open(base + ".json", "w") as f:
        json.dump(res.to_dict(), f, indent=1)
    with open(base + ".pgn", "w") as f:
        for g in res.games:
            game = chess.pgn.Game()
            game.headers.update({"White": g.white, "Black": g.black, "Result": g.result,
                                 "Termination": g.termination})
            if g.start_fen != chess.STARTING_FEN:
                game.headers["FEN"] = g.start_fen
                game.headers["SetUp"] = "1"
            node, b = game, chess.Board(g.start_fen)
            for san in g.moves:
                mv = b.parse_san(san)
                node = node.add_variation(mv)
                b.push(mv)
            print(game, file=f, end="\n\n")
    return base