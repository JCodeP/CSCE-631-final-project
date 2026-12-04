"""Figures for the chess / LLM-evaluator project (PNG files, matplotlib only).

Reads whatever JSON the experiments wrote into results/ and draws every figure
it has data for (missing inputs are skipped, never an error):

  python figures.py                  # all figures -> results/figures/
  python figures.py --dir results    # another results folder

Figures
  heuristics_<tag>.png        round-robin score matrix + total-points ranking
  elo_heuristics_<tag>.png    head-to-head Elo differences with 95% CI (forest plot)
  wdl_heuristics_<tag>.png    win / draw / loss mix per match
  ladder_heuristics_<tag>.png Elo ladder fitted to all matches (anchor-referenced)
  tb_check.png                heuristics vs exact tablebase (4 ground-truth metrics)
  tb_scatter.png              static score vs true tablebase value, one panel per evaluator
  elo_llm.png                 LLM evaluator-vs-player head-to-heads (forest plot)  <- headline
  wdl_llm.png                 win / draw / loss mix for LLM matches
  ladder_llm.png              Elo ladder: LLM-in-search vs LLM-as-player vs classical anchor
  llm_cost_strength.png       strength vs API calls per move for each use of the LLM
  llm_reliability.png         where the LLM players' evaluations came from + failures
  games_<prefix>.png          how games ended + game length, per match

Colour follows the entity (same player = same colour in every figure). Palette is
the validated categorical palette from the data-viz reference (fixed order, not
cycled); win/draw/loss and the score matrix use a blue - grey - orange diverging pair.
"""
import argparse
import glob
import json
import math
import os
from collections import OrderedDict, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from config import RESULTS_DIR

# --------------------------------------------------------------------- style
BASE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = BASE
GREY = "#8c8c8c"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
WIN, DRAW, LOSS = BLUE, "#c9c9c9", ORANGE
DIVERGING = LinearSegmentedColormap.from_list("loss_draw_win", [ORANGE, "#f2f2f2", BLUE])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100,
})

_COLORS = {"material": BLUE, "pst": ORANGE, "hand": AQUA, "noisy": YELLOW, "hand-noqs": MAGENTA}
_EXTRA = {}


def color_for(name: str) -> str:
    """Stable colour per player, whichever figure it appears in."""
    if name in _COLORS:
        return _COLORS[name]
    if name.startswith("llm-pst"):
        return VIOLET
    if name.startswith("material"):
        return BLUE
    if name.startswith("llm-search"):
        return BLUE
    if name.startswith("llm-player-direct"):
        return ORANGE
    if name.startswith("llm-player-greedy"):
        return AQUA
    if name.startswith("hand-d") or name.startswith("hand-bare"):
        return GREY                    # classical anchor = neutral
    if name not in _EXTRA:
        _EXTRA[name] = BASE[(5 + len(_EXTRA)) % len(BASE)]
    return _EXTRA[name]


def _lum(hex_):
    h = hex_.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _text_on(rgba):
    lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return INK if lum > 0.45 else "#ffffff"


def _title(fig, title, sub=None):
    fig.text(0.01, 0.99, title, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 0.99 - 0.055 * (4.0 / fig.get_size_inches()[1]) * 1.0, sub, ha="left", va="top",
                 fontsize=9, color=INK2)


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"[figure] {path}")
    return path


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _label(m):
    return f"{m['a']}  vs  {m['b']}"


def _n(m):
    return m["wins"] + m["draws"] + m["losses"]


# --------------------------------------------------------------------- Elo ladder fit
def fit_elo(matches, iters=800):
    """Logistic (Elo) ratings fitted to all pairwise results at once.
    A half-point pseudo-game per match keeps unanimous results finite."""
    players = sorted({m["a"] for m in matches} | {m["b"] for m in matches})
    idx = {p: i for i, p in enumerate(players)}
    r = np.zeros(len(players))
    for _ in range(iters):
        obs, exp, games = np.zeros(len(r)), np.zeros(len(r)), np.zeros(len(r))
        for m in matches:
            n = _n(m)
            if n == 0:
                continue
            a, b = idx[m["a"]], idx[m["b"]]
            pa_obs = m["wins"] + 0.5 * m["draws"] + 0.25
            pb_obs = m["losses"] + 0.5 * m["draws"] + 0.25
            n_eff = n + 0.5
            p = 1 / (1 + 10 ** (-(r[a] - r[b]) / 400))
            obs[a] += pa_obs
            exp[a] += n_eff * p
            games[a] += n_eff
            obs[b] += pb_obs
            exp[b] += n_eff * (1 - p)
            games[b] += n_eff
        step = 250 * (obs - exp) / np.maximum(games, 1)
        r += np.clip(step, -50, 50)
        r -= r.mean()
    return dict(zip(players, r))


# --------------------------------------------------------------------- generic match figures
def fig_elo_forest(matches, title, sub, outdir, name, clip=800):
    if not matches:
        return None
    h = max(2.6, 0.62 * len(matches) + 1.6)
    fig, ax = plt.subplots(figsize=(8.6, h))
    ys = list(range(len(matches)))[::-1]
    for y, m in zip(ys, matches):
        e, lo, hi = m["elo"], m["elo_lo"], m["elo_hi"]
        if any(isinstance(v, float) and math.isnan(v) for v in (e, lo, hi)):
            continue
        col = color_for(m["a"])
        if abs(e) >= clip:        # decisive sweep: the Elo estimate is unbounded, show an edge marker
            side = 1 if e > 0 else -1
            ax.plot([side * (clip - 15)], [y], marker=">" if side > 0 else "<", ms=11, color=col,
                    mec=SURFACE, mew=1.2, zorder=3, ls="none")
            ax.text(side * (clip - 45), y, "all games " + ("won" if side > 0 else "lost"),
                    ha="right" if side > 0 else "left", va="center", fontsize=8.5, color=INK2)
        else:
            ax.plot([max(lo, -clip), min(hi, clip)], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot([e], [y], "o", ms=8, color=col, mec=SURFACE, mew=1.5, zorder=3)
        ax.text(1.01, y, f"+{m['wins']} ={m['draws']} -{m['losses']}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=9, color=INK2)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([_label(m) for m in matches])
    ax.set_xlim(-clip, clip)
    ax.set_xlabel("Elo difference (first player minus second), 95% CI   ->   right = first player stronger")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.36, right=0.9, top=1 - 0.9 / h * 1.0)
    _title(fig, title, sub)
    return _save(fig, outdir, name)


def fig_wdl(matches, title, sub, outdir, name):
    if not matches:
        return None
    h = max(2.6, 0.55 * len(matches) + 1.6)
    fig, ax = plt.subplots(figsize=(8.6, h))
    ys = list(range(len(matches)))[::-1]
    for y, m in zip(ys, matches):
        n = max(1, _n(m))
        left = 0.0
        for val, col, tc in ((m["wins"], WIN, "#fff"), (m["draws"], DRAW, INK), (m["losses"], LOSS, INK)):
            w = 100 * val / n
            if w > 0:
                ax.barh(y, w, left=left, color=col, edgecolor=SURFACE, linewidth=2, height=0.62)
                if w >= 7:
                    ax.text(left + w / 2, y, str(val), ha="center", va="center", color=tc, fontsize=9)
            left += w
    ax.set_yticks(ys)
    ax.set_yticklabels([_label(m) for m in matches])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of games (%)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (WIN, DRAW, LOSS)]
    ax.legend(handles, ["first player wins", "draw", "first player loses"], loc="upper center",
              bbox_to_anchor=(0.5, 1.0 + 0.55 / h), ncol=3, fontsize=9)
    fig.subplots_adjust(left=0.36, right=0.97, top=1 - 1.25 / h)
    _title(fig, title, sub)
    return _save(fig, outdir, name)


def fig_ladder(matches, title, sub, outdir, name):
    if not matches:
        return None
    ratings = fit_elo(matches)
    ref = next((p for p in ratings if p.startswith("hand")), None)
    base = ratings[ref] if ref else 0.0
    items = sorted(((p, r - base) for p, r in ratings.items()), key=lambda kv: kv[1])
    h = max(2.6, 0.5 * len(items) + 1.8)
    fig, ax = plt.subplots(figsize=(8.0, h))
    for i, (p, r) in enumerate(items):
        ax.plot([0, r], [i, i], color=color_for(p), lw=2, alpha=0.5, zorder=1)
        ax.plot([r], [i], "o", ms=10, color=color_for(p), mec=SURFACE, mew=1.5, zorder=3)
        ax.text(r + (20 if r >= 0 else -20), i, f"{r:+.0f}", ha="left" if r >= 0 else "right",
                va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([p for p, _ in items])
    lim = max(100, max(abs(r) for _, r in items) * 1.25)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"fitted Elo relative to {ref if ref else 'the average player'}")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.24, right=0.97, top=1 - 1.1 / h)
    _title(fig, title, sub)
    return _save(fig, outdir, name)


# --------------------------------------------------------------------- heuristics
def fig_heuristic_overview(summary, tag, outdir):
    matches = summary.get("matches", [])
    points = summary.get("points", {})
    if not matches or not points:
        return None
    names = [n for n, _ in sorted(points.items(), key=lambda kv: -kv[1])]
    k = len(names)
    idx = {n: i for i, n in enumerate(names)}
    M = np.full((k, k), np.nan)
    wdl = {}
    for m in matches:
        a, b = idx[m["a"]], idx[m["b"]]
        M[a, b], M[b, a] = m["score"], 1 - m["score"]
        wdl[(a, b)] = f"{m['wins']}-{m['draws']}-{m['losses']}"
        wdl[(b, a)] = f"{m['losses']}-{m['draws']}-{m['wins']}"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax1.grid(False)
    im = ax1.imshow(M, cmap=DIVERGING, vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            if i == j:
                ax1.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#f7f7f7"))
                continue
            rgba = DIVERGING(M[i, j])
            ax1.text(j, i - 0.12, f"{M[i, j]:.2f}", ha="center", va="center", color=_text_on(rgba), fontsize=10,
                     fontweight="bold")
            ax1.text(j, i + 0.22, wdl[(i, j)], ha="center", va="center", color=_text_on(rgba), fontsize=7.5)
    ax1.set_xticks(range(k))
    ax1.set_yticks(range(k))
    ax1.set_xticklabels(names, rotation=30, ha="right")
    ax1.set_yticklabels(names)
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.set_title("Score of row player vs column player (W-D-L below)")
    cb = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cb.set_label("score (0 = lost all, 0.5 = even, 1 = won all)")
    cb.outline.set_visible(False)
    # ranking
    total = {n: sum(_n(m) for m in matches if n in (m["a"], m["b"])) for n in names}
    ys = list(range(k))[::-1]
    for y, n in zip(ys, names):
        pct = 100 * points[n] / max(1, total[n])
        ax2.barh(y, pct, color=color_for(n), height=0.6, edgecolor=SURFACE)
        ax2.text(pct + 1.2, y, f"{pct:.0f}%  ({points[n]:.1f}/{total[n]})", va="center", fontsize=9, color=INK)
    ax2.axvline(50, color=INK2, lw=1, ls=(0, (4, 3)))
    ax2.set_yticks(ys)
    ax2.set_yticklabels(names)
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("share of all available points won (%)")
    ax2.grid(axis="y", visible=False)
    ax2.set_title("Overall ranking")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _title(fig, f"Node-labelling heuristics: round-robin ({tag})",
           "Same search, different leaf evaluation. Dashed line = break-even (50%).")
    return _save(fig, outdir, f"heuristics_{tag}.png")


# --------------------------------------------------------------------- tablebase ground truth
def fig_tb_check(report, outdir):
    if not report:
        return None
    names = list(report)
    metrics = [("static", "spearman_vs_true_value", "Static score vs true value\n(Spearman rank correlation)", (0, 1.18)),
               ("static", "sign_accuracy", "Static score has the right sign\n(winning positions)", (0, 1.18)),
               ("first_move", "win_kept", "Search move keeps the win\n(from won positions)", (0, 1.18)),
               ("first_move", "fastest_move", "Search move is the fastest mate\n(distance-to-mate −1)", (0, 1.18)),
               ("conversion", "mate_rate", "Delivers checkmate vs perfect defence\n(50-move budget)", (0, 1.18))]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 4.3), sharey=False)
    for ax, (grp, key, ttl, lim) in zip(axes, metrics):
        vals = [report[n].get(grp, {}).get(key) for n in names]
        for i, (n, v) in enumerate(zip(names, vals)):
            if v is None:                      # test not run (e.g. LLM conversion is opt-in)
                ax.text(i, 0.02, "n/a", ha="center", va="bottom", fontsize=8.5, color=INK2)
                continue
            ax.bar(i, v, color=color_for(n), width=0.68, edgecolor=SURFACE)
            ax.text(i, v + 0.02 * (lim[1] - lim[0]), f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8.5)
        lo = min([v for v in vals if v is not None] + [0])
        if lo < 0:                       # e.g. a negative rank correlation: show it
            lim = (lo - 0.1, lim[1])
        ax.set_ylim(*lim)
        ax.set_yticks([t for t in (-0.5, 0, 0.25, 0.5, 0.75, 1.0) if lim[0] <= t <= 1.0])
        ax.set_title(ttl, fontsize=9.5)
        ax.grid(axis="x", visible=False)
    ns = {n: report[n].get("static", {}).get("n") for n in names}
    sub = "Exact KQvK / KRvK tablebase as ground truth. Sample sizes: " + ", ".join(f"{n}={v}" for n, v in ns.items())
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _title(fig, "How close is each heuristic to perfect play in solved endgames?", sub)
    return _save(fig, outdir, "tb_check.png")


def fig_tb_scatter(report, outdir):
    if not report:
        return None
    names = [n for n in report if report[n].get("static", {}).get("points")]
    if not names:
        return None
    cols = min(5, len(names))
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, n in zip(axes.ravel(), names):
        ax.set_visible(True)
        pts = np.array(report[n]["static"]["points"], dtype=float)
        ax.scatter(pts[:, 1], pts[:, 0], s=14, color=color_for(n), alpha=0.55, linewidths=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        rho = report[n]["static"].get("spearman_vs_true_value")
        ax.set_title(f"{n}   (ρ = {rho:.2f})" if rho is not None else n, fontsize=10)
        ax.set_xlabel("true value: + side to move wins sooner,\n− loses sooner, 0 draw", fontsize=8)
        ax.set_ylabel("static score (centipawns)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _title(fig, "Static evaluation vs exact tablebase value",
           "Each dot is one KQvK/KRvK position. A perfect labeller would rise monotonically left to right.")
    return _save(fig, outdir, "tb_scatter.png")


# --------------------------------------------------------------------- LLM-specific
def _calls_per_move(stats):
    if not stats:
        return None
    if "eval_api_calls" in stats and stats.get("moves_searched"):       # LLM inside search
        return stats["eval_api_calls"] / max(1, stats["moves_searched"])
    if "moves" in stats and stats.get("moves"):                          # LLM player
        calls = stats.get("eval_api_calls", stats.get("api_calls", 0)) if "eval_api_calls" in stats \
            else stats.get("api_calls", 0)
        return calls / max(1, stats["moves"])
    return None


def _collect_player_stats(matches):
    out = {}
    for m in matches:
        out[m["a"]] = m.get("a_stats") or out.get(m["a"], {})
        out[m["b"]] = m.get("b_stats") or out.get(m["b"], {})
    return out


def fig_llm_cost_strength(matches, outdir):
    stats = _collect_player_stats(matches)
    anchor_matches = [m for m in matches if m["b"].startswith("hand") and not m["a"].startswith("hand")]
    pts = []
    for m in anchor_matches:
        c = _calls_per_move(stats.get(m["a"]))
        if c is None:
            continue
        pts.append((m["a"], c, m["elo"], m["elo_lo"], m["elo_hi"], m))
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    clip = 800
    for i, (n, c, e, lo, hi, m) in enumerate(sorted(pts, key=lambda p: p[1])):
        col = color_for(n)
        if abs(e) >= clip:
            side = 1 if e > 0 else -1
            ax.plot([c], [side * clip], marker="^" if side > 0 else "v", ms=11, color=col, mec=SURFACE, mew=1.2,
                    ls="none")
            note = "all games " + ("won" if side > 0 else "lost")
            ey = side * clip
        else:
            ax.errorbar([c], [e], yerr=[[max(0, e - max(lo, -clip))], [max(0, min(hi, clip) - e)]], fmt="o", ms=10,
                        color=col, mec=SURFACE, mew=1.5, capsize=4, lw=2)
            note = f"+{m['wins']} ={m['draws']} -{m['losses']}"
            ey = e
        ax.annotate(f"{n}\n{note}", (c, ey), xytext=(8, 14 + 40 * (i % 2) if ey < clip else -44 - 40 * (i % 2)),
                    textcoords="offset points", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color="#bdbdbd", lw=0.8, shrinkA=0, shrinkB=8))
    ax.set_ylim(-clip - 60, clip + 60)
    ax.axhline(0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_xlabel("average fresh API calls per move (cost)")
    ax.set_ylabel(f"Elo vs classical anchor ({anchor_matches[0]['b']})")
    ax.set_xlim(0, max(p[1] for p in pts) * 1.35)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _title(fig, "Strength vs cost: is the LLM worth more as evaluator or as player?",
           "Up and to the left is better. Bars: 95% CI from the match result (small samples are wide).")
    return _save(fig, outdir, "llm_cost_strength.png")


def fig_llm_reliability(matches, outdir):
    stats = _collect_player_stats(matches)
    ev_players = {n: s for n, s in stats.items() if "eval_api_calls" in s}
    dp = {n: s for n, s in stats.items() if "illegal_answers" in s}
    if not ev_players and not dp:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    names = list(ev_players)
    parts = [("answered by the LLM", BLUE), ("served from cache", AQUA), ("fell back to the classical eval", ORANGE)]
    ys = list(range(len(names)))[::-1]
    for y, n in zip(ys, names):
        s = ev_players[n]
        fresh = max(0, s.get("eval_api_calls", 0) - s.get("eval_parse_failures", 0))
        vals = [fresh, s.get("eval_cache_hits", 0), s.get("eval_fallbacks", 0)]
        tot = max(1, sum(vals))
        left = 0
        for v, (_, col) in zip(vals, parts):
            w = 100 * v / tot
            if w > 0:
                ax1.barh(y, w, left=left, color=col, height=0.6, edgecolor=SURFACE, linewidth=2)
                if w >= 8:
                    ax1.text(left + w / 2, y, f"{w:.0f}%", ha="center", va="center",
                             color="#ffffff" if col != AQUA else INK, fontsize=9)
            left += w
        ax1.text(101, y, f"n={tot}", va="center", fontsize=8.5, color=INK2)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(names)
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("share of leaf evaluations (%)")
    ax1.grid(axis="y", visible=False)
    ax1.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts], [p for p, _ in parts],
               loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=8.5)
    ax1.set_title("Where did each evaluation come from?", pad=26)
    # direct player failures
    dn = list(dp)
    for i, n in enumerate(dn):
        s = dp[n]
        mv = max(1, s.get("moves", 1))
        ax2.bar(i - 0.2, 100 * s.get("illegal_answers", 0) / mv, width=0.38, color=VIOLET, edgecolor=SURFACE)
        ax2.bar(i + 0.2, 100 * s.get("random_fallbacks", 0) / mv, width=0.38, color=RED, edgecolor=SURFACE)
    ax2.set_xticks(range(len(dn)))
    ax2.set_xticklabels(dn, fontsize=8.5)
    ax2.set_ylabel("% of moves")
    worst = max([100 * dp[n].get("illegal_answers", 0) / max(1, dp[n].get("moves", 1)) for n in dn] +
                [100 * dp[n].get("random_fallbacks", 0) / max(1, dp[n].get("moves", 1)) for n in dn] + [0])
    ax2.set_ylim(0, max(5, worst * 1.2))
    if worst == 0:
        ax2.text(0.5, 0.5, "no failures recorded", transform=ax2.transAxes, ha="center", va="center",
                 color=INK2, fontsize=10)
    ax2.grid(axis="x", visible=False)
    ax2.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (VIOLET, RED)],
               ["illegal / unparseable answer", "gave up: random move"], fontsize=8.5, loc="upper right")
    ax2.set_title("LLM-as-player failures")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _title(fig, "How reliable was the LLM as a component?",
           "Fallbacks mean the 'LLM' result is partly the classical evaluator: read results in that light.")
    return _save(fig, outdir, "llm_reliability.png")


# --------------------------------------------------------------------- per-game statistics
_TERM = OrderedDict([("checkmate", BLUE), ("tablebase", AQUA), ("material adjudication", ORANGE),
                     ("move limit", "#c9c9c9"), ("draw rule", VIOLET), ("illegal move", RED)])


def _term_group(t):
    if t == "checkmate":
        return "checkmate"
    if t == "tablebase":
        return "tablebase"
    if t == "material_adjudication":
        return "material adjudication"
    if t == "max_plies":
        return "move limit"
    if t == "illegal_move":
        return "illegal move"
    return "draw rule"


def fig_game_stats(prefix, outdir, results_dir):
    files = sorted(f for f in glob.glob(os.path.join(results_dir, f"{prefix}_*.json"))
                   if not f.endswith("_summary.json"))
    matches = [d for d in (_load(f) for f in files) if d and d.get("games")]
    if not matches:
        return None
    k = len(matches)
    h = max(3.0, 0.5 * k + 1.9)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, h), sharey=True, gridspec_kw={"width_ratios": [1.2, 1]})
    ys = list(range(k))[::-1]
    rng = np.random.default_rng(0)
    for y, m in zip(ys, matches):
        cnt = defaultdict(int)
        for g in m["games"]:
            cnt[_term_group(g["termination"])] += 1
        tot = sum(cnt.values())
        left = 0
        for key, col in _TERM.items():
            w = 100 * cnt.get(key, 0) / max(1, tot)
            if w > 0:
                ax1.barh(y, w, left=left, color=col, height=0.62, edgecolor=SURFACE, linewidth=2)
                if w >= 9:
                    ax1.text(left + w / 2, y, str(cnt[key]), ha="center", va="center",
                             color="#fff" if _lum(col) < 0.55 else INK, fontsize=8.5)
            left += w
        plies = np.array([g["plies"] for g in m["games"]])
        c = color_for(m["a"])
        ax2.plot(plies, y + rng.uniform(-0.18, 0.18, len(plies)), "o", ms=5, color=c, alpha=0.6, mec="none")
        ax2.plot([np.median(plies)] * 2, [y - 0.3, y + 0.3], color=INK, lw=2)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([f"{m['a']}  vs  {m['b']}" for m in matches], fontsize=8.5)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("how games ended (% of games)")
    ax1.grid(axis="y", visible=False)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in _TERM.values()], list(_TERM), ncol=6,
               loc="upper left", bbox_to_anchor=(0.01, 1 - 0.62 / h), fontsize=8.5, columnspacing=1.4)
    ax2.set_xlabel("game length (plies); black tick = median")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.0 / h))
    _title(fig, f"How the games went ({prefix} matches)",
           "Many games end by adjudication (material lead or tablebase) to keep LLM runs short.")
    return _save(fig, outdir, f"games_{prefix}.png")


# --------------------------------------------------------------------- ranking / ablation
_RANK_COLORS = {"hand": AQUA, "material": GREY, "pst": YELLOW, "llm-eval": BLUE, "llm": BLUE,
                "llm-direct": ORANGE, "llm-pst": VIOLET, "llm-greedy1": MAGENTA, "noisy": RED}


def fig_ranking(rk, outdir):
    """Left: Elo of every heuristic against H1 (95% interval), equal rank = overlapping intervals.
    Right: E1 ranking = Spearman of the static score vs the exact tablebase value."""
    if not rk or len(rk.get("play", [])) < 2:
        return None
    play = sorted(rk["play"], key=lambda e: (e["rank"], -e["elo"]))
    e1 = sorted(rk.get("e1", []), key=lambda e: (e["rank"], -e["value"]))
    ncol = 2 if e1 else 1
    fig, axes = plt.subplots(1, ncol, figsize=(6.2 * ncol, 0.55 * max(len(play), len(e1), 3) + 2.4), squeeze=False)
    ax = axes[0][0]
    ys = np.arange(len(play))[::-1]
    for y, e in zip(ys, play):
        c = _RANK_COLORS.get(e["name"], GREY)
        lo, hi = max(e["lo"], -1200), min(e["hi"], 1200)
        ax.plot([lo, hi], [y, y], color=c, lw=2.2, solid_capstyle="round")
        ax.plot([e["elo"]], [y], "o", color=c, ms=7, mec="white", mew=1.5)
        cen = "  censored" if e["censored"] else ""
        ax.text(1.02, y, f"rank {e['rank']}   {e['elo']:+.0f}{cen}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([e["name"] + (f"  ({e['n_games']} g)" if e["n_games"] else "") for e in play])
    ax.set_xlabel("Elo difference against H1  (95% interval; equal rank = intervals overlap)")
    ax.set_title("Strength in play")
    if e1:
        ax = axes[0][1]
        ys = np.arange(len(e1))[::-1]
        for y, e in zip(ys, e1):
            c = _RANK_COLORS.get(e["name"], GREY)
            ax.plot([e["lo"], e["hi"]], [y, y], color=c, lw=2.2, solid_capstyle="round")
            ax.plot([e["value"]], [y], "o", color=c, ms=7, mec="white", mew=1.5)
            inv = "  INVALID" if e.get("invalid") else ""
            ax.text(1.02, y, f"rank {e['rank']}   {e['value']:+.3f}{inv}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(ys)
        ax.set_yticklabels([("llm-eval" if e["name"] == "llm" else e["name"]) for e in e1])
        ax.set_xlabel("Spearman correlation with the exact tablebase value  (95% interval)")
        ax.set_title("Static accuracy on tablebase positions (E1)")
    k = rk.get("kendall")
    if k:
        tb = "undefined (a ranking is all ties)" if k["tau_b"] != k["tau_b"] else f"{k['tau_b']:+.2f}"
        sub = (f"Kendall tau-b: {tb} with ties by overlapping intervals; {k['tau_b_point_estimates']:+.2f} on the point "
               f"estimates; {k['n']} heuristics ({', '.join(k['heuristics'])})")
    else:
        sub = "Kendall tau needs >= 3 heuristics with both a play result and an E1 result."
    fig.subplots_adjust(top=0.78, wspace=0.75, right=0.86)
    _title(fig, "Do the rankings from play and from the tablebase agree?", sub)
    return _save(fig, outdir, "ranking.png")


def fig_ablation(ab, outdir):
    if not ab or not ab.get("evaluators"):
        return None
    names = list(ab["evaluators"])
    rows = [ab["evaluators"][n] for n in names]
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(names) + 2.3))
    ys = np.arange(len(names))[::-1]
    for y, n, r in zip(ys, names, rows):
        c = AQUA if n == "hand" else (GREY if n in ("pst", "material") else BLUE)
        ax.plot([r["lo"], r["hi"]], [y, y], color=c, lw=2.2, solid_capstyle="round")
        ax.plot([r["rho"]], [y], "o", color=c, ms=7, mec="white", mew=1.5)
        ax.text(1.02, y, f"{r['rho']:+.3f}   sign {r['sign_agreement']:.2f}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_xlabel("Spearman correlation with the reference label (95% interval)")
    fig.subplots_adjust(top=0.78, right=0.80)
    _title(fig, f"Ablation on {ab['n']} positions after the book ends",
           f"Reference = {ab['reference']} (a deeper search with full H1: a proxy that favours H1 by construction).")
    return _save(fig, outdir, "ablation.png")


# --------------------------------------------------------------------- driver
def make_all(results_dir=RESULTS_DIR):
    outdir = os.path.join(results_dir, "figures")
    made = []

    def add(p):
        if p:
            made.append(p)

    for path in sorted(glob.glob(os.path.join(results_dir, "heuristics_*_summary.json"))):
        tag = os.path.basename(path)[len("heuristics_"):-len("_summary.json")]
        s = _load(path)
        if not s:
            continue
        ms = s.get("matches", [])
        add(fig_heuristic_overview(s, tag, outdir))
        add(fig_elo_forest(ms, f"Head-to-head strength of node-labelling heuristics ({tag})",
                           "Each row is one match; games are played with colours swapped.", outdir,
                           f"elo_heuristics_{tag}.png"))
        add(fig_wdl(ms, f"Win / draw / loss per match ({tag})", "", outdir, f"wdl_heuristics_{tag}.png"))
        add(fig_ladder(ms, f"Elo ladder of heuristics ({tag})",
                       "Ratings fitted jointly to every match; sample sizes are small, so treat gaps under ~100 as noise.",
                       outdir, f"ladder_heuristics_{tag}.png"))
    rep = _load(os.path.join(results_dir, "tb_check.json"))
    add(fig_tb_check(rep, outdir))
    add(fig_tb_scatter(rep, outdir))
    s = _load(os.path.join(results_dir, "llm_vs_llm_summary.json"))
    if s and s.get("matches"):
        ms = s["matches"]
        add(fig_elo_forest(ms, "LLM as evaluator inside search vs LLM as player",
                           "Right of the dashed line = the first-named player is stronger.", outdir, "elo_llm.png"))
        add(fig_wdl(ms, "LLM matches: win / draw / loss", "", outdir, "wdl_llm.png"))
        add(fig_ladder(ms, "Elo ladder: three uses of the LLM vs a classical engine",
                       "Ratings fitted jointly to all LLM matches (anchor = 0).", outdir, "ladder_llm.png"))
        add(fig_llm_cost_strength(ms, outdir))
        add(fig_llm_reliability(ms, outdir))
    add(fig_ranking(_load(os.path.join(results_dir, "ranking.json")), outdir))
    add(fig_ablation(_load(os.path.join(results_dir, "ablation.json")), outdir))
    for prefix in ("heur", "llm", "full"):
        add(fig_game_stats(prefix, outdir, results_dir))
    if not made:
        print(f"[figures] nothing to plot yet in {results_dir}/ (run an experiment first)")
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=RESULTS_DIR)
    make_all(ap.parse_args().dir)