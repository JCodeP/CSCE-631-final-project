"""Rankings of the heuristics and their agreement.

Play ranking : every heuristic's Elo against H1 (the hand-crafted evaluator) with its 95% interval, taken from the
               match results. Two heuristics TIE when their intervals overlap: rank_i = 1 + number of heuristics whose
               interval lies entirely above heuristic i's.
E1 ranking   : the same rule applied to the Spearman correlation (with its 95% interval) of each heuristic's static
               score with the exact tablebase value (results/e1.json, from `experiments.py e1`).
Kendall      : Kendall's tau-b (handles ties) between the two rankings over the heuristics that appear in both.
               Note: with only 3-5 heuristics tau can take very few values; read it as a rough indication.

Needs no API calls: it only reads files in results/.
"""
import glob
import json
import math
import os

from config import FALLBACK_LIMIT, RESULTS_DIR

# match-player name (prefix) -> heuristic name used in the report / E1
PLAY_NAMES = (("llm-pst-search", "llm-pst"), ("llm-search", "llm-eval"), ("llm-player-direct", "llm-direct"),
              ("llm-player-greedy", "llm-greedy1"), ("material", "material"), ("pst", "pst"))
E1_NAME = {"hand": "hand", "material": "material", "pst": "pst", "llm-eval": "llm", "llm-pst": "llm-pst"}


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def tie_ranks(entries, lo="lo", hi="hi"):
    """rank_i = 1 + #{j : lo_j > hi_i}  (entries: dicts; higher value = better)."""
    return [1 + sum(1 for e2 in entries if e2[lo] > e[hi]) for e in entries]


def kendall_tau_b(x, y):
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / den if den else float("nan")


def _play_entries(results_dir):
    """[{name, elo, lo, hi, n_games, censored, source}] : Elo of each heuristic against H1."""
    out = [{"name": "hand", "elo": 0.0, "lo": 0.0, "hi": 0.0, "n_games": None, "censored": False,
            "source": "reference (H1)"}]
    # classical matches: "hand" (H1) vs X  -> X's Elo against H1 is the negative
    for path in sorted(glob.glob(os.path.join(results_dir, "heuristics_h1-vs-*_summary.json"))):
        s = _load(path)
        for m in (s or {}).get("matches", []):
            if m.get("a") == "hand" and m.get("b") in ("material", "pst"):
                out.append({"name": m["b"], "elo": -m["elo"] + 0.0, "lo": -m["elo_hi"] + 0.0, "hi": -m["elo_lo"] + 0.0,
                            "n_games": m["n_games"], "censored": m.get("censored", False),
                            "source": os.path.basename(path)})
    # LLM matches against the H1 anchor ("hand-d2")
    s = _load(os.path.join(results_dir, "llm_vs_llm_summary.json")) or {}
    for m in s.get("matches", []):
        if not m["b"].startswith("hand-d") or not m.get("complete", True):
            continue
        for prefix, name in PLAY_NAMES:
            if m["a"].startswith(prefix):
                out.append({"name": name, "elo": m["elo"], "lo": m["elo_lo"], "hi": m["elo_hi"],
                            "n_games": m["n_games"], "censored": m.get("censored", False),
                            "source": "llm_vs_llm_summary.json", "model": m.get("model"),
                            "fallback_rate": max(m.get("fallback_rate_a") or 0, m.get("fallback_rate_b") or 0)})
                break
    return out


def _e1_entries(results_dir):
    e1 = _load(os.path.join(results_dir, "e1.json"))
    if not e1:
        return [], None
    rows = []
    for name, h in e1["heuristics"].items():
        c = h["common"]
        rows.append({"name": name, "value": c["rho"], "lo": c["lo"], "hi": c["hi"], "n": c["n"],
                     "invalid": h.get("invalid", False)})
    return rows, e1


def build_ranking(results_dir=RESULTS_DIR, save=True, verbose=True):
    play = _play_entries(results_dir)
    for e, r in zip(play, tie_ranks(play)):
        e["rank"] = r
    e1_rows, e1 = _e1_entries(results_dir)
    for e, r in zip(e1_rows, tie_ranks(e1_rows)):
        e["rank"] = r
    res = {"play": play, "e1": e1_rows, "e1_source": (e1 or {}).get("source"), "kendall": None}
    # Kendall over the heuristics present in both rankings
    play_by = {E1_NAME[e["name"]]: e for e in play if e["name"] in E1_NAME}
    e1_by = {e["name"]: e for e in e1_rows}
    common = sorted(set(play_by) & set(e1_by))
    if len(common) >= 3:
        # re-rank within the common set so both rankings cover exactly the same heuristics
        p_sub = [dict(play_by[n]) for n in common]
        e_sub = [dict(e1_by[n]) for n in common]
        pr, er = tie_ranks(p_sub), tie_ranks(e_sub)
        res["kendall"] = {"tau_b": kendall_tau_b(pr, er), "n": len(common), "heuristics": common,
                          "play_ranks": pr, "e1_ranks": er,
                          # same correlation on the raw point estimates (Elo vs Spearman), ignoring the intervals
                          "tau_b_point_estimates": kendall_tau_b([e["elo"] for e in p_sub],
                                                                 [e["value"] for e in e_sub])}
    if verbose:
        print("\nPLAY RANKING: Elo against H1 (95% interval); equal rank = intervals overlap")
        for e in sorted(play, key=lambda e: (e["rank"], -e["elo"])):
            cen = "  (censored: score exactly 0 or 1)" if e["censored"] else ""
            g = f"  [{e['n_games']} games]" if e["n_games"] else ""
            md = f"  model: {e['model'] or 'not recorded'}" if e["name"].startswith("llm") else ""
            inv = "  [INVALID: >5% fallbacks]" if (e.get("fallback_rate") or 0) > FALLBACK_LIMIT else ""
            print(f"  rank {e['rank']}  {e['name']:<12} {e['elo']:+7.0f}  [{e['lo']:+.0f}, {e['hi']:+.0f}]{g}{cen}{md}{inv}")
        mods = {e["model"] or "not recorded" for e in play if e["name"].startswith("llm")}
        if len(mods) > 1:
            print(f"  NOTE: the LLM results come from different models ({', '.join(sorted(mods))}): "
                  f"LLM-vs-LLM differences then mix model strength with method.")
        if e1_rows:
            print(f"\nE1 TABLEBASE RANKING: Spearman of static score vs exact value ({res['e1_source']})")
            for e in sorted(e1_rows, key=lambda e: (e["rank"], -e["value"])):
                inv = "  [INVALID: >5% fallbacks]" if e["invalid"] else ""
                print(f"  rank {e['rank']}  {e['name']:<10} {e['value']:+.3f}  [{e['lo']:+.3f}, {e['hi']:+.3f}]  n={e['n']}{inv}")
        else:
            print("\nE1 ranking: no results/e1.json yet (run: python experiments.py e1)")
        k = res["kendall"]
        if k:
            tb = k["tau_b"]
            tp = k["tau_b_point_estimates"]
            tie_note = ""
            if tb != tb:
                tie_note = ("  <- undefined: at least one ranking has every heuristic tied (all intervals overlap), "
                            "so the ranks carry no order information")
            print(f"\nKENDALL tau-b between play ranking and E1 ranking (ties by overlapping intervals): "
                  f"{tb:+.2f}{tie_note}")
            print(f"KENDALL tau-b on the raw point estimates (Elo vs Spearman, intervals ignored): {tp:+.2f}"
                  f"   over {k['n']} heuristics ({', '.join(k['heuristics'])})")
            if k["n"] <= 4:
                print("  (few heuristics: tau can only take a handful of values; treat as indicative)")
        else:
            print("\nKENDALL: needs >= 3 heuristics that have BOTH a play result against H1 and an E1 result "
                  "(play: classical --vs material,pst + the LLM matches vs H1; E1: experiments.py e1 --llm).")
    if save:
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, "ranking.json"), "w") as f:
            json.dump(res, f, indent=1)
        if verbose:
            print(f"[saved] {os.path.join(results_dir, 'ranking.json')}")
    return res


if __name__ == "__main__":
    build_ranking()