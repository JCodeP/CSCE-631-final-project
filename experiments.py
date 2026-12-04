"""Experiment driver.

  python experiments.py tb-build
  python experiments.py heuristics  --games 20 --depth 3            # classical round-robin
  python experiments.py heuristics  --games 20 --nodes 20000        # equal-node-budget variant
  python experiments.py tb-check    [--llm] [--mock]                # ground truth vs table
  python experiments.py ground-truth                                  # build + save the 2000 tablebase / 200 post-book sets
  python experiments.py classical   --games 50 --depth 2            # H1 vs material-only (non-LLM, 50 openings)
  python experiments.py e1 [--llm]                                    # heuristics vs exact tablebase values (E1)
  python experiments.py ablation                                      # H1 terms removed, 200 post-book positions
  python experiments.py rank                                          # Elo vs H1 with ties, E1 ranking, Kendall tau
  python experiments.py llm-vs-llm  --games 15 --depth 2 [--mock]   # the 5 LLM matches of the report (15 openings)
  python experiments.py full-engine --games 4 [--mock]              # book+TB+search sanity
  python experiments.py figures                                     # redraw all figures (PNG in results/figures/)

`--games N` = number of openings; each is played twice with colours swapped.
Add --mock to run the whole LLM pipeline offline against a fake LLM (no API calls).
"""
import argparse
import itertools
import json
import os
import re
import sys
import time

if "--mock" in sys.argv:    # offline test runs get their own results folder (cache + spend files are separate too)
    os.environ["CHESS_RESULTS_DIR"] = "results_mock"

import chess

from book import BuiltinBook, opening_positions
from config import CACHE_DIR, FALLBACK_LIMIT, RESULTS_DIR, LLMBudget
from llm_budget import BudgetStop
from engine import ChessEngine, build_engine
from evaluation import ClassicEval, make_evaluator
from match import fallback_rate, run_match, save_match
from tablebase import Tablebase, make_tablebase
import tb_check
import ground_truth
import ranking


# ------------------------------------------------------------------ helpers
def model_slug(args=None):
    """Short file-name-safe id of the LLM in use (from TAMU_MODEL, e.g. 'protected.Claude Haiku 4.5' ->
    'protected.claude-haiku-4.5'). Scores, checkpoints and results are kept per model so two models never mix."""
    if args is not None and getattr(args, "mock", False):
        return "mock"
    name = os.getenv("TAMU_MODEL", "unknown-model").strip().lower()
    return re.sub(r"[^a-z0-9.]+", "-", name).strip("-") or "unknown-model"


def _llm_stack(args):
    from llm_client import get_client
    from llm_eval import LLMEvaluator
    budget = LLMBudget()
    if getattr(args, "max_calls", None):
        budget.max_total_calls = args.max_calls
    client = get_client(mock=args.mock, budget=budget)
    cache = os.path.join(CACHE_DIR, "llm_eval_cache_mock.jsonl" if args.mock
                         else f"llm_eval_cache__{model_slug()}.jsonl")
    if not args.mock:
        print(f"LLM model: {os.getenv('TAMU_MODEL', '?')}   max tokens: {os.getenv('TAMU_MAX_TOKENS', '16384 (default)')}   "
              f"score cache: {os.path.basename(cache)}")
    return client, budget, cache


def preflight(client, args, n=8):
    """Before spending real budget: ask the LLM to score n fixed positions and make sure the replies parse.
    A broken setup (wrong model name, empty or chatty replies, token limit too low) is caught after n calls,
    not after thousands. Skip with --no-preflight."""
    if getattr(args, "no_preflight", False):
        return None
    from llm_eval import EVAL_SYSTEM, eval_user_prompt, parse_score
    ok, bad = 0, []
    c0, s0, o0 = client.calls, client.spent, client.out_tokens
    for fen in opening_positions(n):
        board = chess.Board(fen)
        try:
            text = client.complete(EVAL_SYSTEM, eval_user_prompt(board), max_tokens=32, temperature=0.0)
        except BudgetStop as e:
            raise SystemExit(f"[preflight] stopped: {e}")
        except Exception as e:
            bad.append(f"<error: {type(e).__name__}: {str(e)[:120]}>")
            continue
        if parse_score(text) is not None:
            ok += 1
        else:
            bad.append(text)
    made = max(1, client.calls - c0)
    cost_per_call, avg_out = (client.spent - s0) / made, (client.out_tokens - o0) / made
    print(f"[preflight] {ok}/{n} test replies parsed as a score; measured ${cost_per_call:.4f} per call, "
          f"{avg_out:.0f} output tokens per reply")
    if avg_out > 60:
        print("[preflight] WARNING: a bare {\"score\": x} is about 10-20 tokens. Replies this long mean the model is "
              "writing analysis first, so every call costs several times more (and, with a small TAMU_MAX_TOKENS, "
              "can be cut off before the score).")
    if ok < n - 1:      # at most one failure tolerated (the real run re-requests once anyway)
        print("[preflight] FAILED. Replies that could not be read as a score:")
        for t in bad[:4]:
            print(f"    {t!r}"[:200])
        raise SystemExit(
            "Stopping before any match is played, so no budget is wasted. Typical causes: empty replies "
            "(wrong TAMU_MODEL name, expired CF_COOKIE/TAMU_API_KEY), long explanations cut off by "
            "TAMU_MAX_TOKENS, or the model ignoring 'JSON only'. Fix .env or the prompt, then run again "
            "(--no-preflight skips this check).")
    return cost_per_call


def parse_beam(text):
    """'8,5' -> (8, 5); 'none' / '' -> None (no beam)."""
    if text is None or str(text).strip().lower() in ("", "none", "off", "0"):
        return None
    parts = tuple(int(x) for x in str(text).split(","))
    return parts


def make_llm_search_engine(client, budget, cache, depth, node_limit=None, name=None, beam=None,
                           blend=False, shared_cache=None):
    """Alpha-beta whose leaves are labelled by the LLM; blend=True: half PST + half LLM (alpha = 0.5)."""
    from llm_eval import LLMBlendEvaluator, LLMEvaluator
    per_move = budget.max_calls_per_move
    if beam:    # beam (8,5): exactly 8*5 = 40 leaves; keep a little room for one re-request per failed leaf
        per_move = max(per_move, beam[0] * beam[1] + 8)
    ev = LLMEvaluator(client, fallback=ClassicEval("hand"), name="llm", cache_path=cache,
                      max_calls_per_move=per_move, shared_cache=shared_cache)
    if blend:
        ev = LLMBlendEvaluator(ev, alpha=0.5, name="llm-pst")
    default = f"llm-pst-search-d{depth}" if blend else f"llm-search-d{depth}"
    return ChessEngine(name or default, ev, depth=depth, node_limit=node_limit,
                       eval_budget_per_move=per_move, beam=beam, iterative=not beam,
                       check_ext=not beam)    # with the beam: exactly <= 40 leaves per move, no check extensions


def _dump(name, obj):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    print(f"[saved] {path}")


# ------------------------------------------------------------------ commands
def cmd_tb_build(args):
    tb = make_tablebase()
    for part in tb.parts:
        vals = list(part.table.values())
        wins = sum(1 for r, _ in vals if r == 1)
        print(f"{part.path}: {len(vals)} positions, {wins} wins, max DTM {max(d for _, d in vals)} plies")


def cmd_heuristics(args):
    tb = make_tablebase()
    names = ["material", "pst", "hand", "noisy"]
    engines = {n: build_engine(n, depth=args.depth, node_limit=args.nodes, tb=tb, use_tb=True,
                               name=n) for n in names}
    # Ablation: same hand eval but no quiescence search (leaf labelling is raw)
    engines["hand-noqs"] = build_engine("hand", depth=args.depth, node_limit=args.nodes, tb=tb,
                                        use_tb=True, qsearch=False, name="hand-noqs")
    openings = opening_positions(args.games, seed=args.seed)
    results, table = [], {}
    tag = f"d{args.depth}" + (f"_n{args.nodes}" if args.nodes else "")
    for a, b in itertools.combinations(engines, 2):
        print(f"\n== {a} vs {b}")
        r = run_match(engines[a], engines[b], openings, max_plies=args.max_plies, tb=tb)
        print(r.summary())
        save_match(r, f"heur_{tag}")
        results.append(r.to_dict() | {"games": None})
        table.setdefault(a, 0.0)
        table.setdefault(b, 0.0)
        table[a] += r.score * r.n
        table[b] += (1 - r.score) * r.n
    print("\nTotal points (higher is better):")
    for n, p in sorted(table.items(), key=lambda kv: -kv[1]):
        print(f"  {n:<10} {p:6.1f}")
    _dump(f"heuristics_{tag}_summary.json", {"points": table, "matches": results})


def cmd_tb_check(args):
    tb = make_tablebase()
    cands = {n: make_evaluator(n) for n in ["material", "pst", "hand", "noisy"]}
    engines = {n: ChessEngine(n, cands[n], depth=args.depth, tablebase=None) for n in cands}
    if args.llm:
        client, budget, cache = _llm_stack(args)
        from llm_eval import LLMEvaluator
        ev = LLMEvaluator(client, name="llm", cache_path=cache, max_calls_per_move=budget.max_calls_per_move)
        cands["llm"] = ev
        engines["llm"] = ChessEngine("llm", ev, depth=min(args.depth, 2), tablebase=None,
                                     eval_budget_per_move=budget.max_calls_per_move)
    n_llm = args.n_llm if args.llm else args.n
    report = {}
    for name in cands:
        n_static = n_llm if name == "llm" else args.n
        row = {"static": tb_check.static_agreement(cands[name], tb, n_static, args.seed)}
        row["first_move"] = tb_check.first_move_quality(engines[name], tb, max(5, n_static // 5), args.seed)
        if name == "llm" and not args.llm_conversion:
            row["conversion"] = {}      # ~2000 calls per game: opt-in with --llm-conversion
        else:
            row["conversion"] = tb_check.conversion(engines[name], tb, max(3, n_static // 20), seed=args.seed)
        report[name] = row
        print(f"\n[{name}]")
        for k, v in row.items():
            print(f"  {k:<11}", {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                 for kk, vv in v.items() if kk != "points"})
    _dump("tb_check.json", report)


# The five LLM matches of the progress report (LLM-eval and LLM-direct each play three of them):
REPORT_PAIRS = ["search-anchor", "search-material", "search-direct", "direct-anchor", "direct-material"]
# Extra, not in the report: the 1-ply "greedy" LLM player
EXTRA_PAIRS = ["search-greedy", "greedy-anchor", "blend-anchor"]    # blend = half PST + half LLM inside search
PAIR_NAMES = REPORT_PAIRS + EXTRA_PAIRS


def select_pairs(text):
    if text in ("report", "all-report"):
        return list(REPORT_PAIRS)
    if text == "all":
        return list(PAIR_NAMES)
    wanted = [p.strip() for p in text.split(",") if p.strip()]
    for p in wanted:
        if p not in PAIR_NAMES:
            raise SystemExit(f"unknown pair {p!r}; choose from {PAIR_NAMES}, or 'report' / 'all'")
    return wanted
SUMMARY = "llm_vs_llm_summary.json"


def _estimate(args, budget):
    """Rough upper-bound API calls per pair (games can end early, the cache saves more)."""
    cpm = {"search": 0.8 * budget.max_calls_per_move, "blend": 0.8 * budget.max_calls_per_move, "direct": 1.1,
           "greedy": float(args.top_k), "anchor": 0.0, "material": 0.0}
    moves = args.max_plies / 2
    n_games = 2 * args.games
    return {p: int(n_games * moves * (cpm[p.split("-")[0]] + cpm[p.split("-")[1]])) for p in PAIR_NAMES}


def _finished_with_settings(matches, args):
    """Finished matches played with the CURRENT --games. A finished match is KEPT whichever LLM played it (its model,
    when recorded, is shown by `status` and `rank`); only a different number of openings makes it not reusable.
    Unfinished work (checkpoints) and LLM scores (cache) are per model, so they never mix."""
    out = {}
    for m in matches:
        if m.get("target_games", m.get("n_games")) == 2 * args.games and m.get("complete", True):
            out[(m["a"], m["b"])] = m
    return out


def cmd_llm_vs_llm(args):
    budget = LLMBudget()
    if getattr(args, "max_calls", None):
        budget.max_total_calls = args.max_calls
    wanted = select_pairs(args.pairs)
    est = _estimate(args, budget)
    print("Estimated API calls (upper bound, before cache savings):")
    for p in wanted:
        print(f"  {p:<16} ~{est[p]:>7,}")
    print(f"  {'TOTAL':<16} ~{sum(est[p] for p in wanted):>7,}   (this process's cap: {budget.max_total_calls:,})")
    if args.dry_run:
        return
    from llm_eval import LLMPlayer, LLMEvaluator
    client, budget, cache = _llm_stack(args)
    cpc = preflight(client, args)
    if cpc:
        projected = sum(est[p] for p in wanted) * cpc
        print(f"[preflight] projected cost of this command: at most ~${projected:,.2f} "
              f"(upper bound: before cache savings and early stops; today's budget is ${client.tracker.daily_usd:,.2f})")
        if args.max_projected_usd and projected > args.max_projected_usd:
            raise SystemExit(f"Projected cost ${projected:,.2f} is above --max-projected-usd {args.max_projected_usd}. "
                             f"Nothing was run. Use fewer --games, other --pairs, or raise the limit.")
    tb = make_tablebase()
    openings = opening_positions(args.games, seed=args.seed)
    beam = parse_beam(args.beam)
    print(f"Openings: first {args.games} of the fixed six-ply set ({2 * args.games} games per match); "
          f"search depth {args.depth}, beam {beam or 'off'}, max plies {args.max_plies}")
    search = make_llm_search_engine(client, budget, cache, args.depth, args.nodes, beam=beam)
    direct = LLMPlayer(client, "direct")
    greedy = LLMPlayer(client, "greedy1", evaluator=LLMEvaluator(client, name="llm-g", cache_path=cache),
                       top_k=args.top_k)
    anchor = build_engine(args.anchor, depth=args.anchor_depth, tb=tb, use_tb=True, beam=beam,
                          name=f"{args.anchor}-d{args.anchor_depth}")
    material = build_engine("material", depth=args.anchor_depth, tb=tb, use_tb=True, beam=beam,
                            name=f"material-d{args.anchor_depth}")
    blend = make_llm_search_engine(client, budget, cache, args.depth, args.nodes, beam=beam, blend=True,
                                   shared_cache=search.evaluator.cache)    # same cache: blend re-uses LLM scores
    roles = {"search": search, "direct": direct, "greedy": greedy, "anchor": anchor, "material": material,
             "blend": blend}
    path = os.path.join(RESULTS_DIR, SUMMARY)
    old = {"matches": [], "usage": {}}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
    done = set(_finished_with_settings(old["matches"], args))
    new, invalid, last_calls = [], [], client.calls
    for pair in wanted:
        a, b = (roles[x] for x in pair.split("-"))
        if (a.name, b.name) in done and not args.redo:
            kept = next(m for m in old["matches"] if (m["a"], m["b"]) == (a.name, b.name))
            print(f"\n== {a.name} vs {b.name}: KEPT, already finished ({kept['n_games']} games, model: "
                  f"{kept.get('model') or 'not recorded'}); skipping (use --redo to replay)")
            continue
        if client.calls >= budget.max_total_calls:
            print(f"\n[budget] cap of {budget.max_total_calls} calls reached; stopping before {pair}. "
                  f"Re-run the same command later to continue (finished pairs are skipped).")
            break
        print(f"\n== {a.name} vs {b.name}")
        ckpt = os.path.join(RESULTS_DIR, "checkpoints",
                            f"{a.name}__{b.name}__g{args.games}_p{args.max_plies}_s{args.seed}__{model_slug(args)}.json")
        if args.redo and os.path.exists(ckpt):
            os.remove(ckpt)
        r = run_match(a, b, openings, max_plies=args.max_plies, tb=tb, checkpoint=ckpt,
                      abort_fallback=None if args.keep_invalid else 2 * FALLBACK_LIMIT)
        print(r.summary())
        used = client.calls - last_calls
        if r.invalid_stop:
            print(f"   [INVALID, stopped early] the fallback rate is far above {FALLBACK_LIMIT:.0%} "
                  f"({a.name}: {fallback_rate(r.a_stats):.1%}, {b.name}: {fallback_rate(r.b_stats):.1%}) after "
                  f"{r.n} games, so the rest of this match was NOT played (saves budget). Look at the replies in "
                  f".cache/llm_calls.jsonl, fix the prompt/settings, then run the same command again.")
            save_match(r, "invalid")
            if os.path.exists(ckpt):
                os.remove(ckpt)
            invalid.append(f"{a.name} vs {b.name}")
            continue
        last_calls = client.calls
        print(f"   API calls this match: {used}   (this process {client.calls}/{budget.max_total_calls}, "
              f"${client.spent_today:.2f} spent today)")
        if r.interrupted:
            print(f"   [stopped] budget reached after {r.n}/{r.target_games} games. Progress is saved: "
                  f"run the same command again later (or with a higher --max-calls) to continue this match.")
            break
        fa, fb = fallback_rate(r.a_stats), fallback_rate(r.b_stats)
        if max(fa, fb) > FALLBACK_LIMIT and not args.keep_invalid:
            # progress report: "a run with more than 5% fallback positions is discarded and re-run after fixing the prompt"
            print(f"   [INVALID] fallback rate {max(fa, fb):.1%} > {FALLBACK_LIMIT:.0%} "
                  f"({a.name}: {fa:.1%}, {b.name}: {fb:.1%}). This result is DISCARDED (kept in results/invalid_*.json "
                  f"for inspection). Look at .cache/llm_calls.jsonl, fix the prompt/settings, then run the same command again.")
            save_match(r, "invalid")
            if os.path.exists(ckpt):
                os.remove(ckpt)
            invalid.append(f"{a.name} vs {b.name}")
            continue
        save_match(r, "llm")
        d = r.to_dict()
        d["games"], d["api_calls"], d["model"] = None, used, model_slug(args)
        new.append(d)
    if new:   # merge with earlier invocations so figures see every finished match
        replaced = {(m["a"], m["b"]) for m in new}
        merged = [m for m in old["matches"] if (m["a"], m["b"]) not in replaced] + new
        usage = client.usage()
        prev = old.get("usage", {})
        usage["calls"] += prev.get("calls", 0)
        _dump(SUMMARY, {"matches": merged, "usage": usage})
    if invalid:
        print(f"\n[INVALID RUNS] discarded because of more than {FALLBACK_LIMIT:.0%} fallbacks: {', '.join(invalid)}")
    print("\nLLM usage this process:", client.usage())


def cmd_classical(args):
    """Non-LLM matches of the report: H1 (hand-crafted) vs material-only (and optionally vs PST-only),
    the same search for both. --games 50 = the report's 50 openings (100 games per match)."""
    tb = make_tablebase()
    beam = parse_beam(args.beam)
    openings = opening_positions(args.games, seed=args.seed)
    print(f"{args.games} fixed six-ply openings x 2 colours = {2 * args.games} games per match; depth {args.depth}, "
          f"beam {beam or 'off'}, max plies {args.max_plies}")
    for other in [x.strip() for x in args.vs.split(",") if x.strip()]:
        if other not in ("material", "pst"):
            raise SystemExit("--vs takes material and/or pst")
        print(f"\n== hand (H1) vs {other}")
        h1 = build_engine("hand", depth=args.depth, tb=tb, use_tb=True, beam=beam, name="hand")
        opp = build_engine(other, depth=args.depth, tb=tb, use_tb=True, beam=beam, name=other)
        r = run_match(h1, opp, openings, max_plies=args.max_plies, tb=tb)
        print(r.summary())
        tag = f"h1-vs-{other}_d{args.depth}"
        save_match(r, f"heur_{tag}")
        _dump(f"heuristics_{tag}_summary.json",
              {"points": {"hand": r.score * r.n, other: (1 - r.score) * r.n},
               "matches": [r.to_dict() | {"games": None}]})


def cmd_ground_truth(args):
    """Build (once) and save the two fixed position sets; free, no API calls."""
    tb = make_tablebase()
    gt = ground_truth.build_ground_truth(tb, n=args.n_positions, rebuild=args.rebuild)
    ab = ground_truth.build_ablation_set(n=args.n_ablation, rebuild=args.rebuild)
    print("[ablation set] computing reference labels (depth-3 search, ~1 minute)...")
    ground_truth.label_ablation_set(ab, ref_depth=3)
    print(f"Sets are in {ground_truth.DATA_DIR}: keep these files so every run uses the same positions.")


def cmd_e1(args):
    """E1: each heuristic's static score vs the exact tablebase value (2000 positions; the LLM on the first n-llm)."""
    tb = make_tablebase()
    gt = ground_truth.build_ground_truth(tb, n=args.n_positions)
    evs = {n: make_evaluator(n) for n in ["material", "pst", "hand", "noisy"]}
    llm_names = ()
    client = None
    if args.llm:
        from llm_eval import LLMBlendEvaluator, LLMEvaluator
        client, budget, cache = _llm_stack(args)
        preflight(client, args)
        llm = LLMEvaluator(client, name="llm", cache_path=cache)
        evs["llm"] = llm
        evs["llm-pst"] = LLMBlendEvaluator(llm, alpha=0.5)       # shares the LLM's scores: no extra calls
        llm_names = ("llm", "llm-pst")
        print(f"LLM on the first {args.n_llm} positions (about {args.n_llm} calls, fewer if cached)")
    else:
        print("LLM not included (add --llm to score the first --n-llm positions with the LLM)")
    try:
        ground_truth.run_e1(gt, evs, n_llm=args.n_llm, seed=args.seed,
                            save_path=os.path.join(RESULTS_DIR, "e1.json"), llm_names=llm_names,
                            progress=lambda nm, i, t: print(f"   {nm}: {i}/{t}", flush=True) if nm.startswith("llm") else None)
    except BudgetStop as e:
        print(f"\n[stopped] {e}\nScores already obtained are cached: run the same command again to continue.")
        return
    if client is not None:
        print("LLM usage:", client.usage())


def cmd_ablation(args):
    ab = ground_truth.build_ablation_set(n=args.n_ablation)
    ab = ground_truth.label_ablation_set(ab, ref_depth=3)
    ground_truth.run_ablation(ab, save_path=os.path.join(RESULTS_DIR, "ablation.json"), seed=args.seed)


def cmd_rank(args):
    ranking.build_ranking(RESULTS_DIR)


def cmd_status(args):
    """Which LLM matches are finished, partly done (resumable) or not started, and today's spend."""
    from llm_budget import SpendTracker
    names = {"search": f"llm-search-d{args.depth}", "direct": "llm-player-direct", "greedy": "llm-player-greedy1",
             "anchor": f"{args.anchor}-d{args.anchor_depth}", "material": f"material-d{args.anchor_depth}",
             "blend": f"llm-pst-search-d{args.depth}"}
    wanted = select_pairs(args.pairs)
    path = os.path.join(RESULTS_DIR, SUMMARY)
    saved = []
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)["matches"]
    finished = _finished_with_settings(saved, args)
    other = {(m["a"], m["b"]): m for m in saved if (m["a"], m["b"]) not in finished}
    target = 2 * args.games
    todo = 0
    print(f"Results folder: {RESULTS_DIR}   (settings: --games {args.games} --depth {args.depth} "
          f"--max-plies {args.max_plies} --seed {args.seed})\n")
    for pair in wanted:
        a, b = (names[x] for x in pair.split("-"))
        ckpt = os.path.join(RESULTS_DIR, "checkpoints",
                            f"{a}__{b}__g{args.games}_p{args.max_plies}_s{args.seed}__{model_slug(args)}.json")
        if (a, b) in finished:
            m = finished[(a, b)]
            fbr = max(m.get("fallback_rate_a") or 0, m.get("fallback_rate_b") or 0)
            flag = f"  <-- fallbacks above {FALLBACK_LIMIT:.0%}: INVALID, replay with --redo" if fbr > FALLBACK_LIMIT else ""
            state = (f"DONE         {m['n_games']}/{m['target_games']} games, Elo {m['elo']:+.0f}, "
                     f"fallbacks {fbr:.1%}, model: {m.get('model') or 'not recorded'}{flag}")
        elif os.path.exists(ckpt):
            with open(ckpt) as f:
                k = len(json.load(f).get("games", []))
            state, todo = f"PARTIAL      {k}/{target} games saved: rerun to continue", todo + 1
        elif (a, b) in other:
            m = other[(a, b)]
            state, todo = (f"OLD RESULT   saved with {m.get('target_games', m['n_games'])} games and model "
                           f"'{m.get('model', 'unknown/older')}', not {target} games with '{model_slug(args)}': "
                           f"run it again to replay"), todo + 1
        else:
            state, todo = "NOT STARTED", todo + 1
        print(f"  {pair:<16} {state}")
    tr = SpendTracker(os.path.join(CACHE_DIR, "spend_mock.json") if args.mock else None)
    print(f"\nSpent today: ${tr.spent_today:.2f} of ${tr.daily_usd:.2f}  ({tr.calls_today} calls)")
    models = {(finished[k].get("model") or "not recorded") for k in finished}
    if len(models | {model_slug(args)}) > 1 and models:
        print(f"\nNOTE: finished matches come from different models ({', '.join(sorted(models))}); you will "
              f"run new ones with '{model_slug(args)}'. Say so in the report, or replay with --redo for one model.")
    print("\nAll selected matches are finished." if not todo else
          f"\n{todo} match(es) still to do: run the same llm-vs-llm command again.")


def cmd_figures(args):
    import figures
    figures.make_all(RESULTS_DIR)


def _auto_figures(args):
    if getattr(args, "no_figures", False):
        return
    try:
        import figures
        figures.make_all(RESULTS_DIR)
    except Exception as e:   # plotting must never lose experiment results
        print(f"[figures] skipped: {e}")


def cmd_full_engine(args):
    """Everything on at once: book + tablebase + alpha-beta (hand eval) vs a no-extras copy."""
    tb = make_tablebase()
    full = build_engine("hand", depth=args.depth, use_book=True, use_tb=True, tb=tb, name="hand+book+tb")
    bare = build_engine("hand", depth=args.depth, use_book=False, use_tb=False, name="hand-bare")
    r = run_match(full, bare, opening_positions(args.games, args.seed, 0, 0) if False else [chess.STARTING_FEN] * args.games,
                  max_plies=args.max_plies, tb=tb)
    print(r.summary())
    save_match(r, "full")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--games", type=int, default=8, help="openings (x2 colours)")
        p.add_argument("--depth", type=int, default=3)
        p.add_argument("--nodes", type=int, default=None, help="node limit per move")
        p.add_argument("--max-plies", type=int, default=160)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--mock", action="store_true", help="fake LLM, no API calls")
        p.add_argument("--no-figures", action="store_true", help="skip figure generation afterwards")
        p.add_argument("--max-calls", type=int, default=None,
                       help="cap on API calls for this run (overrides LLM_MAX_TOTAL_CALLS in .env)")
    sub.add_parser("tb-build")
    common(sub.add_parser("heuristics"))
    p = sub.add_parser("tb-check")
    common(p)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--n-llm", type=int, default=20)
    p.add_argument("--llm", action="store_true")
    p.add_argument("--llm-conversion", action="store_true",
                   help="also run the (expensive, ~2000 calls/game) mate-conversion test for the LLM")
    p = sub.add_parser("llm-vs-llm")
    common(p)
    p.add_argument("--top-k", type=int, default=8, help="greedy1: candidate moves scored per turn")
    p.add_argument("--anchor", default="hand")
    p.add_argument("--anchor-depth", type=int, default=2)
    p.add_argument("--pairs", default="report",
                   help="'report' (the 5 matches of the progress report, default), 'all' (+ greedy extras), "
                        "or a comma list of: " + ",".join(PAIR_NAMES))
    p.add_argument("--beam", default="8,5", help="keep best N root moves and M replies (report: 8,5); 'none' = off")
    p.add_argument("--dry-run", action="store_true", help="print estimated API calls and exit (no calls made)")
    p.add_argument("--no-preflight", action="store_true", help="skip the 8-call check that replies can be parsed")
    p.add_argument("--max-projected-usd", type=float, default=None,
                   help="refuse to start if the projected cost of this command exceeds this many dollars")
    p.add_argument("--keep-invalid", action="store_true",
                   help="keep matches whose fallback rate exceeds 5%% (NOT recommended: the report discards them)")
    p.add_argument("--redo", action="store_true", help="replay pairs already saved in the summary")
    p = sub.add_parser("classical", help="report's non-LLM match: H1 vs material-only (use --games 50)")
    common(p)
    p.add_argument("--beam", default="8,5", help="keep best N root moves and M replies, e.g. 8,5; 'none' = off")
    p.add_argument("--vs", default="material", help="opponent(s) of H1: material (report) or material,pst")
    p = sub.add_parser("ground-truth", help="build + save the 2000-position tablebase set and the 200-position post-book set")
    p.add_argument("--n-positions", type=int, default=2000)
    p.add_argument("--n-ablation", type=int, default=200)
    p.add_argument("--rebuild", action="store_true", help="regenerate the sets (e.g. after setting SYZYGY_PATH)")
    for name, hlp in (("e1", "heuristics vs exact tablebase values (E1 ranking)"),
                      ("ablation", "H1 terms removed, scored on the 200 post-book positions"),
                      ("rank", "Elo-vs-H1 ranking with ties, E1 ranking, Kendall tau (no API calls)")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--mock", action="store_true")
        p.add_argument("--no-figures", action="store_true")
        p.add_argument("--n-positions", type=int, default=2000)
        p.add_argument("--n-ablation", type=int, default=200)
        p.add_argument("--n-llm", type=int, default=200, help="e1: positions scored by the LLM (first N of the set)")
        p.add_argument("--llm", action="store_true", help="e1: include LLM-eval and LLM+PST (uses the API)")
        p.add_argument("--max-calls", type=int, default=None)
    common(sub.add_parser("full-engine"))
    p = sub.add_parser("status", help="show which LLM matches are done / partial / not started")
    common(p)
    p.add_argument("--anchor", default="hand")
    p.add_argument("--anchor-depth", type=int, default=2)
    p.add_argument("--pairs", default="report")
    sub.add_parser("figures", help="(re)draw all figures from results/ (add --mock for results_mock/)") \
        .add_argument("--mock", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    {"tb-build": cmd_tb_build, "heuristics": cmd_heuristics, "tb-check": cmd_tb_check,
     "llm-vs-llm": cmd_llm_vs_llm, "full-engine": cmd_full_engine, "classical": cmd_classical,
     "ground-truth": cmd_ground_truth, "e1": cmd_e1, "ablation": cmd_ablation, "rank": cmd_rank,
     "figures": cmd_figures, "status": cmd_status}[args.cmd](args)
    if args.cmd in ("heuristics", "tb-check", "llm-vs-llm", "classical", "e1", "ablation", "rank") and not getattr(args, "dry_run", False):
        _auto_figures(args)
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()