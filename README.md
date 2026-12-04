# Node-labelling heuristics for chess alpha-beta search: classical evaluators vs an LLM

A pure-Python chess engine (negamax alpha-beta + Syzygy endgame tablebases) used to study **which way of labelling
the leaf nodes of a depth-limited search works best**, and whether a large language model (Claude Haiku 4.5, via the
TAMU gateway) is worth more **as the evaluator inside the search** or **as a direct move-chooser**. The engine is the
same for every condition; only the leaf estimator differs by design (see *Known differences between conditions*).

> **Reported results correspond to:** repository tag / commit `[FILL IN: e.g. v1.0-report / abc1234]`
> (create it with `git tag v1.0-report && git push --tags`).
> Instructor access: `[FILL IN: public repository, or invited GitHub username]`.

## Contents
1. [Headline results](#1-headline-results)
2. [Setup and installation](#2-setup-and-installation)
3. [Repository layout](#3-repository-layout)
4. [Reproducing the reported tables and figures](#4-reproducing-the-reported-tables-and-figures)
5. [Study design: games, datasets, instances](#5-study-design-games-datasets-instances)
6. [Algorithms and implementation](#6-algorithms-and-implementation)
7. [LLM setup: model, sampling, prompts, context, invalid outputs](#7-llm-setup)
8. [Baselines](#8-baselines)
9. [Metrics, statistics and uncertainty](#9-metrics-statistics-and-uncertainty)
10. [Seeds, trial counts and stopping criteria](#10-seeds-trial-counts-and-stopping-criteria)
11. [Compute, API usage and budget](#11-compute-api-usage-and-budget)
12. [Reproducibility: what can and cannot be rerun](#12-reproducibility-what-can-and-cannot-be-rerun)
13. [Known differences between conditions and deviations from the plan](#13-known-differences-between-conditions-and-deviations-from-the-plan)
14. [Supplementary materials](#14-supplementary-materials)
15. [Software versions, third-party data, AI assistance](#15-software-versions-third-party-data-ai-assistance)

---

## 1. Headline results

All Elo values use the colour-swapped match protocol of Section 9. Intervals are 95% bootstrap intervals over
openings; a bound of ±1200 is the censoring sentinel, not a measurement.

| Question | Result (measured) |
|---|---|
| Classical heuristics, depth 3, 160-ply limit, 10 openings (20 games per pairing) | Points out of 80: H1 71, PST 65, noisy 27.5, material 25.5, H1-without-quiescence 11. H1 and PST are tied (H1 vs PST 8-8-4, Elo +70, [-35, +191]); both clearly beat material-only. |
| H1 vs material, depth 2, beam 8/5, 60-ply limit, 50 openings (100 games) | 9-80-11, Elo -7, [-35, +21]. All 80 draws are the 60-ply limit. |
| LLM as evaluator vs H1 / material (8 openings, 16 games each) | 0-1-15 both, Elo -597, [-1200, -394] |
| LLM as direct player vs H1 / material (15 openings, 30 games each) | 0-2-28 (Elo -585) / 0-1-29 (Elo -708) |
| LLM-eval vs LLM-direct head to head (8 openings, 16 games) | 13-3-0, Elo +394, [+221, +1200] |
| Tablebase test (E1), 200 common positions, Spearman with exact value | noisy 0.715, material 0.736, PST 0.747, H1 0.756, LLM 0.695, LLM+PST 0.760; all 95% intervals overlap |
| Agreement of play ranking and E1 ranking | Kendall tau-b undefined (E1 ranking is all ties); +0.33 on point estimates over 3 heuristics |

Main limitation: the LLM engine searches with no quiescence, no iterative deepening and no check extensions
(about 23 nodes per move against about 130-200 for the classical engines), so its losses to the classical engines
cannot be attributed to the evaluator alone. Samples are small (8-15 openings per LLM match, one model).

---

## 2. Setup and installation

Developed and run on Windows with Anaconda (commands below use PowerShell paths; on Linux/macOS use `/`).
Python **3.9 or newer** is required (the code uses `str.removeprefix` and the `dict | dict` merge operator).

```powershell
git clone [FILL IN: repository URL]
cd [FILL IN: repository folder]\src
python -m venv .venv ; .\.venv\Scripts\activate      # or use a conda environment
pip install -r requirements.txt                      # chess, openai, matplotlib, numpy
copy .env.example .env                               # then edit .env (see below)
```

**Settings live in `.env`** (next to the `.py` files; never commit it). Values used for the reported LLM runs:

```ini
TAMU_BASE_URL=https://chat.tamu.ai/api
TAMU_API_KEY=<your key>
CF_COOKIE=<fresh CF_Authorization cookie>            # expires periodically; refresh when calls fail
TAMU_MODEL=protected.claude-haiku-4.5                # identifier recorded in the result files
TAMU_MAX_TOKENS=256
LLM_DAILY_BUDGET_USD=20.0
LLM_PRICE_IN_PER_M=1.0
LLM_PRICE_OUT_PER_M=5.0
LLM_MIN_DELAY_SECONDS=1.0
LLM_CALLS_PER_MINUTE=30
LLM_MAX_TOTAL_CALLS=1000000                          # effectively uncapped per process
FALLBACK_LIMIT=0.05
SYZYGY_PATH=<folder with the 3-4-5 piece Syzygy files>   # see Section 5.3
```

**Syzygy tables.** Download the 3-4-5 piece files (`.rtbw` WDL, and optionally `.rtbz` DTZ) with the helper
(standard library only; resumable; skips files already complete):

```powershell
python download_syzygy.py https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/ `
                          https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/ --out C:\chess\syzygy
```
`[FILL IN: the exact folder URLs you used, and whether DTZ files were downloaded; see Section 5.3.]`

**Check the connection** (one API call): `python tamu_client.py`.
**Offline test of the whole pipeline** (no API, no cost): add `--mock` to any command; mock output goes to `results_mock/`.

---

## 3. Repository layout

| file | role |
|---|---|
| `experiments.py` | command-line driver for every experiment (`classical`, `heuristics`, `llm-vs-llm`, `ground-truth`, `e1`, `ablation`, `rank`, `figures`, `status`, ...) |
| `search.py` | negamax alpha-beta, iterative deepening, transposition table, quiescence, check extension, move ordering, beam |
| `evaluation.py` | classical evaluators: `material`, `pst`, `hand` (H1), H1 ablations, `noisy` |
| `llm_eval.py` | prompts; `LLMEvaluator` (LLM inside search), `LLMBlendEvaluator` (half PST, half LLM), `LLMPlayer` (direct / greedy1) |
| `llm_client.py` | rate-limited client: 1 s delay, per-minute limit, retries, spend tracking, empty-reply and failure handling, mock client |
| `tamu_client.py` | TAMU gateway client (OpenAI-compatible API, streaming) |
| `llm_budget.py` | daily dollar budget (`.cache/spend.json`), token-based cost accounting |
| `tablebase.py` | Syzygy probing (via python-chess) plus built-in KQvK/KRvK solver |
| `match.py` | game loop, adjudication, colour-swapped matches, checkpoints, Elo, bootstrap |
| `book.py` | the fixed six-ply opening set (`python book.py` writes `data/openings_6ply.json`) |
| `engine.py` | `ChessEngine` = (optional book) + tablebase-aware search with a pluggable evaluator |
| `ground_truth.py` | tablebase ground-truth set, ablation set, E1 and ablation scoring |
| `ranking.py` | play ranking, E1 ranking, ties, Kendall tau-b |
| `tb_check.py` | optional extra tablebase tests (`tb-check` command; not used for the reported tables) |
| `figures.py` | all figures from the saved JSON |
| `download_syzygy.py` | Syzygy downloader |
| `data/` | `openings_6ply.json`, `ground_truth_2000.json`, `ablation_200.json` (generated, fixed by seeds) |
| `results/` | JSON summaries, PGN game records, `figures/` |
| `.cache/` | LLM score cache `llm_eval_cache__<model>.jsonl`, call log `llm_calls.jsonl`, `spend.json` |

---

## 4. Reproducing the reported tables and figures

Run from the `src` folder. Steps marked **free** make no API calls. Timing for LLM steps: about 2.5-2.7 s per call
(1.45-1.7 s latency plus the 1 s delay), no concurrency.

| # | Command | Produces | Cost |
|---|---|---|---|
| 1 | `python experiments.py tb-build` | built-in KQvK/KRvK tables in `.cache/` | free |
| 2 | `python experiments.py ground-truth --rebuild` | `data/ground_truth_2000.json`, `data/ablation_200.json` (needs `SYZYGY_PATH`) | free |
| 3 | `python experiments.py heuristics --games 10 --depth 3` | `results/heuristics_d3_summary.json` (depth-3 round-robin, Table 2) | free |
| 4 | `python experiments.py classical --games 50 --depth 2 --max-plies 60` | `results/heuristics_h1-vs-material_d2_summary.json` (Table 3) | free |
| 5 | `python experiments.py llm-vs-llm --games 15 --depth 2 --max-plies 60 --pairs direct-anchor,direct-material` | LLM-direct vs H1 and vs material (30 games each) | ~900 calls |
| 6 | `python experiments.py llm-vs-llm --games 8 --depth 2 --max-plies 60 --pairs search-anchor` | LLM-eval vs H1 (16 games) | ~1,600-2,400 calls |
| 7 | `python experiments.py llm-vs-llm --games 8 --depth 2 --max-plies 60 --pairs search-material` | LLM-eval vs material (16 games) | ~3,000 calls |
| 8 | `python experiments.py llm-vs-llm --games 8 --depth 2 --max-plies 60 --pairs search-direct` | LLM-eval vs LLM-direct (16 games) | ~3,500 calls |
| 9 | `python experiments.py llm-vs-llm --games 5 --depth 2 --max-plies 60 --pairs greedy-anchor` | supplementary greedy-1 vs H1 (10 games) | ~540 calls |
| 10 | `python experiments.py e1 --llm --n-llm 200` | `results/e1.json` (tablebase test, Table 5) | ~210 calls |
| 11 | `python experiments.py ablation` | `results/ablation.json` (Table 6) | free |
| 12 | `python experiments.py rank` (or `python ranking.py`) | `results/ranking.json` | free |
| 13 | `python experiments.py figures` | all PNGs in `results/figures/` | free |

Notes:
* Steps 5-9 write to `results/llm_vs_llm_summary.json`, which Table 4 reads. Each match checkpoints after every game
  and **resumes if you rerun the same command** (flags must be identical). A finished match is skipped
  ("KEPT, already finished"); `--redo` replays it. Run `python experiments.py status --games 8 --depth 2 --max-plies 60`
  (same flags) to see what is done, partial or not started.
* Before a long LLM run, add `--dry-run` to print the estimated calls without making any, and use
  `--max-projected-usd 10` to refuse a run whose projected cost is above $10. Every LLM run starts with an 8-call
  preflight that checks the replies parse and measures cost per call.
* Steps 5 and 9 were run in an earlier session than steps 6-8 (see Section 13).

**Mapping to the report:**

| Report item | Source file |
|---|---|
| Table 2 (depth-3 round-robin) | `results/heuristics_d3_summary.json` |
| Table 3 (H1 vs material, depth 2) | `results/heuristics_h1-vs-material_d2_summary.json` |
| Table 4 (LLM matches) | `results/llm_vs_llm_summary.json` |
| Table 5 (tablebase test) | `results/e1.json` |
| Table 6 (H1 ablation) | `results/ablation.json` |
| Rankings and Kendall tau | `results/ranking.json` |
| Figures 1-2 | `results/figures/heuristics_d3.png`, `elo_heuristics_d3.png` |
| Figures 3-6 | `results/figures/elo_llm.png`, `wdl_llm.png`, `llm_cost_strength.png`, `llm_reliability.png` |
| Figure 7 | `results/figures/ranking.png` |
| Figure 8 | `results/figures/ablation.png` |
| How games ended | `results/figures/games_llm.png`, `games_heur.png` |

---

## 5. Study design: games, datasets, instances

### 5.1 Games and openings
* **Game:** standard chess, played by two engines. No opening book is used in matches; instead each game starts from a
  fixed **six-ply opening position** (`book.py`): the distinct six-ply positions reached by the built-in mainline
  lines (then an extra list), in list order, until 50 distinct positions exist. The set is fixed and identical on every
  run and machine (`data/openings_6ply.json`). A match with *k* openings uses the first *k* of them.
* **Colour swap:** every opening is played twice, once with each colour, so *k* openings give 2*k* games.
* **Openings per experiment:** 10 (depth-3 round-robin), 50 (H1 vs material), 8 (LLM-eval matches), 15
  (LLM-direct matches), 5 (greedy-1).

### 5.2 Game termination and adjudication (`match.py`, `config.py`)
A game ends at the first of: checkmate, stalemate or a drawing rule (`board.outcome(claim_draw=True)`, which includes
threefold repetition and fifty-move claims and insufficient material); an exact **tablebase result** when the piece
count is within the table (<=5 pieces with Syzygy, 3 pieces with the built-in tables only); **material
adjudication** when one side leads by at least 1000 cp (piece values P 100, N 320, B 330, R 500, Q 900) for 10
consecutive plies; or the **ply limit** (60 for the report's depth-2 matches; the depth-3 round-robin used the default
160), scored as a draw. An illegal move forfeits (never occurred).

### 5.3 Datasets
* **Tablebase ground-truth set** (`data/ground_truth_2000.json`, seed 11): 2,000 distinct non-terminal positions.
  Pieces: 3, 4 or 5 in total (sampled with weights 1:2:3); two kings at least 2 squares apart, other pieces drawn
  uniformly from {Q, R, B, N, P} and colour (pawns not on the first or last rank), random side to move; positions
  must satisfy `board.is_valid()`; duplicates removed; each position is probed in the Syzygy tables. The label is
  the side-to-move value `wdl * (1000 - dtm)`. **With Syzygy, `dtm` is the absolute DTZ value** (0 if no DTZ files
  are present), and cursed/blessed results are treated as draws (value 0). In the reported set 1,488 positions are
  decisive and 512 are draws. `[FILL IN: WDL files only, or WDL + DTZ.]` The set is rebuilt whenever the tablebase
  source changes (`ground-truth --rebuild`). Without `SYZYGY_PATH` the code falls back to KQvK/KRvK positions only.
* **Ablation set** (`data/ablation_200.json`, seed 7): 200 distinct middlegame positions with at least 8 pieces, taken
  at plies 17, 22, 29 and 36 of self-play games from the 50 fixed openings (H1 at depth 1, one of the three best
  moves chosen at random). Reference label: the score of a **depth-3 search with quiescence using full H1**. This is a
  proxy that shares H1's evaluation and therefore favours H1.
* **No training/test split.** Nothing in the study is trained or tuned. H1's weights and the piece-square tables are
  hand-set and were not fitted to any of these sets, so all positions are evaluation-only. (The ablation positions
  derive from the same 50 openings as the matches.)

---

## 6. Algorithms and implementation

### 6.1 Search (`search.py`, `engine.py`)
Negamax alpha-beta with a transposition table, MVV-LVA / killer / history move ordering, exact mate and stalemate
scores, and tablebase probing at interior nodes. No time limit and no node limit are used in the reported runs
(depth-limited only). Options and where they differ between engines:

| setting | classical engines | LLM-eval engine |
|---|---|---|
| depth | 2 (report matches), 3 (round-robin) | 2 |
| root beam | 8 root moves, 5 replies (depth-2 matches); none in the round-robin | 8 / 5 |
| quiescence search (max depth 6) | on | **off** (each node costs an API call) |
| iterative deepening | on | **off** |
| check extension | on | **off** |
| uncached LLM calls per move | n/a | at most 48 (= 8 x 5 + 8) |

**Beam:** moves at ply 0 (root) and ply 1 (replies) are ranked by a cheap piece-square evaluation of the resulting
position (checkmates first), and only the best 8 and 5 are searched, so a depth-2 search has at most 40 leaves.
The beam is a heuristic cut: alpha-beta is exact on the tree it searches, but the beam can discard the best move.

### 6.2 Evaluators (`evaluation.py`; centipawns, side-to-move view)
* `material`: piece values only.
* `pst`: material plus piece-square tables that depend on the game phase (opening / middlegame / endgame); tables
  follow the Simplified Evaluation Function layout (see the report's reference list; `[CONFIRM attribution]`).
* `hand` (**H1**): `pst` + mobility (and bishop pair) + king safety (pawn shield) + pawn structure (and rook files).
* `hand-nomob`, `hand-noksafe`, `hand-nostruct`: H1 with one component removed (ablation).
* `noisy`: material plus deterministic Gaussian noise (sigma = 150 cp) keyed on the position, so the search is
  self-consistent. A deliberately poor estimator used as a control.
* `hand-noqs`: H1 with quiescence search switched off (a search ablation, round-robin only).
* LLM evaluators: Section 7.

### 6.3 Tablebases (`tablebase.py`)
Syzygy WDL (and DTZ if present) probed with python-chess (`chess.syzygy`); up to 5 pieces
(`SYZYGY_MAX_PIECES`, default 5). Cursed wins and blessed losses count as draws. Without `SYZYGY_PATH` a built-in
retrograde solver provides KQvK and KRvK only.

---

## 7. LLM setup

### 7.1 Model and access
* **Model:** Claude Haiku 4.5, identifier recorded in the results as `protected.claude-haiku-4.5`, accessed through
  the TAMU gateway (`https://chat.tamu.ai/api`, an OpenAI-compatible endpoint) with an API key and a Cloudflare
  `CF_Authorization` cookie. The gateway is internal to the university, so reproducing the LLM runs requires access
  to it or a replacement client (`LLMClient` interface in `llm_client.py`; implement `complete(system, user, ...)`).
* **Dates of the reported runs:** `[FILL IN: first and last date of the LLM runs]`. The match result files are
  `results/llm_vs_llm_summary.json` and `.cache/llm_calls.jsonl` (timestamped log).
* **Earlier runs not reported:** the project first used Claude Sonnet 4.5 (printed inline reasoning text, 6-9 s per
  call, exhausted the $20 daily budget) and early Haiku runs with invalid output; these are excluded (Section 13).

### 7.2 Sampling and request settings
* **Temperature:** the gateway fixes temperature at 1.0 (`TAMU_TEMPERATURE` default 1.0); the temperature requested by
  the code is ignored unless `TAMU_HONOR_TEMPERATURE=1`, which was not set. Replies are therefore **not deterministic**.
* **Output limit:** `TAMU_MAX_TOKENS=256` (the per-call `max_tokens` hints in the code are not forwarded). Streaming
  is used; token usage comes from the gateway's usage field.
* **Context and history:** every call is **stateless**: one system message plus one user message. No conversation
  history, no few-shot examples, no tools, and no move history is given. The model sees only the current position.

### 7.3 Prompts (verbatim from `llm_eval.py`)

*Evaluator system prompt* (`EVAL_SYSTEM`):
```
MODE:EVAL
You are the static evaluation function of a chess engine. Given a position, estimate how much better one side is, in PAWNS from WHITE's perspective: positive = White is better, negative = Black is better, 0 = equal, 1.0 = one pawn of advantage. Use values between -10 and +10 (+10 / -10 = completely winning for White / Black). Consider material, king safety, piece activity, pawn structure and immediate tactics. Reply with ONLY a JSON object like {"score": 0.35} and nothing else.
```
*Evaluator user message:*
```
FEN: <fen>
Side to move: <White|Black>
Board:
<ASCII board from python-chess>
Reply with ONLY the JSON object {"score": <pawns>}. Do NOT write any analysis, explanation, headings or lists.
```
On the single re-request after an unusable reply, this line is appended: `Your previous reply was not a bare JSON object. Reply now with exactly one line: {"score": <number>} and nothing else.`

*Direct-player system prompt* (`MOVE_SYSTEM`):
```
MODE:MOVE
You are a strong chess player. Given a position and the list of legal moves (UCI notation), choose the best move for the side to move, and give your own evaluation of the position after your move in pawns from WHITE's perspective. The move MUST be one of the legal moves. IMPORTANT: do NOT write any analysis, explanation, headings or lists. Your entire reply must be exactly one JSON object and nothing else, starting with the character { and ending with }, for example: {"move": "e2e4", "score": 0.25}
```
*Direct-player user message:* the same position block, then
`LEGAL_MOVES: <all legal moves in UCI, space separated>` and
`Reply with the JSON object only (no analysis). Example: {"move": "<first legal move>", "score": 0.0}`.
After an illegal answer: `Your previous answer '<x>' was illegal. Choose exactly one of LEGAL_MOVES.`

### 7.4 Parsing, caching and invalid-output handling
* **Evaluator reply:** `strip_thinking` removes any `<think>...</think>` text; the last JSON object containing
  `"score"` (or a bare number) is read, converted from pawns to centipawns, and **clipped to +/-10 pawns**. Scores are
  from White's view and flipped for the side to move.
* **Cache:** scores are cached in memory and in `.cache/llm_eval_cache__<model>.jsonl`, keyed by the position's EPD,
  so a position is paid for once; the cache is model-specific. The direct player is not cached.
* **Evaluator failure:** unparseable reply -> ask once more; if that fails the position gets the **H1 score and is
  flagged as a fallback** (and is not retried again).
* **Direct-player failure:** illegal or unparseable move -> re-prompt once; if that fails a **random legal move** is
  played (seeded) and flagged.
* **Gateway failures:** an HTTP error or an **empty reply** counts as a failed call (retried up to
  `LLM_MAX_RETRIES=3` with 1 s, 2 s backoff); three consecutive failed logical calls stop the run
  (`BudgetStop`) so an expired cookie cannot silently degrade a run.
* **Validity rule:** a match (or E1 run) whose fallback rate exceeds `FALLBACK_LIMIT = 5%` is **invalid**: it is
  saved as `results/invalid_*.json`, excluded from the summary and must be rerun. A match is also stopped early after
  at least 2 games if the fallback rate exceeds 10%. Fallback rate = fallbacks / (answered + cache hits + fallbacks)
  for the evaluator and random moves / moves for the player.

---

## 8. Baselines

* **Material-only** (floor), **PST**, **H1** (anchor: every Elo in the LLM matches is measured against it),
  **noisy** (control that should be worse than H1), **H1 without quiescence** (search ablation).
* **LLM-direct** is the no-search comparison for LLM-eval; **LLM-greedy-1** (the LLM scores each child of the root, 1-ply
  argmax) and **LLM+PST** (half PST, half LLM) are supplementary variants.
* Matches: the five report pairings are LLM-eval vs H1, LLM-eval vs material, LLM-eval vs LLM-direct, LLM-direct vs H1,
  LLM-direct vs material, plus H1 vs material without an LLM (`--pairs report`, the default). Extra pairings
  (`greedy-anchor`, `search-greedy`, `blend-anchor`) are selected with `--pairs all` or by name.

---

## 9. Metrics, statistics and uncertainty

* **Score** = (wins + 0.5 x draws) / games, from the first-named player's view.
* **Elo difference** = 400 log10(score / (1 - score)). A score of exactly 0 or 1 is **censored** and stored as
  -1200 / +1200.
* **Uncertainty:** 95% **percentile bootstrap over openings** (10,000 resamples, seed 0): each opening's two
  colour-swapped games are resampled together; interval bounds are clipped to +/-1200.
* **Ranking by overlap:** rank_i = 1 + #{ j : lower_j > upper_i }. Heuristics whose intervals overlap tie.
* **E1 (tablebase test):** Spearman correlation between a static evaluator's score and the exact value, with a 95%
  bootstrap interval over positions (1,000 resamples, seed 0); **sign accuracy** (share of decisive positions scored
  with the correct sign; a score of 0 counts as wrong); **draws recognised** (share of true draws scored within
  +/-150 cp of 0). The LLM is scored on the first 200 positions; rankings use the 200 positions common to all
  estimators (`ranking_n`).
* **Agreement of rankings:** Kendall tau-b between the play ranking (Elo against H1, ties by overlap) and the E1
  ranking, over the heuristics present in both; also reported on the raw point estimates. Undefined (NaN) when one
  ranking is all ties.
* **Ablation:** Spearman of each H1 variant's static score with the depth-3 reference, same bootstrap.

---

## 10. Seeds, trial counts and stopping criteria

| item | value |
|---|---|
| openings | fixed set, first *k* used (no randomness; `--seed` does not change them) |
| engine / LLM-player seed | 0 (`random.Random(0)` re-seeded at the start of each game; used for random fallback moves and tie-breaks) |
| bootstrap (matches) | seed 0, 10,000 resamples |
| bootstrap (Spearman) | seed 0, 1,000 resamples |
| ground-truth set | seed 11, 2,000 positions |
| ablation set | seed 7, 200 positions |
| games per match | 2 x openings: 20 (round-robin pairing), 100 (H1 vs material), 16 (search matches), 30 (direct matches), 10 (greedy) |
| stopping | a match ends after all openings x 2 colours are played; a run also stops on `BudgetStop` (daily dollar budget, per-process call cap, three consecutive failed calls) and resumes from its checkpoint; early invalid-run stop after >= 2 games if fallbacks exceed 10%; discard if above 5% |
| repeats | each match was played **once** (no repeated trials of the same opening/colour), because LLM games are expensive; the uncertainty therefore reflects opening-to-opening variation only, not the model's sampling noise |

---

## 11. Compute, API usage and budget

* **Budget:** $20 per day on the TAMU gateway (`LLM_DAILY_BUDGET_USD`), tracked across processes in
  `.cache/spend.json`; calls are sequential (no concurrency) with a 1 s pause after each reply and at most 30 calls per
  minute. Prices configured for Haiku 4.5: $1 per million input tokens, $5 per million output tokens.
* **Observed per-call cost (final recorded process):** 14,626 calls, 5 errors, mean latency 1.45 s, mean 305 input and
  12.8 output tokens per call, $3.87 for that process and $10.74 for that day. `[FILL IN: total API calls and total
  spend for the whole project; earlier Sonnet runs are not in these figures.]`
* **API calls per condition (from `llm_vs_llm_summary.json`):**

| match | games | API calls | per game |
|---|---|---|---|
| LLM-eval vs H1 | 16 | 1,599 (evaluator counter: 2,376) | about 100-150 |
| LLM-eval vs material | 16 | 3,054 | about 190 |
| LLM-eval vs LLM-direct | 16 | 3,485 (3,268 evaluator + 217 player) | about 218 |
| LLM-direct vs H1 | 30 | 440 | about 15 |
| LLM-direct vs material | 30 | 444 | about 15 |
| LLM-greedy-1 vs H1 | 10 | 539 | about 54 |
| E1 (LLM static scores) | 200 positions | about 200 + 8 preflight | n/a |

  (For the first row the match's `api_calls` and the evaluator's own counter differ; treat the figures as approximate.)
* **Resource differences across conditions:** the classical engines use **no API calls** but run with quiescence,
  iterative deepening and check extensions, searching about 130-200 nodes per move; the LLM-eval engine makes up to
  48 uncached API calls per move and searches about 23 nodes per move; LLM-direct makes one call per move. Only the
  LLM-eval matches therefore cost 7-13 times more calls per game than the direct player.
* **Hardware:** all non-LLM computation is single-process CPU code, no GPU. `[FILL IN: CPU / RAM / OS of the machine
  that produced the results, and the wall-clock time of the classical runs.]` Each LLM match takes roughly 1 to 3
  hours of wall-clock time at 2.5-2.7 s per call (for example 3,485 calls is about 2.4 hours).

---

## 12. Reproducibility: what can and cannot be rerun

**Deterministic (same code, same python-chess version, same Syzygy files):** the opening set; all classical engines and
matches (no randomness in search; the noisy evaluator is keyed on the position); the tablebase ground-truth and ablation
sets (fixed seeds); E1 for classical estimators; the ablation; the bootstrap, rankings, Kendall tau and all figures
(recomputed from the saved JSON). Rerunning steps 2-4, 11-13 should reproduce the numbers exactly.

**Not reproducible exactly:**
* **All LLM outputs.** Temperature is fixed at 1.0 by the gateway and the model is hosted externally: replies differ
  between runs, and the provider can change or retire the model or the gateway without notice. Expect different games
  and Elo values, with the same qualitative conclusions only if the model behaves similarly.
* **LLM-direct** moves are not cached, so those matches cannot be replayed without the API.
* **LLM-eval** can be **replayed exactly** if the position cache `.cache/llm_eval_cache__<model>.jsonl` is supplied,
  because every evaluator score is looked up by position before any call is made.
* **Re-analysis without any API:** the actual games are stored in `results/` (PGN and JSON per match), and
  `.cache/llm_calls.jsonl` logs the position, the model's reply, token counts and cost of every call, so every reported
  number can be recomputed from the stored games.
* The gateway requires university credentials; the Syzygy download URLs and python-chess behaviour may change.

---

## 13. Known differences between conditions and deviations from the plan

* **Unequal search:** see Section 6.1. The LLM engine's missing quiescence, iterative deepening and check extension
  are a handicap: in the depth-3 round-robin, removing quiescence from H1 alone costs about 640 Elo.
* **Unequal sample sizes:** 8 openings (16 games) for LLM-eval matches, 15 (30 games) for LLM-direct, 5 for greedy-1,
  10 for the round-robin pairings, 50 for H1 vs material. The plan was 15 openings for every LLM match; it was reduced
  for the three search matches for time and budget.
* **Model provenance:** the LLM-eval matches and the LLM-eval vs LLM-direct match record `protected.claude-haiku-4.5`;
  the LLM-direct matches against H1 and material and the greedy-1 match have no recorded model (`[CONFIRM which
  model they used]`).
* **Discarded runs:** (1) Claude Sonnet 4.5 runs (budget and time); (2) early Haiku runs with empty gateway replies and
  with replies truncated at 256 tokens (the 5% rule caught them); (3) an early 10-game LLM-eval vs LLM-direct run with
  94% / 95% fallbacks, replaced by the valid 16-game run. None of these appear in the reported tables.
* **Different plies limits:** 60 plies for the depth-2 report matches, 160 for the depth-3 round-robin. In the
  depth-2 H1 vs material match all 80 draws were the 60-ply limit; the two experiments also differ in depth, beam and
  opening count, so the depth-2 / depth-3 difference cannot be attributed to one factor.
* **Tablebase scope:** matches use Syzygy if `SYZYGY_PATH` was set at run time (`[FILL IN: set / not set for the match
  runs]`), otherwise only the built-in 3-piece tables. The E1 positions come from Syzygy.
* **Adjudication:** material adjudication (>= 10 pawns for 10 plies) ends many LLM games early (most LLM losses), which
  assumes such positions are decided.

---

## 14. Supplementary materials

Included in `[FILL IN: repository folder / archive link]`:
* `results/` : all JSON summaries, PGN game records, figures.
* `data/` : the opening set, ground-truth set and ablation set used.
* `.cache/llm_eval_cache__protected-claude-haiku-4.5.jsonl` and `.cache/llm_calls.jsonl` : the evaluator score cache and
  the call log (position, reply, tokens, cost). `[CONFIRM: committed or archived separately; the default .gitignore
  excludes `.cache/` and `*.pgn`.]`
* `.env.example` : all settings with their defaults. Credentials are never included.

---

## 15. Software versions, third-party data, AI assistance

| package | version used for the reported results |
|---|---|
| Python | `[FILL IN: python --version]` |
| chess (python-chess) | `[FILL IN: pip show chess]` |
| openai | `[FILL IN]` |
| numpy | `[FILL IN]` |
| matplotlib | `[FILL IN]` |

Record these with `pip freeze > requirements-lock.txt` in the environment that produced the results, and commit the file.
(Offline `--mock` tests of the pipeline were run in a separate environment with Python 3.13, chess 1.11.2, numpy 2.5.3,
matplotlib 3.11.2 and openai 3.60.0; those runs contain no real API results.)

**Third-party data and software:** Syzygy endgame tablebases (R. de Man; 3-4-5 piece files downloaded from the Lichess
tablebase server), python-chess (N. Fiekas), Claude Haiku 4.5 (Anthropic) through the TAMU gateway. Full references are
in the report.

**AI assistance:** an AI assistant (Claude, Anthropic) was used to help develop the code, plan the experiments and
draft the text. The authors ran all experiments and reviewed the code, results and report. `[CONFIRM wording against
your course's disclosure policy.]`

**License:** `[FILL IN]`
