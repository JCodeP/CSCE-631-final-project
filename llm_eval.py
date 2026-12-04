"""The ways of using the LLM.

LLMEvaluator       -- LLM as a node-labelling function INSIDE alpha-beta search.
LLMBlendEvaluator  -- half PST evaluation, half LLM ("LLM + PST").
LLMPlayer          -- LLM plays directly, without search:
    mode="direct"  : one call, the LLM picks a move from the legal-move list
    mode="greedy1" : the LLM's score of every candidate child (1-ply argmax)

Output handling (per the project plan):
  * Evaluator reply cannot be parsed -> request again once; if it fails again, use the
    H1 (handcrafted) score for that position and FLAG it (counted as a fallback).
  * Scores are in PAWNS from White's view and clipped to [-10, +10] (stored as centipawns).
  * Player move illegal / unparseable -> re-prompt once; if that fails, play a random move.
  * A run with more than 5% fallback positions (or moves) is considered invalid:
    see `fallback_rate` in stats() and protocol.FALLBACK_LIMIT.
All LLM-scored positions are cached (memory + optional JSONL on disk), so repeated
positions cost nothing, and several evaluators can share one cache dict.
"""
import json
import os
import random
import re
from typing import Optional

import chess

from llm_budget import BudgetStop
from evaluation import ClassicEval, Evaluator, make_evaluator
from llm_client import LLMClient

SCORE_CLIP_PAWNS = 10.0

EVAL_SYSTEM = (
    "MODE:EVAL\n"
    "You are the static evaluation function of a chess engine. Given a position, estimate how much "
    "better one side is, in PAWNS from WHITE's perspective: positive = White is better, negative = Black "
    "is better, 0 = equal, 1.0 = one pawn of advantage. Use values between -10 and +10 "
    "(+10 / -10 = completely winning for White / Black). Consider material, king safety, piece activity, "
    "pawn structure and immediate tactics. "
    "Reply with ONLY a JSON object like {\"score\": 0.35} and nothing else."
)

MOVE_SYSTEM = (
    "MODE:MOVE\n"
    "You are a strong chess player. Given a position and the list of legal moves (UCI notation), "
    "choose the best move for the side to move, and give your own evaluation of the position "
    "after your move in pawns from WHITE's perspective. "
    "The move MUST be one of the legal moves. "
    "IMPORTANT: do NOT write any analysis, explanation, headings or lists. Your entire reply must be "
    "exactly one JSON object and nothing else, starting with the character { and ending with }, "
    "for example: {\"move\": \"e2e4\", \"score\": 0.25}"
)


def _describe(board: chess.Board) -> str:
    side = "White" if board.turn == chess.WHITE else "Black"
    return f"FEN: {board.fen()}\nSide to move: {side}\nBoard:\n{board}\n"


EVAL_REMINDER = ('Reply with ONLY the JSON object {"score": <pawns>}. '
                 'Do NOT write any analysis, explanation, headings or lists.\n')
EVAL_RETRY_NOTE = ('Your previous reply was not a bare JSON object. Reply now with exactly one line: '
                   '{"score": <number>} and nothing else.\n')


def eval_user_prompt(board: chess.Board, retry: bool = False) -> str:
    """User message of an evaluation request: the position, then a reminder to answer with the JSON only."""
    return _describe(board) + EVAL_REMINDER + (EVAL_RETRY_NOTE if retry else "")


def strip_thinking(text: str) -> str:
    """Remove the model's <think>...</think> reasoning (some gateway models print it inline). If a <think> block
    is never closed (cut off by the token limit) there is no answer yet: return an empty string."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I)
    return "" if re.search(r"<think>", t, re.I) else t


def parse_json_field(text: str, field: str):
    text = strip_thinking(text)
    for obj in reversed(re.findall(r"\{[^{}]*\}", text, re.S)):      # the LAST JSON object is the answer
        try:
            d = json.loads(obj)
            if isinstance(d, dict) and field in d:
                return d[field]
        except json.JSONDecodeError:
            continue
    m = re.search(rf"\"?{field}\"?\W+([^\s,}}]+)", text)
    return m.group(1).strip("\"'") if m else None


def parse_score(text: str) -> Optional[int]:
    """Reply -> centipawns (White's view), clipped to +/-10 pawns. None if unparseable."""
    text = strip_thinking(text)
    raw = parse_json_field(text, "score")
    if raw is None and re.fullmatch(r"\s*[-+]?\d+(\.\d+)?\s*", text or ""):
        raw = text.strip()
    if raw is None:
        return None
    try:
        v = float(str(raw).replace("+", ""))
    except ValueError:
        return None
    if v != v:       # NaN
        return None
    return int(round(max(-SCORE_CLIP_PAWNS, min(SCORE_CLIP_PAWNS, v)) * 100))


class LLMEvaluator(Evaluator):
    uses_qsearch = False   # every node costs an API call; leaves are evaluated exactly as reached

    def __init__(self, client: LLMClient, fallback: Optional[Evaluator] = None, name="llm-eval",
                 cache_path: Optional[str] = None, max_calls_per_move: Optional[int] = None,
                 temperature: float = 0.0, shared_cache: Optional[dict] = None):
        self.client = client
        self.fallback = fallback or make_evaluator("hand")       # H1
        self.name = name
        self.default_budget = max_calls_per_move
        self.temperature = temperature
        self.cache = shared_cache if shared_cache is not None else {}
        self.cache_path = cache_path
        self.move_calls = 0
        self.move_budget = max_calls_per_move
        self.failed = set()
        self.reset_stats()
        if cache_path and os.path.exists(cache_path) and not self.cache:
            with open(cache_path) as f:
                for line in f:
                    try:
                        k, v = json.loads(line)
                        self.cache[k] = v
                    except (ValueError, TypeError):
                        pass

    def reset_stats(self):
        self.api_calls = self.cache_hits = self.fallbacks = self.parse_failures = 0
        self.errors = self.answered = 0

    def begin_move(self, budget=None):
        self.move_calls = 0
        self.move_budget = budget if budget is not None else self.default_budget

    @property
    def exhausted(self):
        return self.move_budget is not None and self.move_calls >= self.move_budget

    def white_score(self, board: chess.Board) -> Optional[int]:
        """LLM score in centipawns from White's view (cached); None if the LLM could not answer."""
        key = board.epd()
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        if key in self.failed or self.exhausted:
            return None
        for _attempt in range(2):                 # ask, then re-request once
            self.move_calls += 1
            try:
                text = self.client.complete(EVAL_SYSTEM, eval_user_prompt(board, retry=_attempt > 0), max_tokens=32,
                                            temperature=self.temperature)
            except BudgetStop:
                raise
            except Exception:
                self.errors += 1
                continue
            self.api_calls += 1
            v = parse_score(text)
            if v is not None:
                self.answered += 1
                self.cache[key] = v
                if self.cache_path:
                    os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                    with open(self.cache_path, "a") as f:
                        f.write(json.dumps([key, v]) + "\n")
                return v
            self.parse_failures += 1
        self.failed.add(key)
        return None

    def evaluate(self, board):
        w = self.white_score(board)
        if w is None:
            self.fallbacks += 1                  # flagged: counted towards the 5% validity limit
            return self.fallback.evaluate(board)
        return w if board.turn == chess.WHITE else -w

    @property
    def fallback_rate(self):
        total = self.answered + self.cache_hits + self.fallbacks
        return self.fallbacks / total if total else 0.0

    def stats(self):
        return {"api_calls": self.api_calls, "cache_hits": self.cache_hits, "answered": self.answered,
                "fallbacks": self.fallbacks, "parse_failures": self.parse_failures,
                "errors": self.errors, "fallback_rate": self.fallback_rate}


class LLMBlendEvaluator(Evaluator):
    """value = alpha * PST + (1 - alpha) * LLM   (alpha = 0.5: half and half).
    If the LLM cannot answer for a position, the H1 score is used instead (flagged)."""
    uses_qsearch = False

    def __init__(self, llm: LLMEvaluator, pst: Optional[Evaluator] = None, alpha: float = 0.5, name="llm-pst"):
        self.llm = llm
        self.pst = pst or make_evaluator("pst")
        self.alpha = alpha
        self.name = name

    def begin_move(self, budget=None):
        self.llm.begin_move(budget)

    @property
    def exhausted(self):
        return self.llm.exhausted

    def new_game(self):
        self.llm.new_game()

    def reset_stats(self):
        self.llm.reset_stats()

    def evaluate(self, board):
        w = self.llm.white_score(board)
        if w is None:
            self.llm.fallbacks += 1
            return self.llm.fallback.evaluate(board)
        llm_stm = w if board.turn == chess.WHITE else -w
        return int(round(self.alpha * self.pst.evaluate(board) + (1 - self.alpha) * llm_stm))

    @property
    def fallback_rate(self):
        return self.llm.fallback_rate

    def stats(self):
        return self.llm.stats()


class LLMPlayer:
    def __init__(self, client: LLMClient, mode: str = "direct", name: Optional[str] = None,
                 evaluator: Optional[LLMEvaluator] = None, top_k: Optional[int] = None,
                 max_retries: int = 1, seed: int = 0):
        assert mode in ("direct", "greedy1")
        self.client, self.mode = client, mode
        self.name = name or f"llm-player-{mode}"
        self.evaluator = evaluator if evaluator is not None else LLMEvaluator(client)
        self.top_k = top_k
        self.max_retries = max_retries          # re-prompts after an illegal / unparseable answer
        self.rng = random.Random(seed)
        self.seed = seed
        self.reset_stats()
        self._cheap = ClassicEval("pst", mobility=False, structure=False, king_safety=False, mopup=False)

    def reset_stats(self):
        self.api_calls = self.illegal = self.random_fallbacks = self.moves = 0
        self.last_score = None
        self.evaluator.reset_stats()

    def new_game(self):
        self.rng = random.Random(self.seed)

    def choose_move(self, board: chess.Board) -> chess.Move:
        self.moves += 1
        legal = list(board.legal_moves)
        m = self._direct(board, legal) if self.mode == "direct" else self._greedy(board, legal)
        if m is None:
            self.random_fallbacks += 1           # flagged
            m = self.rng.choice(legal)
        return m

    @property
    def fallback_rate(self):
        return self.random_fallbacks / self.moves if self.moves else 0.0

    def _direct(self, board, legal):
        ucis = [m.uci() for m in legal]
        note = ""
        for attempt in range(self.max_retries + 1):
            user = (_describe(board) + f"LEGAL_MOVES: {' '.join(ucis)}\n"
                    "Reply with the JSON object only (no analysis). Example: "
                    '{"move": "' + ucis[0] + '", "score": 0.0}\n' + note)
            try:
                text = self.client.complete(MOVE_SYSTEM, user, max_tokens=48, temperature=0.0)
            except BudgetStop:
                raise
            except Exception:
                return None
            self.api_calls += 1
            raw = parse_json_field(text, "move")
            mv = None
            if raw:
                raw = str(raw).strip()
                try:
                    cand = chess.Move.from_uci(raw)
                    if cand in legal:
                        mv = cand
                except ValueError:
                    try:
                        mv = board.parse_san(raw)
                    except ValueError:
                        mv = None
            if mv is not None:
                self.last_score = parse_json_field(text, "score")
                return mv
            self.illegal += 1
            note = f"Your previous answer {raw!r} was illegal. Choose exactly one of LEGAL_MOVES.\n"
        return None

    def _greedy(self, board, legal):
        cands = legal
        if self.top_k and len(legal) > self.top_k:
            def cheap(m):
                board.push(m)
                s = -self._cheap.evaluate(board)
                board.pop()
                return s
            cands = sorted(legal, key=cheap, reverse=True)[:self.top_k]
        self.evaluator.begin_move(None)
        best, best_s = None, None
        for m in cands:
            board.push(m)
            if board.is_checkmate():
                board.pop()
                return m
            w = self.evaluator.white_score(board)
            mover_s = None if w is None else (w if not board.turn == chess.WHITE else -w)
            board.pop()
            if mover_s is None:
                continue
            s = mover_s + self.rng.random() * 1e-3
            if best_s is None or s > best_s:
                best, best_s = m, s
        self.api_calls = self.evaluator.api_calls
        return best

    def stats(self):
        out = {"moves": self.moves, "api_calls": self.api_calls, "illegal_answers": self.illegal,
               "random_fallbacks": self.random_fallbacks, "fallback_rate": self.fallback_rate}
        if self.mode == "greedy1":
            out.update({f"eval_{k}": v for k, v in self.evaluator.stats().items()})
        return out