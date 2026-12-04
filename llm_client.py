"""LLM access layer.

`tamu_client.TAMUClient` (your gateway code) does the actual API call.
`get_client()` wraps it in a RateLimitedClient that enforces:
  * the DOLLAR budget (budget.SpendTracker, $5/day by default) -> BudgetStop
  * an optional per-process call cap (LLM_MAX_TOTAL_CALLS)      -> BudgetStop
  * a requests-per-minute throttle and retry/backoff on transient errors
`MockLLMClient` fakes an LLM offline so the whole pipeline can be tested for free
(it can also inject unparseable answers: MOCK_FAIL_RATE=0.1).
"""
import dataclasses
import json
import os
import random
import re
import time
from abc import ABC, abstractmethod
from collections import deque

from llm_budget import BudgetStop, SpendTracker, call_cost, est_tokens
from config import CACHE_DIR, LLMBudget

LLMBudgetExceeded = BudgetStop    # backwards-compatible name


class LLMClient(ABC):
    last_usage = None   # optional: (input_tokens, output_tokens) of the latest call, if the gateway reports it

    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> str:
        """Return the model's text reply."""


class RateLimitedClient(LLMClient):
    def __init__(self, inner: LLMClient, budget: LLMBudget = None, sleep=time.sleep, tracker: SpendTracker = None,
                 log_path: str = None):
        self.inner = inner
        self.log_path = log_path
        self.consecutive_failures = 0
        self._last_end = 0.0
        self.budget = budget or LLMBudget()
        self.tracker = tracker or SpendTracker()
        self.calls = 0
        self.errors = 0
        self.total_latency = 0.0
        self.in_tokens = self.out_tokens = 0.0
        self.spent = 0.0
        self._stamps = deque()
        self._sleep = sleep

    @property
    def spent_today(self):
        return self.tracker.spent_today

    def _show(self, system, user, out, latency, tin, tout, cost):
        """Print the reply (and append it to the call log) so you can watch what the LLM says."""
        mode = "EVAL" if "MODE:EVAL" in system else ("MOVE" if "MODE:MOVE" in system else "CALL")
        m = re.search(r"FEN: (.+)", user)
        fen = m.group(1).strip() if m else ""
        reply = " ".join((out or "").split())
        if self.budget.show_responses:
            shown = reply if len(reply) <= 300 else reply[:300] + "..."
            print(f"[LLM #{self.calls} {mode} {latency:.1f}s ${cost:.4f}] {fen}\n    -> {shown}", flush=True)
        if self.log_path and self.budget.log_calls:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "n": self.calls, "mode": mode,
                                    "fen": fen, "reply": out, "latency_s": round(latency, 2),
                                    "in_tokens": tin, "out_tokens": tout, "usd": round(cost, 6)}) + "\n")

    def _throttle(self):
        gap = self.budget.min_delay_s - (time.time() - self._last_end)     # fixed pause between calls
        if gap > 0:
            self._sleep(gap)
        now = time.time()
        while self._stamps and now - self._stamps[0] > 60:
            self._stamps.popleft()
        if len(self._stamps) >= self.budget.calls_per_minute:
            wait = 60 - (now - self._stamps[0]) + 0.05
            if wait > 0:
                self._sleep(wait)
        self._stamps.append(time.time())

    def complete(self, system, user, max_tokens=64, temperature=0.0):
        if self.calls >= self.budget.max_total_calls:
            raise BudgetStop(f"per-process cap of {self.budget.max_total_calls} calls reached")
        est_in = est_tokens(system + user)
        est_out = (self.out_tokens / self.calls) if self.calls else 40
        self.tracker.check(call_cost(est_in, est_out))       # may raise BudgetStop
        last = None
        for attempt in range(self.budget.max_retries):
            self._throttle()
            t0 = time.time()
            try:
                out = self.inner.complete(system, user, max_tokens, temperature)
                if not (out or "").strip():
                    # an empty reply is a failed call (typically an expired CF_COOKIE or a wrong TAMU_MODEL: the gateway
                    # answers instantly with nothing), never a valid answer: retry, then stop the run loudly
                    raise RuntimeError("the gateway returned an EMPTY reply (expired CF_COOKIE? wrong TAMU_MODEL?)")
            except BudgetStop:
                raise
            except Exception as e:       # transient gateway errors
                last = e
                self.errors += 1
                print(f"[LLM error] attempt {attempt + 1}/{self.budget.max_retries}: "
                      f"{type(e).__name__}: {str(e)[:200]}", flush=True)
                self._sleep(2 ** attempt)
                continue
            self.consecutive_failures = 0
            latency = time.time() - t0
            self._last_end = time.time()
            self.total_latency += latency
            self.calls += 1
            usage = getattr(self.inner, "last_usage", None)
            tin, tout = usage if usage else (est_in, est_tokens(out))
            cost = call_cost(tin, tout)
            self.in_tokens += tin
            self.out_tokens += tout
            self.spent += cost
            self.tracker.add(cost)
            self._show(system, user, out, latency, tin, tout, cost)
            return out
        self.consecutive_failures += 1
        if self.consecutive_failures >= 3:    # e.g. expired cookie / wrong key: stop loudly instead of degrading silently
            raise BudgetStop(f"the gateway keeps failing ({type(last).__name__}: {str(last)[:150]}). "
                             f"Check CF_COOKIE / TAMU_API_KEY / network, then rerun the same command to continue.")
        raise RuntimeError(f"LLM call failed after retries: {last}")

    def usage(self) -> dict:
        n = max(1, self.calls)
        return {"calls": self.calls, "errors": self.errors, "avg_latency_s": self.total_latency / n,
                "usd_this_process": round(self.spent, 4), "usd_today": round(self.tracker.spent_today, 4),
                "avg_in_tokens": self.in_tokens / n, "avg_out_tokens": self.out_tokens / n}


class MockLLMClient(LLMClient):
    """Offline stand-in. Scores come from the classical evaluator (+noise) in PAWNS, like the real prompt."""

    def __init__(self, noise=0.4, seed=0, fail_rate=None):
        from evaluation import ClassicEval
        self.ev = ClassicEval("hand")
        self.rng = random.Random(seed)
        self.noise = noise
        self.fail_rate = float(os.getenv("MOCK_FAIL_RATE", "0")) if fail_rate is None else fail_rate
        self.calls = 0

    def complete(self, system, user, max_tokens=64, temperature=0.0):
        import chess
        self.calls += 1
        if self.fail_rate and self.rng.random() < self.fail_rate:
            return "I think White is slightly better but I cannot give a number."
        fen = re.search(r"FEN: (.+)", user).group(1).strip()
        board = chess.Board(fen)
        if "MODE:EVAL" in system:
            w = self.ev.white_score(board) / 100 + self.rng.gauss(0, self.noise)
            return json.dumps({"score": round(max(-12, min(12, w)), 2)})
        legal = re.search(r"LEGAL_MOVES: (.+)", user).group(1).split()
        best, bs = None, -1e9
        for u in legal:
            board.push_uci(u)
            s = -self.ev.evaluate(board) / 100 + self.rng.gauss(0, self.noise)
            board.pop()
            if s > bs:
                best, bs = u, s
        return json.dumps({"move": best, "score": round(bs if board.turn else -bs, 2)})


def get_client(mock: bool = False, budget: LLMBudget = None) -> RateLimitedClient:
    if mock:
        tracker = SpendTracker(os.path.join(CACHE_DIR, "spend_mock.json"),
                               daily_usd=float(os.getenv("LLM_MOCK_DAILY_BUDGET_USD", "1e9")))
        budget = dataclasses.replace(budget or LLMBudget(), min_delay_s=0.0)
        if "LLM_SHOW_RESPONSES" not in os.environ:      # mock runs make thousands of calls: stay quiet by default
            budget.show_responses = False
        return RateLimitedClient(MockLLMClient(), budget, sleep=lambda s: None, tracker=tracker)
    try:
        from tamu_client import TAMUClient   # you provide this file
    except ImportError as e:
        raise SystemExit(
            "No tamu_client.py found. Create it with a class TAMUClient(LLMClient) "
            "(see llm_client.py docstring), or run with --mock to test offline.") from e
    return RateLimitedClient(TAMUClient(), budget, log_path=os.path.join(CACHE_DIR, "llm_calls.jsonl"))