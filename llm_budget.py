"""Dollar budget for the TAMU gateway (student allowance: $5 per day).

`SpendTracker` keeps a per-day running total on disk, so the limit survives
restarts. When the next call would cross the daily limit it raises `BudgetStop`.
BudgetStop is NEVER swallowed anywhere in the project: the current game is
abandoned, finished work is checkpointed, and the run can be resumed tomorrow.

Prices are configurable because the gateway's real rates are not known to the code:
    LLM_DAILY_BUDGET_USD      default 5.0
    LLM_BUDGET_RESERVE_USD    default 0.15   (safety margin below the limit)
    LLM_PRICE_IN_PER_M        default 3.0    ($ per million input tokens)
    LLM_PRICE_OUT_PER_M       default 15.0   ($ per million output tokens)
    LLM_HIDDEN_OUT_TOKENS     default 0      (extra billed "thinking" tokens per call, if any)
    LLM_COST_PER_CALL         optional flat override ($) -- use the number `calibrate` suggests
Token counts come from the gateway's usage field when it reports one, otherwise from
a characters/3.5 estimate.
"""
import atexit
import datetime
import json
import os

from config import CACHE_DIR   # importing config also loads the .env file


class BudgetStop(Exception):
    """A spending / call budget was reached. Stop cleanly; resume later."""


def _f(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return float(default)


def prices():
    return {"in": _f("LLM_PRICE_IN_PER_M", 3.0), "out": _f("LLM_PRICE_OUT_PER_M", 15.0),
            "hidden_out": _f("LLM_HIDDEN_OUT_TOKENS", 0), "flat": os.getenv("LLM_COST_PER_CALL")}


def est_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.5))


def call_cost(in_tokens: float, out_tokens: float) -> float:
    p = prices()
    if p["flat"]:
        return float(p["flat"])
    return (in_tokens * p["in"] + (out_tokens + p["hidden_out"]) * p["out"]) / 1e6


def calibration_path():
    return os.path.join(CACHE_DIR, "calibration.json")


def load_calibration():
    try:
        with open(calibration_path()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class SpendTracker:
    def __init__(self, path=None, daily_usd=None):
        self.path = path or os.path.join(CACHE_DIR, "spend.json")
        self.daily_usd = _f("LLM_DAILY_BUDGET_USD", 5.0) if daily_usd is None else daily_usd
        self.reserve = _f("LLM_BUDGET_RESERVE_USD", 0.15)
        self.data = {"days": {}}
        self._dirty = 0
        try:
            with open(self.path) as f:
                self.data = json.load(f)
        except (OSError, ValueError):
            pass
        atexit.register(self.save)

    @staticmethod
    def _day():
        return datetime.date.today().isoformat()

    def _today(self):
        return self.data["days"].setdefault(self._day(), {"usd": 0.0, "calls": 0})

    @property
    def spent_today(self):
        return self._today()["usd"]

    @property
    def calls_today(self):
        return self._today()["calls"]

    @property
    def spent_total(self):
        return sum(d["usd"] for d in self.data["days"].values())

    @property
    def remaining_today(self):
        return max(0.0, self.daily_usd - self.reserve - self.spent_today)

    def check(self, est_cost: float):
        if self.spent_today + est_cost > self.daily_usd - self.reserve:
            raise BudgetStop(f"daily budget reached: ${self.spent_today:.2f} spent of ${self.daily_usd:.2f} "
                             f"(reserve ${self.reserve:.2f}). Resume tomorrow, or raise LLM_DAILY_BUDGET_USD.")

    def add(self, cost: float):
        d = self._today()
        d["usd"] += cost
        d["calls"] += 1
        self._dirty += 1
        if self._dirty >= 20:
            self.save()

    def save(self):
        if not self._dirty:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)
        self._dirty = 0