"""Central configuration: budgets, paths, defaults.

LLM budgets are the knobs that matter for the "gateway limit" constraint.
They can be overridden with environment variables so you never edit code
to change them.
"""
import os
from dataclasses import dataclass


def _load_dotenv():
    """Read KEY=VALUE lines from a `.env` file next to the code (or in the working folder).
    Variables already set in the terminal win. Lets Windows users avoid setting variables by hand."""
    for folder in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        path = os.path.join(folder, ".env")
        if not os.path.isfile(path):
            if os.path.isfile(path + ".txt"):
                print(f"[config] found '{path}.txt' but no '.env': rename it to exactly .env "
                      f"(in File Explorer turn on 'File name extensions').")
            continue
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip().removeprefix("export ").strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value


_load_dotenv()

CACHE_DIR = os.getenv("CHESS_CACHE_DIR", ".cache")
RESULTS_DIR = os.getenv("CHESS_RESULTS_DIR", "results")


@dataclass
class LLMBudget:
    # Hard cap on API calls for the whole process (every run of experiments.py).
    max_total_calls: int = int(os.getenv("LLM_MAX_TOTAL_CALLS", "2000"))
    # Gateway rate limit (requests per minute). The client sleeps to respect it.
    calls_per_minute: int = int(os.getenv("LLM_CALLS_PER_MINUTE", "30"))
    # Per-move cap on *uncached* LLM evaluations inside a search.
    max_calls_per_move: int = int(os.getenv("LLM_MAX_CALLS_PER_MOVE", "40"))
    # Retries on transient API errors (inside the rate-limited client).
    max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "3"))
    # Minimum pause between the end of one API call and the start of the next (seconds).
    min_delay_s: float = float(os.getenv("LLM_MIN_DELAY_SECONDS", "1.0"))
    # Print every API reply to the terminal (1) or stay quiet (0).
    show_responses: bool = os.getenv("LLM_SHOW_RESPONSES", "1") == "1"
    # Also append every call (prompt position, reply, tokens, cost) to .cache/llm_calls.jsonl
    log_calls: bool = os.getenv("LLM_LOG_CALLS", "1") == "1"


# Games are adjudicated to keep (expensive) LLM games short.
# A run (match / evaluation) in which more than this share of positions or moves used a fallback is INVALID:
# it is discarded and has to be re-run after fixing the prompt (progress report: "more than 5% fallback").
FALLBACK_LIMIT = float(os.getenv("FALLBACK_LIMIT", "0.05"))

ADJUDICATE_CP = int(os.getenv("ADJUDICATE_CP", "1000"))      # material lead in cp
ADJUDICATE_PLIES = int(os.getenv("ADJUDICATE_PLIES", "10"))  # sustained for N plies
DEFAULT_MAX_PLIES = int(os.getenv("MAX_PLIES", "160"))