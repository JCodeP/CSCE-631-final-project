"""ChessEngine: book -> (tablebase-aware) alpha-beta search with a pluggable
node-labelling evaluator. Any object with `name`, `new_game()`, `choose_move(board)`
and `stats()` can play in matches (the LLM player implements the same interface)."""
import random
from typing import Optional

import chess

from book import BuiltinBook
from evaluation import Evaluator, make_evaluator
from search import Searcher
from tablebase import Tablebase


class ChessEngine:
    def __init__(self, name: str, evaluator: Evaluator, depth: int = 3,
                 node_limit: Optional[int] = None, time_limit: Optional[float] = None,
                 book=None, tablebase: Optional[Tablebase] = None,
                 qsearch: Optional[bool] = None, eval_budget_per_move: Optional[int] = None,
                 seed: int = 0, beam=None, iterative: bool = True, check_ext: bool = True):
        self.name = name
        self.evaluator = evaluator
        self.depth, self.node_limit, self.time_limit = depth, node_limit, time_limit
        self.book, self.tb = book, tablebase
        self.eval_budget = eval_budget_per_move
        self.searcher = Searcher(evaluator, tablebase, qsearch, beam=beam, iterative=iterative,
                                 check_ext=check_ext)
        self.rng = random.Random(seed)
        self.seed = seed
        self.log = []   # per-move info
        self.last_info = {}

    def reset_stats(self):
        self.log = []
        self.evaluator.reset_stats()

    def new_game(self):
        self.searcher.clear()
        self.evaluator.new_game()
        self.rng = random.Random(self.seed)

    def choose_move(self, board: chess.Board) -> chess.Move:
        if self.book is not None:
            m = self.book.choose(board, self.rng)
            if m is not None:
                self.last_info = {"source": "book"}
                self.log.append(self.last_info)
                return m
        self.evaluator.begin_move(self.eval_budget)
        r = self.searcher.search(board, self.depth, self.node_limit, self.time_limit)
        self.last_info = {"source": "search", "depth": r.depth, "score": r.score,
                          "nodes": r.nodes, "evals": r.evals, "sec": round(r.seconds, 3),
                          "stopped": r.stopped}
        self.log.append(self.last_info)
        return r.move

    def stats(self) -> dict:
        moves = [x for x in self.log if x["source"] == "search"]
        n = max(1, len(moves))
        out = {"moves_searched": len(moves),
               "book_moves": len(self.log) - len(moves),
               "avg_depth": sum(x["depth"] for x in moves) / n,
               "avg_nodes": sum(x["nodes"] for x in moves) / n,
               "avg_evals": sum(x["evals"] for x in moves) / n}
        out.update({f"eval_{k}": v for k, v in self.evaluator.stats().items()})
        return out


def build_engine(eval_name: str, depth=3, use_book=False, use_tb=False, tb: Optional[Tablebase] = None,
                 node_limit=None, qsearch=None, name=None, seed=0, beam=None, iterative=True) -> ChessEngine:
    return ChessEngine(name or f"{eval_name}-d{depth}", make_evaluator(eval_name), depth=depth,
                       node_limit=node_limit, book=BuiltinBook() if use_book else None,
                       tablebase=(tb or Tablebase()) if use_tb else None, qsearch=qsearch, seed=seed,
                       beam=beam, iterative=iterative)


if __name__ == "__main__":
    # Quick demo: hand-eval engine plays itself from the book.
    e = build_engine("hand", depth=3, use_book=True, use_tb=True)
    b = chess.Board()
    while not b.is_game_over(claim_draw=True) and b.ply() < 40:
        m = e.choose_move(b)
        print(b.ply() // 2 + 1, b.san(m), e.last_info)
        b.push(m)
    print(b)