"""Alpha-beta search (negamax form).

Features: iterative deepening, transposition table, check extension, quiescence
search (optional per evaluator), MVV-LVA / killer / history move ordering,
tablebase probing at interior nodes, and node / time / evaluator-budget limits.

Node labelling: the value assigned to a leaf of the searched subtree comes from
`evaluator.evaluate(board)`. Interior nodes are labelled by backward induction
(max over children of -child value), pruned by alpha-beta. Terminal positions
and tablebase hits get exact values.

Budget handling (important for the LLM evaluator): depth 1 is always completed
(the evaluator falls back to a cheap heuristic if its budget runs out). Deeper
iterations abort as soon as the node limit, time limit or the evaluator's
budget is exhausted; the result of the last COMPLETED depth is returned.
"""
import time
from dataclasses import dataclass, field
from typing import List, Optional

import chess

from evaluation import PIECE_VALUE, Evaluator, make_evaluator
from tablebase import TB_WIN, Tablebase

MATE = 30000
INF = 10 ** 6
EXACT, LOWER, UPPER = 0, 1, 2


class SearchStop(Exception):
    pass


@dataclass
class SearchResult:
    move: Optional[chess.Move]
    score: int
    depth: int
    nodes: int
    evals: int
    seconds: float
    stopped: str = ""
    root_scores: dict = field(default_factory=dict)


def _to_tt(score, ply):
    if score > MATE - 1000:
        return score + ply
    if score < -MATE + 1000:
        return score - ply
    return score


def _from_tt(score, ply):
    if score > MATE - 1000:
        return score - ply
    if score < -MATE + 1000:
        return score + ply
    return score


class Searcher:
    def __init__(self, evaluator: Evaluator, tablebase: Optional[Tablebase] = None,
                 qsearch: Optional[bool] = None, max_qdepth: int = 6,
                 beam=None, iterative: bool = True, check_ext: bool = True):
        """beam: e.g. (8, 5) keeps the 8 best root moves and the 5 best replies (ranked by a cheap
        piece-square evaluation), so a depth-2 search has at most 8 x 5 = 40 leaves."""
        self.ev = evaluator
        self.tb = tablebase
        self.qsearch = evaluator.uses_qsearch if qsearch is None else qsearch
        self.max_qdepth = max_qdepth
        self.beam = tuple(beam) if beam else None
        self.iterative = iterative
        self.check_ext = check_ext
        self.order_eval = make_evaluator("pst") if self.beam else None
        self.clear()

    def clear(self):
        self.tt = {}
        self.killers = [[None, None] for _ in range(256)]
        self.history = {}

    # ------------------------------------------------------------ API
    def search(self, board: chess.Board, max_depth: int = 3, node_limit: Optional[int] = None,
               time_limit: Optional[float] = None) -> SearchResult:
        self.board = board.copy()
        self.root_ply = board.ply()
        self.nodes = 0
        self.evals = 0
        self.node_limit = node_limit
        self.deadline = time.time() + time_limit if time_limit else None
        self.completed = 0
        self.root_depth = 1
        self.t0 = time.time()
        stopped = ""
        root_moves = self._candidates(self.board, None, 0)
        if not root_moves:
            return SearchResult(None, 0, 0, 0, 0, 0.0, "no legal moves")
        best_move, best_score, best_scores = root_moves[0], 0, {}
        for depth in (range(1, max_depth + 1) if self.iterative else [max_depth]):
            self.root_depth = depth
            try:
                score, move, scores = self._root(depth, root_moves)
            except SearchStop as e:
                stopped = str(e)
                break
            self.completed = depth
            best_move, best_score, best_scores = move, score, scores
            root_moves.remove(move)
            root_moves.insert(0, move)
            if abs(score) > TB_WIN - 1000:
                break  # forced mate / tablebase win found
        return SearchResult(best_move, best_score, self.completed, self.nodes, self.evals,
                            time.time() - self.t0, stopped, best_scores)

    # ------------------------------------------------------------ internals
    def _tick(self):
        self.nodes += 1
        if self.completed >= 1:
            if self.node_limit and self.nodes > self.node_limit:
                raise SearchStop("node limit")
            if self.ev.exhausted:
                raise SearchStop("evaluator budget")
            if self.deadline and (self.nodes & 255) == 0 and time.time() > self.deadline:
                raise SearchStop("time limit")

    def _static(self, board):
        if board.is_checkmate():                       # exact terminal values never go to the evaluator
            return -(MATE - (board.ply() - self.root_ply))
        if board.is_stalemate():
            return 0
        self.evals += 1
        v = self.ev.evaluate(board)
        lim = TB_WIN - 1000
        return max(-lim, min(lim, v))

    def _root(self, depth, root_moves):
        board = self.board
        alpha, beta = -INF, INF
        best, best_move, scores = -INF, root_moves[0], {}
        for m in root_moves:
            board.push(m)
            s = -self._negamax(board, depth - 1, -beta, -alpha, 1)
            board.pop()
            scores[m] = s
            if s > best:
                best, best_move = s, m
            if s > alpha:
                alpha = s
        return best, best_move, scores

    def _order(self, board, tt_move, ply):
        moves = list(board.legal_moves)
        k = self.killers[min(ply, 255)]

        def key(m):
            if m == tt_move:
                return 10_000_000
            if board.is_capture(m):
                victim = board.piece_at(m.to_square)
                v = PIECE_VALUE[victim.piece_type] if victim else 100
                a = PIECE_VALUE[board.piece_type_at(m.from_square)]
                return 1_000_000 + 10 * v - a // 10
            if m.promotion:
                return 900_000 + m.promotion
            if m == k[0]:
                return 800_000
            if m == k[1]:
                return 700_000
            return self.history.get((m.from_square, m.to_square), 0)
        moves.sort(key=key, reverse=True)
        return moves

    def _candidates(self, board, tt_move, ply):
        """Move list for this node; with a beam, only the best few by cheap PST evaluation."""
        moves = self._order(board, tt_move, ply)
        if not self.beam or ply >= len(self.beam) or len(moves) <= self.beam[ply]:
            return moves
        scored = []
        for m in moves:
            board.push(m)
            s = 10 ** 6 if board.is_checkmate() else -self.order_eval.evaluate(board)
            board.pop()
            scored.append((s, m))
        scored.sort(key=lambda t: -t[0])
        return [m for _, m in scored[:self.beam[ply]]]

    def _negamax(self, board, depth, alpha, beta, ply):
        self._tick()
        if board.is_repetition(2) or board.halfmove_clock >= 100 or board.is_insufficient_material():
            return 0
        in_check = board.is_check()
        if in_check and self.check_ext and ply < 2 * self.root_depth + 2:
            depth += 1
        if self.tb is not None and chess.popcount(board.occupied) <= self.tb.max_pieces:
            r = self.tb.probe(board)
            if r is not None:
                return Tablebase.score(r, ply)
        if depth <= 0:
            if self.qsearch:
                return self._qsearch(board, alpha, beta, 0)
            return self._static(board)
        key = board._transposition_key()
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            d, flag, sc, mv = entry
            tt_move = mv
            if d >= depth:
                sc = _from_tt(sc, ply)
                if flag == EXACT:
                    return sc
                if flag == LOWER and sc >= beta:
                    return sc
                if flag == UPPER and sc <= alpha:
                    return sc
        moves = self._candidates(board, tt_move, ply)
        if not moves:
            return -(MATE - ply) if in_check else 0
        alpha0 = alpha
        best, best_move = -INF, None
        for m in moves:
            quiet = not board.is_capture(m) and not m.promotion
            board.push(m)
            s = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if s > best:
                best, best_move = s, m
            if s > alpha:
                alpha = s
            if alpha >= beta:
                if quiet:
                    k = self.killers[min(ply, 255)]
                    if k[0] != m:
                        k[1], k[0] = k[0], m
                    hk = (m.from_square, m.to_square)
                    self.history[hk] = self.history.get(hk, 0) + depth * depth
                break
        flag = UPPER if best <= alpha0 else (LOWER if best >= beta else EXACT)
        self.tt[key] = (depth, flag, _to_tt(best, ply), best_move)
        return best

    def _qsearch(self, board, alpha, beta, qd):
        self._tick()
        stand = self._static(board)
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        if qd >= self.max_qdepth:
            return stand
        caps = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]

        def mvv(m):
            v = board.piece_at(m.to_square)
            return (PIECE_VALUE[v.piece_type] if v else 100) * 10 - PIECE_VALUE[board.piece_type_at(m.from_square)] // 10
        caps.sort(key=mvv, reverse=True)
        for m in caps:
            board.push(m)
            s = -self._qsearch(board, -beta, -alpha, qd + 1)
            board.pop()
            if s >= beta:
                return s
            if s > alpha:
                alpha = s
        return alpha