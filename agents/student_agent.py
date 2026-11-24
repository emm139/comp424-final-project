"""Student agent: edit ONLY this file."""



from __future__ import annotations

import time

import numpy as np

import constants
from agents.agent import Agent
from helpers import Move, LINES, get_valid_moves
from store import register_agent

BS = constants.BOARD_SIZE                 # 4
NCELL = BS * BS                           # 16 cells, indexed i = r * 4 + c
SMALL, MEDIUM, LARGE = constants.SMALL, constants.MEDIUM, constants.LARGE
OBST = constants.OBSTACLE

TIME_BUDGET = 1.5                         # seconds per step; the hard limit is 2.0
MAX_DEPTH = 20
WIN_SCORE = 1_000_000                     # |score| of a decided game; a faster win scores higher

# Evaluation weights (owner B designs them, owner C tunes them).
WEIGHTS = {
    "attack": 1.0,                        # our almost-complete lines
    "defense": 1.0,                       # opponent's almost-complete lines
    "line": {4: (0, 1, 8, 60, 0), 3: (0, 2, 40, 0)},   # value by pieces in a line (per WIN_LENGTH)
    "soft_block": 0.35,                   # factor per small/medium enemy piece in the line (can be gobbled)
}


class _Timeout(Exception):
    """Raised inside the search when the time budget is used up."""


# PART 1 - FastState (shared)
# A move is a tuple (src, dest, size): src = -1 for a placement from the reserve, otherwise the
# cell index of the piece that moves. Cells are 0..15 (i = r * 4 + c).

class FastState:
    """The position as flat Python lists: much faster than numpy copies inside a search."""

    def __init__(self, board, reserves):
        self.b = [0] * (NCELL * 3)        # b[i * 3 + size] = owner of that slot (0 = empty)
        self.obst = -1
        for r in range(BS):
            for c in range(BS):
                i = r * BS + c
                if board[r, c, 0] == OBST:
                    self.obst = i
                    continue
                for s in range(3):
                    self.b[i * 3 + s] = int(board[r, c, s])
        self.res = [[0, 0, 0], [int(x) for x in reserves[1]], [int(x) for x in reserves[2]]]
        self.k = constants.WIN_LENGTH                 # read at runtime: the rules are set per game
        self.allow_moves = constants.ALLOW_MOVES
        # Only lines that avoid the obstacle can ever be completed.
        self.lines = [tuple(r * BS + c for r, c in ln) for ln in LINES[self.k]
                      if all(r * BS + c != self.obst for r, c in ln)]

    def tops(self):
        """Return (owner list, size list) of the top piece of every cell. Obstacle: (3, 3)."""
        b = self.b
        own = [0] * NCELL
        sz = [-1] * NCELL
        for i in range(NCELL):
            j = i * 3
            if b[j + 2]:
                own[i] = b[j + 2]; sz[i] = 2
            elif b[j + 1]:
                own[i] = b[j + 1]; sz[i] = 1
            elif b[j]:
                own[i] = b[j]; sz[i] = 0
        if self.obst >= 0:
            own[self.obst] = OBST; sz[self.obst] = 3      # size 3: nothing fits on it
        return own, sz

    def moves(self, p, own=None, sz=None):
        """All legal moves of player p, larger pieces first."""
        if own is None:
            own, sz = self.tops()
        mv = []
        res = self.res[p]
        for s in (LARGE, MEDIUM, SMALL):
            if res[s] > 0:
                for d in range(NCELL):
                    if sz[d] < s:
                        mv.append((-1, d, s))
        if self.allow_moves:
            for src in range(NCELL):
                if own[src] == p:
                    s = sz[src]
                    for d in range(NCELL):
                        if d != src and sz[d] < s:
                            mv.append((src, d, s))
        return mv

    def do(self, p, m):
        """Play move m for p in place. Returns a token for undo()."""
        src, d, s = m
        if src < 0:
            self.res[p][s] -= 1
        else:
            self.b[src * 3 + s] = 0
        prev = self.b[d * 3 + s]
        self.b[d * 3 + s] = p
        return prev

    def undo(self, p, m, prev):
        """Take back move m of p; prev is the token do() returned."""
        src, d, s = m
        self.b[d * 3 + s] = prev
        if src < 0:
            self.res[p][s] += 1
        else:
            self.b[src * 3 + s] = p

    def has_line(self, own, p):
        for ln in self.lines:
            for i in ln:
                if own[i] != p:
                    break
            else:
                return True
        return False

    def winner(self, last):
        """Winner right after `last` moved, or 0. The other player is checked first ."""
        own, _ = self.tops()
        if self.has_line(own, 3 - last):
            return 3 - last
        if self.has_line(own, last):
            return last
        return 0

    def key(self, to_move):
        """Hashable key of the position, for a transposition table."""
        return (tuple(self.b), tuple(self.res[1]), tuple(self.res[2]), to_move)


# PART 2 - evaluate (owner B)


def evaluate(state: FastState, me: int) -> float:
    """Score of a non-terminal position from `me`'s point of view (higher = better for me)  """
    own, sz = state.tops()
    opp = 3 - me
    w = WEIGHTS["line"][state.k]
    soft_f = WEIGHTS["soft_block"]
    mine = theirs = 0.0
    for ln in state.lines:
        n_me = n_opp = 0
        soft_me = soft_opp = 0            # small/medium pieces in the line (can be gobbled)
        hard_me = hard_opp = False        # a large in the line blocks it for good
        for i in ln:
            o = own[i]
            if o == me:
                n_me += 1
                if sz[i] == LARGE: hard_me = True
                else: soft_me += 1
            elif o == opp:
                n_opp += 1
                if sz[i] == LARGE: hard_opp = True
                else: soft_opp += 1
        if n_me and not hard_opp:
            mine += w[n_me] * (soft_f ** soft_opp)
        if n_opp and not hard_me:
            theirs += w[n_opp] * (soft_f ** soft_me)
    return WEIGHTS["attack"] * mine - WEIGHTS["defense"] * theirs


# PART 3 - search 


class Searcher:
    """Iterative-deepening alpha-beta
    Scores: a win is WIN_SCORE minus its distance (faster wins first, slower losses first);
    reaching MAX_PLIES without a line is a draw (0); with board moves off, a player without a
    placement passes, and the game is a draw when neither can place.
    """

    def __init__(self, state: FastState, me: int, deadline: float, rng, root_ply: int = 0):
        self.s, self.me, self.deadline, self.rng = state, me, deadline, rng
        self.root_ply = root_ply                  # plies already played in the real game
        self.nodes = 0

    def negamax(self, depth, alpha, beta, p, ply):
        """Value of the position for p (the player to move)."""
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            raise _Timeout
        if self.root_ply + ply >= constants.MAX_PLIES:
            return 0                                  # ply cap reached without a line: draw
        if depth == 0:
            v = evaluate(self.s, self.me)
            return v if p == self.me else -v
        moves = self.s.moves(p)
        if not moves:
            if self.s.allow_moves:
                return -WIN_SCORE + ply               # board moves on: no legal move loses
            if not self.s.moves(3 - p):
                return 0                              # nobody can place: draw ("exhausted")
            # board moves off: p passes; the pass counts as a ply
            return -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1)
        best = -float("inf")
        for m in moves:
            tok = self.s.do(p, m)
            w = self.s.winner(p)
            if w == p:
                v = WIN_SCORE - ply - 1
            elif w:
                v = -WIN_SCORE + ply + 1
            else:
                v = -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1)
            self.s.undo(p, m, tok)
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break
        return best

    def root(self, depth, order):
        """Search every root move to `depth`. Returns (best value, best move, re-sorted order)."""
        p = self.me
        alpha, beta = -float("inf"), float("inf")
        scored = []
        for m in order:
            tok = self.s.do(p, m)
            try:
                w = self.s.winner(p)
                if w == p:
                    v = WIN_SCORE
                elif w:
                    v = -WIN_SCORE
                else:
                    v = -self.negamax(depth - 1, -beta, -alpha, 3 - p, 1)
            finally:
                self.s.undo(p, m, tok)
            scored.append((v, m))
            if v > alpha:
                alpha = v
        scored.sort(key=lambda t: -t[0])              # best move first for the next iteration
        return scored[0][0], scored[0][1], [m for _, m in scored]


def search(state: FastState, me: int, deadline: float, rng, root_ply: int = 0):
    """Return (best move tuple, depth reached, nodes searched).

    root_ply = plies already played; the search never looks past MAX_PLIES (draw).
    """
    order = state.moves(me)
    order = [order[i] for i in rng.permutation(len(order))]   # random tie-breaks
    best, done = None, 0
    sr = Searcher(state, me, deadline, rng, root_ply)
    max_depth = max(1, min(MAX_DEPTH, constants.MAX_PLIES - root_ply))
    for depth in range(1, max_depth + 1):
        try:
            val, mv, order = sr.root(depth, order)
        except _Timeout:
            break
        best, done = mv, depth
        if abs(val) >= WIN_SCORE - MAX_DEPTH:         # forced win or loss found: stop
            break
    if best is None:                                  # not even depth 1 finished
        best = safe_move(state, me, order)
    return best, done, sr.nodes


def safe_move(state: FastState, me: int, order):
    """Emergency move: a winning move, else one that does not lose at once, else any."""
    fallback = None
    for m in order:
        tok = state.do(me, m)
        w = state.winner(me)
        state.undo(me, m, tok)
        if w == me:
            return m
        if w == 0 and fallback is None:
            fallback = m
    return fallback if fallback is not None else order[0]


# GLUE - the agent


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.rng = np.random.default_rng()
        self.debug = False                # True: print depth / nodes / time every move
        self._turns = 0                   # how many times step() was called this game

    def _current_ply(self, player):
        """Plies played before this move. step() runs on every one of our turns (a pass counts
        as a ply but only happens once we can never place again), so exactly 2 plies separate
        two of our calls: P1 moves at plies 0, 2, 4...; P2 at 1, 3, 5..."""
        return 2 * self._turns + player - 1

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        ply = self._current_ply(player)
        self._turns += 1
        state = FastState(board, reserves)
        mv, depth, nodes = search(state, player, start + TIME_BUDGET, self.rng, ply)
        if self.debug:
            print(f"[student] ply {ply} depth {depth} nodes {nodes} "
                  f"time {time.perf_counter() - start:.2f}s")
        src, d, s = mv
        move = Move(None if src < 0 else (src // BS, src % BS), (d // BS, d % BS), s)
        legal = get_valid_moves(board, reserves, player)
        return move if move in legal else legal[0]    # safety net: never play an illegal move
