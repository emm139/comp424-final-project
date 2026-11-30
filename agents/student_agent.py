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
MATE_BOUND = WIN_SCORE - 1000             # |score| above this means a forced win or loss
TT_MAX_ENTRIES = 400_000                  # transposition-table cap (about 100 MB); cleared when full

# Evaluation weights (owner B designs them, owner C tunes them).
WEIGHTS = {
    "attack": 1.0,                        # our almost-complete lines
    "defense": 1.0,                       # opponent's almost-complete lines
    "line": {4: (0, 1, 8, 60, 0), 3: (0, 2, 40, 0)},   # value by pieces in a line (per WIN_LENGTH)
    "soft_block": 0.35,                   # factor per small/medium enemy piece in the line (can be gobbled)
}

# Transposition-table bound types.
EXACT, LOWER, UPPER = 0, 1, 2


class _Timeout(Exception):
    """Raised inside the search when the time budget is used up."""


# PART 1 - FastState (shared)
# A move is a tuple (src, dest, size): src = -1 for a placement from the reserve, otherwise the
# cell index of the piece that moves. Cells are 0..15 (i = r * 4 + c).
#
# The top piece of every cell (owner `own[i]`, size `sz[i]`) and a Zobrist hash of the board are
# kept up to date by do()/undo(), so no per-node recomputation is needed. Pieces never return to
# a reserve, so the board alone determines both reserves: the hash covers the full position.

class FastState:
    """The position as flat Python lists, with incrementally maintained top pieces and hash."""

    def __init__(self, board, reserves, zobrist=None):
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
        # cell_lines[i]: the live lines through cell i (only these can change when i changes).
        self.cell_lines = [[ln for ln in self.lines if i in ln] for i in range(NCELL)]
        self.own, self.sz = self._compute_tops()
        # Zobrist keys: z[slot][owner] for slot = i * 3 + size, owner 1 or 2.
        self.z = zobrist if zobrist is not None else make_zobrist(np.random.default_rng(424))
        h = 0
        for j in range(NCELL * 3):
            if self.b[j]:
                h ^= self.z[j][self.b[j]]
        self.h = h

    def _compute_tops(self):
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

    def tops(self):
        """Return (owner list, size list) of the top piece of every cell. Obstacle: (3, 3)."""
        return self.own, self.sz

    def moves(self, p):
        """All legal moves of player p, larger pieces first."""
        own, sz = self.own, self.sz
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
        b, own, sz, z = self.b, self.own, self.sz, self.z
        if src < 0:
            self.res[p][s] -= 1
        else:
            j = src * 3
            b[j + s] = 0
            self.h ^= z[j + s][p]
            # The piece below (if any) becomes the top of the source cell.
            t = s - 1
            while t >= 0 and not b[j + t]:
                t -= 1
            if t >= 0:
                own[src] = b[j + t]; sz[src] = t
            else:
                own[src] = 0; sz[src] = -1
        tok = (own[d], sz[d])
        b[d * 3 + s] = p
        self.h ^= z[d * 3 + s][p]
        own[d] = p; sz[d] = s
        return tok

    def undo(self, p, m, tok):
        """Take back move m of p; tok is the token do() returned."""
        src, d, s = m
        b, own, sz, z = self.b, self.own, self.sz, self.z
        b[d * 3 + s] = 0
        self.h ^= z[d * 3 + s][p]
        own[d], sz[d] = tok
        if src < 0:
            self.res[p][s] += 1
        else:
            b[src * 3 + s] = p
            self.h ^= z[src * 3 + s][p]
            own[src] = p; sz[src] = s

    def has_line(self, own, p):
        for ln in self.lines:
            for i in ln:
                if own[i] != p:
                    break
            else:
                return True
        return False

    def winner(self, last):
        """Winner right after `last` moved, or 0. The other player is checked first (full scan)."""
        own = self.own
        if self.has_line(own, 3 - last):
            return 3 - last
        if self.has_line(own, last):
            return last
        return 0

    def winner_after(self, p, m):
        """Winner right after p played m (already applied), or 0.

        Only valid when nobody had a line before the move, which holds at every searched node.
        Only lines through the changed cells can change: the source (a lifted piece can reveal a
        line for either player) and the destination (only p's lines). Opponent first.
        """
        own = self.own
        src, d, _ = m
        q = 3 - p
        if src >= 0:
            lines_src = self.cell_lines[src]
            for ln in lines_src:
                for i in ln:
                    if own[i] != q:
                        break
                else:
                    return q
            for ln in lines_src:
                for i in ln:
                    if own[i] != p:
                        break
                else:
                    return p
        for ln in self.cell_lines[d]:
            for i in ln:
                if own[i] != p:
                    break
            else:
                return p
        return 0

    def key(self, to_move):
        """Hashable key of the position, for a transposition table."""
        return self.h * 2 + to_move


def make_zobrist(rng):
    """Random 62-bit keys for every (slot, owner) pair; index 0 (empty) is unused."""
    vals = rng.integers(1, 2 ** 62, size=(NCELL * 3, 3), dtype=np.int64)
    return [[int(v) for v in row] for row in vals]


# PART 2 - evaluate (owner B)


def evaluate(state: FastState, me: int) -> float:
    """Score of a non-terminal position from `me`'s point of view (higher = better for me)  """
    own, sz = state.own, state.sz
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


def _move_index(m):
    """Index of a move in the history table: (src + 1, dest, size)."""
    return ((m[0] + 1) * NCELL + m[1]) * 3 + m[2]


HIST_SIZE = (NCELL + 1) * NCELL * 3


class Searcher:
    """Iterative-deepening alpha-beta (negamax) with a transposition table and move ordering.

    Scores: a win is WIN_SCORE minus its distance (faster wins first, slower losses first);
    reaching MAX_PLIES without a line is a draw (0); with board moves off, a player without a
    placement passes, and the game is a draw when neither can place.

    Move ordering at every node: the transposition-table move, then moves that complete one of
    our lines, then moves into a cell that blocks an opponent's almost-complete line, then the
    two killer moves of this ply, then the history heuristic.
    """

    def __init__(self, state: FastState, me: int, deadline: float, rng, root_ply: int = 0,
                 tt=None, use_tt: bool = True):
        self.s, self.me, self.deadline, self.rng = state, me, deadline, rng
        self.root_ply = root_ply                  # plies already played in the real game
        self.nodes = 0
        self.tt = tt if tt is not None else {}
        self.use_tt = use_tt
        self.killers = [[None, None] for _ in range(MAX_DEPTH + 2)]
        self.history = [[0] * HIST_SIZE for _ in range(3)]

    # -- move ordering --------------------------------------------------------------------------

    def _hot_cells(self, p):
        """Cells where p completes a line (win) and cells holding the opponent's last gap (block)."""
        own = self.s.own
        q = 3 - p
        k1 = self.s.k - 1
        win, block = set(), set()
        for ln in self.s.lines:
            n_p = n_q = 0
            gap_p = gap_q = -1
            for i in ln:
                o = own[i]
                if o == p:
                    n_p += 1; gap_q = i
                elif o == q:
                    n_q += 1; gap_p = i
                else:
                    gap_p = gap_q = i
            if n_p == k1:
                win.add(gap_p)
            if n_q == k1:
                block.add(gap_q)
        return win, block

    def order(self, p, moves, tt_move, ply):
        win, block = self._hot_cells(p)
        k0, k1 = self.killers[ply] if ply < len(self.killers) else (None, None)
        hist = self.history[p]

        def score(m):
            if m == tt_move:
                return 1 << 40
            d = m[1]
            if d in win:
                return 1 << 39
            if d in block:
                return (1 << 38) + m[2]
            if m == k0:
                return 1 << 37
            if m == k1:
                return 1 << 36
            return hist[_move_index(m)]

        moves.sort(key=score, reverse=True)
        return moves

    # -- search ---------------------------------------------------------------------------------

    def negamax(self, depth, alpha, beta, p, ply):
        """Value of the position for p (the player to move)."""
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            raise _Timeout
        if self.root_ply + ply >= constants.MAX_PLIES:
            return 0                                  # ply cap reached without a line: draw
        s = self.s
        if depth == 0:
            v = evaluate(s, self.me)
            return v if p == self.me else -v

        # Transposition table (skipped near the ply cap, where the draw rule depends on the ply).
        use_tt = self.use_tt and self.root_ply + ply + depth < constants.MAX_PLIES
        key = tt_move = None
        alpha0 = alpha
        if use_tt:
            key = s.key(p)
            e = self.tt.get(key)
            if e is not None:
                e_depth, e_val, e_flag, tt_move = e
                if e_depth >= depth:
                    # Stored mate scores are relative to the node; convert to this ply.
                    if e_val > MATE_BOUND:
                        e_val -= ply
                    elif e_val < -MATE_BOUND:
                        e_val += ply
                    if e_flag == EXACT:
                        return e_val
                    if e_flag == LOWER:
                        if e_val > alpha:
                            alpha = e_val
                    elif e_val < beta:
                        beta = e_val
                    if alpha >= beta:
                        return e_val

        moves = s.moves(p)
        if not moves:
            if s.allow_moves:
                return -WIN_SCORE + ply               # board moves on: no legal move loses
            if not s.moves(3 - p):
                return 0                              # nobody can place: draw ("exhausted")
            # board moves off: p passes; the pass counts as a ply
            return -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1)

        self.order(p, moves, tt_move, ply)
        best = -float("inf")
        best_move = None
        for m in moves:
            tok = s.do(p, m)
            w = s.winner_after(p, m)
            if w == p:
                v = WIN_SCORE - ply - 1
            elif w:
                v = -WIN_SCORE + ply + 1
            else:
                try:
                    v = -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1)
                except _Timeout:
                    s.undo(p, m, tok)
                    raise
            s.undo(p, m, tok)
            if v > best:
                best = v
                best_move = m
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        # Beta cutoff: remember the quiet move that caused it.
                        if ply < len(self.killers) and self.killers[ply][0] != m:
                            self.killers[ply][1] = self.killers[ply][0]
                            self.killers[ply][0] = m
                        self.history[p][_move_index(m)] += depth * depth
                        break

        if use_tt:
            if best <= alpha0:
                flag = UPPER
            elif best >= beta:
                flag = LOWER
            else:
                flag = EXACT
            sv = best
            if sv > MATE_BOUND:
                sv += ply
            elif sv < -MATE_BOUND:
                sv -= ply
            if len(self.tt) >= TT_MAX_ENTRIES:
                self.tt.clear()
            self.tt[key] = (depth, sv, flag, best_move)
        return best

    def root(self, depth, order):
        """Search every root move to `depth`. Returns (best value, best move, re-sorted order).

        If time runs out during this iteration, raises _Timeout carrying the best move among the
        root moves that were fully searched (order[0], the previous best, is always searched
        first, so any completed move that beats it is genuinely better).
        """
        p = self.me
        alpha, beta = -float("inf"), float("inf")
        scored = []
        for m in order:
            tok = self.s.do(p, m)
            try:
                w = self.s.winner_after(p, m)
                if w == p:
                    v = WIN_SCORE
                elif w:
                    v = -WIN_SCORE
                else:
                    v = -self.negamax(depth - 1, -beta, -alpha, 3 - p, 1)
            except _Timeout:
                self.s.undo(p, m, tok)
                if scored:
                    best_v, best_m = max(scored, key=lambda t: t[0])
                    raise _PartialTimeout(best_v, best_m)
                raise
            self.s.undo(p, m, tok)
            scored.append((v, m))
            if v > alpha:
                alpha = v
        scored.sort(key=lambda t: -t[0])              # best move first for the next iteration
        return scored[0][0], scored[0][1], [m for _, m in scored]


class _PartialTimeout(_Timeout):
    """Timeout after at least one root move was fully searched in the unfinished iteration."""

    def __init__(self, value, move):
        super().__init__()
        self.value, self.move = value, move


def search(state: FastState, me: int, deadline: float, rng, root_ply: int = 0, tt=None,
           use_tt: bool = True, max_depth: int | None = None):
    """Return (best move tuple, depth reached, nodes searched).

    root_ply = plies already played; the search never looks past MAX_PLIES (draw).
    """
    order = state.moves(me)
    order = [order[i] for i in rng.permutation(len(order))]   # random tie-breaks
    best, done = None, 0
    sr = Searcher(state, me, deadline, rng, root_ply, tt, use_tt)
    # Root ordering for depth 1: winning moves first, then blocks (stable: keeps random ties).
    sr.order(me, order, None, 0)
    limit = max(1, min(MAX_DEPTH, constants.MAX_PLIES - root_ply))
    if max_depth is not None:
        limit = min(limit, max_depth)
    for depth in range(1, limit + 1):
        try:
            val, mv, order = sr.root(depth, order)
        except _PartialTimeout as e:
            # Use the partial iteration only if it does not run into a forced loss we have
            # not confirmed for the old best move.
            if best is None or e.value > -MATE_BOUND:
                best = e.move
            break
        except _Timeout:
            break
        best, done = mv, depth
        if abs(val) >= MATE_BOUND:                    # forced win or loss found: stop
            break
    if best is None:                                  # not even depth 1 finished
        best = safe_move(state, me, order)
    return best, done, sr.nodes


def safe_move(state: FastState, me: int, order):
    """Emergency move: a winning move, else one that does not lose at once, else any."""
    fallback = None
    for m in order:
        tok = state.do(me, m)
        w = state.winner_after(me, m)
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
        self.zobrist = make_zobrist(np.random.default_rng(424))
        self.tt = {}                      # transposition table, kept across moves of one game

    def _current_ply(self, player):
        """Plies played before this move. step() runs on every one of our turns (a pass counts
        as a ply but only happens once we can never place again), so exactly 2 plies separate
        two of our calls: P1 moves at plies 0, 2, 4...; P2 at 1, 3, 5..."""
        return 2 * self._turns + player - 1

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        ply = self._current_ply(player)
        self._turns += 1
        state = FastState(board, reserves, self.zobrist)
        mv, depth, nodes = search(state, player, start + TIME_BUDGET, self.rng, ply, self.tt)
        if self.debug:
            print(f"[student] ply {ply} depth {depth} nodes {nodes} "
                  f"time {time.perf_counter() - start:.2f}s")
        src, d, s = mv
        move = Move(None if src < 0 else (src // BS, src % BS), (d // BS, d % BS), s)
        legal = get_valid_moves(board, reserves, player)
        return move if move in legal else legal[0]    # safety net: never play an illegal move
