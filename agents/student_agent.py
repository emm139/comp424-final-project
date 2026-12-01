"""Student agent: edit ONLY this file.
"""
from __future__ import annotations

import time

import numpy as np

import constants
from agents.agent import Agent
from helpers import Move, LINES, get_valid_moves
from store import register_agent

BS = constants.BOARD_SIZE                 # 4
NCELL = BS * BS                           # 16 cells, cell i = r * 4 + c, bit i of a mask
FULL = (1 << NCELL) - 1
SMALL, MEDIUM, LARGE = constants.SMALL, constants.MEDIUM, constants.LARGE
OBST = constants.OBSTACLE

TIME_BUDGET = 1.7                         # seconds per step; the limit is 2.0
MAX_DEPTH = 30
WIN_SCORE = 1_000_000                     # |score| of a decided game; a faster win scores higher
MATE_ZONE = WIN_SCORE - 1000              # scores beyond this are wins / losses
TT_MAX = 300_000                          # transposition-table entries kept (memory limit 500 MB)
EVAL_MAX = 300_000                        # cached leaf evaluations kept
EXACT, LOWER, UPPER = 0, 1, 2

# Evaluation weights 
WEIGHTS = {
    "attack": 1.25,                      
    "defense": 1.0,
    "line": {4: (0, 1, 8, 60, 0), 3: (0, 2, 40, 0)},   # value by own top pieces in an open line
    "soft_cover": 0.45,                   # factor per enemy small/medium in the line that we can cover
    "soft_stuck": 0.12,                   # ... that we cannot cover with the pieces we have
    "win_next": 4000,                     # side to move can complete a line now
    "double": 1500,                       # side not to move still has 2+ completion cells
    "contempt": 40,                       # a draw (ply cap, no placements, repetition) is this bad
    "fork": 120,                          # a cell that would turn two of our lines into threats
    "fork_tempo": 1.5,                    # ... worth more for the side to move
}


class _Timeout(Exception):
    """Raised inside the search when the time budget is used up."""


class _PartialTimeout(_Timeout):
    """Timeout after at least one root move of the unfinished iteration was fully searched."""

    def __init__(self, value, move):
        super().__init__()
        self.value, self.move = value, move


# Tables, built once per process 
_T = {}


def _tables():
    """BITS[mask] = cell indices of the set bits; ZC/ZR/ZS = Zobrist keys."""
    if not _T:
        _T["BITS"] = [[i for i in range(NCELL) if (m >> i) & 1] for m in range(1 << NCELL)]
        rng = np.random.default_rng(424_2026)

        def r64():
            return int(rng.integers(0, 1 << 62)) << 2 | int(rng.integers(0, 4))
        _T["ZC"] = [[[r64() for _ in range(NCELL)] for _ in range(3)] for _ in range(3)]
        _T["ZR"] = [[[r64() for _ in range(4)] for _ in range(3)] for _ in range(3)]
        _T["ZS"] = [0, r64(), r64()]
    return _T


# PART 1 - FastState 
# pm[p][s] is a 16-bit mask of the cells where player p has a piece of size s.
# A move is a tuple (src, dest, size, xmask): src = -1 for a placement from the reserve, else
# the cell the piece leaves; xmask = the bits to flip in pm[p][size] to play or undo it.

class FastState:
    """The position as bitboards, with an incremental Zobrist hash."""

    def __init__(self, board, reserves):
        T = _tables()
        self.BITS, self.ZC, self.ZR, self.ZS = T["BITS"], T["ZC"], T["ZR"], T["ZS"]
        self.pm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.obst = 0
        for r in range(BS):
            for c in range(BS):
                i = r * BS + c
                if board[r, c, 0] == OBST:
                    self.obst = 1 << i
                    continue
                for s in range(3):
                    o = int(board[r, c, s])
                    if o:
                        self.pm[o][s] |= 1 << i
        self.res = [[0, 0, 0], [int(x) for x in reserves[1]], [int(x) for x in reserves[2]]]
        self.k = constants.WIN_LENGTH                 # read at runtime: the rules are set per game
        self.allow_moves = constants.ALLOW_MOVES
        self.lines = [sum(1 << (r * BS + c) for r, c in ln) for ln in LINES[self.k]]
        self.lines = [m for m in self.lines if not m & self.obst]   # lines through the obstacle never win
        # cell_lines[i]: the live lines through cell i (only these can change when i changes)
        self.cell_lines = [[ln for ln in self.lines if ln >> i & 1] for i in range(NCELL)]
        h = 0
        for p in (1, 2):
            for s in range(3):
                for i in self.BITS[self.pm[p][s]]:
                    h ^= self.ZC[p][s][i]
                h ^= self.ZR[p][s][self.res[p][s]]
        self.h = h

    def tops(self):
        """Return (top1, top2, L, M): masks of the cells topped by player 1 / player 2, and of
        the cells holding any large / any medium piece."""
        pm = self.pm
        L = pm[1][2] | pm[2][2]
        M = pm[1][1] | pm[2][1]
        nL = ~L
        nLM = ~(L | M)
        return (pm[1][2] | (pm[1][1] & nL) | (pm[1][0] & nLM),
                pm[2][2] | (pm[2][1] & nL) | (pm[2][0] & nLM), L, M)

    def moves(self, p):
        """All legal moves of player p, larger pieces first (they are usually the best)."""
        pm = self.pm
        t1, t2, L, M = self.tops()
        S = pm[1][0] | pm[2][0]
        free = FULL & ~self.obst
        fit = (free & ~(L | M | S), free & ~(L | M), free & ~L)   # where a piece of size s fits
        BITS = self.BITS
        res = self.res[p]
        mv = []
        for s in (LARGE, MEDIUM, SMALL):
            if res[s] > 0:
                for d in BITS[fit[s]]:
                    mv.append((-1, d, s, 1 << d))
        if self.allow_moves:
            own = pm[p]
            tops_by_size = (own[0] & ~(L | M), own[1] & ~L, own[2])   # p's top pieces of each size
            for s in (LARGE, MEDIUM, SMALL):
                f = fit[s]
                for src in BITS[tops_by_size[s]]:
                    sb = 1 << src
                    for d in BITS[f]:
                        mv.append((src, d, s, sb | (1 << d)))
        return mv

    def is_legal(self, p, m):
        """legality test for a move remembered from elsewhere (TT, killers)."""
        src, d, s, _ = m
        pm = self.pm
        t1, t2, L, M = self.tops()
        db = 1 << d
        if db & self.obst or db & L:
            return False
        if s < 2 and db & M:
            return False
        if s == 0 and db & (pm[1][0] | pm[2][0]):
            return False
        if src < 0:
            return self.res[p][s] > 0
        if not self.allow_moves:
            return False
        sb = 1 << src
        if s == 2:
            return bool(pm[p][2] & sb)
        if s == 1:
            return bool(pm[p][1] & sb and not L & sb)
        return bool(pm[p][0] & sb and not (L | M) & sb)

    def do(self, p, m):
        """Play move m for p in place."""
        src, d, s, x = m
        self.pm[p][s] ^= x
        z = self.ZC[p][s]
        if src < 0:
            r = self.res[p][s]
            self.res[p][s] = r - 1
            zr = self.ZR[p][s]
            self.h ^= z[d] ^ zr[r] ^ zr[r - 1]
        else:
            self.h ^= z[d] ^ z[src]

    def undo(self, p, m):
        """Take back move m of p."""
        src, d, s, x = m
        self.pm[p][s] ^= x
        z = self.ZC[p][s]
        if src < 0:
            r = self.res[p][s]
            self.res[p][s] = r + 1
            zr = self.ZR[p][s]
            self.h ^= z[d] ^ zr[r] ^ zr[r + 1]
        else:
            self.h ^= z[d] ^ z[src]

    def has_line(self, mask):
        for ln in self.lines:
            if mask & ln == ln:
                return True
        return False

    def winner(self, last):
        """Winner right after `last` moved, or 0. The other player is checked first (rule 26:
        uncovering the opponent's line loses even if you complete your own)."""
        t1, t2, _, _ = self.tops()
        if last == 1:
            return 2 if self.has_line(t2) else (1 if self.has_line(t1) else 0)
        return 1 if self.has_line(t1) else (2 if self.has_line(t2) else 0)

    def winner_after(self, p, m):
        """Winner right after p played m (already applied), or 0. Only lines through the two
        changed cells can change; valid when nobody had a line before the move (true at every
        searched node). Opponent first: a lifted piece can uncover the opponent's line."""
        t1, t2, _, _ = self.tops()
        tp, tq = (t1, t2) if p == 1 else (t2, t1)
        src, d = m[0], m[1]
        if src >= 0:
            for ln in self.cell_lines[src]:
                if tq & ln == ln:
                    return 3 - p
            for ln in self.cell_lines[src]:
                if tp & ln == ln:
                    return p
        for ln in self.cell_lines[d]:
            if tp & ln == ln:
                return p
        return 0

    def key(self, to_move):
        """64-bit Zobrist key of the position with `to_move` to play."""
        return self.h ^ self.ZS[to_move]


# PART 2 - evaluate (owner B)

def _can_fill(st, q, cell_bit, line, top_q, L, M, S):
    """Can player q put a piece on `cell_bit` right now without taking one from `line`?"""
    if cell_bit & L:
        return False                              # a large can never be covered
    res = st.res[q]
    pm = st.pm[q]
    spare = top_q & ~line                         # q's top pieces outside the line can move
    can_move = st.allow_moves
    if cell_bit & M:                              # need a large (a large is always on top)
        return res[2] > 0 or (can_move and bool(spare & pm[2]))
    if cell_bit & S:                              # need a medium or a large on top
        return res[2] > 0 or res[1] > 0 or (can_move and bool(spare & (pm[2] | (pm[1] & ~L))))
    return res[0] + res[1] + res[2] > 0 or (can_move and bool(spare))


def evaluate(st: FastState, me: int, to_move: int) -> float:
    """Score of a non-terminal position from `me`'s point of view (higher = better for me).

    1. Every open line: value by the number of our top pieces; a line with an enemy large is
       dead; an enemy small and medium in it counts as a partial block.
    2. Threats: a line missing one piece whose last cell can be filled now. The side to move
       with such a threat almost wins; the other side with 2+ distinct completion cells has a
       double threat.
    """
    W = WEIGHTS
    t1, t2, L, M = st.tops()
    pm = st.pm
    S = pm[1][0] | pm[2][0]
    opp = 3 - me
    top = (0, t1, t2)
    tm, to = top[me], top[opp]
    w = W["line"][st.k]
    k1 = st.k - 1
    sc, ss = W["soft_cover"], W["soft_stuck"]
    big_me = st.res[me][2] > 0 or (st.allow_moves and bool(tm & pm[me][2]))
    big_op = st.res[opp][2] > 0 or (st.allow_moves and bool(to & pm[opp][2]))
    mine = theirs = 0.0
    fill_me = fill_op = 0
    k2 = st.k - 2
    seen_me = fork_me = seen_op = fork_op = 0
    for ln in st.lines:
        a = tm & ln
        b = to & ln
        na = a.bit_count()
        nb = b.bit_count()
        if na == k2 and not b:                    # fork building blocks: k-2 of ours, rest free of them
            c = ln & ~a & ~L                      # cells we could still occupy in this line
            fork_me |= seen_me & c
            seen_me |= c
        if nb == k2 and not a:
            c = ln & ~b & ~L
            fork_op |= seen_op & c
            seen_op |= c
        if na and not (b & L):                    
            f = 1.0
            if nb:
                f = (sc if big_me else ss) ** nb
            mine += w[na] * f
            if na == k1:
                c = ln & ~a
                if _can_fill(st, me, c, ln, tm, L, M, S):
                    fill_me |= c
        if nb and not (a & L):
            f = 1.0
            if na:
                f = (sc if big_op else ss) ** na
            theirs += w[nb] * f
            if nb == k1:
                c = ln & ~b
                if _can_fill(st, opp, c, ln, to, L, M, S):
                    fill_op |= c
    score = W["attack"] * mine - W["defense"] * theirs
    if fork_me or fork_op:
        fw, ft = W["fork"], W["fork_tempo"]
        fm, fo = fork_me.bit_count() * fw, fork_op.bit_count() * fw
        if to_move == me:
            fm *= ft
        else:
            fo *= ft
        score += W["attack"] * fm - W["defense"] * fo
    if to_move == me:
        if fill_me:
            score += W["win_next"]
        elif fill_op.bit_count() >= 2:
            score -= W["double"]
    else:
        if fill_op:
            score -= W["win_next"]
        elif fill_me.bit_count() >= 2:
            score += W["double"]
    return score


# PART 3 - search

class Searcher:
    """Iterative-deepening alpha-beta in negamax form.

    Scores: a win is WIN_SCORE minus its distance.
    Draws score -contempt for us, so the agent keeps looking for a win.
    Move ordering: transposition-table move, then two killer moves per ply, then large pieces
    first. The transposition table persists between moves of a game.
    """

    def __init__(self, state, me, deadline, root_ply, tt, history, ecache=None):
        self.s, self.me, self.deadline = state, me, deadline
        self.root_ply = root_ply
        self.tt = tt
        self.hist = history                       # keys of positions seen in the real game
        self.path = set()                         # keys on the current search line
        self.killers = [[None, None] for _ in range(MAX_DEPTH + 2)]
        self.hist_h = [{}, {}, {}]               # history heuristic
        self.nodes = 0
        self.contempt = WEIGHTS["contempt"]
        self.ecache = {} if ecache is None else ecache   # leaf evaluations by position key

    def draw(self, p):
        return -self.contempt if p == self.me else self.contempt

    def leaf(self, p, key):
        v = self.ecache.get(key)
        if v is None:
            v = evaluate(self.s, self.me, p)
            if len(self.ecache) > EVAL_MAX:
                self.ecache.clear()
            self.ecache[key] = v
        return v if p == self.me else -v

    def negamax(self, depth, alpha, beta, p, ply):
        """Value of the position for p (the player to move)."""
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            raise _Timeout
        st = self.s
        abs_ply = self.root_ply + ply
        if abs_ply >= constants.MAX_PLIES:
            return self.draw(p)                   # ply cap reached without a line
        key = st.key(p)
        if key in self.path or key in self.hist:
            return self.draw(p)                   # repetition: treat as a draw
        if depth <= 0:
            return self.leaf(p, key)

        alpha0 = alpha
        tt_move = None
        e = self.tt.get(key)
        if e is not None:
            ed, ev, ef, tt_move = e
            if ed >= depth and abs_ply + depth < constants.MAX_PLIES:
                if ev > MATE_ZONE:
                    ev -= ply
                elif ev < -MATE_ZONE:
                    ev += ply
                if ef == EXACT:
                    return ev
                if ef == LOWER:
                    if ev > alpha:
                        alpha = ev
                elif ev < beta:
                    beta = ev
                if alpha >= beta:
                    return ev

        moves = st.moves(p)
        if not moves:
            if st.allow_moves:
                return -WIN_SCORE + ply           # board moves on: no legal move loses
            st_moves_opp = st.moves(3 - p)
            if not st_moves_opp:
                return self.draw(p)               # nobody can place: draw
            return -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1)   # pass

        moves = self.order(p, moves, tt_move, ply)
        kl = self.killers[ply]
        self.path.add(key)
        best, best_m = -float("inf"), None
        try:
            for m in moves:
                st.do(p, m)
                w = st.winner_after(p, m)
                if w == p:
                    v = WIN_SCORE - ply - 1
                elif w:
                    v = -WIN_SCORE + ply + 1
                else:
                    v = -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1)
                st.undo(p, m)
                if v > best:
                    best, best_m = v, m
                    if v > alpha:
                        alpha = v
                        if alpha >= beta:
                            if m != kl[0]:
                                kl[1] = kl[0]
                                kl[0] = m
                            hh = self.hist_h[p]
                            hh[m] = hh.get(m, 0) + depth * depth
                            break
        finally:
            self.path.discard(key)

        if len(self.tt) > TT_MAX:
            self.tt.clear()
        sv = best
        if sv > MATE_ZONE:
            sv += ply
        elif sv < -MATE_ZONE:
            sv -= ply
        flag = UPPER if best <= alpha0 else (LOWER if best >= beta else EXACT)
        self.tt[key] = (depth, sv, flag, best_m)
        return best

    def order(self, p, moves, tt_move, ply):
        """Sort moves: TT move, moves onto a cell that completes our line, moves onto the
        opponent's last gap, killers, then history credit."""
        st = self.s
        t1, t2, _, _ = st.tops()
        tp, tq = (t1, t2) if p == 1 else (t2, t1)
        k1 = st.k - 1
        win = block = 0
        for ln in st.lines:
            a = tp & ln
            if a.bit_count() == k1:
                win |= ln & ~a
            b = tq & ln
            if b.bit_count() == k1:
                block |= ln & ~b
        kl = self.killers[ply]
        k0, k1m = kl[0], kl[1]
        hh = self.hist_h[p]

        def score(m):
            if m == tt_move:
                return 1 << 40
            db = 1 << m[1]
            if db & win:
                return 1 << 39
            if db & block:
                return (1 << 38) + m[2]
            if m == k0:
                return 1 << 37
            if m == k1m:
                return 1 << 36
            return hh.get(m, 0)

        moves.sort(key=score, reverse=True)
        return moves

    def root(self, depth, order):
        """Search every root move to `depth`. Returns (best value, best move, re-sorted order)."""
        p, st = self.me, self.s
        alpha, beta = -float("inf"), float("inf")
        self.path = {st.key(p)}
        scored = []
        for m in order:
            st.do(p, m)
            try:
                w = st.winner_after(p, m)
                if w == p:
                    v = WIN_SCORE
                elif w:
                    v = -WIN_SCORE
                else:
                    v = -self.negamax(depth - 1, -beta, -alpha, 3 - p, 1)
            except _Timeout:
                st.undo(p, m)
                if scored:                       # order[0] was searched first
                    bv, bm = max(scored, key=lambda t: t[0])
                    raise _PartialTimeout(bv, bm)
                raise
            st.undo(p, m)
            scored.append((v, m))
            if v > alpha:
                alpha = v
        scored.sort(key=lambda t: -t[0])          # stable: earlier moves win ties
        return scored[0][0], scored[0][1], [m for _, m in scored]


def search(state, me, deadline, rng, root_ply=0, tt=None, history=None, ecache=None):
    """Return (best move tuple, depth reached, nodes searched)."""
    order = state.moves(me)
    order = [order[i] for i in rng.permutation(len(order))]   # random tie-breaks
    tt = {} if tt is None else tt
    e = tt.get(state.key(me))
    if e is not None and e[3] in order:           # last search's best move first
        order.remove(e[3])
        order.insert(0, e[3])
    best, done = None, 0
    sr = Searcher(state, me, deadline, root_ply, tt, history or set(), ecache)
    max_depth = max(1, min(MAX_DEPTH, constants.MAX_PLIES - root_ply))
    for depth in range(1, max_depth + 1):
        try:
            val, mv, order = sr.root(depth, order)
        except _PartialTimeout as e:
            if best is None or e.value > -MATE_ZONE:   # never switch into an unconfirmed loss
                best = e.move
            break
        except _Timeout:
            break
        best, done = mv, depth
        if abs(val) >= MATE_ZONE:                 # forced win or loss found: stop
            break
    if best is None:                              # not even depth 1 finished
        best = safe_move(state, me, order)
    return best, done, sr.nodes


def safe_move(state, me, order):
    """Emergency move: a winning move, else one that does not lose at once, else any."""
    fallback = None
    for m in order:
        state.do(me, m)
        w = state.winner(me)
        state.undo(me, m)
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
        self.tt = {}                      # transposition table, kept for the whole game
        self.history = set()              # positions seen in this game 
        self.ecache = {}                  # leaf evaluations, kept for the whole game
        _tables()                         # build the lookup tables now 

    def _current_ply(self, player):
        """Plies played before this move. step() runs on every one of our turns, so exactly 2 plies separate
        two of our calls: P1 moves at plies 0, 2, 4...; P2 at 1, 3, 5..."""
        return 2 * self._turns + player - 1

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        ply = self._current_ply(player)
        self._turns += 1
        state = FastState(board, reserves)
        self.history.add(state.key(player))
        mv, depth, nodes = search(state, player, start + TIME_BUDGET, self.rng, ply,
                                  self.tt, self.history, self.ecache)
        state.do(player, mv)
        self.history.add(state.key(opponent))
        if self.debug:
            print(f"[student] ply {ply} depth {depth} nodes {nodes} "
                  f"time {time.perf_counter() - start:.2f}s")
        src, d, s, _ = mv
        move = Move(None if src < 0 else (src // BS, src % BS), (d // BS, d % BS), s)
        legal = get_valid_moves(board, reserves, player)
        return move if move in legal else legal[0]    # safety net: never play an illegal move
