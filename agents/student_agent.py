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

TIME_BUDGET = 1.85                        # seconds per step; the limit is 2.0
MAX_DEPTH = 30
WIN_SCORE = 1_000_000                     # |score| of a decided game; a faster win scores higher
MATE_ZONE = WIN_SCORE - 1000              # scores beyond this are wins / losses
TT_MAX = 300_000                          # transposition-table entries kept (memory limit 500 MB)
EVAL_MAX = 300_000                        # cached leaf evaluations kept
EXACT, LOWER, UPPER = 0, 1, 2

# Evaluation weights 
WEIGHTS = {
    "attack": 1.0,                        # how much our own lines count
    "defense": 1.0,
    "line": {4: (0, 1, 8, 60, 0), 3: (0, 2, 40, 0)},   # value by own top pieces in an open line
    "soft_cover": 0.45,                   # factor per enemy small/medium in the line that we can cover
    "soft_stuck": 0.12,                   # ... that we cannot cover with the pieces we have
    "win_next": 4000,                     # side to move can complete a line now
    "double": 1500,                       # side not to move still has 2+ completion cells
    "contempt": 40,                       # size of the draw score (its sign depends on the position)
    "fork": 120,                          # a cell that would turn two of our lines into threats
    "fork_tempo": 1.5,                    # ... worth more for the side to move
    "unblockable": 2000,                  # single threat the side to move cannot block
    "draw_ahead": 20,                     # root score above which a draw is bad for us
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


# PART 2a - evaluate (used when large is removed)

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
    lines_me, lines_op = [], []                   # (completion square, line) of each threat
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
                if _can_fill_x(st, me, c, ln, tm, L, M, S):   # exact test
                    fill_me |= c
                    lines_me.append((c, ln))
        if nb and not (a & L):
            f = 1.0
            if na:
                f = (sc if big_op else ss) ** na
            theirs += w[nb] * f
            if nb == k1:
                c = ln & ~b
                if _can_fill_x(st, opp, c, ln, to, L, M, S):  # exact test
                    fill_op |= c
                    lines_op.append((c, ln))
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
        elif fill_op and not _can_block_x(st, me, lines_op, tm, to, L, M, S):   # exact test
            score -= W["unblockable"]             # they win next turn whatever we do
    else:
        if fill_op:
            score -= W["win_next"]
        elif fill_me.bit_count() >= 2:
            score += W["double"]
        elif fill_me and not _can_block_x(st, opp, lines_me, to, tm, L, M, S):  # exact test
            score += W["unblockable"]             # we win next turn whatever they do
    return score


def _can_block(st, d, threats, top_d, top_a, L, M, S):
    """Quick test: can defender d stop every listed threat (completion square, line) of the
    attacker with one move: a piece onto the square, or covering an attacker piece in the line?
    It does not play the moves, so it can be wrong about uncovering. Not used by the search;
    _can_block_x below is the exact version."""
    res, pm = st.res[d], st.pm[d]
    for cell, line in threats:
        if _can_fill(st, d, cell, 0, top_d, L, M, S):
            continue
        covered = False
        for i in st.BITS[top_a & line & ~L]:
            need = 2 if M >> i & 1 else 1             # a medium needs a large, a small a medium+
            bit = 1 << i
            if any(res[s] for s in range(need, 3)):
                covered = True
                break
            if st.allow_moves:
                movable = pm[2] | (pm[1] & ~L) if need == 1 else pm[2]
                if top_d & movable & ~bit:
                    covered = True
                    break
        if not covered:
            return False
    return True


# PART 2b - evaluate (strategic_eval) (used when small or medium is removed)

SW = {"line": 20, "insecure": 0.6, "threat": 60, "fork": 120, "fork_no_large": 0.25,
      "reserve": (2, 5, 10), "pinned": 40, "to_move": 1.5}
REPEAT_AHEAD, REPEAT_MARGIN = 20, 10        # when ahead by more than 20, a repeated position loses 10
USE_PVS, USE_EXTENSION = True, False        # principal-variation search on; threat extension off
EXTENSION_RESERVE_LIMIT = 4                 # extension (when on): only once both reserves together hold 4 pieces or fewer


def _top_size(i, L, M):
    b = 1 << i
    return 2 if L & b else (1 if M & b else 0)


def strategic_eval(st, me, to_move):
    """Score of the position from `me`'s point of view, `to_move` to play (higher = better for me).

    For each side: pieces in open lines (a piece the other side can cover counts less),
    threats and fork squares (more for the side to move), pieces still in reserve, minus
    pieces that cannot move without uncovering an enemy line. Returns our total minus theirs.
    """
    pm, res, lines = st.pm, st.res, st.lines
    t1, t2, L, M = st.tops()
    vis = (0, t1, t2)
    BITS = st.BITS
    large = (0, pm[1][2], pm[2][2])
    pin = [0, 0, 0]
    seen = multi = 0                            # cells holding two or more pieces
    for m in (pm[1][0], pm[1][1], pm[1][2], pm[2][0], pm[2][1], pm[2][2]):
        multi |= seen & m
        seen |= m
    for owner in (1, 2):
        for i in BITS[vis[owner] & multi]:
            s = _top_size(i, L, M)
            under = 0
            for x in range(s - 1, -1, -1):
                if pm[1][x] >> i & 1:
                    under = 1
                    break
                if pm[2][x] >> i & 1:
                    under = 2
                    break
            if under and under != owner and st.has_line(vis[under] | (1 << i)):
                pin[owner] |= 1 << i
    biggest = [-1, -1, -1]
    large_available = [False, False, False]
    for side in (1, 2):
        if res[side][2] or (large[side] & ~pin[side]):
            biggest[side] = 2
            large_available[side] = True
            continue
        best = 1 if res[side][1] else 0 if res[side][0] else -1
        if best < 1:
            for i in BITS[vis[side] & ~pin[side]]:
                s = _top_size(i, L, M)
                if s > best:
                    best = s
                    if best == 1:
                        break
        biggest[side] = best
    secure = [0, large[1], large[2]]
    for side in (1, 2):
        limit = biggest[3 - side]
        mine = vis[side] & ~large[side]
        if limit <= 1 and mine:
            for i in BITS[mine]:
                if _top_size(i, L, M) >= limit:
                    secure[side] |= 1 << i
    f = SW["insecure"]
    occupancy = [0.0, 0.0, 0.0]
    threats = [0, 0, 0]
    twos = ([], [], [])
    for line in lines:
        for side in (1, 2):
            if line & large[3 - side]:
                continue
            mine = vis[side]
            held = line & mine
            if not held:
                continue
            count = held.bit_count()
            safe = (line & secure[side]).bit_count()
            occupancy[side] += safe + f * (count - safe)
            if count == 3:
                hole = (line & ~mine).bit_length() - 1
                hb = 1 << hole
                hole_size = 2 if L & hb else 1 if M & hb else 0 if (pm[1][0] | pm[2][0]) & hb else -1
                takeable = any(res[side][s] for s in range(hole_size + 1, 3))
                if not takeable:
                    for i in BITS[mine & ~line & ~pin[side]]:
                        if _top_size(i, L, M) > hole_size:
                            takeable = True
                            break
                if takeable:
                    threats[side] += 1
            elif count == 2:
                twos[side].append(line)
    totals = [0.0, 0.0, 0.0]
    for side in (1, 2):
        forks = 0
        pl = twos[side]
        if len(pl) >= 2:
            cross = 0
            for a in range(len(pl)):
                for b in range(a + 1, len(pl)):
                    cross |= pl[a] & pl[b] & ~vis[side]
            forks = min(2, cross.bit_count())
        pressure = threats[side] * SW["threat"]
        if forks:
            pressure += forks * SW["fork"] * (1.0 if large_available[side] else SW["fork_no_large"])
        if to_move == side:
            pressure *= SW["to_move"]
        rw = SW["reserve"]
        totals[side] = (occupancy[side] * SW["line"] + pressure + res[side][0] * rw[0]
                        + res[side][1] * rw[1] + res[side][2] * rw[2]
                        - pin[side].bit_count() * SW["pinned"])
    return int(totals[me] - totals[3 - me])


def repeat_adjust(v):
    """Score of a repeated position, from our point of view: lowered by REPEAT_MARGIN when we
    are ahead, but never below REPEAT_AHEAD; unchanged when we are not ahead or the game is
    decided."""
    if v <= REPEAT_AHEAD or v >= MATE_ZONE:
        return v
    return REPEAT_AHEAD if v <= REPEAT_AHEAD + REPEAT_MARGIN else v - REPEAT_MARGIN


def repeat_window(low, high):
    """Search window to use under a repeated position, so that after repeat_adjust the result
    is exact inside (low, high) and a correct bound outside it."""
    raw_low = min(low + REPEAT_MARGIN, MATE_ZONE - 1) if REPEAT_AHEAD <= low < MATE_ZONE else low
    if high <= REPEAT_AHEAD:
        raw_high = high
    elif high + REPEAT_MARGIN < MATE_ZONE:
        raw_high = high + REPEAT_MARGIN
    else:
        raw_high = max(high, MATE_ZONE)
    return raw_low, raw_high


def removed_size(st, p):
    """The size removed at setup: the one of which p owns only 2 pieces in all; -1 if unclear."""
    counts = [st.res[p][s] + st.pm[p][s].bit_count() for s in range(3)]
    low = [s for s in range(3) if counts[s] == min(counts)]
    return low[0] if len(low) == 1 else -1


def can_win_next(st, q):
    """Quick test: can q complete a line with its next move? Only checks piece sizes, so it can
    be wrong about uncovering. Used by the root safety filter when small or medium is removed."""
    t1, t2, L, M = st.tops()
    tq = t1 if q == 1 else t2
    S = st.pm[1][0] | st.pm[2][0]
    k1 = st.k - 1
    for ln in st.lines:
        a = tq & ln
        if a.bit_count() == k1 and _can_fill(st, q, ln & ~a, ln, tq, L, M, S):
            return True
    return False


# Exact threat tests (used when large is removed): candidate moves are played and checked,
# so a piece lifted off a line, or off an enemy piece, is handled correctly

def _moves_to(st, p, dmask):
    """p's legal moves whose destination is in dmask (same encoding as FastState.moves)."""
    pm = st.pm
    L = pm[1][2] | pm[2][2]
    M = pm[1][1] | pm[2][1]
    S = pm[1][0] | pm[2][0]
    free = FULL & ~st.obst & dmask
    fit = (free & ~(L | M | S), free & ~(L | M), free & ~L)
    BITS = st.BITS
    res = st.res[p]
    mv = []
    for s in (LARGE, MEDIUM, SMALL):
        if res[s] > 0:
            for d in BITS[fit[s]]:
                mv.append((-1, d, s, 1 << d))
    if st.allow_moves:
        own = pm[p]
        tops_by_size = (own[0] & ~(L | M), own[1] & ~L, own[2])
        for s in (LARGE, MEDIUM, SMALL):
            f = fit[s]
            if not f:
                continue
            for src in BITS[tops_by_size[s]]:
                sb = 1 << src
                for d in BITS[f & ~sb]:
                    mv.append((src, d, s, sb | (1 << d)))
    return mv


def _win_moves(st, q, first_only=False):
    """q's moves that win at once (exact: each candidate is played and checked)."""
    t1, t2, L, _ = st.tops()
    tq = t1 if q == 1 else t2
    k1 = st.k - 1
    targets = 0
    for ln in st.lines:
        a = tq & ln
        if a.bit_count() == k1:
            targets |= ln & ~a
    targets &= ~L
    if not targets:
        return []
    out = []
    for m in _moves_to(st, q, targets):
        st.do(q, m)
        w = st.winner_after(q, m)
        st.undo(q, m)
        if w == q:
            out.append(m)
            if first_only:
                break
    return out


def _can_fill_x(st, q, cell_bit, line, top_q, L, M, S):
    """q has a legal move onto cell_bit that (line != 0) wins at once, or (line == 0) does not
    lose at once. A placement from the reserve can never uncover anything, so it counts at once."""
    if cell_bit & L:
        return False
    res = st.res[q]
    if cell_bit & M:
        need = 2
    elif cell_bit & S:
        need = 1
    else:
        need = 0
    for s in range(need, 3):
        if res[s]:
            return True
    if not st.allow_moves:
        return False
    opp = 3 - q
    d = (cell_bit & -cell_bit).bit_length() - 1
    pm = st.pm[q]
    movable = (pm[0] & ~(L | M), pm[1] & ~L, pm[2])      # top pieces of q by size
    under = (0, S, M | S)                                 # cells where a piece of size s has one below
    cand = []
    for s in range(2, need - 1, -1):
        srcs = top_q & movable[s] & ~cell_bit
        # nothing below it and not in the line: lifting it uncovers nothing, so it counts
        if srcs & ~under[s] & ~line:
            return True
        cand.append((s, srcs))
    for s, srcs in cand:
        for src in st.BITS[srcs]:
            m = (src, d, s, (1 << src) | cell_bit)
            st.do(q, m)
            w = st.winner_after(q, m)
            st.undo(q, m)
            if (w == q) if line else (w != opp):
                return True
    return False


def _can_block_x(st, d, threats, top_d, top_a, L, M, S):
    """Can defender d stop the attacker's threats with one move (without uncovering an
    attacker line)? Only defender moves onto cells that every attacker win depends on (its
    src, its dest and the lines through them) are tried: other moves cannot stop them all.""" 
    a = 3 - d
    wm = _win_moves(st, a)
    if not wm:
        return True
    gaps = 0
    for m in wm:
        gaps |= 1 << m[1]
    if gaps & (gaps - 1) == 0 and not gaps & L:
        # only one winning cell: a reserve piece the attacker can never cover blocks it
        # (a placement lifts nothing, so it cannot uncover anything)
        rd = st.res[d]
        if rd[LARGE]:
            return True
        if rd[MEDIUM] and not gaps & M:
            ra = st.res[a]
            if not ra[LARGE] and not st.pm[a][LARGE]:
                return True
    rel = []
    cl = st.cell_lines
    t1, t2, _, _ = st.tops()
    ta = t1 if a == 1 else t2
    k1 = st.k - 1
    for m in wm:
        db = 1 << m[1]
        r = db
        for ln in cl[m[1]]:                   # only the lines this win completes
            if (ta & ln & ~db).bit_count() == k1:
                r |= ln
        if m[0] >= 0:
            r |= 1 << m[0]
            for ln in cl[m[0]]:
                r |= ln
        rel.append(r)
    inter = FULL
    for r in rel:
        inter &= r
    # a defender move can only stop an attacker win through the cell it lands on, so only
    # moves landing on a cell that every attacker win depends on are played
    for m in _moves_to(st, d, inter):
        st.do(d, m)
        try:
            if st.winner_after(d, m) != a and not _still_wins(st, a, wm, m[0]):
                return True
        finally:
            st.undo(d, m)
    return False


def _still_wins(st, a, wm, src_d):
    """After a defender move (already played): can the attacker still win at once?
    After a placement (src_d < 0), only the attacker's old winning moves wm need checking.
    After a board move, a new attacker win can appear (the defender may have broken its own
    line), so every attacker move is checked."""
    if src_d >= 0:
        return bool(_win_moves(st, a, True))
    for m in wm:
        if st.is_legal(a, m):
            st.do(a, m)
            w = st.winner_after(a, m)
            st.undo(a, m)
            if w == a:
                return True
    return False


def can_win_next_x(st, q):
    """q has a real winning move (exact)."""
    return bool(_win_moves(st, q, True))


# PART 3 - search

class Searcher:
    """Iterative-deepening alpha-beta in negamax form.

    Scores: a win is WIN_SCORE minus its distance, so a faster win scores higher.
    A draw scores -contempt for us; search() sets contempt from the position.
    Move ordering: transposition-table move, moves that complete our line, moves that block
    theirs, two killer moves per ply, then history. The transposition table persists between
    moves of a game.
    """

    def __init__(self, state, me, deadline, root_ply, tt, history, ecache=None, strategic=False):
        self.s, self.me, self.deadline = state, me, deadline
        self.strategic = strategic               # True: small/medium removed
        self.root_ply = root_ply
        self.tt = tt
        self.hist = history                       # keys of positions seen in the real game
        self.path = set()                         # keys on the current search line
        self.killers = [[None, None] for _ in range(MAX_DEPTH + 2)]
        self.hist_h = [{}, {}, {}]               # history heuristic
        self.nodes = 0
        self.contempt = 0 if strategic else WEIGHTS["contempt"]
        self.ecache = {} if ecache is None else ecache   # leaf evaluations by position key

    def draw(self, p):
        return -self.contempt if p == self.me else self.contempt

    def leaf(self, p, key):
        v = self.ecache.get(key)
        if v is None:
            v = (strategic_eval(self.s, self.me, p) if self.strategic
                 else evaluate(self.s, self.me, p))
            if len(self.ecache) > EVAL_MAX:
                self.ecache.clear()
            self.ecache[key] = v
        return v if p == self.me else -v

    def negamax(self, depth, alpha, beta, p, ply, ext=0):
        """Value of the position for p (the player to move)."""
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() > self.deadline:
            raise _Timeout
        st = self.s
        abs_ply = self.root_ply + ply
        if abs_ply >= constants.MAX_PLIES:
            return self.draw(p)                   # ply cap reached without a line
        key = st.key(p)
        if self.strategic:
            if key in self.hist:                  # seen earlier in the game: repeat penalty
                me_view = p == self.me
                lo, hi = (alpha, beta) if me_view else (-beta, -alpha)
                rlo, rhi = repeat_window(lo, hi)
                a2, b2 = (rlo, rhi) if me_view else (-rhi, -rlo)
                v = self.node(depth, a2, b2, p, ply, ext, key, abs_ply)
                vr = repeat_adjust(v if me_view else -v)
                return vr if me_view else -vr
        elif key in self.path or key in self.hist:
            return self.draw(p)                   # repetition: treat as a draw
        return self.node(depth, alpha, beta, p, ply, ext, key, abs_ply)

    def node(self, depth, alpha, beta, p, ply, ext, key, abs_ply):
        st = self.s
        if depth <= 0:
            # threat extension (off): search one ply more if only the opponent can win next move
            if USE_EXTENSION and ext < 2 and abs_ply + 1 < constants.MAX_PLIES and (
                    sum(st.res[1]) + sum(st.res[2]) <= EXTENSION_RESERVE_LIMIT) and (
                    can_win_next(st, 3 - p) and not can_win_next(st, p)):
                depth, ext = 1, ext + 1
            else:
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
            return -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1, ext)   # pass

        moves = self.order(p, moves, tt_move, ply)
        kl = self.killers[ply]
        self.path.add(key)
        best, best_m = -float("inf"), None
        try:
            for idx, m in enumerate(moves):
                st.do(p, m)
                try:
                    w = st.winner_after(p, m)
                    if w == p:
                        v = WIN_SCORE - ply - 1
                    elif w:
                        v = -WIN_SCORE + ply + 1
                    elif USE_PVS and idx and alpha + 1 < beta:   # principal-variation search
                        v = -self.negamax(depth - 1, -alpha - 1, -alpha, 3 - p, ply + 1, ext)
                        if alpha < v < beta:
                            v = -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1, ext)
                    else:
                        v = -self.negamax(depth - 1, -beta, -alpha, 3 - p, ply + 1, ext)
                finally:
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


def search(state, me, deadline, rng, root_ply=0, tt=None, history=None, ecache=None, strategic=False):
    """Return (best move tuple, depth reached, nodes searched)."""
    order = state.moves(me)
    order = [order[i] for i in rng.permutation(len(order))]   # random tie-breaks
    # root safety: drop moves after which the opponent completes a line at once
    safe = []
    for m in order:
        state.do(me, m)
        w = state.winner_after(me, m)
        if w == me:
            state.undo(me, m)
            return m, 0, 0
        if w == 0 and not (can_win_next if strategic else can_win_next_x)(state, 3 - me):
            safe.append(m)
        state.undo(me, m)
    if safe:
        order = safe
    tt = {} if tt is None else tt
    e = tt.get(state.key(me))
    if e is not None and e[3] in order:           # last search's best move first
        order.remove(e[3])
        order.insert(0, e[3])
    best, done = None, 0
    sr = Searcher(state, me, deadline, root_ply, tt, history or set(), ecache, strategic)
    if not strategic:                             # draw score depends on who is ahead now
        root_eval = evaluate(state, me, me)
        ahead = WEIGHTS["draw_ahead"]
        sr.contempt = (WEIGHTS["contempt"] if root_eval > ahead
                       else -WEIGHTS["contempt"] if root_eval < -ahead else 5)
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
        self._strategic = None            # True with small/medium removed (set on the first move)
        self.last_depth = 0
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
        if self._strategic is None:               # choose the scoring once, fixed for the game
            self._strategic = removed_size(state, player) in (0, 1)
        mv, depth, nodes = search(state, player, start + TIME_BUDGET, self.rng, ply,
                                  self.tt, self.history, self.ecache, self._strategic)
        self.last_depth = depth
        state.do(player, mv)
        self.history.add(state.key(opponent))
        if self.debug:
            print(f"[student] ply {ply} depth {depth} nodes {nodes} "
                  f"time {time.perf_counter() - start:.2f}s")
        src, d, s, _ = mv
        move = Move(None if src < 0 else (src // BS, src % BS), (d // BS, d % BS), s)
        legal = get_valid_moves(board, reserves, player)
        return move if move in legal else legal[0]    # safety net: never play an illegal move
