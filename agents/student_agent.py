"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (get_valid_moves, execute_move, check_endgame,
                     copy_state, top_view, LINES)
import constants
import time


class _SearchDeadlineReached(Exception):
    """Stop search when timeout, keep last completed result"""


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up the agent once at the start of each game."""
        super().__init__()
        self.name = "StudentAgent"
        self._turns = 0
        self.completed_depth = 0
        self.nodes_searched = 0
        self._deadline = 0.0
        self._player = 0

    def _check_time(self):
        if time.perf_counter() >= self._deadline:
            raise _SearchDeadlineReached

    def _evaluate(self, board):
        """score = sum of line scores, counting only top pieces.
        for n pieces and the rest empty: ours +10**(n-1), theirs -10**(n-1).
        score 0 if empty lines, lines with both colours, or has a blocked square
        """
        owners, _ = top_view(board)
        score = 0
        for line in LINES[constants.WIN_LENGTH]:
            mine = theirs = 0
            blocked = False
            for r, c in line:
                owner = owners[r, c]
                if owner == constants.OBSTACLE:
                    blocked = True
                    break
                if owner == self._player:
                    mine += 1
                elif owner == 3 - self._player:
                    theirs += 1
            if not blocked:
                if mine and not theirs:
                    score += 10 ** (mine - 1)
                elif theirs and not mine:
                    score -= 10 ** (theirs - 1)
        return score

    def _search(self, board, reserves, to_move, ply, depth, alpha, beta, distance):
        self._check_time()
        self.nodes_searched += 1
        # Higher scores to quicker wins and losses that happen later
        over, winner, _ = check_endgame(board, reserves, to_move, ply)
        if over:
            if winner == self._player:
                return 1_000_000 - distance
            if winner == 3 - self._player:
                return -1_000_000 + distance
            return 0
        if depth == 0:
            return self._evaluate(board)

        moves = get_valid_moves(board, reserves, to_move)
        if not moves:
            return self._search(board, reserves, 3 - to_move, ply + 1,
                                depth - 1, alpha, beta, distance + 1)
        maximizing = to_move == self._player
        best = -float("inf") if maximizing else float("inf")
        for move in moves:
            self._check_time()
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board, child_reserves, to_move, move)
            value = self._search(child_board, child_reserves, 3 - to_move,
                                 ply + 1, depth - 1, alpha, beta, distance + 1)
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            # Skip the other moves here: cannot change the earlier choice
            if alpha >= beta:
                break
        return best

    def step(self, board, reserves, player, opponent):
        """Choose a legal move within the time limit."""
        start = time.perf_counter()
        self._deadline = start + max(0.0, constants.STEP_TIME_LIMIT - 0.3)
        self._player = player
        self.completed_depth = 0
        self.nodes_searched = 0
        ply = 2 * self._turns + player - 1
        self._turns += 1
        moves = get_valid_moves(board, reserves, player)
        # If no search depth finishes in time, return first legal move
        best_move = moves[0]
        try:
            for depth in range(1, constants.MAX_PLIES - ply + 1):
                iteration_move = moves[0]
                iteration_score = -float("inf")
                alpha = -float("inf")
                for move in moves:
                    self._check_time()
                    child_board, child_reserves = copy_state(board, reserves)
                    execute_move(child_board, child_reserves, player, move)
                    score = self._search(child_board, child_reserves, opponent,
                                         ply + 1, depth - 1, alpha, float("inf"), 1)
                    if score > iteration_score:
                        iteration_score, iteration_move = score, move
                    alpha = max(alpha, iteration_score)
                self._check_time()
                # Save best move after finishing the search at this depth
                best_move = iteration_move
                self.completed_depth = depth
                if abs(iteration_score) >= 1_000_000 - constants.MAX_PLIES:
                    break
        except _SearchDeadlineReached:
            pass
        return best_move
