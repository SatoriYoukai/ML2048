"""
Expectimax baseline agent for 2048

Treats the game as a player-vs-chance tree:
  - MAX node: agent picks the action maximizing expected utility.
  - CHANCE node: environment spawns a tile (90% '2', 10% '4') uniformly
    over empty cells.

A heuristic evaluates non-terminal leaf states. The heuristic combines
(weights from the well-known Yiyuan Lee 2048 AI):
  - empty cells (more is better)
  - monotonicity along rows/columns
  - smoothness (small log2 diffs between neighbors)
  - max tile in corner bonus
"""
from typing import Optional, Tuple
import math
import numpy as np

from agents.base import BaseAgent
from env.game_2048 import Game2048


# Default heuristic weights (commonly used in 2048 AIs)
W_EMPTY = 2.7
W_MONO = 1.0
W_SMOOTH = 0.1
W_MAX_CORNER = 1.0


class ExpectimaxAgent(BaseAgent):
    """
    Expectimax search with depth-limited lookahead.
    
    depth counts plies: each player ply (MAX) followed by one chance ply
    consumes 2 from the depth budget. A larger depth means stronger but
    slower play.
    
    chance_sample_size limits the number of empty cells expanded at chance
    nodes (when there are many empties early game). Set to 0 to expand all.
    """
    
    name = "expectimax"
    
    def __init__(self,
                 depth: int = 3,
                 chance_sample_size: int = 4,
                 seed: Optional[int] = None,
                 w_empty: float = W_EMPTY,
                 w_mono: float = W_MONO,
                 w_smooth: float = W_SMOOTH,
                 w_max_corner: float = W_MAX_CORNER):
        self.depth = depth
        self.chance_sample_size = chance_sample_size
        self.rng = np.random.default_rng(seed)
        self.w_empty = w_empty
        self.w_mono = w_mono
        self.w_smooth = w_smooth
        self.w_max_corner = w_max_corner
    
    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def select_action(self, game: Game2048) -> int:
        valid = game.get_valid_actions()
        if not valid:
            return int(self.rng.integers(0, 4))
        
        best_value = -math.inf
        best_actions = []
        
        for action in valid:
            sim = game.clone()
            sim._move(action)  # deterministic: no tile spawn here
            # After our move it's the chance node's turn
            value = self._chance_value(sim, self.depth - 1)
            if value > best_value:
                best_value = value
                best_actions = [action]
            elif value == best_value:
                best_actions.append(action)
        
        return int(self.rng.choice(best_actions))
    
    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _max_value(self, game: Game2048, depth: int) -> float:
        """Player's turn: maximize over valid actions."""
        if depth <= 0 or game.done:
            return self._heuristic(game.board)
        
        valid = game.get_valid_actions()
        if not valid:
            return self._heuristic(game.board)
        
        best = -math.inf
        for action in valid:
            sim = game.clone()
            sim._move(action)
            v = self._chance_value(sim, depth - 1)
            if v > best:
                best = v
        return best
    
    def _chance_value(self, game: Game2048, depth: int) -> float:
        """Environment's turn: weighted average over tile spawns."""
        if depth <= 0 or game.done:
            return self._heuristic(game.board)
        
        empty_cells = list(zip(*np.where(game.board == 0)))
        if not empty_cells:
            # No room to spawn. Game effectively continues with player turn.
            return self._max_value(game, depth)
        
        # Optional sub-sampling for speed when there are many empties.
        if self.chance_sample_size > 0 and len(empty_cells) > self.chance_sample_size:
            idx = self.rng.choice(len(empty_cells),
                                  size=self.chance_sample_size,
                                  replace=False)
            sampled = [empty_cells[i] for i in idx]
        else:
            sampled = empty_cells
        
        n = len(sampled)
        total = 0.0
        for (i, j) in sampled:
            for tile_val, prob in ((2, 0.9), (4, 0.1)):
                sim = game.clone()
                sim.board[i, j] = tile_val
                # After spawn, check if game ended right there
                sim.done = sim._is_game_over()
                v = self._max_value(sim, depth - 1)
                total += prob * v
        return total / n
    
    # ------------------------------------------------------------------
    # Heuristic
    # ------------------------------------------------------------------
    def _heuristic(self, board: np.ndarray) -> float:
        log_board = self._log2_board(board)
        empty = float(np.sum(board == 0))
        
        empty_score = self.w_empty * empty
        mono_score = self.w_mono * self._monotonicity(log_board)
        smooth_score = self.w_smooth * self._smoothness(log_board)
        corner_score = self.w_max_corner * self._max_corner_bonus(board, log_board)
        
        return empty_score + mono_score + smooth_score + corner_score
    
    @staticmethod
    def _log2_board(board: np.ndarray) -> np.ndarray:
        log_board = np.zeros_like(board, dtype=np.float32)
        mask = board > 0
        log_board[mask] = np.log2(board[mask])
        return log_board
    
    @staticmethod
    def _monotonicity(log_board: np.ndarray) -> float:
        """
        Reward boards whose rows/cols are monotonic in some direction.
        For each axis, accumulate scores in both increasing and decreasing
        directions and take the better one.
        """
        totals = [0.0, 0.0, 0.0, 0.0]  # left, right, up, down
        size = log_board.shape[0]
        
        # Horizontal: compare consecutive cells in each row
        for i in range(size):
            for j in range(size - 1):
                cur, nxt = log_board[i, j], log_board[i, j + 1]
                if cur > nxt:
                    totals[0] += nxt - cur  # decreasing left->right penalizes left dir
                else:
                    totals[1] += cur - nxt
        # Vertical: compare consecutive cells in each column
        for j in range(size):
            for i in range(size - 1):
                cur, nxt = log_board[i, j], log_board[i + 1, j]
                if cur > nxt:
                    totals[2] += nxt - cur
                else:
                    totals[3] += cur - nxt
        
        return max(totals[0], totals[1]) + max(totals[2], totals[3])
    
    @staticmethod
    def _smoothness(log_board: np.ndarray) -> float:
        """
        Penalize large differences between adjacent log2 values.
        Returned as a non-positive number (closer to 0 is smoother).
        """
        size = log_board.shape[0]
        smoothness = 0.0
        for i in range(size):
            for j in range(size):
                v = log_board[i, j]
                if v == 0:
                    continue
                if j + 1 < size and log_board[i, j + 1] > 0:
                    smoothness -= abs(v - log_board[i, j + 1])
                if i + 1 < size and log_board[i + 1, j] > 0:
                    smoothness -= abs(v - log_board[i + 1, j])
        return smoothness
    
    @staticmethod
    def _max_corner_bonus(board: np.ndarray, log_board: np.ndarray) -> float:
        """Bonus equal to log2(max_tile) if max tile sits in any corner."""
        max_val = board.max()
        if max_val == 0:
            return 0.0
        size = board.shape[0]
        corners = [(0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1)]
        if any(board[i, j] == max_val for (i, j) in corners):
            return float(log_board.max())
        return 0.0
