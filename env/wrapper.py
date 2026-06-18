"""
Gym-style environment wrapper for 2048
Provides observation encoding suitable for neural networks
"""
import numpy as np
from typing import Tuple, Optional
from env.game_2048 import Game2048


# Minimal Gym-like space classes
class Discrete:
    """Discrete action space"""
    def __init__(self, n):
        self.n = n
    
    def sample(self):
        return np.random.randint(0, self.n)


class Box:
    """Continuous observation space"""
    def __init__(self, low, high, shape, dtype=np.float32):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype


class Env2048:
    """
    Gym-style wrapper for 2048 game
    
    Observation space: 4x4x16 one-hot encoded board
        - Channel k is 1 where a tile has value 2^k
        - Channel 0 represents empty cells
    Action space: Discrete(4) -> UP(0), RIGHT(1), DOWN(2), LEFT(3)
    """
    
    NUM_ACTIONS = 4
    BOARD_SIZE = 4
    NUM_CHANNELS = 16  # enough for tiles up to 2^15 = 32768
    
    def __init__(self, invalid_move_penalty: float = -1.0, 
                 reward_mode: str = "score"):
        """
        Args:
            invalid_move_penalty: penalty for attempting an invalid move
            reward_mode: 
                "score" - raw merge score
                "log2"  - log2(merge_score) for more stable training
                "dense" - score + bonus for empty cells
        """
        self.game = Game2048()
        self.invalid_move_penalty = invalid_move_penalty
        self.reward_mode = reward_mode
        self.total_steps = 0
        self.invalid_moves = 0
        
        # Gym-like spaces
        self.action_space = Discrete(self.NUM_ACTIONS)
        self.observation_space = Box(
            low=0.0, 
            high=1.0, 
            shape=(self.NUM_CHANNELS, self.BOARD_SIZE, self.BOARD_SIZE),
            dtype=np.float32
        )
    
    def reset(self) -> np.ndarray:
        """Reset environment and return initial observation"""
        self.game.reset()
        self.total_steps = 0
        self.invalid_moves = 0
        return self._get_observation()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take an action in the environment
        
        Args:
            action: integer in [0, 3]
            
        Returns:
            observation: one-hot encoded board (4x4x16)
            reward: float reward signal
            done: game over flag
            info: additional information
        """
        state, raw_reward, done, info = self.game.step(action)
        self.total_steps += 1
        
        if not info["valid_move"]:
            self.invalid_moves += 1
            reward = self.invalid_move_penalty
        else:
            reward = self._compute_reward(raw_reward)
        
        info["total_steps"] = self.total_steps
        info["invalid_moves"] = self.invalid_moves
        info["score"] = self.game.score
        
        return self._get_observation(), reward, done, info
    
    def get_valid_actions_mask(self) -> np.ndarray:
        """Return boolean mask of valid actions (for action masking)"""
        mask = np.zeros(self.NUM_ACTIONS, dtype=np.bool_)
        for action in self.game.get_valid_actions():
            mask[action] = True
        return mask
    
    def _get_observation(self) -> np.ndarray:
        """
        Encode board as one-hot tensor of shape (16, 4, 4)
        Channel-first format for PyTorch conv layers
        """
        return self.encode_board(self.game.board)
    
    @staticmethod
    def encode_board(board: np.ndarray) -> np.ndarray:
        """
        One-hot encode a 4x4 board into (16, 4, 4) tensor
        
        For each cell:
            - If empty (0): channel 0 is 1
            - If value is 2^k: channel k is 1
        """
        encoded = np.zeros((16, 4, 4), dtype=np.float32)
        
        for i in range(4):
            for j in range(4):
                val = board[i, j]
                if val == 0:
                    encoded[0, i, j] = 1.0
                else:
                    # log2(val) gives the channel index
                    channel = int(np.log2(val))
                    if channel < 16:
                        encoded[channel, i, j] = 1.0
        
        return encoded
    
    @staticmethod
    def encode_board_flat(board: np.ndarray) -> np.ndarray:
        """
        Encode board as flat vector for MLP input
        Uses log2 normalization: value / 15.0 (max is ~2^15)
        Returns: shape (16,) flat array
        """
        log_board = np.zeros(16, dtype=np.float32)
        flat = board.flatten()
        mask = flat > 0
        log_board[mask] = np.log2(flat[mask]) / 15.0
        return log_board
    
    def _compute_reward(self, raw_reward: int) -> float:
        """Compute reward based on reward mode"""
        if self.reward_mode == "score":
            return float(raw_reward)
        elif self.reward_mode == "log2":
            if raw_reward > 0:
                return float(np.log2(raw_reward))
            return 0.0
        elif self.reward_mode == "dense":
            # Score + bonus for empty cells
            empty_bonus = float(np.sum(self.game.board == 0)) * 0.1
            return float(raw_reward) + empty_bonus
        else:
            return float(raw_reward)
    
    @property
    def observation_shape(self) -> tuple:
        """Shape of observation tensor"""
        return (self.NUM_CHANNELS, self.BOARD_SIZE, self.BOARD_SIZE)
    
    @property
    def action_space_n(self) -> int:
        return self.NUM_ACTIONS
