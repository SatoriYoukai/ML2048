"""
2048 Game Engine for Machine Learning Training
High-performance numpy-based implementation
"""
import numpy as np
from typing import Tuple, Optional
from enum import IntEnum


class Action(IntEnum):
    """Actions available in 2048"""
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class Game2048:
    """
    2048 Game Engine
    
    State representation: 4x4 numpy array with tile values (0 for empty)
    Actions: UP(0), RIGHT(1), DOWN(2), LEFT(3)
    """
    
    def __init__(self, seed: Optional[int] = None):
        self.size = 4
        self.board = np.zeros((self.size, self.size), dtype=np.int32)
        self.score = 0
        self.done = False
        
        if seed is not None:
            np.random.seed(seed)
        
        # Add initial two tiles
        self._add_random_tile()
        self._add_random_tile()
    
    def reset(self) -> np.ndarray:
        """Reset game to initial state"""
        self.board = np.zeros((self.size, self.size), dtype=np.int32)
        self.score = 0
        self.done = False
        self._add_random_tile()
        self._add_random_tile()
        return self.board.copy()
    
    def step(self, action: int) -> Tuple[np.ndarray, int, bool, dict]:
        """
        Execute action and return (state, reward, done, info)
        
        Args:
            action: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
            
        Returns:
            state: 4x4 board after action
            reward: score increase from this move
            done: whether game is over
            info: additional information
        """
        if self.done:
            return self.board.copy(), 0, True, {"valid_move": False}
        
        old_board = self.board.copy()
        old_score = self.score
        
        # Execute move
        moved = self._move(action)
        
        if not moved:
            # Invalid move - board didn't change
            return self.board.copy(), 0, self.done, {"valid_move": False}
        
        # Add new tile after valid move
        self._add_random_tile()
        
        # Calculate reward as score increase
        reward = self.score - old_score
        
        # Check if game is over
        self.done = self._is_game_over()
        
        info = {
            "valid_move": True,
            "max_tile": int(np.max(self.board)),
            "empty_cells": int(np.sum(self.board == 0))
        }
        
        return self.board.copy(), reward, self.done, info
    
    def get_valid_actions(self) -> list:
        """Return list of valid actions that would change the board"""
        valid = []
        for action in range(4):
            if self._can_move(action):
                valid.append(action)
        return valid
    
    def _move(self, action: int) -> bool:
        """
        Execute a move and return whether board changed
        
        Strategy: Rotate board so all moves become "left" moves,
        then rotate back
        """
        # Rotate board to make all directions work like LEFT.
        # Action labels: UP(0), RIGHT(1), DOWN(2), LEFT(3). LEFT needs no
        # rotation, so the rotation count is (action + 1) % 4.
        k = (action + 1) % 4
        rotated = np.rot90(self.board, k=k)
        moved, new_board, score_increase = self._move_left(rotated)
        
        if moved:
            self.board = np.rot90(new_board, k=-k)
            self.score += score_increase
        
        return moved
    
    def _move_left(self, board: np.ndarray) -> Tuple[bool, np.ndarray, int]:
        """
        Move and merge tiles to the left
        Returns: (moved, new_board, score_increase)
        """
        new_board = np.zeros_like(board)
        score_increase = 0
        moved = False
        
        for i in range(self.size):
            # Extract non-zero tiles from this row
            row = board[i, :]
            non_zero = row[row != 0]
            
            if len(non_zero) == 0:
                continue
            
            # Merge tiles
            merged = []
            skip = False
            for j in range(len(non_zero)):
                if skip:
                    skip = False
                    continue
                
                if j + 1 < len(non_zero) and non_zero[j] == non_zero[j + 1]:
                    # Merge two equal tiles
                    merged_value = non_zero[j] * 2
                    merged.append(merged_value)
                    score_increase += merged_value
                    skip = True
                else:
                    merged.append(non_zero[j])
            
            # Place merged tiles at the beginning of the row
            new_board[i, :len(merged)] = merged
            
            # Check if anything changed
            if not np.array_equal(board[i, :], new_board[i, :]):
                moved = True
        
        return moved, new_board, score_increase
    
    def _can_move(self, action: int) -> bool:
        """Check if a move is valid (changes the board)"""
        k = (action + 1) % 4
        rotated = np.rot90(self.board, k=k)
        moved, _, _ = self._move_left(rotated)
        return moved
    
    def _add_random_tile(self) -> bool:
        """Add a random tile (2 or 4) to an empty cell"""
        empty_cells = list(zip(*np.where(self.board == 0)))
        
        if not empty_cells:
            return False
        
        # Choose random empty cell
        i, j = empty_cells[np.random.randint(len(empty_cells))]
        
        # 90% chance for 2, 10% chance for 4
        self.board[i, j] = 2 if np.random.random() < 0.9 else 4
        
        return True
    
    def _is_game_over(self) -> bool:
        """Check if no valid moves remain"""
        # If there are empty cells, game is not over
        if np.any(self.board == 0):
            return False
        
        # Check if any adjacent tiles can merge
        for i in range(self.size):
            for j in range(self.size):
                current = self.board[i, j]
                # Check right
                if j < self.size - 1 and self.board[i, j + 1] == current:
                    return False
                # Check down
                if i < self.size - 1 and self.board[i + 1, j] == current:
                    return False
        
        return True
    
    def render(self, mode: str = 'human') -> Optional[str]:
        """Render the game board"""
        if mode == 'human':
            print(f"\nScore: {self.score}")
            print("+" + "------+" * self.size)
            for i in range(self.size):
                row_str = "|"
                for j in range(self.size):
                    val = self.board[i, j]
                    if val == 0:
                        row_str += "      |"
                    else:
                        row_str += f"{val:5} |"
                print(row_str)
                print("+" + "------+" * self.size)
            print()
        elif mode == 'ansi':
            # Return string representation
            output = f"Score: {self.score}\n"
            for i in range(self.size):
                for j in range(self.size):
                    val = self.board[i, j]
                    output += f"{val:5} " if val > 0 else "    . "
                output += "\n"
            return output
    
    def get_board_log2(self) -> np.ndarray:
        """
        Get board with log2 transformation for neural network input
        Empty cells (0) -> 0, tile with value 2^k -> k
        """
        board_log = np.zeros_like(self.board, dtype=np.float32)
        mask = self.board > 0
        board_log[mask] = np.log2(self.board[mask])
        return board_log
    
    def clone(self) -> 'Game2048':
        """Create a deep copy of the game state"""
        new_game = Game2048.__new__(Game2048)
        new_game.size = self.size
        new_game.board = self.board.copy()
        new_game.score = self.score
        new_game.done = self.done
        return new_game


if __name__ == "__main__":
    # Simple test
    game = Game2048(seed=42)
    game.render()
    
    print("Testing random moves:")
    for _ in range(10):
        valid_actions = game.get_valid_actions()
        if not valid_actions:
            print("Game Over!")
            break
        
        action = np.random.choice(valid_actions)
        action_names = ["UP", "RIGHT", "DOWN", "LEFT"]
        state, reward, done, info = game.step(action)
        
        print(f"Action: {action_names[action]}, Reward: {reward}, Max Tile: {info['max_tile']}")
        game.render()
        
        if done:
            print("Game Over!")
            break
