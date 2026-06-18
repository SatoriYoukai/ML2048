"""Unit tests for 2048 game engine"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from env.game_2048 import Game2048, Action
from env.wrapper import Env2048


def test_init():
    """Test game initialization"""
    game = Game2048(seed=42)
    # Board should have exactly 2 non-zero tiles
    assert np.sum(game.board != 0) == 2
    # All non-zero tiles should be 2 or 4
    non_zero = game.board[game.board != 0]
    assert all(v in [2, 4] for v in non_zero)
    print("✓ test_init passed")


def test_move_left():
    """Test left move merging"""
    game = Game2048(seed=0)
    # Set up a known board state
    game.board = np.array([
        [2, 2, 4, 4],
        [2, 0, 0, 2],
        [4, 4, 4, 4],
        [0, 0, 0, 2]
    ], dtype=np.int32)
    
    game._move(Action.LEFT)
    
    expected = np.array([
        [4, 8, 0, 0],
        [4, 0, 0, 0],
        [8, 8, 0, 0],
        [2, 0, 0, 0]
    ], dtype=np.int32)
    
    assert np.array_equal(game.board, expected), f"\nGot:\n{game.board}\nExpected:\n{expected}"
    print("✓ test_move_left passed")


def test_move_right():
    """Test right move merging"""
    game = Game2048(seed=0)
    game.board = np.array([
        [2, 2, 4, 4],
        [2, 0, 0, 2],
        [4, 4, 4, 4],
        [2, 0, 0, 0]
    ], dtype=np.int32)
    
    game._move(Action.RIGHT)
    
    expected = np.array([
        [0, 0, 4, 8],
        [0, 0, 0, 4],
        [0, 0, 8, 8],
        [0, 0, 0, 2]
    ], dtype=np.int32)
    
    assert np.array_equal(game.board, expected), f"\nGot:\n{game.board}\nExpected:\n{expected}"
    print("✓ test_move_right passed")


def test_move_up():
    """Test up move merging"""
    game = Game2048(seed=0)
    game.board = np.array([
        [2, 4, 0, 2],
        [2, 4, 0, 0],
        [4, 0, 0, 2],
        [4, 0, 0, 2]
    ], dtype=np.int32)
    
    game._move(Action.UP)
    
    expected = np.array([
        [4, 8, 0, 4],
        [8, 0, 0, 2],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ], dtype=np.int32)
    
    assert np.array_equal(game.board, expected), f"\nGot:\n{game.board}\nExpected:\n{expected}"
    print("✓ test_move_up passed")


def test_move_down():
    """Test down move merging"""
    game = Game2048(seed=0)
    game.board = np.array([
        [2, 4, 0, 2],
        [2, 4, 0, 0],
        [4, 0, 0, 2],
        [4, 0, 0, 2]
    ], dtype=np.int32)
    
    game._move(Action.DOWN)
    
    expected = np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [4, 0, 0, 2],
        [8, 8, 0, 4]
    ], dtype=np.int32)
    
    assert np.array_equal(game.board, expected), f"\nGot:\n{game.board}\nExpected:\n{expected}"
    print("✓ test_move_down passed")


def test_score_calculation():
    """Test score increases correctly on merges"""
    game = Game2048(seed=0)
    game.board = np.array([
        [2, 2, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ], dtype=np.int32)
    game.score = 0
    
    game._move(Action.LEFT)
    assert game.score == 4, f"Expected score 4, got {game.score}"
    print("✓ test_score_calculation passed")


def test_game_over():
    """Test game over detection"""
    game = Game2048(seed=0)
    # Fill board with no possible merges
    game.board = np.array([
        [2, 4, 2, 4],
        [4, 2, 4, 2],
        [2, 4, 2, 4],
        [4, 2, 4, 2]
    ], dtype=np.int32)
    
    assert game._is_game_over() == True
    print("✓ test_game_over passed")


def test_not_game_over_with_merges():
    """Test that game is not over when merges exist"""
    game = Game2048(seed=0)
    game.board = np.array([
        [2, 4, 2, 4],
        [4, 2, 4, 2],
        [2, 4, 2, 4],
        [4, 2, 4, 4]  # Last two can merge
    ], dtype=np.int32)
    
    assert game._is_game_over() == False
    print("✓ test_not_game_over_with_merges passed")


def test_valid_actions():
    """Test valid action detection"""
    game = Game2048(seed=0)
    game.board = np.array([
        [2, 4, 2, 4],
        [4, 2, 4, 2],
        [2, 4, 2, 4],
        [4, 2, 4, 2]
    ], dtype=np.int32)
    
    assert game.get_valid_actions() == []
    print("✓ test_valid_actions passed")


def test_env_encoding():
    """Test one-hot encoding"""
    env = Env2048()
    env.game.board = np.array([
        [2, 0, 0, 0],
        [0, 4, 0, 0],
        [0, 0, 8, 0],
        [0, 0, 0, 16]
    ], dtype=np.int32)
    
    obs = env._get_observation()
    
    # Shape should be (16, 4, 4)
    assert obs.shape == (16, 4, 4), f"Got shape {obs.shape}"
    
    # Check encoding
    assert obs[1, 0, 0] == 1.0  # 2 = 2^1, channel 1
    assert obs[2, 1, 1] == 1.0  # 4 = 2^2, channel 2
    assert obs[3, 2, 2] == 1.0  # 8 = 2^3, channel 3
    assert obs[4, 3, 3] == 1.0  # 16 = 2^4, channel 4
    
    # Empty cells should be in channel 0
    assert obs[0, 0, 1] == 1.0
    assert obs[0, 0, 2] == 1.0
    
    # Each cell should have exactly one channel active
    assert np.all(obs.sum(axis=0) == 1.0)
    print("✓ test_env_encoding passed")


def test_env_step():
    """Test environment step interface"""
    env = Env2048()
    obs = env.reset()
    
    assert obs.shape == (16, 4, 4)
    
    # Take a step
    obs, reward, done, info = env.step(0)
    assert obs.shape == (16, 4, 4)
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert "score" in info
    print("✓ test_env_step passed")


def test_clone():
    """Test game cloning"""
    game = Game2048(seed=42)
    clone = game.clone()
    
    # Modify original
    game.step(0)
    
    # Clone should be unchanged
    assert not np.array_equal(game.board, clone.board) or game.score != clone.score
    print("✓ test_clone passed")


def test_full_game():
    """Test playing a complete random game"""
    game = Game2048(seed=123)
    moves = 0
    
    while not game.done:
        valid = game.get_valid_actions()
        if not valid:
            break
        action = np.random.choice(valid)
        game.step(action)
        moves += 1
        
        # Safety limit
        if moves > 10000:
            break
    
    assert game.done or moves > 10000
    assert game.score > 0
    print(f"✓ test_full_game passed (moves={moves}, score={game.score}, max_tile={np.max(game.board)})")


if __name__ == "__main__":
    test_init()
    test_move_left()
    test_move_right()
    test_move_up()
    test_move_down()
    test_score_calculation()
    test_game_over()
    test_not_game_over_with_merges()
    test_valid_actions()
    test_env_encoding()
    test_env_step()
    test_clone()
    test_full_game()
    
    print("\n✅ All tests passed!")
