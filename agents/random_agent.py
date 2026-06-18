"""
Random baseline agent for 2048
Picks a uniformly random valid action each step.
"""
from typing import Optional
import numpy as np

from agents.base import BaseAgent
from env.game_2048 import Game2048


class RandomAgent(BaseAgent):
    """
    Selects a uniformly random action among the currently valid actions.
    Falls back to a random action in [0,3] if no valid action exists
    (which only happens at terminal states).
    """
    
    name = "random"
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
    
    def select_action(self, game: Game2048) -> int:
        valid = game.get_valid_actions()
        if not valid:
            return int(self.rng.integers(0, 4))
        return int(self.rng.choice(valid))
