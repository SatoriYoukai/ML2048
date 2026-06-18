"""
Greedy baseline agent for 2048
Picks the action that yields the highest immediate merge reward.
"""
from typing import Optional
import numpy as np

from agents.base import BaseAgent
from env.game_2048 import Game2048


class GreedyAgent(BaseAgent):
    """
    One-step lookahead: simulate each valid action (without spawning a
    random tile) and pick the one giving the largest score increase.
    Ties are broken randomly.
    """
    
    name = "greedy"
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
    
    def select_action(self, game: Game2048) -> int:
        valid = game.get_valid_actions()
        if not valid:
            return int(self.rng.integers(0, 4))
        
        best_reward = -1
        best_actions = []
        
        for action in valid:
            sim = game.clone()
            score_before = sim.score
            # _move only moves/merges, no random tile spawn -> deterministic
            sim._move(action)
            reward = sim.score - score_before
            
            if reward > best_reward:
                best_reward = reward
                best_actions = [action]
            elif reward == best_reward:
                best_actions.append(action)
        
        return int(self.rng.choice(best_actions))
