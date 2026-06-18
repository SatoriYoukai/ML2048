"""
Base agent interface for 2048
"""
from abc import ABC, abstractmethod
from env.game_2048 import Game2048


class BaseAgent(ABC):
    """
    Abstract base class for all 2048 agents.
    
    Subclasses must implement select_action(game) which returns
    an integer action in {0, 1, 2, 3} (UP, RIGHT, DOWN, LEFT).
    """
    
    name: str = "base"
    
    @abstractmethod
    def select_action(self, game: Game2048) -> int:
        """
        Choose an action given the current game state.
        
        Args:
            game: current Game2048 instance (read-only; clone if needed)
        Returns:
            action: integer in [0, 3]
        """
        raise NotImplementedError
    
    def reset(self) -> None:
        """Reset internal state between episodes (override if needed)."""
        pass
