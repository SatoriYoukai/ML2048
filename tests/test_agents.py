"""Smoke tests for baseline agents."""
import numpy as np
import pytest

from agents import RandomAgent, GreedyAgent, ExpectimaxAgent
from env.game_2048 import Game2048
from eval.evaluate import run_episode


@pytest.mark.parametrize("agent_factory", [
    lambda: RandomAgent(seed=0),
    lambda: GreedyAgent(seed=0),
    lambda: ExpectimaxAgent(depth=2, chance_sample_size=2, seed=0),
])
def test_agent_returns_valid_action(agent_factory):
    agent = agent_factory()
    game = Game2048(seed=42)
    a = agent.select_action(game)
    assert isinstance(a, int)
    assert 0 <= a <= 3


@pytest.mark.parametrize("agent_factory", [
    lambda: RandomAgent(seed=1),
    lambda: GreedyAgent(seed=1),
])
def test_agent_finishes_episode(agent_factory):
    res = run_episode(agent_factory(), seed=1, max_steps=2000,
                      record_trajectory=False)
    assert res.steps > 0
    assert res.score >= 0
    assert res.max_tile >= 2


def test_expectimax_finishes_short_episode():
    # Keep depth small to stay fast in tests
    agent = ExpectimaxAgent(depth=2, chance_sample_size=2, seed=0)
    res = run_episode(agent, seed=0, max_steps=300,
                      record_trajectory=False)
    assert res.steps > 0
    assert res.score >= 0


def test_greedy_beats_random_on_average():
    """Greedy should clearly outperform random on a small batch."""
    rand_scores = [run_episode(RandomAgent(seed=s), seed=s,
                               max_steps=2000,
                               record_trajectory=False).score
                   for s in range(5)]
    greedy_scores = [run_episode(GreedyAgent(seed=s), seed=s,
                                 max_steps=2000,
                                 record_trajectory=False).score
                     for s in range(5)]
    assert np.mean(greedy_scores) > np.mean(rand_scores)
