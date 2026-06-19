"""Smoke tests for PPO components."""
import numpy as np
import torch

from agents.ppo.agent import PPOAgent
from agents.ppo.networks import build_actor_critic


def _dummy_rollout(n=16):
    obs_shape = (16, 4, 4)
    return {
        "states": np.random.rand(n, *obs_shape).astype(np.float32),
        "actions": np.random.randint(0, 4, size=n).astype(np.int64),
        "rewards": np.random.rand(n).astype(np.float32),
        "dones": np.zeros(n, dtype=np.float32),
        "values": np.zeros(n, dtype=np.float32),
        "logprobs": np.zeros(n, dtype=np.float32),
        "valid_masks": np.ones((n, 4), dtype=np.bool_),
        "last_value": 0.0,
    }


def test_actor_critic_output_shapes():
    x = torch.randn(2, 16, 4, 4)
    for arch in ("mlp", "cnn", "transformer"):
        net = build_actor_critic(arch)
        logits, values = net(x)
        assert logits.shape == (2, 4)
        assert values.shape == (2,)


def test_ppo_select_action_from_game():
    from env.game_2048 import Game2048
    agent = PPOAgent(arch="cnn", device="cpu", seed=0)
    game = Game2048(seed=42)
    action = agent.select_action(game)
    assert 0 <= action <= 3


def test_ppo_update():
    agent = PPOAgent(arch="mlp", batch_size=8, n_epochs=1,
                     device="cpu", seed=0)
    metrics = agent.update(_dummy_rollout(16))
    assert "policy_loss" in metrics
    assert "value_loss" in metrics
    assert agent.train_steps == 16


def test_ppo_save_and_load(tmp_path):
    agent = PPOAgent(arch="mlp", device="cpu", seed=0)
    path = str(tmp_path / "ppo.pt")
    agent.save(path, extra={"step": 100})
    agent2 = PPOAgent(arch="mlp", device="cpu")
    payload = agent2.load(path)
    assert payload["step"] == 100
