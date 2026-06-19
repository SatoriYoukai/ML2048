"""Unit tests for DQN agent components."""
import numpy as np
import pytest
import torch

from agents.dqn.networks import DQN_CNN, DQN_MLP, DQN_Transformer, build_network
from agents.dqn.replay import ReplayBuffer, PrioritizedReplayBuffer
from agents.dqn.agent import DQNAgent
from env.wrapper import Env2048


@pytest.fixture
def obs_shape():
    return (16, 4, 4)


class TestNetworks:
    def test_cnn_output_shape(self, obs_shape):
        net = DQN_CNN()
        x = torch.randn(2, *obs_shape)
        out = net(x)
        assert out.shape == (2, 4)

    def test_mlp_output_shape(self, obs_shape):
        net = DQN_MLP()
        x = torch.randn(2, *obs_shape)
        out = net(x)
        assert out.shape == (2, 4)

    def test_transformer_output_shape(self, obs_shape):
        net = DQN_Transformer()
        x = torch.randn(2, *obs_shape)
        out = net(x)
        assert out.shape == (2, 4)

    def test_build_network(self):
        for arch in ("cnn", "mlp", "transformer"):
            net = build_network(arch, dueling=True)
            assert net is not None

    def test_no_dueling(self, obs_shape):
        net = DQN_CNN(dueling=False)
        x = torch.randn(1, *obs_shape)
        assert net(x).shape == (1, 4)


class TestReplayBuffer:
    def test_push_and_sample(self, obs_shape):
        buf = ReplayBuffer(100, obs_shape)
        for _ in range(50):
            s = np.random.rand(*obs_shape).astype(np.float32)
            ns = np.random.rand(*obs_shape).astype(np.float32)
            buf.push(s, 1, 0.5, ns, False)
        assert len(buf) == 50
        batch = buf.sample(16)
        assert batch[0].shape == (16, *obs_shape)
        assert batch[1].shape == (16,)

    def test_prioritized_buffer(self, obs_shape):
        buf = PrioritizedReplayBuffer(100, obs_shape)
        for _ in range(50):
            s = np.random.rand(*obs_shape).astype(np.float32)
            ns = np.random.rand(*obs_shape).astype(np.float32)
            buf.push(s, 0, 1.0, ns, False)
        batch = buf.sample(16)
        assert len(batch) == 7  # (s, a, r, ns, d, indices, weights)
        assert batch[6].shape == (16,)


class TestDQNAgent:
    def test_select_action_from_game(self):
        from env.game_2048 import Game2048
        agent = DQNAgent(arch="cnn", device="cpu", seed=0)
        game = Game2048(seed=42)
        action = agent.select_action(game)
        assert 0 <= action <= 3

    def test_train_step(self, obs_shape):
        agent = DQNAgent(arch="cnn", batch_size=8, buffer_size=50,
                         device="cpu", seed=0)
        # Fill buffer
        for _ in range(50):
            s = np.random.rand(*obs_shape).astype(np.float32)
            ns = np.random.rand(*obs_shape).astype(np.float32)
            agent.remember(s, np.random.randint(4), 1.0, ns, False)
        loss = agent.learn()
        assert loss is not None and loss >= 0.0

    def test_save_and_load(self, tmp_path, obs_shape):
        agent = DQNAgent(arch="cnn", device="cpu", seed=0)
        path = str(tmp_path / "test.pt")
        agent.save(path, extra={"step": 1000})
        agent2 = DQNAgent(arch="cnn", device="cpu")
        payload = agent2.load(path)
        assert payload["step"] == 1000
