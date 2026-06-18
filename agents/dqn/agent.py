"""
DQN agent for 2048.

Supports:
  - Double DQN target computation (reduces Q-value overestimation).
  - Optional Dueling network heads (set on the network itself).
  - Optional Prioritized Experience Replay.
  - Action masking: invalid moves are never selected (greedy or epsilon),
    which keeps the agent from wasting steps on no-op moves.

The agent implements ``select_action(game)`` from BaseAgent so it can be
dropped straight into eval/evaluate.py, while ``act`` / ``learn`` /
``update_target`` drive the training loop.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base import BaseAgent
from agents.dqn.networks import build_network
from agents.dqn.replay import ReplayBuffer, PrioritizedReplayBuffer
from env.game_2048 import Game2048
from env.wrapper import Env2048


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DQNAgent(BaseAgent):
    name = "dqn"

    def __init__(self,
                 arch: str = "cnn",
                 dueling: bool = True,
                 double_dqn: bool = True,
                 lr: float = 1e-4,
                 gamma: float = 0.99,
                 buffer_size: int = 100_000,
                 batch_size: int = 256,
                 prioritized: bool = False,
                 grad_clip: float = 10.0,
                 device: Optional[str] = None,
                 seed: Optional[int] = None):
        self.arch = arch
        self.gamma = gamma
        self.batch_size = batch_size
        self.double_dqn = double_dqn
        self.prioritized = prioritized
        self.grad_clip = grad_clip
        self.device = torch.device(device or default_device())

        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.obs_shape = (Env2048.NUM_CHANNELS,
                          Env2048.BOARD_SIZE, Env2048.BOARD_SIZE)

        self.online = build_network(arch, dueling=dueling).to(self.device)
        self.target = build_network(arch, dueling=dueling).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)

        if prioritized:
            self.buffer = PrioritizedReplayBuffer(buffer_size, self.obs_shape)
        else:
            self.buffer = ReplayBuffer(buffer_size, self.obs_shape)

        self.train_steps = 0

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _q_values(self, obs: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        q = self.online(t).squeeze(0).cpu().numpy()
        return q

    def act(self, obs: np.ndarray, valid_mask: np.ndarray,
            epsilon: float) -> int:
        """Epsilon-greedy action with masking, for training rollouts."""
        valid_actions = np.flatnonzero(valid_mask)
        if valid_actions.size == 0:
            return int(self.rng.integers(0, 4))
        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid_actions))
        q = self._q_values(obs)
        masked = np.full_like(q, -np.inf)
        masked[valid_actions] = q[valid_actions]
        return int(np.argmax(masked))

    def select_action(self, game: Game2048) -> int:
        """Greedy masked action from raw game state (BaseAgent interface)."""
        valid = game.get_valid_actions()
        if not valid:
            return int(self.rng.integers(0, 4))
        obs = Env2048.encode_board(game.board)
        q = self._q_values(obs)
        masked = np.full_like(q, -np.inf)
        for a in valid:
            masked[a] = q[a]
        return int(np.argmax(masked))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def remember(self, state, action, reward, next_state, done) -> None:
        self.buffer.push(state, action, reward, next_state, done)

    def learn(self) -> Optional[float]:
        """Single gradient step. Returns loss, or None if buffer too small."""
        if len(self.buffer) < self.batch_size:
            return None

        if self.prioritized:
            (states, actions, rewards, next_states, dones,
             indices, weights) = self.buffer.sample(self.batch_size)
            weights_t = torch.from_numpy(weights).to(self.device)
        else:
            (states, actions, rewards, next_states,
             dones) = self.buffer.sample(self.batch_size)
            weights_t = None

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).to(self.device)
        rewards_t = torch.from_numpy(rewards).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        dones_t = torch.from_numpy(dones).to(self.device)

        # Current Q(s, a)
        q_values = self.online(states_t)
        q_sa = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target
        with torch.no_grad():
            if self.double_dqn:
                next_online = self.online(next_states_t)
                next_actions = next_online.argmax(dim=1, keepdim=True)
                next_q = self.target(next_states_t).gather(
                    1, next_actions).squeeze(1)
            else:
                next_q = self.target(next_states_t).max(dim=1)[0]
            target = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        td_error = q_sa - target

        if weights_t is not None:
            loss = (weights_t * F.smooth_l1_loss(
                q_sa, target, reduction="none")).mean()
        else:
            loss = F.smooth_l1_loss(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()
        self.train_steps += 1

        if self.prioritized:
            self.buffer.update_priorities(
                indices, td_error.detach().cpu().numpy())

        return float(loss.item())

    def update_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def soft_update_target(self, tau: float) -> None:
        for tp, op in zip(self.target.parameters(), self.online.parameters()):
            tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "arch": self.arch,
            "online": self.online.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "train_steps": self.train_steps,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: str, load_optimizer: bool = True) -> dict:
        payload = torch.load(path, map_location=self.device)
        self.online.load_state_dict(payload["online"])
        self.target.load_state_dict(payload["online"])
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.train_steps = payload.get("train_steps", 0)
        return payload

    def eval_mode(self) -> None:
        self.online.eval()

    def train_mode(self) -> None:
        self.online.train()
