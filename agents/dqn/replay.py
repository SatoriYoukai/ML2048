"""
Experience replay buffers for DQN.

Provides:
  - ReplayBuffer: uniform-random replay (standard DQN).
  - PrioritizedReplayBuffer: prioritized by TD-error magnitude (PER).
"""
from __future__ import annotations

import numpy as np
from typing import Tuple


class ReplayBuffer:
    """Fixed-capacity ring buffer for (s, a, r, s', done) transitions."""

    def __init__(self, capacity: int, obs_shape: tuple):
        self.capacity = capacity
        self.pos = 0
        self.size = 0
        self.states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool) -> None:
        idx = self.pos % self.capacity
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        self.pos += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )

    def __len__(self) -> int:
        return self.size


class PrioritizedReplayBuffer:
    """
    Proportional priority replay (Schaul et al., 2015).

    Priorities are stored as raw |TD| + eps. Sampling uses proportional
    probability via a simple numpy-based approach (efficient enough for
    our moderate buffer sizes).
    """

    def __init__(self, capacity: int, obs_shape: tuple,
                 alpha: float = 0.6, beta_start: float = 0.4,
                 beta_frames: int = 100000, eps: float = 1e-5):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.eps = eps
        self.frame = 0
        self.pos = 0
        self.size = 0

        self.states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.priorities = np.zeros(capacity, dtype=np.float64)

    @property
    def beta(self) -> float:
        return min(1.0, self.beta_start + self.frame *
                   (1.0 - self.beta_start) / self.beta_frames)

    def push(self, state, action, reward, next_state, done) -> None:
        max_prio = self.priorities[:self.size].max() if self.size > 0 else 1.0
        idx = self.pos % self.capacity
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        self.priorities[idx] = max_prio
        self.pos += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        self.frame += 1
        prios = self.priorities[:self.size] ** self.alpha
        probs = prios / prios.sum()
        indices = np.random.choice(self.size, size=batch_size,
                                   replace=False, p=probs)
        # Importance-sampling weights
        total = self.size
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()  # normalize

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            indices,
            weights.astype(np.float32),
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        self.priorities[indices] = np.abs(td_errors) + self.eps

    def __len__(self) -> int:
        return self.size
