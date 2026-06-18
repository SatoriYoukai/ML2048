"""
Neural network architectures for DQN on 2048.

Two architectures are provided:
  - DQN_CNN: convolutional network operating on the (16, 4, 4) one-hot board.
    This is the recommended architecture: it can capture the spatial
    relationships between adjacent tiles that matter for merges.
  - DQN_MLP: simple multi-layer perceptron over the flattened one-hot board,
    used as a weaker architectural baseline.

Both networks support the Dueling DQN head (separate value/advantage streams),
which usually stabilises learning. Pass ``dueling=False`` for a plain head.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


NUM_ACTIONS = 4
NUM_CHANNELS = 16
BOARD_SIZE = 4


class _DuelingHead(nn.Module):
    """Splits a feature vector into value + advantage streams."""

    def __init__(self, in_features: int, hidden: int, num_actions: int):
        super().__init__()
        self.value = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = self.value(x)
        advantage = self.advantage(x)
        # Combine: Q = V + (A - mean(A)) for identifiability.
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class DQN_CNN(nn.Module):
    """
    Convolutional Q-network.

    Input:  (batch, 16, 4, 4) one-hot encoded board.
    Output: (batch, 4) Q-values for UP, RIGHT, DOWN, LEFT.

    Uses small kernels (no spatial downsampling, the board is only 4x4) with
    padding to preserve the grid, then a fully-connected head.
    """

    def __init__(self, num_actions: int = NUM_ACTIONS,
                 channels: int = 128, hidden: int = 256,
                 dueling: bool = True):
        super().__init__()
        self.dueling = dueling
        self.conv = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, channels, kernel_size=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=2),
            nn.ReLU(inplace=True),
        )
        # Compute the flattened conv-feature size from a dummy pass.
        with torch.no_grad():
            dummy = torch.zeros(1, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
            flat = self.conv(dummy).flatten(1).shape[1]
        self.flat_features = flat

        if dueling:
            self.head = _DuelingHead(flat, hidden, num_actions)
        else:
            self.head = nn.Sequential(
                nn.Linear(flat, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, num_actions),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.flatten(1)
        return self.head(x)


class DQN_MLP(nn.Module):
    """
    MLP Q-network over the flattened one-hot board.

    Input:  (batch, 16, 4, 4) -> flattened to (batch, 256).
    Output: (batch, 4) Q-values.
    """

    def __init__(self, num_actions: int = NUM_ACTIONS,
                 hidden=(256, 256, 128), dueling: bool = True):
        super().__init__()
        self.dueling = dueling
        in_features = NUM_CHANNELS * BOARD_SIZE * BOARD_SIZE

        layers = []
        prev = in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(inplace=True)]
            prev = h
        self.body = nn.Sequential(*layers)

        if dueling:
            self.head = _DuelingHead(prev, prev, num_actions)
        else:
            self.head = nn.Linear(prev, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        x = self.body(x)
        return self.head(x)


def build_network(arch: str, dueling: bool = True) -> nn.Module:
    """Factory: build a Q-network by architecture name."""
    arch = arch.lower()
    if arch == "cnn":
        return DQN_CNN(dueling=dueling)
    if arch == "mlp":
        return DQN_MLP(dueling=dueling)
    raise ValueError(f"Unknown architecture: {arch!r} (expected 'cnn' or 'mlp')")
