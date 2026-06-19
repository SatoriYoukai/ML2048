"""
Neural network architectures for DQN on 2048.

Two architectures are provided:
  - DQN_CNN: convolutional network operating on the (16, 4, 4) one-hot board.
    This is the recommended architecture: it can capture the spatial
    relationships between adjacent tiles that matter for merges.
  - DQN_MLP: simple multi-layer perceptron over the flattened one-hot board,
    used as a weaker architectural baseline.
  - DQN_Transformer: tokenizes the 4x4 board and applies self-attention over
    cells, used for the global-context architecture comparison.

Both networks support the Dueling DQN head (separate value/advantage streams),
which usually stabilises learning. Pass ``dueling=False`` for a plain head.
"""
from __future__ import annotations

import torch
import torch.nn as nn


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


class DQN_Transformer(nn.Module):
    """
    Transformer Q-network over the 16 board cells.

    Input:  (batch, 16, 4, 4) one-hot encoded board.
    Tokens: 16 cells, each represented by its 16 tile channels.
    Output: (batch, 4) Q-values.
    """

    def __init__(self, num_actions: int = NUM_ACTIONS,
                 d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 256,
                 hidden: int = 256, dropout: float = 0.0,
                 dueling: bool = True):
        super().__init__()
        self.dueling = dueling
        self.input_proj = nn.Linear(NUM_CHANNELS, d_model)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, BOARD_SIZE * BOARD_SIZE, d_model)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.norm = nn.LayerNorm(d_model)

        if dueling:
            self.head = _DuelingHead(d_model, hidden, num_actions)
        else:
            self.head = nn.Sequential(
                nn.Linear(d_model, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, num_actions),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, H*W, C)
        x = x.permute(0, 2, 3, 1).reshape(
            x.shape[0], BOARD_SIZE * BOARD_SIZE, NUM_CHANNELS
        )
        x = self.input_proj(x) + self.pos_embed
        x = self.encoder(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_network(arch: str, dueling: bool = True) -> nn.Module:
    """Factory: build a Q-network by architecture name."""
    arch = arch.lower()
    if arch == "cnn":
        return DQN_CNN(dueling=dueling)
    if arch == "mlp":
        return DQN_MLP(dueling=dueling)
    if arch == "transformer":
        return DQN_Transformer(dueling=dueling)
    raise ValueError(
        f"Unknown architecture: {arch!r} "
        "(expected 'cnn', 'mlp', or 'transformer')"
    )
