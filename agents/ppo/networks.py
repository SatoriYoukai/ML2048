"""Actor-critic networks for PPO on 2048."""
from __future__ import annotations

import torch
import torch.nn as nn


NUM_ACTIONS = 4
NUM_CHANNELS = 16
BOARD_SIZE = 4


class MLPFeatureExtractor(nn.Module):
    """MLP feature extractor over the flattened one-hot board."""

    def __init__(self, hidden=(256, 256, 128)):
        super().__init__()
        layers = []
        prev = NUM_CHANNELS * BOARD_SIZE * BOARD_SIZE
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(inplace=True)]
            prev = h
        self.net = nn.Sequential(*layers)
        self.out_features = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))


class CNNFeatureExtractor(nn.Module):
    """Small convolutional feature extractor for the 4x4 board."""

    def __init__(self, channels: int = 128, hidden: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, channels, kernel_size=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=2),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
            flat = self.conv(dummy).flatten(1).shape[1]
        self.fc = nn.Sequential(
            nn.Linear(flat, hidden),
            nn.ReLU(inplace=True),
        )
        self.out_features = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).flatten(1))


class TransformerFeatureExtractor(nn.Module):
    """Self-attention feature extractor over the 16 board cells."""

    def __init__(self, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 256,
                 dropout: float = 0.0):
        super().__init__()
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
        self.out_features = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1).reshape(
            x.shape[0], BOARD_SIZE * BOARD_SIZE, NUM_CHANNELS
        )
        x = self.input_proj(x) + self.pos_embed
        x = self.encoder(x)
        return self.norm(x).mean(dim=1)


class ActorCriticNetwork(nn.Module):
    """Shared backbone with separate policy and value heads."""

    def __init__(self, arch: str = "cnn"):
        super().__init__()
        arch = arch.lower()
        if arch == "mlp":
            self.features = MLPFeatureExtractor()
        elif arch == "cnn":
            self.features = CNNFeatureExtractor()
        elif arch == "transformer":
            self.features = TransformerFeatureExtractor()
        else:
            raise ValueError(
                f"Unknown architecture: {arch!r} "
                "(expected 'cnn', 'mlp', or 'transformer')"
            )

        self.policy = nn.Linear(self.features.out_features, NUM_ACTIONS)
        self.value = nn.Linear(self.features.out_features, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.features(x)
        logits = self.policy(feats)
        value = self.value(feats).squeeze(-1)
        return logits, value


def build_actor_critic(arch: str) -> ActorCriticNetwork:
    """Factory for PPO actor-critic networks."""
    return ActorCriticNetwork(arch=arch)
