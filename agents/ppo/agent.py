"""PPO agent for 2048."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from agents.base import BaseAgent
from agents.ppo.networks import build_actor_critic
from env.game_2048 import Game2048
from env.wrapper import Env2048


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PPOAgent(BaseAgent):
    """Masked-action PPO actor-critic agent."""

    name = "ppo"

    def __init__(self,
                 arch: str = "cnn",
                 lr: float = 3e-4,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_range: float = 0.2,
                 ent_coef: float = 0.01,
                 vf_coef: float = 0.5,
                 max_grad_norm: float = 0.5,
                 n_epochs: int = 4,
                 batch_size: int = 256,
                 device: Optional[str] = None,
                 seed: Optional[int] = None):
        self.arch = arch
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = torch.device(device or default_device())

        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.model = build_actor_critic(arch).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.train_steps = 0

    @staticmethod
    def _masked_logits(logits: torch.Tensor,
                       valid_masks: torch.Tensor) -> torch.Tensor:
        return logits.masked_fill(~valid_masks.bool(), -1.0e9)

    def _distribution(self, obs_t: torch.Tensor,
                      valid_masks_t: torch.Tensor) -> tuple[Categorical,
                                                            torch.Tensor]:
        logits, values = self.model(obs_t)
        masked_logits = self._masked_logits(logits, valid_masks_t)
        return Categorical(logits=masked_logits), values

    @torch.no_grad()
    def act(self, obs: np.ndarray,
            valid_mask: np.ndarray) -> tuple[int, float, float]:
        """Sample a training action and return action, logprob, value."""
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(valid_mask).unsqueeze(0).to(self.device)
        dist, value = self._distribution(obs_t, mask_t)
        action = dist.sample()
        return (
            int(action.item()),
            float(dist.log_prob(action).item()),
            float(value.squeeze(0).item()),
        )

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> float:
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        _, value = self.model(obs_t)
        return float(value.squeeze(0).item())

    @torch.no_grad()
    def select_action(self, game: Game2048) -> int:
        """Greedy masked action for evaluation."""
        valid = game.get_valid_actions()
        if not valid:
            return int(self.rng.integers(0, Env2048.NUM_ACTIONS))

        obs = Env2048.encode_board(game.board)
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        logits, _ = self.model(obs_t)
        mask = torch.zeros(1, Env2048.NUM_ACTIONS, dtype=torch.bool,
                           device=self.device)
        mask[0, valid] = True
        masked_logits = self._masked_logits(logits, mask)
        return int(masked_logits.argmax(dim=1).item())

    def update(self, rollout: dict) -> dict:
        """Run PPO updates from a collected rollout."""
        states = rollout["states"]
        actions = rollout["actions"]
        old_logprobs = rollout["logprobs"]
        rewards = rollout["rewards"]
        dones = rollout["dones"]
        values = rollout["values"]
        valid_masks = rollout["valid_masks"]
        last_value = rollout["last_value"]

        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]
            next_non_terminal = 1.0 - dones[t]
            delta = (rewards[t] + self.gamma * next_value *
                     next_non_terminal - values[t])
            last_gae = (delta + self.gamma * self.gae_lambda *
                        next_non_terminal * last_gae)
            advantages[t] = last_gae
        returns = advantages + values

        adv_mean = advantages.mean()
        adv_std = advantages.std()
        if adv_std > 1e-8:
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).to(self.device)
        old_logprobs_t = torch.from_numpy(old_logprobs).to(self.device)
        returns_t = torch.from_numpy(returns).to(self.device)
        advantages_t = torch.from_numpy(advantages).to(self.device)
        masks_t = torch.from_numpy(valid_masks).to(self.device)

        n = len(actions)
        indices = np.arange(n)
        metrics = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
        }

        for _ in range(self.n_epochs):
            self.rng.shuffle(indices)
            for start in range(0, n, self.batch_size):
                mb_idx = indices[start:start + self.batch_size]
                dist, value = self._distribution(states_t[mb_idx],
                                                  masks_t[mb_idx])
                new_logprob = dist.log_prob(actions_t[mb_idx])
                entropy = dist.entropy().mean()

                log_ratio = new_logprob - old_logprobs_t[mb_idx]
                ratio = log_ratio.exp()
                unclipped = ratio * advantages_t[mb_idx]
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.clip_range,
                    1.0 + self.clip_range,
                ) * advantages_t[mb_idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = 0.5 * (returns_t[mb_idx] - value).pow(2).mean()
                loss = (policy_loss + self.vf_coef * value_loss -
                        self.ent_coef * entropy)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                metrics["policy_loss"].append(float(policy_loss.item()))
                metrics["value_loss"].append(float(value_loss.item()))
                metrics["entropy"].append(float(entropy.item()))
                metrics["approx_kl"].append(float(approx_kl.item()))

        self.train_steps += n
        return {k: float(np.mean(v)) if v else 0.0
                for k, v in metrics.items()}

    def save(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "algo": "ppo",
            "arch": self.arch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "train_steps": self.train_steps,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: str, load_optimizer: bool = True) -> dict:
        payload = torch.load(path, map_location=self.device)
        self.model.load_state_dict(payload["model"])
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.train_steps = payload.get("train_steps", 0)
        return payload

    def eval_mode(self) -> None:
        self.model.eval()

    def train_mode(self) -> None:
        self.model.train()
