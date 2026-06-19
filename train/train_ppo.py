"""
Train a PPO agent on 2048.

Examples:
    # Quick smoke test
    python -m train.train_ppo --arch cnn --total-steps 2048 --n-steps 512 \
        --eval-interval 1024 --eval-episodes 5

    # A longer run
    python -m train.train_ppo --arch transformer --total-steps 500000
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque

import numpy as np
import torch

from agents.ppo.agent import PPOAgent, default_device
from env.wrapper import Env2048
from eval.evaluate import run_episode


def evaluate_agent(agent: PPOAgent, episodes: int, seed: int) -> dict:
    """Greedy evaluation over fixed seeds."""
    agent.eval_mode()
    scores, max_tiles, steps = [], [], []
    for i in range(episodes):
        res = run_episode(agent, seed=seed + i, max_steps=20000,
                          record_trajectory=False)
        scores.append(res.score)
        max_tiles.append(res.max_tile)
        steps.append(res.steps)
    agent.train_mode()
    scores = np.array(scores)
    max_tiles = np.array(max_tiles)
    return {
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_max": int(scores.max()),
        "max_tile_mean": float(max_tiles.mean()),
        "max_tile_best": int(max_tiles.max()),
        "reach_256": float(np.mean(max_tiles >= 256)),
        "reach_512": float(np.mean(max_tiles >= 512)),
        "reach_1024": float(np.mean(max_tiles >= 1024)),
        "steps_mean": float(np.mean(steps)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train PPO on 2048")
    p.add_argument("--arch", choices=["cnn", "mlp", "transformer"],
                   default="cnn")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-steps", type=int, default=2048)
    p.add_argument("--total-steps", type=int, default=500_000)
    p.add_argument("--reward-mode", choices=["score", "log2", "dense"],
                   default="log2")
    p.add_argument("--invalid-penalty", type=float, default=-1.0)
    p.add_argument("--max-episode-steps", type=int, default=20_000)
    p.add_argument("--eval-interval", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-seed", type=int, default=0)
    p.add_argument("--log-interval", type=int, default=1_000)
    p.add_argument("--ckpt-dir", type=str, default="checkpoints")
    p.add_argument("--log-dir", type=str, default="logs/ppo")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = args.device or default_device()
    run_name = args.run_name or f"ppo_{args.arch}_{time.strftime('%Y%m%d-%H%M%S')}"
    os.makedirs(args.ckpt_dir, exist_ok=True)

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(args.log_dir, run_name))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] TensorBoard unavailable ({e}); continuing without it.")

    env = Env2048(invalid_move_penalty=args.invalid_penalty,
                  reward_mode=args.reward_mode)
    agent = PPOAgent(
        arch=args.arch,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )

    print(f"Run: {run_name}")
    print(f"Device: {agent.device} | arch={args.arch}")
    print(f"Total steps: {args.total_steps:,} | reward_mode={args.reward_mode}")

    obs = env.reset()
    ep_reward = 0.0
    ep_len = 0
    global_step = 0
    next_log = args.log_interval
    next_eval = args.eval_interval
    recent_scores = deque(maxlen=100)
    recent_max_tiles = deque(maxlen=100)
    recent_rewards = deque(maxlen=100)
    best_eval_score = -np.inf
    start_time = time.time()

    while global_step < args.total_steps:
        rollout_len = min(args.n_steps, args.total_steps - global_step)
        states, actions, rewards, dones = [], [], [], []
        values, logprobs, masks = [], [], []

        for _ in range(rollout_len):
            valid_mask = env.get_valid_actions_mask()
            action, logprob, value = agent.act(obs, valid_mask)
            next_obs, reward, done, info = env.step(action)

            states.append(obs)
            actions.append(action)
            rewards.append(reward)
            dones.append(float(done))
            values.append(value)
            logprobs.append(logprob)
            masks.append(valid_mask)

            obs = next_obs
            ep_reward += reward
            ep_len += 1
            global_step += 1

            if done or ep_len >= args.max_episode_steps:
                recent_scores.append(env.game.score)
                recent_max_tiles.append(int(np.max(env.game.board)))
                recent_rewards.append(ep_reward)
                if writer is not None:
                    writer.add_scalar("train/episode_score", env.game.score,
                                      global_step)
                    writer.add_scalar("train/episode_reward", ep_reward,
                                      global_step)
                    writer.add_scalar("train/episode_len", ep_len,
                                      global_step)
                obs = env.reset()
                ep_reward = 0.0
                ep_len = 0

            if global_step >= args.total_steps:
                break

        rollout = {
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.int64),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "dones": np.asarray(dones, dtype=np.float32),
            "values": np.asarray(values, dtype=np.float32),
            "logprobs": np.asarray(logprobs, dtype=np.float32),
            "valid_masks": np.asarray(masks, dtype=np.bool_),
            "last_value": 0.0 if dones and dones[-1] else agent.value(obs),
        }
        metrics = agent.update(rollout)

        if global_step >= next_log:
            avg_score = np.mean(recent_scores) if recent_scores else 0.0
            avg_tile = np.mean(recent_max_tiles) if recent_max_tiles else 0.0
            avg_reward = np.mean(recent_rewards) if recent_rewards else 0.0
            sps = global_step / (time.time() - start_time)
            print(f"step {global_step:>8,} | "
                  f"avg_score {avg_score:7.1f} | avg_tile {avg_tile:6.1f} | "
                  f"avg_reward {avg_reward:7.1f} | "
                  f"pi {metrics['policy_loss']:.4f} | "
                  f"vf {metrics['value_loss']:.4f} | "
                  f"ent {metrics['entropy']:.3f} | {sps:5.0f} sps")
            if writer is not None:
                writer.add_scalar("train/avg_score_100", avg_score,
                                  global_step)
                writer.add_scalar("train/avg_reward_100", avg_reward,
                                  global_step)
                writer.add_scalar("train/sps", sps, global_step)
                for k, v in metrics.items():
                    writer.add_scalar(f"train/{k}", v, global_step)
            while next_log <= global_step:
                next_log += args.log_interval

        if global_step >= next_eval:
            metrics_eval = evaluate_agent(agent, args.eval_episodes,
                                          args.eval_seed)
            print(f"  [eval @ {global_step:,}] "
                  f"score {metrics_eval['score_mean']:.1f}+/-"
                  f"{metrics_eval['score_std']:.1f} "
                  f"(best {metrics_eval['score_max']}) | "
                  f"max_tile {metrics_eval['max_tile_best']} | "
                  f"P(>=256)={metrics_eval['reach_256']*100:.0f}% "
                  f"P(>=512)={metrics_eval['reach_512']*100:.0f}% "
                  f"P(>=1024)={metrics_eval['reach_1024']*100:.0f}%")
            if writer is not None:
                for k, v in metrics_eval.items():
                    writer.add_scalar(f"eval/{k}", v, global_step)
            agent.save(os.path.join(args.ckpt_dir, f"{run_name}_latest.pt"),
                       extra={"step": global_step, "metrics": metrics_eval,
                              "args": vars(args)})
            if metrics_eval["score_mean"] > best_eval_score:
                best_eval_score = metrics_eval["score_mean"]
                agent.save(os.path.join(args.ckpt_dir, f"{run_name}_best.pt"),
                           extra={"step": global_step,
                                  "metrics": metrics_eval,
                                  "args": vars(args)})
                print(f"  -> new best (mean score {best_eval_score:.1f}), saved.")
            while next_eval <= global_step:
                next_eval += args.eval_interval

    agent.save(os.path.join(args.ckpt_dir, f"{run_name}_final.pt"),
               extra={"step": args.total_steps, "args": vars(args)})
    if writer is not None:
        writer.close()
    print(f"\nDone. Best eval mean score: {best_eval_score:.1f}")
    print(f"Checkpoints in: {args.ckpt_dir}/{run_name}_*.pt")


if __name__ == "__main__":
    main()
