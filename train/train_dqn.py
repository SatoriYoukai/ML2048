"""
Train a DQN agent on 2048.

Examples:
    # Quick smoke test (CPU-friendly)
    python -m train.train_dqn --arch cnn --total-steps 2000 \
        --learning-starts 200 --eval-interval 1000 --eval-episodes 5

    # A real run
    python -m train.train_dqn --arch cnn --total-steps 500000 \
        --reward-mode log2 --prioritized

Checkpoints are written to checkpoints/ and TensorBoard logs to logs/dqn/.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque

import numpy as np
import torch

from agents.dqn.agent import DQNAgent, default_device
from env.wrapper import Env2048
from eval.evaluate import run_episode


def linear_epsilon(step: int, start: float, end: float, decay_steps: int) -> float:
    if step >= decay_steps:
        return end
    frac = step / decay_steps
    return start + frac * (end - start)


def evaluate_agent(agent: DQNAgent, episodes: int, seed: int) -> dict:
    """Greedy (epsilon=0) evaluation over fixed seeds."""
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
    p = argparse.ArgumentParser(description="Train DQN on 2048")
    # Architecture / algorithm
    p.add_argument("--arch", choices=["cnn", "mlp", "transformer"],
                   default="cnn")
    p.add_argument("--no-dueling", action="store_true")
    p.add_argument("--no-double", action="store_true")
    p.add_argument("--prioritized", action="store_true")
    # Optimization
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--grad-clip", type=float, default=10.0)
    # Schedule
    p.add_argument("--total-steps", type=int, default=500_000)
    p.add_argument("--learning-starts", type=int, default=5_000)
    p.add_argument("--train-freq", type=int, default=4)
    p.add_argument("--target-update", type=int, default=1_000)
    p.add_argument("--tau", type=float, default=None,
                   help="If set, use soft target updates every train step.")
    # Exploration
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.01)
    p.add_argument("--eps-decay-steps", type=int, default=100_000)
    # Environment
    p.add_argument("--reward-mode", choices=["score", "log2", "dense"],
                   default="log2")
    p.add_argument("--invalid-penalty", type=float, default=-1.0)
    p.add_argument("--max-episode-steps", type=int, default=20_000)
    # Eval / logging
    p.add_argument("--eval-interval", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-seed", type=int, default=0)
    p.add_argument("--log-interval", type=int, default=1_000)
    p.add_argument("--ckpt-dir", type=str, default="checkpoints")
    p.add_argument("--log-dir", type=str, default="logs/dqn")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = args.device or default_device()
    run_name = args.run_name or f"dqn_{args.arch}_{time.strftime('%Y%m%d-%H%M%S')}"
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # TensorBoard (optional dependency)
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(args.log_dir, run_name))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] TensorBoard unavailable ({e}); continuing without it.")

    env = Env2048(invalid_move_penalty=args.invalid_penalty,
                  reward_mode=args.reward_mode)

    agent = DQNAgent(
        arch=args.arch,
        dueling=not args.no_dueling,
        double_dqn=not args.no_double,
        lr=args.lr,
        gamma=args.gamma,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        prioritized=args.prioritized,
        grad_clip=args.grad_clip,
        device=device,
        seed=args.seed,
    )

    print(f"Run: {run_name}")
    print(f"Device: {agent.device} | arch={args.arch} "
          f"dueling={not args.no_dueling} double={not args.no_double} "
          f"per={args.prioritized}")
    print(f"Total steps: {args.total_steps:,} | reward_mode={args.reward_mode}")

    obs = env.reset()
    ep_reward = 0.0
    ep_len = 0
    recent_scores = deque(maxlen=100)
    recent_max_tiles = deque(maxlen=100)
    recent_losses = deque(maxlen=1000)
    best_eval_score = -np.inf
    start_time = time.time()

    for step in range(1, args.total_steps + 1):
        eps = linear_epsilon(step, args.eps_start, args.eps_end,
                             args.eps_decay_steps)
        valid_mask = env.get_valid_actions_mask()
        action = agent.act(obs, valid_mask, eps)

        next_obs, reward, done, info = env.step(action)
        agent.remember(obs, action, reward, next_obs, done)
        obs = next_obs
        ep_reward += reward
        ep_len += 1

        # Learn
        if step >= args.learning_starts and step % args.train_freq == 0:
            loss = agent.learn()
            if loss is not None:
                recent_losses.append(loss)

        # Target update
        if args.tau is not None:
            if step >= args.learning_starts:
                agent.soft_update_target(args.tau)
        elif step % args.target_update == 0:
            agent.update_target()

        # Episode termination (game over or step cap)
        if done or ep_len >= args.max_episode_steps:
            recent_scores.append(env.game.score)
            recent_max_tiles.append(int(np.max(env.game.board)))
            if writer is not None:
                writer.add_scalar("train/episode_score", env.game.score, step)
                writer.add_scalar("train/episode_reward", ep_reward, step)
                writer.add_scalar("train/episode_len", ep_len, step)
            obs = env.reset()
            ep_reward = 0.0
            ep_len = 0

        # Periodic logging
        if step % args.log_interval == 0:
            avg_score = np.mean(recent_scores) if recent_scores else 0.0
            avg_tile = np.mean(recent_max_tiles) if recent_max_tiles else 0.0
            avg_loss = np.mean(recent_losses) if recent_losses else 0.0
            sps = step / (time.time() - start_time)
            print(f"step {step:>8,} | eps {eps:.3f} | "
                  f"avg_score {avg_score:7.1f} | avg_tile {avg_tile:6.1f} | "
                  f"loss {avg_loss:.4f} | buffer {len(agent.buffer):>7,} | "
                  f"{sps:5.0f} sps")
            if writer is not None:
                writer.add_scalar("train/epsilon", eps, step)
                writer.add_scalar("train/avg_score_100", avg_score, step)
                writer.add_scalar("train/avg_loss", avg_loss, step)
                writer.add_scalar("train/sps", sps, step)

        # Periodic evaluation + checkpoint
        if step % args.eval_interval == 0:
            metrics = evaluate_agent(agent, args.eval_episodes, args.eval_seed)
            print(f"  [eval @ {step:,}] "
                  f"score {metrics['score_mean']:.1f}±{metrics['score_std']:.1f} "
                  f"(best {metrics['score_max']}) | "
                  f"max_tile {metrics['max_tile_best']} | "
                  f"P(>=256)={metrics['reach_256']*100:.0f}% "
                  f"P(>=512)={metrics['reach_512']*100:.0f}% "
                  f"P(>=1024)={metrics['reach_1024']*100:.0f}%")
            if writer is not None:
                for k, v in metrics.items():
                    writer.add_scalar(f"eval/{k}", v, step)

            agent.save(os.path.join(args.ckpt_dir, f"{run_name}_latest.pt"),
                       extra={"step": step, "metrics": metrics, "args": vars(args)})
            if metrics["score_mean"] > best_eval_score:
                best_eval_score = metrics["score_mean"]
                agent.save(os.path.join(args.ckpt_dir, f"{run_name}_best.pt"),
                           extra={"step": step, "metrics": metrics,
                                  "args": vars(args)})
                print(f"  -> new best (mean score {best_eval_score:.1f}), saved.")

    # Final save
    agent.save(os.path.join(args.ckpt_dir, f"{run_name}_final.pt"),
               extra={"step": args.total_steps, "args": vars(args)})
    if writer is not None:
        writer.close()
    print(f"\nDone. Best eval mean score: {best_eval_score:.1f}")
    print(f"Checkpoints in: {args.ckpt_dir}/{run_name}_*.pt")


if __name__ == "__main__":
    main()
