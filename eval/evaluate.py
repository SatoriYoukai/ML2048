"""
Run an agent for N episodes and report aggregate statistics.

Usage:
    python -m eval.evaluate --agent random --episodes 100
    python -m eval.evaluate --agent greedy --episodes 100
    python -m eval.evaluate --agent expectimax --episodes 50 --depth 3

Each run writes a JSONL log to logs/eval/<agent>_<timestamp>.jsonl
containing one line per episode with full per-step trajectory details.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from agents import BaseAgent, ExpectimaxAgent, GreedyAgent, RandomAgent
from env.game_2048 import Game2048

# DQN agent loading (optional; fails gracefully if torch not installed)
def _load_dqn_agent(ckpt_path, device=None):
    from agents.dqn.agent import DQNAgent
    import torch
    payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch = payload.get('arch', 'cnn')
    agent = DQNAgent(arch=arch, device=device or 'cpu')
    agent.online.load_state_dict(payload['online'])
    agent.online.eval()
    return agent


def _load_ppo_agent(ckpt_path, device=None):
    from agents.ppo.agent import PPOAgent
    import torch
    payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch = payload.get('arch', 'cnn')
    agent = PPOAgent(arch=arch, device=device or 'cpu')
    agent.model.load_state_dict(payload['model'])
    agent.model.eval()
    return agent


ACTION_NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]


# ----------------------------------------------------------------------
# Episode runner
# ----------------------------------------------------------------------
@dataclass
class EpisodeResult:
    score: int
    steps: int
    max_tile: int
    invalid_moves: int
    duration_sec: float
    trajectory: List[dict] = field(default_factory=list)


def run_episode(agent: BaseAgent,
                seed: Optional[int] = None,
                max_steps: int = 20000,
                record_trajectory: bool = True) -> EpisodeResult:
    """Run a single game episode with the given agent."""
    game = Game2048(seed=seed)
    agent.reset()
    
    invalid_moves = 0
    trajectory = []
    start = time.time()
    
    for step in range(max_steps):
        if game.done:
            break
        action = agent.select_action(game)
        score_before = game.score
        _, reward, done, info = game.step(action)
        if not info["valid_move"]:
            invalid_moves += 1
        
        if record_trajectory:
            trajectory.append({
                "step": step,
                "action": int(action),
                "action_name": ACTION_NAMES[int(action)],
                "reward": int(reward),
                "score": int(game.score),
                "max_tile": int(np.max(game.board)),
                "valid_move": bool(info["valid_move"]),
            })
        
        if done:
            break
    
    return EpisodeResult(
        score=int(game.score),
        steps=len(trajectory) if record_trajectory else step + 1,
        max_tile=int(np.max(game.board)),
        invalid_moves=invalid_moves,
        duration_sec=time.time() - start,
        trajectory=trajectory,
    )


# ----------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------
def summarize(results: List[EpisodeResult]) -> dict:
    scores = np.array([r.score for r in results])
    steps = np.array([r.steps for r in results])
    max_tiles = np.array([r.max_tile for r in results])
    invalids = np.array([r.invalid_moves for r in results])
    durations = np.array([r.duration_sec for r in results])
    
    tile_counts = Counter(int(t) for t in max_tiles)
    n = len(results)
    tile_distribution = {
        str(tile): {"count": cnt, "ratio": cnt / n}
        for tile, cnt in sorted(tile_counts.items())
    }
    
    # Cumulative reach probabilities (e.g. P(max_tile >= 1024))
    thresholds = [256, 512, 1024, 2048, 4096, 8192]
    reach = {
        f">={t}": float(np.mean(max_tiles >= t)) for t in thresholds
    }
    
    return {
        "episodes": n,
        "score": {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "min": int(scores.min()),
            "max": int(scores.max()),
            "median": float(np.median(scores)),
        },
        "steps": {
            "mean": float(steps.mean()),
            "std": float(steps.std()),
        },
        "max_tile": {
            "mean": float(max_tiles.mean()),
            "max": int(max_tiles.max()),
            "distribution": tile_distribution,
            "reach_probability": reach,
        },
        "invalid_moves": {
            "mean": float(invalids.mean()),
            "total": int(invalids.sum()),
        },
        "duration_sec_per_episode": {
            "mean": float(durations.mean()),
            "total": float(durations.sum()),
        },
    }


def print_summary(agent_name: str, summary: dict) -> None:
    s = summary
    print(f"\n=== {agent_name}  ({s['episodes']} episodes) ===")
    sc = s["score"]
    print(f"  Score:  mean={sc['mean']:.1f}  std={sc['std']:.1f}  "
          f"median={sc['median']:.1f}  min={sc['min']}  max={sc['max']}")
    mt = s["max_tile"]
    print(f"  Max tile: mean={mt['mean']:.1f}  best={mt['max']}")
    print(f"  Distribution:")
    for tile, info in mt["distribution"].items():
        print(f"    {tile:>5}: {info['count']:4d}  ({info['ratio']*100:5.1f}%)")
    print(f"  Reach probability:")
    for thr, p in mt["reach_probability"].items():
        print(f"    {thr:>8}: {p*100:5.1f}%")
    st = s["steps"]
    print(f"  Steps/ep: mean={st['mean']:.1f}  std={st['std']:.1f}")
    inv = s["invalid_moves"]
    print(f"  Invalid moves: mean={inv['mean']:.2f}  total={inv['total']}")
    dur = s["duration_sec_per_episode"]
    print(f"  Time/ep: {dur['mean']:.3f}s  total={dur['total']:.1f}s")


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_agent(name: str, args: argparse.Namespace) -> BaseAgent:
    name = name.lower()
    if name == "random":
        return RandomAgent(seed=args.seed)
    if name == "greedy":
        return GreedyAgent(seed=args.seed)
    if name == "expectimax":
        return ExpectimaxAgent(
            depth=args.depth,
            chance_sample_size=args.chance_samples,
            seed=args.seed,
        )
    if name == "dqn":
        if not args.checkpoint:
            raise ValueError("--checkpoint required for DQN agent")
        return _load_dqn_agent(args.checkpoint, device=getattr(args, 'device', None))
    if name == "ppo":
        if not args.checkpoint:
            raise ValueError("--checkpoint required for PPO agent")
        return _load_ppo_agent(args.checkpoint, device=getattr(args, 'device', None))
    raise ValueError(f"Unknown agent: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a 2048 agent")
    parser.add_argument("--agent", required=True,
                        choices=["random", "greedy", "expectimax", "dqn",
                                 "ppo"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None,
                        help="Base seed; episode i uses seed+i if provided")
    parser.add_argument("--depth", type=int, default=3,
                        help="Search depth for expectimax")
    parser.add_argument("--chance-samples", type=int, default=4,
                        help="Empty cells to expand at chance nodes (0=all)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to DQN/PPO checkpoint (.pt)")
    parser.add_argument("--device", type=str, default=None,
                        help="Torch device for neural agents")
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--log-dir", type=str, default="logs/eval")
    parser.add_argument("--no-log", action="store_true",
                        help="Skip writing per-episode trajectory log")
    parser.add_argument("--quiet", action="store_true",
                        help="Skip per-episode progress prints")
    args = parser.parse_args()
    
    agent = build_agent(args.agent, args)
    
    # Prepare logging
    log_path = None
    if not args.no_log:
        os.makedirs(args.log_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        suffix = f"d{args.depth}" if args.agent == "expectimax" else ""
        log_path = os.path.join(
            args.log_dir,
            f"{args.agent}{('-' + suffix) if suffix else ''}_{ts}.jsonl"
        )
    
    print(f"Running {agent.name} for {args.episodes} episodes...")
    if log_path:
        print(f"Trajectory log: {log_path}")
    
    results: List[EpisodeResult] = []
    log_file = open(log_path, "w") if log_path else None
    try:
        for i in range(args.episodes):
            ep_seed = (args.seed + i) if args.seed is not None else None
            res = run_episode(agent, seed=ep_seed,
                              max_steps=args.max_steps,
                              record_trajectory=log_file is not None)
            results.append(res)
            
            if log_file is not None:
                log_file.write(json.dumps({
                    "episode": i,
                    "seed": ep_seed,
                    "score": res.score,
                    "steps": res.steps,
                    "max_tile": res.max_tile,
                    "invalid_moves": res.invalid_moves,
                    "duration_sec": res.duration_sec,
                    "trajectory": res.trajectory,
                }) + "\n")
                log_file.flush()
            
            if not args.quiet:
                print(f"  ep {i+1:4d}/{args.episodes}  "
                      f"score={res.score:6d}  max_tile={res.max_tile:5d}  "
                      f"steps={res.steps:4d}  time={res.duration_sec:.2f}s")
    finally:
        if log_file is not None:
            log_file.close()
    
    summary = summarize(results)
    print_summary(agent.name, summary)
    
    # Save summary alongside the log
    if log_path:
        summary_path = log_path.replace(".jsonl", ".summary.json")
        with open(summary_path, "w") as f:
            json.dump({"agent": agent.name, "args": vars(args),
                       "summary": summary}, f, indent=2)
        print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
