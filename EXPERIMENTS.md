# Full Matrix GPU Experiment

This document records the full DQN/PPO x MLP/CNN/Transformer experiment run on
June 19, 2026.

## Environment

- GPU: NVIDIA GeForce RTX 3060 Ti, 8 GB VRAM
- PyTorch: `2.7.0+cu128`
- CUDA visible to PyTorch: yes
- Device argument: `cuda`
- Random seed: `0`
- Evaluation seed: `1000`

Before running the full matrix, verify that `torch.cuda.is_available()` returns
`True`. A CPU-only PyTorch install will not satisfy the `-Device cuda` run.

## Training Protocol

Each of the six algorithm/architecture combinations was trained for 500,000
environment steps with `reward_mode=log2`.

Training checkpoints were saved under `checkpoints/full_matrix/`, and
TensorBoard/event logs plus evaluation JSONL summaries were saved under
`logs/full_matrix/`. These directories are intentionally ignored by Git because
they contain generated artifacts.

Run command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_full_matrix.ps1 `
  -DqnSteps 500000 `
  -PpoSteps 500000 `
  -TrainEvalInterval 50000 `
  -TrainEvalEpisodes 20 `
  -FinalEvalEpisodes 100 `
  -CheckpointDir checkpoints\full_matrix `
  -LogDir logs\full_matrix `
  -Device cuda
```

The script trains in this order:

1. DQN + MLP
2. DQN + CNN
3. DQN + Transformer
4. PPO + MLP
5. PPO + CNN
6. PPO + Transformer

After training, the script evaluates each best checkpoint for 100 episodes.

## Final Evaluation

Evaluation uses `--episodes 100 --seed 1000 --device cuda` on the best
checkpoint from each training run.

| Algorithm | Architecture | Mean Score | Std | Best Score | Best Tile | P(>=256) | P(>=512) | P(>=1024) | Invalid Moves |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN | MLP | 2925.5 | 1503.1 | 7580 | 512 | 67.0% | 10.0% | 0.0% | 0 |
| DQN | CNN | 3677.2 | 2092.7 | 9016 | 512 | 65.0% | 27.0% | 0.0% | 0 |
| DQN | Transformer | 2273.0 | 1212.4 | 5792 | 512 | 45.0% | 7.0% | 0.0% | 0 |
| PPO | MLP | 2356.7 | 957.6 | 4684 | 512 | 47.0% | 1.0% | 0.0% | 0 |
| PPO | CNN | 3884.5 | 2108.8 | 8608 | 512 | 74.0% | 32.0% | 0.0% | 0 |
| PPO | Transformer | 2860.4 | 1745.9 | 8456 | 512 | 52.0% | 19.0% | 0.0% | 0 |

## Summary

- Best final 100-episode mean score: PPO + CNN, 3884.5.
- Best final reach rate for 512 tile: PPO + CNN, 32.0%.
- All neural agents used action masking successfully: every final evaluation
  reported zero invalid moves.
- Transformer variants trained and evaluated successfully, but in this run both
  DQN and PPO Transformer trailed the corresponding CNN baselines.

## Generated Artifacts

Important local artifacts from this run:

- `checkpoints/full_matrix/full_dqn_mlp_seed0_best.pt`
- `checkpoints/full_matrix/full_dqn_cnn_seed0_best.pt`
- `checkpoints/full_matrix/full_dqn_transformer_seed0_best.pt`
- `checkpoints/full_matrix/full_ppo_mlp_seed0_best.pt`
- `checkpoints/full_matrix/full_ppo_cnn_seed0_best.pt`
- `checkpoints/full_matrix/full_ppo_transformer_seed0_best.pt`
- `logs/full_matrix/run_full_matrix_20260619-152346.log`
- `logs/full_matrix/eval/*.summary.json`
