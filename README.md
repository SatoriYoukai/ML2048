# ML2048

Full GPU experiment results for DQN/PPO x MLP/CNN/Transformer are documented
in [EXPERIMENTS.md](EXPERIMENTS.md).

**使用机器学习训练AI玩2048游戏的实验项目**

## 项目概述

这是一个用于学习和实验强化学习算法的项目。通过训练不同架构的神经网络来玩经典的2048游戏，系统地对比**算法**（DQN vs PPO）和**网络架构**（MLP vs CNN vs Transformer）对性能的影响。

## 项目结构

```
ML2048/
├── game/              # 原版2048游戏（HTML/JS，用于可视化）
├── env/               # Python游戏引擎
│   ├── game_2048.py   # 核心游戏逻辑（numpy实现）
│   ├── wrapper.py     # Gym风格环境封装
│   └── __init__.py
├── agents/            # 各种智能体实现
│   ├── base.py             # BaseAgent 抽象基类
│   ├── random_agent.py     # 随机基线
│   ├── greedy_agent.py     # 贪心基线（一步前瞻）
│   ├── expectimax_agent.py # Expectimax 搜索基线
│   └── dqn/                # DQN 系列智能体
│       ├── networks.py     # CNN / MLP Q-网络（Dueling 可选）
│       ├── replay.py       # 经验回放 / PER
│       └── agent.py        # DQN 训练 + 推理逻辑
├── eval/              # 评估和可视化
│   └── evaluate.py    # 统一评估脚本（支持 DQN 检查点加载）
├── train/             # 训练脚本
│   └── train_dqn.py   # DQN 训练入口
├── tests/             # 单元测试
├── checkpoints/       # 模型权重保存目录
├── logs/              # 评估输出 / TensorBoard 日志
├── MODELS.md          # 详细的模型架构和实验规划
└── requirements.txt   # Python依赖

```

## 快速开始

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd ML2048
```

### 2. 设置环境

创建虚拟环境并安装依赖（如果需要代理，请设置 `http_proxy` 和 `https_proxy`）：

```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 如果需要代理
export http_proxy=http://localhost:7897
export https_proxy=http://localhost:7897

pip install -r requirements.txt
```

### 3. 运行测试

验证游戏引擎工作正常：

```bash
python tests/test_game.py
```

### 4. 尝试游戏引擎

```bash
python env/game_2048.py
```

### 5. 玩原版游戏

在浏览器中打开 `game/index.html` 即可体验原版2048游戏。

## 实验计划

详细的模型架构、实验设计和预期结果请查看 [MODELS.md](MODELS.md)。

### 计划实现的模型

**基线算法（对照组）：**
- 随机策略
- 贪心策略  
- Expectimax搜索（最强非学习基线）

**强化学习算法：**
- DQN（Deep Q-Network）及改进版本
- PPO（Proximal Policy Optimization）⭐推荐

**网络架构对比：**
- MLP（多层感知机）
- CNN（卷积神经网络）⭐推荐
- Transformer（自注意力机制）

### 实验矩阵

我们将系统地对比以下组合的效果：

```
           MLP       CNN       Transformer
DQN        ✓         ✓         ✓
PPO        ✓         ✓         ✓
```

## 基线评估结果（已运行）

使用 `python -m eval.evaluate` 在固定种子（`--seed 0`）下运行 50 局：

| Agent | Episodes | Score (mean ± std) | Best score | Max tile (best) | P(≥256) | P(≥512) | Time/ep |
|-------|---------:|-------------------:|-----------:|:---------------:|:-------:|:-------:|--------:|
| **Random**             | 50 | 1126.8 ± 491.8 | 2396 | 256 |  8.0% |  0.0% | 0.05s |
| **Greedy**             | 50 | 1972.5 ± 902.9 | 4900 | 512 | 44.0% |  2.0% | 0.09s |
| **Expectimax (d=2)**   | 50 | 4245.9 ± 1247.5 | 7440 | 512 | 94.0% | 24.0% | 0.88s |

观察：
- 贪心相对随机的提升约 **+75%**（局部最优有效，但仍止步 128/256）。
- Expectimax(d=2) 相对贪心再 **+115%**，且 94% 局面到 256 — 是 RL 必须超越的对照基线。
- 提高搜索深度 / 改用 log-empty 评估函数还有可观空间，但代价是耗时（d=3 已 >5s/局）。

复现：
```bash
python -m eval.evaluate --agent random     --episodes 50 --seed 0 --no-log --quiet
python -m eval.evaluate --agent greedy     --episodes 50 --seed 0 --no-log --quiet
python -m eval.evaluate --agent expectimax --episodes 50 --depth 2 --chance-samples 2 --seed 0 --no-log --quiet
```

## DQN 训练

### 快速开始训练

```bash
source venv/bin/activate

# 推荐配置：CNN + Double DQN + Dueling + log2 奖励
python -m train.train_dqn --arch cnn --total-steps 500000 \
    --reward-mode log2 --eval-interval 10000 --eval-episodes 20

# 启用优先经验回放（更高效但稍慢）
python -m train.train_dqn --arch cnn --total-steps 500000 \
    --reward-mode log2 --prioritized

# MLP 架构对比实验
python -m train.train_dqn --arch mlp --total-steps 500000
```

### 评估已训练模型

```bash
python -m eval.evaluate --agent dqn --checkpoint checkpoints/dqn_cnn_XXXXXX_best.pt \
    --episodes 100 --seed 0
```

训练过程自动保存 best / latest / final 检查点到 `checkpoints/`，
TensorBoard 日志写入 `logs/dqn/`：

```bash
tensorboard --logdir logs/dqn
```

## 游戏环境说明


- **状态空间**：4×4棋盘，值为0（空）或2的幂（2, 4, 8, ..., 32768）
- **动作空间**：4个离散动作（上、右、下、左）
- **观察编码**：
  - CNN/Transformer：16通道one-hot编码 `(16, 4, 4)`
  - MLP：16维向量，log2归一化
- **奖励函数**：合并产生的分数（如合并两个64获得128分）

## 开发路线图

- [x] 克隆原版2048游戏
- [x] 实现Python游戏引擎
- [x] 创建Gym风格环境封装
- [x] 编写单元测试
- [x] 文档和实验规划
- [x] 实现基线算法（随机、贪心、Expectimax）
- [x] 实现DQN + CNN（第一个深度学习模型）

- [ ] 实现PPO + CNN
- [ ] 完整的训练和评估流程
- [ ] 多模型对比实验
- [ ] 可视化和结果分析

## 技术栈

- **Python 3.8+**
- **NumPy**：高性能游戏引擎
- **PyTorch**：深度学习框架
- **TensorBoard**：训练可视化
- **Matplotlib/Seaborn**：结果分析

## 参考资料

- [原版2048游戏](https://github.com/gabrielecirulli/2048)
- [强化学习入门](https://spinningup.openai.com/)
- [DQN论文](https://arxiv.org/abs/1312.5602)
- [PPO论文](https://arxiv.org/abs/1707.06347)

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License

---

**实验学习，探索AI的可能性！** 🎮🤖
