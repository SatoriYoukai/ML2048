# ML2048 模型架构和实验规划

## 项目概述

这是一个用于训练和对比不同机器学习架构玩2048游戏的实验项目。我们将系统地对比**算法**和**网络架构**两个维度的影响。

## 游戏环境

- **状态空间**: 4x4 棋盘，每格可以是空(0)或2的幂(2,4,8...32768)
- **动作空间**: 4个离散动作（上、右、下、左）
- **观察编码**: 
  - CNN/Transformer: 16通道 one-hot 编码 (16×4×4)，通道k表示值为2^k的格子
  - MLP: 16维向量，log2归一化
- **奖励函数**: 合并产生的分数（如合并两个64得到128分）

## 实验矩阵

### A. 基线算法（非学习，对照组）

#### 1. 随机策略 (Random)
- 每步随机选择有效动作
- 用途: 最弱基线，证明学习有效
- 预期: 平均分~500, 最大方块512

#### 2. 贪心策略 (Greedy)
- 选择立即获得最高分数的动作
- 用途: 简单启发式基线
- 预期: 平均分~1000-2000, 最大方块1024

#### 3. Expectimax 搜索 (深度2-3)
- 蒙特卡洛树搜索变体，考虑随机新方块
- **用途: 最强非学习基线**，衡量RL是否真正学会
- 预期: 平均分8000+, 最大方块2048-8192
- 实现: 使用game.clone()进行前向模拟

### B. 强化学习算法

#### 1. DQN (Deep Q-Network)
**基础版本:**
- Experience Replay (容量100k)
- Target Network (每1000步更新)
- ε-greedy 探索 (1.0→0.01, 衰减100k步)

**改进版本:**
- Double DQN: 减少Q值过估计
- Dueling DQN: 分离状态价值和优势函数
- Prioritized Experience Replay: 优先采样重要经验

**关键超参数:**
```python
lr = 1e-4
batch_size = 256
gamma = 0.99
buffer_size = 100000
update_freq = 4
target_update = 1000
```

#### 2. PPO (Proximal Policy Optimization) ⭐推荐重点
**优势:**
- 更稳定的训练
- 更好的探索-利用平衡
- 适合处理无效动作（action masking）

**关键组件:**
- Actor-Critic 架构
- Clip ratio: 0.2
- Entropy bonus: 0.01 (鼓励探索)
- GAE (λ=0.95)
- Mini-batch updates: 4 epochs per rollout

**关键超参数:**
```python
lr = 3e-4
n_steps = 2048  # rollout length
batch_size = 256
n_epochs = 4
clip_range = 0.2
ent_coef = 0.01
```

### C. 网络架构对比

#### 1. MLP (Multi-Layer Perceptron)
**结构:**
```
Input: (16,) flat log2-normalized board
Hidden: [256, 256, 128]
Activation: ReLU
Output: Q(s,a) for 4 actions
```

**特点:**
- 最简单，训练最快
- 无法捕捉空间关系
- 预期: 能学到基本策略，但上限低

#### 2. CNN (Convolutional Neural Network) ⭐推荐重点
**结构:**
```
Input: (16, 4, 4) one-hot encoded
Conv1: 128 filters, 2×2 kernel, stride 1 → (128, 3, 3)
Conv2: 256 filters, 2×2 kernel, stride 1 → (256, 2, 2)
Conv3: 512 filters, 2×2 kernel, stride 1 → (512, 1, 1)
Flatten → FC: [512] → Output: 4 actions
```

**特点:**
- 天然适合棋盘类游戏
- 卷积捕捉相邻格子的合并关系
- 参数效率高
- 预期: 最适合2048，效果最好

**变体:**
- Residual CNN: 加残差连接
- Attention Conv: 加通道注意力机制

#### 3. Transformer
**结构:**
```
Input: (16, 4, 4) → Flatten to 16 tokens
Positional Encoding: 2D sinusoidal
Transformer Blocks: 4 layers
  - Multi-head Attention (8 heads, d_model=128)
  - FFN (hidden=512)
  - LayerNorm + Residual
Global Average Pooling → FC → 4 actions
```

**特点:**
- Self-attention 建模全局依赖
- 可学习最优合并路径
- 参数量大，训练慢
- 预期: 可能不如CNN（2048的局部性很强），但实验价值高

## 实验对比维度

### 主实验矩阵: 算法 × 架构
```
           MLP       CNN       Transformer
DQN        ✓         ✓         ✓
PPO        ✓         ✓         ✓
```

### 评估指标
1. **平均分数**: 100局的平均得分
2. **最大方块分布**: 达到512/1024/2048/4096的比例
3. **训练效率**: 达到2048所需的训练步数
4. **收敛稳定性**: 分数曲线的方差
5. **无效动作率**: 衡量策略质量

### 实验步骤（推荐渐进式）

**Phase 1: 环境验证**
- ✅ Python游戏引擎
- ✅ 单元测试
- ✅ 实现随机/贪心/Expectimax 基线（已完成）


**Phase 2: 第一个RL agent**
- ⬜ DQN + CNN（最经典组合）
- ⬜ 训练到稳定达到1024
- ⬜ 评估和可视化

**Phase 3: 算法对比**
- ⬜ 同一CNN架构下，对比DQN vs PPO
- ⬜ 分析学习曲线、样本效率

**Phase 4: 架构对比**
- ⬜ 同一算法(推荐PPO)下，对比MLP/CNN/Transformer
- ⬜ 消融实验（CNN深度、Transformer层数等）

**Phase 5: 高级优化**
- ⬜ Expectimax基线（目标：超越它）
- ⬜ 超参数调优
- ⬜ 集成学习

## 关键技术细节

### 1. Action Masking
2048中无效动作很常见（如满格向下不能移动）。应该：
- 训练时：mask掉无效动作的Q值或logits
- 推理时：只从有效动作中选择
```python
valid_mask = env.get_valid_actions_mask()
logits[~valid_mask] = -1e9  # mask before softmax
```

### 2. 奖励塑形（可选）
原始奖励稀疏（只有合并时有奖励）。可以尝试：
- Log奖励: log2(score) 缩小数值范围
- 密集奖励: +0.1 × 空格数（鼓励保持空间）
- 归一化: (reward - mean) / std

### 3. 训练技巧
- Curriculum learning: 从简单局面开始
- 定期评估: 每5000步用固定种子测试100局
- 早停: 如果100轮不提升则停止
- 模型检查点: 保存最佳/最新模型

### 4. 调试策略
- 如果完全不学习: 检查奖励是否正常传播
- 如果不探索: 增加entropy bonus (PPO) 或 ε (DQN)
- 如果不稳定: 降低学习率，增加batch size
- 如果过拟合: 增加dropout，减少网络容量

## 文件结构
```
ML2048/
├── game/                    # 原版JS 2048（可视化）
├── env/                     # Python游戏引擎
│   ├── game_2048.py         # ✅ 核心逻辑
│   ├── wrapper.py           # ✅ Gym风格接口
│   └── __init__.py
├── agents/                  # 各种智能体
│   ├── base.py              # 基类
│   ├── random_agent.py      # 随机基线
│   ├── greedy_agent.py      # 贪心基线
│   ├── expectimax.py        # Expectimax
│   ├── dqn/                 # DQN系列
│   │   ├── networks.py      # MLP/CNN/Transformer
│   │   ├── agent.py         # DQN算法
│   │   └── replay.py        # 经验回放
│   └── ppo/                 # PPO系列
│       ├── networks.py
│       ├── agent.py
│       └── rollout.py
├── train/                   # 训练脚本
│   ├── train_dqn.py
│   └── train_ppo.py
├── eval/                    # 评估和可视化
│   ├── evaluate.py          # 运行N局测试
│   ├── compare.py           # 对比多个模型
│   └── visualize.py         # 绘制学习曲线
├── checkpoints/             # 模型权重
├── logs/                    # TensorBoard日志
├── tests/                   # ✅ 单元测试
└── requirements.txt         # ✅ 依赖
```

## 预期结果

| 模型 | 平均分 | 达到2048比例 | 训练步数 |
|------|--------|-------------|----------|
| Random | 500 | 0% | - |
| Greedy | 1500 | ~5% | - |
| Expectimax-2 | 8000 | ~40% | - |
| DQN+MLP | 3000 | ~10% | 1M |
| DQN+CNN | 6000 | ~30% | 500k |
| PPO+CNN | 8000 | ~50% | 300k |
| PPO+Transformer | 7000? | ~40%? | 500k |

## 实测基线结果（n=50, seed=0）

| 模型 | 平均分 | 最大方块（最佳） | P(≥256) | P(≥512) | 用时/局 |
|------|-------:|:----------------:|:-------:|:-------:|--------:|
| Random              | 1126.8 | 256 |  8.0% |  0.0% | 0.05s |
| Greedy              | 1972.5 | 512 | 44.0% |  2.0% | 0.09s |
| Expectimax (d=2)    | 4245.9 | 512 | 94.0% | 24.0% | 0.88s |
| Expectimax (d=2,n=10) | 4821.2 | 512 |100.0% | 50.0% | 0.70s |

注:
- 当前 Expectimax 用的是 `corner + monotonicity + smoothness + empty + max-tile` 加权启发式，d=2 已能稳定打到 256/512。
- 没有跑完整的 d=3：50 局耗时 >4 分钟，留作后续基线对照（理论可达 1024+）。
- 这些数字在论文里偏低主要是因为我们的 Expectimax 启发式还没用 log-empty / 学习权重；目标是 PPO+CNN 能稳定超过 d=2。


## 参考资源

- [2048-AI论文](https://arxiv.org/abs/1604.05085): Temporal Difference Learning
- [AlphaGo Zero论文](https://www.nature.com/articles/nature24270): 自对弈+MCTS思想
- [OpenAI Baselines](https://github.com/openai/baselines): PPO/DQN参考实现
- [Gym接口文档](https://www.gymlibrary.dev/): 环境标准

## 下一步行动

让我们按照 Phase 1→2→3→4 的顺序，先实现：
1. ✅ 游戏引擎和测试
2. 随机/贪心基线（快速验证）
3. 第一个DQN+CNN agent（核心实现）
4. 完整的训练/评估流程

准备好后切换到 Act mode，我会逐步实现！
