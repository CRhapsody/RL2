# RL2 项目完整学习文档

> **RL2** — 一个极简、高性能的大语言模型（LLM）强化学习后训练框架  
> 仓库地址：[https://github.com/ChenmienTan/RL2](https://github.com/ChenmienTan/RL2)

---

## 目录

- [1. 项目概览](#1-项目概览)
  - [1.1 项目定位与核心价值](#11-项目定位与核心价值)
  - [1.2 支持的训练范式](#12-支持的训练范式)
  - [1.3 技术栈](#13-技术栈)
- [2. 项目目录结构](#2-项目目录结构)
- [3. 软件工程设计模式与架构思路](#3-软件工程设计模式与架构思路)
  - [3.1 整体架构：Actor-Critic + Rollout 三角架构](#31-整体架构actor-critic--rollout-三角架构)
  - [3.2 设计模式详解](#32-设计模式详解)
  - [3.3 并行策略体系（4D 并行）](#33-并行策略体系4d-并行)
- [4. 核心模块逐文件深度解析](#4-核心模块逐文件深度解析)
  - [4.1 Trainer 层](#41-trainer-层)
  - [4.2 Worker 层](#42-worker-层)
  - [4.3 Rollout 层](#43-rollout-层)
  - [4.4 Dataset 层](#44-dataset-层)
  - [4.5 Utils 工具层](#45-utils-工具层)
  - [4.6 Environment 层](#46-environment-层)
- [5. 以 `orz_ppo.sh` 为脉络的 RL Post-Training 全流程解析](#5-以-orz_pposh-为脉络的-rl-post-training-全流程解析)
  - [5.1 启动命令解析](#51-启动命令解析)
  - [5.2 初始化阶段](#52-初始化阶段)
  - [5.3 训练循环详解](#53-训练循环详解)
  - [5.4 数据流全景图](#54-数据流全景图)
- [6. 关键算法详解](#6-关键算法详解)
  - [6.1 PPO（Proximal Policy Optimization）](#61-ppoproximal-policy-optimization)
  - [6.2 GAE（Generalized Advantage Estimation）](#62-gaegeneralized-advantage-estimation)
  - [6.3 REINFORCE Baseline](#63-reinforce-baseline)
  - [6.4 KL 散度控制](#64-kl-散度控制)
- [7. 并行化实现细节](#7-并行化实现细节)
  - [7.1 FSDP（Fully Sharded Data Parallel）](#71-fsdpfully-sharded-data-parallel)
  - [7.2 Tensor Parallelism](#72-tensor-parallelism)
  - [7.3 Context Parallelism（Ring Attention）](#73-context-parallelismring-attention)
  - [7.4 序列长度均衡分区](#74-序列长度均衡分区)
- [8. 配置系统详解（Hydra）](#8-配置系统详解hydra)
- [9. 关键工程技巧与最佳实践](#9-关键工程技巧与最佳实践)
- [10. 扩展指南](#10-扩展指南)

---

## 1. 项目概览

### 1.1 项目定位与核心价值

RL2 是一个专注于 **LLM 强化学习后训练（RL Post-Training）** 的开源框架。其核心设计哲学是：

- **极简（Minimalist）**：~2000 行核心代码，无冗余抽象
- **高性能**：支持 4D 并行（DP + FSDP + TP + CP），GPU 利用率最大化
- **模块化**：Trainer / Worker / Rollout / Environment 清晰分层
- **灵活**：通过 Hydra 配置系统，一行命令切换训练范式

RL2 的典型应用场景是 **OpenReasonerZero（ORZ）** 风格的数学推理强化学习训练——用 PPO 算法让 LLM 学会逐步推理并给出正确答案。

### 1.2 支持的训练范式

| 训练范式 | Trainer 类 | 说明 |
|---------|-----------|------|
| **SFT** | `SFTTrainer` | 监督微调，基于 prompt-response 对 |
| **DPO** | `DPOTrainer` | 直接偏好优化，基于 chosen/rejected 对 |
| **RM** | `RMTrainer` | 奖励模型训练，Bradley-Terry 排序损失 |
| **PPO** | `PPOTrainer` | 近端策略优化，支持 GAE/REINFORCE 优势估计 |

### 1.3 技术栈

| 组件 | 技术 |
|------|------|
| 分布式训练 | PyTorch FSDP / Megatron-LM |
| 推理引擎 | SGLang（Router + Worker 架构） |
| 配置管理 | Hydra + OmegaConf |
| 模型加载 | HuggingFace Transformers |
| 长序列注意力 | Ring Flash Attention（zigzag 变体） |
| 实验追踪 | Weights & Biases (wandb) |
| 数据加载 | HuggingFace Datasets + torchdata StatefulDataLoader |

---

## 2. 项目目录结构

```
RL2/
├── RL2/                          # 核心库
│   ├── __init__.py
│   ├── datasets/                 # 数据集定义
│   │   ├── __init__.py           # 导出所有 Dataset 类和工具函数
│   │   ├── base.py               # BaseDataset, get_tensor_dict, pack_tensor_dicts, 
│   │   │                         #   StatefulCycleDataLoader, get_dataloaders
│   │   ├── rl.py                 # Sample, SampleGroup, RLDataset, base_generate
│   │   ├── sft.py                # SFTDataset
│   │   ├── dpo.py                # DPODataset
│   │   └── rm.py                 # RMDataset
│   │
│   ├── trainer/                  # 训练器
│   │   ├── __init__.py           # 导出 Trainer 基类
│   │   ├── base.py               # Trainer 基类（配置、checkpoint、wandb）
│   │   ├── ppo.py                # PPOTrainer（核心 RL 训练循环）
│   │   ├── sft.py                # SFTTrainer
│   │   ├── dpo.py                # DPOTrainer
│   │   ├── rm.py                 # RMTrainer
│   │   └── config/               # Hydra 配置文件
│   │       ├── ppo.yaml          # PPO 默认配置
│   │       ├── sft.yaml          # SFT 默认配置
│   │       ├── dpo.yaml          # DPO 默认配置
│   │       ├── rm.yaml           # RM 默认配置
│   │       ├── actor/
│   │       │   ├── fsdp.yaml     # Actor FSDP 后端配置
│   │       │   └── megatron.yaml # Actor Megatron 后端配置
│   │       ├── ref_actor/        # 参考 Actor 配置（结构同 actor/）
│   │       └── critic/           # Critic 配置（结构同 actor/）
│   │
│   ├── workers/                  # 计算工作节点
│   │   ├── __init__.py           # initialize_actor/critic/rollout 工厂函数
│   │   ├── base.py               # Worker 基类（tokenizer 加载）
│   │   ├── rollout.py            # Rollout Worker（SGLang 推理引擎管理）
│   │   ├── fsdp/                 # FSDP 后端实现
│   │   │   ├── __init__.py
│   │   │   ├── base.py           # FSDPWorker（FSDP 通用逻辑）
│   │   │   ├── actor.py          # FSDPActor（策略模型前向/更新）
│   │   │   └── critic.py         # FSDPCritic（价值模型前向/更新）
│   │   └── megatron/             # Megatron 后端实现
│   │       ├── __init__.py
│   │       ├── base.py           # MegatronWorker
│   │       ├── actor.py          # MegatronActor
│   │       └── critic.py         # MegatronCritic
│   │
│   └── utils/                    # 工具函数
│       ├── __init__.py
│       ├── algorithms.py         # RL 算法核心（PPO loss, GAE, KL, DPO loss 等）
│       ├── communication.py      # 分布式通信（HTTP 请求、进程组、广播）
│       ├── functions.py          # 分布式 logps/entropy 计算
│       ├── logging.py            # 日志、进度条、metrics 聚合
│       ├── sequences.py          # 序列打包、scatter/gather、CP 切片
│       ├── seqlen_balance.py     # Karmarkar-Karp 序列长度均衡分区
│       └── fsdp/                 # FSDP 并行化工具
│           ├── context_parallelism.py  # Ring Attention 实现
│           ├── data_parallelism.py     # FSDP 模型包装
│           └── tensor_parallelism.py   # TP 模型并行化
│
├── envs/                         # 环境定义（用户自定义）
│   ├── orz.py                    # OpenReasonerZero 数学环境
│   ├── equation_game.py          # 方程式游戏环境（多轮交互示例）
│   ├── deep_research.py          # 深度研究环境（工具调用示例）
│   └── gem.py                    # GEM 基准环境
│
├── examples/                     # 示例脚本
│   ├── orz_ppo.sh                # ORZ PPO 训练启动脚本
│   ├── orz_grpo.sh               # ORZ GRPO 训练脚本
│   ├── equation_game_ppo.sh      # 方程式游戏 PPO 脚本
│   └── ...
│
├── setup.py                      # 包安装配置
└── README.md                     # 项目说明
```

---

## 3. 软件工程设计模式与架构思路

### 3.1 整体架构：Actor-Critic + Rollout 三角架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         PPOTrainer                                  │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                    Training Loop                              │   │
│  │  for step in 1..total_steps:                                  │   │
│  │    ① tensor_dict, cu_seqs = rollout(train=True)               │   │
│  │    ② ref_actor.compute_logps(tensor_dict)     # if KL > 0    │   │
│  │    ③ critic.compute_values(tensor_dict)        # if GAE       │   │
│  │    ④ actor.compute_logps(tensor_dict)          # if multi-update│  │
│  │    ⑤ compute_advantages(tensor_dict, cu_seqs)                 │   │
│  │    ⑥ actor.ppo_update(tensor_dict)                            │   │
│  │    ⑦ critic.ppo_update(tensor_dict)            # if GAE       │   │
│  │    ⑧ actor.update_rollout(rollout)                            │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────────────────┐   │
│  │   Actor      │  │   Critic    │  │      Rollout             │   │
│  │  (FSDPActor) │  │ (FSDPCritic)│  │  ┌────────┐ ┌────────┐  │   │
│  │             │  │             │  │  │ Router │→│Workers │  │   │
│  │  策略模型    │  │  价值模型    │  │  └────────┘ └────────┘  │   │
│  │  (CausalLM) │  │ (TokenCls)  │  │  SGLang 推理引擎         │   │
│  └─────────────┘  └─────────────┘  └──────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

**核心数据流**：
1. **Rollout** 使用 SGLang 推理引擎生成 response → 环境打分 → 收集 `tensor_dict`
2. **Actor/Critic** 使用 FSDP 分布式训练计算 logps/values
3. **Trainer** 协调三者，执行 PPO 更新
4. Actor 权重同步回 Rollout 的 SGLang Worker

### 3.2 设计模式详解

#### 3.2.1 模板方法模式（Template Method）

`Trainer` 基类定义了训练骨架，子类只需实现特定逻辑：

```python
# base.py — 定义通用的 checkpoint 加载/保存、wandb 初始化
class Trainer:
    def __init__(self, config): ...
    def load_ckpt(self, workers): ...
    def save_ckpt(self, workers, step): ...
    def save_model(self, workers): ...

# ppo.py — 只实现 PPO 特有的训练循环
class PPOTrainer(Trainer):
    async def train(self): ...  # PPO 训练循环

# sft.py — 只实现 SFT 特有的训练循环
class SFTTrainer(Trainer):
    def train(self): ...  # SFT epoch 循环
```

#### 3.2.2 工厂模式（Factory Method）

`workers/__init__.py` 根据 Hydra 配置动态选择后端：

```python
def initialize_actor(config, train):
    backend = HydraConfig.get().runtime.choices.get("actor" if train else "ref_actor")
    if backend == "fsdp":
        return FSDPActor(config, train)
    elif backend == "megatron":
        return MegatronActor(config, train)
```

用户只需在配置中指定 `actor: fsdp` 或 `actor: megatron`，无需修改代码。

#### 3.2.3 策略模式（Strategy Pattern）

优势估计算法可插拔切换：

```python
# algorithms.py
if config.adv.estimator == "gae":
    tensor_dict_delta = _compute_gae(processed_tensor_dict, ...)
elif config.adv.estimator == "reinforce":
    tensor_dict_delta = _compute_reinforce_adv(processed_tensor_dict, ...)
```

KL 惩罚方式也是策略模式：`reward` 型（加到奖励上）、`loss` 型（加到损失上）、`advantage` 型（加到优势上）。

#### 3.2.4 观察者模式 / 装饰器模式

`@time_logger` 装饰器透明地为每个关键函数添加计时日志：

```python
@time_logger("rollout")
async def __call__(self, train, step): ...

@time_logger("update_actor")
def ppo_update(self, tensor_dict, step): ...
```

自动检测同步/异步函数，记录到 wandb 的 `timing/` namespace。

#### 3.2.5 组合模式（Composite）

`SampleGroup` 组合多个 `Sample`，对外提供统一接口：

```python
class SampleGroup:
    def __init__(self, ...):
        self.samples = [Sample(...) for _ in range(responses_per_prompt)]
    
    async def generate(self, ...):  # 并发生成所有 sample
        await asyncio.gather(*(generate_fn(..., sample) for sample in self.samples))
```

#### 3.2.6 依赖注入 + 插件式环境

环境通过文件路径动态加载，实现零耦合：

```python
# rollout.py — 动态导入用户环境
spec = importlib.util.spec_from_file_location("custom_module", self.config.env_path)
self.env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(self.env)
```

用户只需实现一个 `generate` 函数（或 `env_step` + `base_generate`）。

### 3.3 并行策略体系（4D 并行）

```
┌──────────────────────────────────────────────────────────┐
│                     4D 并行体系                           │
│                                                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐  │
│  │     DDP      │  │    FSDP     │  │       TP        │  │
│  │  数据并行    │  │ 参数分片    │  │   张量并行      │  │
│  │  (ddp dim)  │  │ (fsdp dim)  │  │   (tp dim)      │  │
│  └─────────────┘  └─────────────┘  └─────────────────┘  │
│                                                          │
│  ┌─────────────────────────────────────────────────────┐ │
│  │              Context Parallelism (CP)                │ │
│  │         Ring Attention (zigzag 变体)                  │ │
│  │         序列维度并行，处理超长序列                      │ │
│  └─────────────────────────────────────────────────────┘ │
│                                                          │
│  Device Mesh 示例 (8 GPUs, tp=2, cp=2):                  │
│  ┌──────────────────────────────────────┐                │
│  │  model_mesh: (ddp=1, fsdp=4, tp=2)  │                │
│  │  data_mesh:  (dp=2, cp=2, tp=2)     │                │
│  └──────────────────────────────────────┘                │
└──────────────────────────────────────────────────────────┘
```

---

## 4. 核心模块逐文件深度解析

### 4.1 Trainer 层

#### `RL2/trainer/base.py` — Trainer 基类

**职责**：配置解析、wandb 初始化、checkpoint 管理

**核心逻辑**：
1. **配置解析**：`OmegaConf.resolve(config)` 解析所有 `${}` 插值
2. **Checkpoint 恢复**：支持 `load_ckpt_from: latest` 自动找最新 checkpoint
3. **模型路径重写**：加载 checkpoint 时，自动将 `actor.model_name` 和 `rollout.server_args.model_path` 指向 checkpoint 中的模型
4. **分布式 Checkpoint**：使用 `torch.distributed.checkpoint`（DCP）保存/加载，支持不同并行度间的 resharding

```python
class Trainer:
    def __init__(self, config):
        OmegaConf.resolve(config)
        # 自动查找最新 checkpoint
        if self.load_dir == "latest":
            load_dirs = glob.glob(f"{config.trainer.save_dir}/step*")
            self.load_dir = max(load_dirs, key=lambda d: int(d.split("/step")[-1]))
        # 重写模型路径
        if self.load_dir:
            config.actor.model_name = f"{self.load_dir}/actor/model"
            config.rollout.server_args.model_path = f"{self.load_dir}/actor/model"
```

#### `RL2/trainer/ppo.py` — PPOTrainer

**职责**：编排 PPO 训练的完整循环

**关键特性**：
- 使用 `asyncio` 驱动异步 rollout
- `@shutdown_processes_when_exit` 确保 SGLang 进程清理
- `@with_session` 管理 aiohttp 会话生命周期
- 支持 `eval_only` 模式（只做推理评估）

```python
class PPOTrainer(Trainer):
    @shutdown_processes_when_exit
    @with_session
    async def train(self):
        for step in range(1, total_steps + 1):
            # ① Rollout: 生成 + 环境评分
            tensor_dict, cu_seqs = await self.rollout(True, step)
            # ② 计算参考模型 logps（KL 控制）
            if self.config.actor.kl.coef > 0:
                tensor_dict = self.ref_actor.compute_logps(tensor_dict, step)
            # ③ 计算价值函数（GAE 需要）
            if self.config.adv.estimator == "gae":
                tensor_dict = self.critic.compute_values(tensor_dict, step)
            # ④ 计算优势
            compute_advantages(self.config, tensor_dict, cu_seqs, step)
            # ⑤ PPO 更新
            self.actor.ppo_update(tensor_dict, step)
            if self.config.adv.estimator == "gae":
                self.critic.ppo_update(tensor_dict, step)
            # ⑥ 同步权重到推理引擎
            self.actor.update_rollout(self.rollout, step)
```

#### `RL2/trainer/sft.py` — SFTTrainer

**职责**：标准监督微调

```python
class SFTTrainer(Trainer):
    def train(self):
        for epoch in range(n_epochs):
            for tensor_dict in train_dataloader:
                self.actor.sft_step(tensor_dict, True, step)
```

#### `RL2/trainer/dpo.py` — DPOTrainer

**职责**：直接偏好优化训练

```python
class DPOTrainer(Trainer):
    def train(self):
        for epoch in range(n_epochs):
            for tensor_dict in train_dataloader:
                # 先用参考模型计算 ref_logps
                tensor_dict = self.ref_actor.compute_logps(tensor_dict, step, pair=True)
                # 再做 DPO 更新
                self.actor.dpo_step(tensor_dict, True, step)
```

#### `RL2/trainer/rm.py` — RMTrainer

**职责**：奖励模型训练（Bradley-Terry 排序损失）

```python
class RMTrainer(Trainer):
    def train(self):
        for epoch in range(n_epochs):
            for tensor_dict in train_dataloader:
                self.critic.rm_step(tensor_dict, True, step)
```

### 4.2 Worker 层

#### `RL2/workers/base.py` — Worker 基类

最简基类，只负责加载 tokenizer：

```python
class Worker:
    def __init__(self, config, train):
        self.config = config
        self.train = train
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
```

#### `RL2/workers/__init__.py` — 工厂函数

根据 Hydra 配置的 `runtime.choices` 动态选择后端（fsdp / megatron）：

```python
def initialize_actor(config, train):
    backend = HydraConfig.get().runtime.choices.get("actor" if train else "ref_actor")
    if backend == "fsdp":
        return FSDPActor(config, train)
    elif backend == "megatron":
        return MegatronActor(config, train)
```

#### `RL2/workers/fsdp/base.py` — FSDPWorker

**职责**：FSDP 后端的通用逻辑

**核心功能**：

1. **双 Device Mesh 设计**：
   ```python
   # 模型并行 mesh：(ddp, fsdp, tp) — 用于模型初始化和参数分片
   self.model_device_mesh = init_device_mesh("cuda", ("ddp", "fsdp", "tp"), ...)
   # 数据并行 mesh：(dp, cp, tp) — 用于数据分发和序列切片
   self.device_mesh = init_device_mesh("cuda", ("dp", "cp", "tp"), ...)
   ```

2. **Meta Tensor 初始化**：非 rank0 进程在 meta device 上初始化模型（零显存），FSDP 的 `sync_module_states=True` 会自动广播权重

3. **模型/优化器 Offload**：
   ```python
   def _load_model_to_device(self, device):  # CPU ↔ GPU 切换
   def _load_optimizer_to_device(self, device):  # 优化器状态 offload
   ```

4. **Loss 缩放**：
   ```python
   def _scale_loss(self, loss):
       return self.device_mesh["dp"].size() * self.config.cp_size * loss
   ```
   FSDP 默认对梯度做 `mean` 归约，但我们需要在 DP 维度上 `sum`（因为每个 DP rank 处理不同的 minibatch），所以乘以 `dp_size * cp_size`。

5. **Checkpoint 保存**：使用 DCP 保存分布式 checkpoint（optimizer + scheduler），以及完整模型权重。

#### `RL2/workers/fsdp/actor.py` — FSDPActor

**职责**：策略模型的前向传播和 PPO 更新

**关键方法**：

1. **`_forward`**：核心前向传播
   ```python
   def _forward(self, minibatch, prefix="", return_entropy=False):
       # ① Context Parallelism: 切分序列
       minibatch, cu_seqlens = slide_along_cp(minibatch, cp_group, tp_size)
       update_ring_attn_params(cp_group, cu_seqlens)
       # ② 模型前向
       logits = self.model(input_ids=..., position_ids=...).logits.to(float32)
       # ③ 计算 logps 和 entropy（支持 TP 下的分片 logits）
       compute_logps_and_entropy(logits / temperature, minibatch, tp_group, ...)
       # ④ 收集 CP 各 rank 的结果
       return gather_along_cp(minibatch, cp_group, cu_seqlens)
   ```

2. **`compute_logps`**：推理模式下计算 log 概率（用于 ref_actor 或 old_logps）

3. **`ppo_update`**：PPO 训练更新
   ```python
   def ppo_update(self, tensor_dict, step):
       if step < self.config.freeze_steps:  # 冻结前 N 步
           return
       batches = self._scatter_data(tensor_dict, pack_minibatches=True)
       for batch in batches:  # update_per_rollout 次更新
           for minibatch in batch:
               minibatch = self._forward(minibatch, return_entropy=True)
               losses, clip_ratios, kl = actor_ppo_loss(self.config, minibatch)
               loss = aggregate_values(losses, ...)
               self._scale_loss(loss).backward()
           self._optimizer_step()  # 每个 batch 更新一次
   ```

4. **`update_rollout`**：将训练后的权重同步到 SGLang 推理引擎
   ```python
   def update_rollout(self, rollout, step):
       state_dict = self._get_model_state_dict()  # 获取分布式 state_dict
       rollout.update(state_dict.items())  # 通过 HTTP 发送到 SGLang Worker
   ```

#### `RL2/workers/fsdp/critic.py` — FSDPCritic

**职责**：价值模型的前向传播和 PPO 更新

使用 `AutoModelForTokenClassification(num_labels=1)` 作为价值模型——这是一个巧妙的设计：
- 复用 CausalLM 的 backbone
- 将 `lm_head` 替换为 `score`（1 维输出）
- 每个 token 输出一个标量 value

```python
class FSDPCritic(FSDPWorker):
    def __init__(self, config):
        self.model = AutoModelForTokenClassification.from_pretrained(
            config.model_name, num_labels=1, ...
        )
    
    def _forward(self, minibatch, prefix=""):
        # value = model(input_ids).logits.squeeze(-1) * action_mask
        minibatch[f"{prefix}values"] = self.model(...).logits.squeeze(-1) * minibatch["action_mask"]
```

### 4.3 Rollout 层

#### `RL2/workers/rollout.py` — Rollout

**职责**：管理 SGLang 推理引擎，协调数据收集

**架构**：
```
Rank 0:                          Other Ranks:
┌──────────────┐                 ┌──────────────┐
│  DataLoader  │                 │              │
│  Environment │                 │   SGLang     │
│  Router      │                 │   Worker     │
│  SGLang Worker│                │   (TP shard) │
└──────────────┘                 └──────────────┘
```

**初始化流程**：
1. `_prepare_device_mesh`：创建 `(dp, tp)` mesh（注意：这里的 tp 是 SGLang 的 tp，不是训练的 tp）
2. `_prepare_environment_variables`：收集所有 TP rank 的 `CUDA_VISIBLE_DEVICES`
3. `_prepare_environment`：动态加载用户环境文件
4. `_launch_router_process`：启动 SGLang Router（只在 rank 0）
5. `_launch_server_process`：启动 SGLang Worker（每个 TP group 的 rank 0）

**Rollout 流程**（`__call__`）：
```python
async def __call__(self, train, step):
    # 只在 rank 0 执行数据收集
    if dist.get_rank() == 0:
        # 异步并发生成所有 SampleGroup
        while completed_groups < groups_to_complete:
            sample_groups = dataloader(batch_size)
            for sg in sample_groups:
                pendings.add(asyncio.create_task(sg.generate(router_url, env.generate)))
            done, pendings = await asyncio.wait(pendings, return_when=FIRST_COMPLETED)
            for task in done:
                sample_group = task.result()
                # 动态过滤：如果所有 response 的 reward 标准差为 0，跳过
                if dynamic_filtering and std(rewards) == 0:
                    continue
                all_tensor_dicts.extend(sample_group.to_all_tensor_dicts_and_metrics())
    
    # 所有 rank 同步（使用 GLOO 避免影响 SGLang 的 NCCL）
    dist.barrier(group=get_gloo_group())
    
    # 释放 SGLang 的 GPU 显存给训练使用
    await async_request(worker_url, "release_memory_occupation", ...)
    
    return tensor_dict, cu_seqs
```

**权重更新**（`update`）：
```python
def update(self, named_tensor_generator):
    # ① 释放 KV cache 显存
    sync_request(worker_url, "resume_memory_occupation", tags=["weights"])
    # ② 按 bucket 收集参数
    for name, tensor in named_tensor_generator:
        # 将 DTensor 转为完整 tensor
        if isinstance(tensor, DTensor):
            tensor = tensor.redistribute(placements=[Replicate()]).to_local()
        dtype_to_named_tensors[tensor.dtype].append((name, tensor))
        if bucket_size > threshold:
            # ③ Flatten + TP gather + HTTP 发送
            _update_tensor_bucket(dtype_to_named_tensors)
    # ④ 恢复 KV cache
    sync_request(worker_url, "resume_memory_occupation", tags=["kv_cache"])
```

### 4.4 Dataset 层

#### `RL2/datasets/base.py` — 基础设施

**`get_tensor_dict`**：将 token 序列转为训练用的 tensor dict
```python
def get_tensor_dict(states, actions, action_mask, max_length=None, rm=False):
    if not rm:
        states = states[:-1]   # 输入序列（去掉最后一个 token）
        actions = actions[1:]  # 目标序列（去掉第一个 token）
        action_mask = action_mask[1:]
    return {
        "states": LongTensor(states),      # 输入 token ids
        "eos_mask": LongTensor([0,...,1]),  # 最后一个位置为 1
        "position_ids": arange(len),       # 位置编码
        "actions": LongTensor(actions),    # 目标 token ids
        "action_mask": LongTensor(mask),   # 哪些位置是 action（需要计算 loss）
    }
```

**`pack_tensor_dicts`**：将多个 tensor dict pad 后拼接成 batch

**`StatefulCycleDataLoader`**：支持 checkpoint 的循环数据加载器
```python
class StatefulCycleDataLoader(StatefulDataLoader):
    def __call__(self, batch_size):
        # 支持可变 batch_size 的取数据
        # 数据用完自动从头循环
```

**`_tokenize_messages`**：多轮对话的 tokenization
- 处理 `apply_chat_template` 的增量编码
- 当 `next_state` 不是 `prev_state + action` 的前缀时，创建新的 trajectory 段

#### `RL2/datasets/rl.py` — RL 数据集

**`Sample`** 数据类：
```python
@dataclass
class Sample:
    class Status(Enum):
        RUNNING = "running"   # 正在生成
        ABORTED = "aborted"   # 被中断（partial rollout）
        DONE = "done"         # 完成

    sample: Dict             # 原始数据（prompt、answer 等）
    state_text: str          # 当前状态文本
    action_text: str         # 当前动作文本（LLM 生成的 response）
    state_dict: Dict         # 当前 trajectory 的 token 级数据
    state_dicts: List[Dict]  # 所有 trajectory 段
    turn: int                # 当前轮次
    metrics: Dict            # 评估指标
    status: Status           # 当前状态
```

**`base_generate`**：通用的 RL 生成循环
```python
async def base_generate(config, tokenizer, router_url, sample, env_step_fn):
    # 初始化状态
    sample.state_text = tokenizer.apply_chat_template(messages, ...)
    sample.state_dict = initialize_state_dict(tokenizer, sample.state_text)
    
    while True:
        # LLM 生成
        response = await async_request(router_url, "generate", json={
            "input_ids": sample.state_dict["states"],
            "sampling_params": {...},
            "return_logprob": True
        })
        add_llm_response(sample, response)  # 更新 token 级数据
        if sample.status == ABORTED: return
        
        # 环境评估
        response = await env_step_fn(sample)
        add_env_response(tokenizer, sample, response)  # 更新奖励
        if sample.status == DONE: return
```

**`SampleGroup`**：管理同一 prompt 的多个 response
```python
class SampleGroup:
    async def generate(self, router_url, generate_fn):
        # 并发生成 responses_per_prompt 个 response
        await asyncio.gather(*(
            generate_fn(config, tokenizer, router_url, sample)
            for sample in self.samples
        ))
```

### 4.5 Utils 工具层

#### `RL2/utils/algorithms.py` — RL 算法核心

**KL 散度近似**（三种估计器）：
```python
def compute_approx_kl(logps, ref_logps, estimator):
    log_ratio = logps - ref_logps
    if estimator == "k1":    return log_ratio           # 一阶近似
    elif estimator == "k2":  return log_ratio.pow(2)/2  # 二阶近似
    elif estimator == "k3":  return log_ratio + exp(-log_ratio) - 1  # 全近似
```

**GAE 计算**：
```python
def _compute_gae(tensor_dict, gamma, lamda):
    # δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
    deltas = rewards + gamma * next_values - old_values
    # A_t = δ_t + γλ * A_{t+1}（反向递推）
    gae = 0
    for t in reversed(range(T)):
        gae = deltas[:, t] + gamma * lamda * gae
    # 标准化
    advantages = (gaes - mean) / (std + eps) * action_mask
```

**REINFORCE 优势**：
```python
def _compute_reinforce_adv(tensor_dict, responses_per_prompt, ...):
    rewards = tensor_dict["rewards"].sum(-1).view(-1, responses_per_prompt)
    if responses_per_prompt == 1 or global_norm:
        baseline = rewards.mean()       # 全局 baseline
    else:
        baseline = rewards.mean(-1)     # per-prompt baseline（GRPO 风格）
    advantages = (rewards - baseline) / std
```

**PPO Actor Loss**：
```python
def actor_ppo_loss(config, minibatch):
    ratio = exp(logps - old_logps)
    clipped_ratio = clamp(ratio, 1-ε, 1+ε)
    loss = -min(advantages * ratio, advantages * clipped_ratio)
    
    if config.kl.type == "loss":     # KL 加到 loss 上
        loss += kl_coef * kl_loss
    if config.tis_coef > 0:          # Truncated Importance Sampling
        tis = exp(logps - llm_logps).clamp(max=tis_coef)
        loss *= tis
    loss -= entropy_coef * entropy   # 熵正则化
```

**PPO Critic Loss**：
```python
def critic_ppo_loss(config, minibatch):
    clipped_values = clamp(values, old_values - ε, old_values + ε)
    loss = max((values - returns)², (clipped_values - returns)²)
```

#### `RL2/utils/functions.py` — 分布式计算工具

**分布式 LogSumExp**（支持 TP）：
```python
def _compute_logsumexp(logits, process_group, chunk_size=1024):
    # 每个 TP rank 只有 vocab 的一个 shard
    # ① 各 rank 本地 logsumexp
    logsumexp = torch.logsumexp(logits_chunk, -1)
    # ② AllGather 所有 rank 的结果
    dist.all_gather(logsumexps, logsumexp, group=process_group)
    # ③ 再做一次 logsumexp 得到全局结果
    return torch.logsumexp(stacked_logsumexps, -1)
```

**分布式 Action Logits 收集**（支持 TP）：
```python
def gather_action_logits(logits, actions, process_group):
    # 每个 rank 只收集属于自己 shard 范围内的 action logits
    local_mask = (actions >= start) & (actions < end)
    action_logits = where(local_mask, gather(logits, local_actions), 0.0)
    # AllReduce 合并
    return _differentiable_all_reduce(action_logits, process_group)
```

**可微分 AllReduce**：
```python
def _differentiable_all_reduce(tensor, process_group):
    detached = tensor.detach()
    dist.all_reduce(detached, ReduceOp.SUM, group=process_group)
    return tensor + detached - tensor.detach()  # 直通梯度
```

#### `RL2/utils/sequences.py` — 序列打包与分发

**Minibatch 打包**：
```python
def _tensor_dict_to_minibatches(tensor_dict, multiple_of, max_length_per_dp, pair):
    # ① 计算每个序列的长度
    seq_len_list = (tensor_dict["eos_mask"].argmax(-1) + 1).tolist()
    # ② 使用 Karmarkar-Karp 算法均衡分区
    partitions = get_seqlen_balanced_partitions(seq_len_list, n_minibatches)
    # ③ 确保最长 minibatch 不超过 max_length_per_dp
    # ④ 确保 minibatch 数量是 multiple_of（dp_size）的倍数
```

**CP 序列切片**（zigzag 模式）：
```python
def slide_along_cp(minibatch, process_group, multiple_of):
    # 将每个序列切成 2*cp_size 份
    # rank k 取第 k 份和第 (2*cp_size-k-1) 份（zigzag 模式）
    # 这确保了 causal mask 下的负载均衡
    chunk_size = len(tensor) // (2 * cp_size)
    start_1 = cp_rank * chunk_size
    start_2 = (2 * cp_size - cp_rank - 1) * chunk_size
    return cat(tensor[start_1:end_1], tensor[start_2:end_2])
```

#### `RL2/utils/seqlen_balance.py` — Karmarkar-Karp 均衡分区

实现了 **Largest Differencing Method (LDM)** 算法，用于将不等长序列均衡地分配到 k 个分区中：

```python
def karmarkar_karp(seqlen_list, k_partitions, equal_size):
    # 使用最小堆维护状态
    # 每次取出 spread 最大的两个状态，合并（最大配最小）
    # 最终得到 spread 最小的分区方案
```

这是一个 NP-hard 问题（多路分区问题）的高效近似算法。

#### `RL2/utils/communication.py` — 通信工具

**进程组初始化**：
```python
def initialize_global_process_group(create_gloo_group=False):
    dist.init_process_group("nccl")  # 主通信后端
    if create_gloo_group:
        GLOO_GROUP = dist.new_group(backend="gloo")  # 用于 CPU 同步
```

**异步 HTTP 请求**（与 SGLang 通信）：
```python
async def async_request(url, endpoint, method="POST", ...):
    async with SESSION.post(f"{url}/{endpoint}", **kwargs) as response:
        return await response.json()
```

#### `RL2/utils/logging.py` — 日志工具

**时间装饰器**：自动检测同步/异步函数
```python
def time_logger(name):
    def decorator(func):
        if inspect.iscoroutinefunction(func):
            async def wrapper(*args, **kwargs):
                start = time.perf_counter()
                output = await func(*args, **kwargs)
                wandb.log({"timing/{name}": time.perf_counter() - start})
                return output
        else:
            def wrapper(*args, **kwargs): ...
```

#### `RL2/utils/fsdp/context_parallelism.py` — Ring Attention

通过 monkey-patching HuggingFace Transformers 的 Flash Attention 实现：

```python
# 替换全局的 flash attention 函数
transformers.modeling_flash_attention_utils._flash_attention_forward = _flash_attention_forward
ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = flash_attention_forward

def _flash_attention_forward(...):
    # 使用 zigzag_ring_flash_attn_varlen_func 替代标准 flash attention
    return zigzag_ring_flash_attn_varlen_func(
        q, k, v,
        cu_seqlens=DATA_PARAMS["cu_seqlens"],
        max_seqlen=DATA_PARAMS["max_seqlen"],
        group=DATA_PARAMS["group"],  # CP 通信组
        causal=True
    )
```

#### `RL2/utils/fsdp/data_parallelism.py` — FSDP 包装

```python
def prepare_dp_model(model, dtype, sync_module_states, device_mesh):
    # 自动检测 transformer layer 类（通过 model._no_split_modules）
    auto_wrap_policy = transformer_auto_wrap_policy(transformer_layer_cls=...)
    # 使用 HYBRID_SHARD 策略：节点内 FSDP，节点间 DDP
    return FSDP(model, sharding_strategy=HYBRID_SHARD, device_mesh=device_mesh, ...)
```

#### `RL2/utils/fsdp/tensor_parallelism.py` — 张量并行

支持 Llama/Qwen2/Qwen3 系列模型的 TP：

```python
# Actor 的 TP 方案
parallelize_plan = {
    "model.embed_tokens": ColwiseParallel(output_layouts=Shard(1)),  # 词表按列切
    "self_attn.q_proj": ColwiseParallel(),   # QKV 按列切
    "self_attn.o_proj": RowwiseParallel(),   # Output 按行切
    "mlp.gate_proj": ColwiseParallel(),      # MLP 按列切
    "mlp.down_proj": RowwiseParallel(),      # MLP 按行切
    "model.norm": SequenceParallel(),        # 序列并行
    "lm_head": ColwiseParallel(),            # LM head 按列切
}
```

### 4.6 Environment 层

#### `envs/orz.py` — OpenReasonerZero 数学环境

最简单的单轮环境——LLM 生成答案，`math_verify` 验证正确性：

```python
async def env_step(sample):
    reward = float(verify(parse(sample.sample["answer"]), parse(sample.action_text)))
    return {"next_state": None, "done": True, "reward": reward}

generate = partial(base_generate, env_step_fn=env_step)
```

#### `envs/equation_game.py` — 多轮交互环境

展示了多轮 RL 环境的实现模式：

```python
async def env_step(sample):
    # 解析 LLM 的猜测
    guess = extract_guess(sample.action_text)
    if guess == target:
        return {"next_state": None, "done": True, "reward": 1.0}
    # 给出提示，继续下一轮
    hint = "too high" if guess > target else "too low"
    next_state = sample.state_text + sample.action_text + f"\n[Hint: {hint}]\n"
    return {"next_state": next_state, "done": False, "reward": step_reward}
```

---

## 5. 以 `orz_ppo.sh` 为脉络的 RL Post-Training 全流程解析

### 5.1 启动命令解析

```bash
torchrun \
    --nproc_per_node=4 \                              # 4 GPU
    -m RL2.trainer.ppo \                              # 入口：PPOTrainer
    rollout.train.path=Chenmien/OpenReasonerZero \    # 训练数据集
    rollout.train.prompts_per_rollout=128 \           # 每轮 rollout 128 个 prompt
    rollout.train.responses_per_prompt=64 \           # 每个 prompt 64 个 response
    rollout.train.sampling_params.max_new_tokens=8192 \  # 最大生成长度
    rollout.test.path=Chenmien/OlympiadBench \        # 测试数据集
    rollout.env_path=envs/orz.py \                    # 环境：数学验证
    actor.model_name=Qwen/Qwen2.5-7B \               # 策略模型
    actor.cp_size=2 \                                 # Context Parallelism = 2
    actor.max_length_per_device=8192 \                # 每 GPU 最大序列长度
    actor.freeze_steps=4 \                            # 前 4 步冻结 actor
    critic.model_name=Qwen/Qwen2.5-7B \              # 价值模型
    critic.cp_size=2 \
    critic.max_length_per_device=8192 \
    adv.estimator=gae \                               # 使用 GAE 优势估计
    trainer.project=OpenReasonerZero \                # wandb 项目
    trainer.experiment_name=qwen2.5-7b-ppo \          # 实验名
    trainer.total_steps=512 \                         # 总训练步数
    trainer.test_freq=8 \                             # 每 8 步测试一次
    trainer.save_freq=32                              # 每 32 步保存 checkpoint
```

### 5.2 初始化阶段

```
启动 torchrun (4 GPUs)
    │
    ├─① initialize_global_process_group(create_gloo_group=True)
    │   ├─ dist.init_process_group("nccl")     # NCCL 通信
    │   ├─ torch.cuda.set_device(LOCAL_RANK)   # 绑定 GPU
    │   └─ GLOO_GROUP = new_group("gloo")      # CPU 同步组
    │
    ├─② PPOTrainer.__init__(config)
    │   ├─ Trainer.__init__()
    │   │   ├─ OmegaConf.resolve(config)       # 解析配置插值
    │   │   ├─ 检查 load_ckpt_from              # checkpoint 恢复
    │   │   └─ wandb.init()                     # rank 0 初始化 wandb
    │   │
    │   ├─ Actor 初始化
    │   │   ├─ initialize_actor(config.actor, train=True)
    │   │   │   └─ FSDPActor(config, train=True)
    │   │   │       ├─ Worker.__init__() → 加载 tokenizer
    │   │   │       ├─ FSDPWorker.__init__()
    │   │   │       │   ├─ model_device_mesh: (ddp=1, fsdp=2, tp=1)
    │   │   │       │   └─ data_device_mesh: (dp=2, cp=2, tp=1)
    │   │   │       ├─ AutoModelForCausalLM.from_pretrained("Qwen2.5-7B")
    │   │   │       │   └─ rank 0 加载权重, 其他 rank 用 meta tensor
    │   │   │       └─ _prepare_model_optimizer()
    │   │   │           ├─ gradient_checkpointing_enable()
    │   │   │           ├─ prepare_dp_model() → FSDP 包装
    │   │   │           └─ AdamW optimizer
    │   │   └─ actor.prepare_scheduler(total_steps=512)
    │   │
    │   ├─ Critic 初始化（结构同 Actor，但用 TokenClassification）
    │   │
    │   └─ Rollout 初始化
    │       └─ Rollout(config.rollout)
    │           ├─ rank 0:
    │           │   ├─ 加载训练/测试 DataLoader
    │           │   ├─ _prepare_environment() → 加载 envs/orz.py
    │           │   └─ _launch_router_process() → SGLang Router
    │           ├─ dist.barrier(gloo)  # 等待所有 rank 就绪
    │           └─ 每个 TP group 的 rank 0:
    │               └─ _launch_server_process() → SGLang Worker
    │                   ├─ 加载 Qwen2.5-7B 到推理引擎
    │                   └─ 注册到 Router
    │
    └─③ asyncio.run(trainer.train())
```

### 5.3 训练循环详解

```
for step in 1..512:
    │
    ├─① Rollout（异步，rank 0 驱动）
    │   ├─ 从 DataLoader 取 128 个 prompt
    │   ├─ 每个 prompt 创建 SampleGroup (64 responses)
    │   ├─ 并发调度所有 SampleGroup.generate()
    │   │   ├─ 每个 Sample:
    │   │   │   ├─ apply_chat_template → state_text
    │   │   │   ├─ initialize_state_dict → token 编码
    │   │   │   ├─ async_request(router, "generate") → LLM 生成
    │   │   │   ├─ add_llm_response → 记录 action tokens + logps
    │   │   │   ├─ env_step → math_verify 验证 → reward ∈ {0, 1}
    │   │   │   └─ add_env_response → 记录 reward, 标记 DONE
    │   │   └─ 返回 SampleGroup
    │   ├─ 动态过滤：跳过 reward 标准差为 0 的 group
    │   ├─ 收集 tensor_dict + metrics
    │   ├─ dist.barrier(gloo) — 所有 rank 同步
    │   ├─ release_memory_occupation(weights, kv_cache) — 释放推理显存
    │   └─ 返回 (tensor_dict, cu_seqs)
    │
    ├─② Compute ref_logps（如果 kl.coef > 0）
    │   └─ ref_actor.compute_logps(tensor_dict)
    │       ├─ scatter_data → 分发到各 DP rank
    │       ├─ _forward(minibatch, prefix="ref_")
    │       │   ├─ slide_along_cp → CP 切片
    │       │   ├─ model(input_ids) → logits
    │       │   ├─ compute_logps_and_entropy → ref_logps
    │       │   └─ gather_along_cp → 收集
    │       └─ gather_data → 汇总到 rank 0
    │
    ├─③ Compute values（GAE 需要）
    │   └─ critic.compute_values(tensor_dict)
    │       ├─ scatter_data → 分发
    │       ├─ _forward(minibatch, prefix="old_")
    │       │   └─ model(input_ids).logits.squeeze(-1) → old_values
    │       └─ gather_data → 汇总
    │
    ├─④ Compute old_logps（多次更新时需要）
    │   └─ actor.compute_logps(tensor_dict)
    │
    ├─⑤ Compute Advantages（rank 0）
    │   ├─ KL reward 惩罚：rewards -= kl_coef * approx_kl
    │   ├─ 按 cu_seqs 拆分 trajectory，提取 action tokens
    │   ├─ GAE 计算：
    │   │   ├─ δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
    │   │   ├─ A_t = δ_t + γλ * A_{t+1}
    │   │   └─ 标准化：(A - mean) / (std + eps)
    │   └─ 写回 tensor_dict["advantages"], tensor_dict["returns"]
    │
    ├─⑥ Actor PPO Update
    │   ├─ scatter_data(pack_minibatches=True) → 分发 + 打包
    │   ├─ resume_memory_occupation(weights) → 加载模型到 GPU
    │   ├─ for batch in batches:  # update_per_rollout 次
    │   │   ├─ for minibatch in batch:
    │   │   │   ├─ _forward(return_entropy=True) → logps, entropy
    │   │   │   ├─ actor_ppo_loss → PPO 裁剪损失
    │   │   │   └─ scale_loss(loss).backward()
    │   │   └─ optimizer_step() → clip_grad_norm + AdamW step
    │   └─ 记录 metrics (loss, entropy, clip_ratio, kl)
    │
    ├─⑦ Critic PPO Update（结构同 Actor）
    │   ├─ critic_ppo_loss → 价值函数裁剪损失
    │   └─ optimizer_step()
    │
    ├─⑧ Save Checkpoint（每 32 步）
    │   ├─ actor.save_ckpt → model + optimizer + scheduler
    │   ├─ critic.save_ckpt → model + optimizer + scheduler
    │   └─ DCP save trainer state (step, dataloader)
    │
    ├─⑨ Update Rollout（同步权重到 SGLang）
    │   ├─ actor._get_model_state_dict()
    │   ├─ 按 dtype 分组，flatten 成 bucket
    │   ├─ TP gather → 收集所有 TP shard
    │   └─ HTTP POST → SGLang Worker 更新权重
    │
    └─⑩ Test（每 8 步）
        └─ await rollout(train=False, step)
            ├─ temperature=0.0（贪心解码）
            └─ 记录测试 metrics
```

### 5.4 数据流全景图

```
                     ┌──────────────────────────────────┐
                     │          tensor_dict              │
                     │  ┌─────────────────────────────┐  │
                     │  │ states:     [B, L] LongTensor│  │
                     │  │ actions:    [B, L] LongTensor│  │
                     │  │ action_mask:[B, L] LongTensor│  │
                     │  │ eos_mask:   [B, L] LongTensor│  │
                     │  │ position_ids:[B, L] LongTensor│ │
                     │  │ llm_logps:  [B, L] FloatTensor│ │
                     │  │ rewards:    [B, L] FloatTensor│ │
                     │  │ ref_logps:  [B, L] FloatTensor│ │ ← ref_actor
                     │  │ old_logps:  [B, L] FloatTensor│ │ ← actor (if multi-update)
                     │  │ old_values: [B, L] FloatTensor│ │ ← critic
                     │  │ advantages: [B, L] FloatTensor│ │ ← compute_advantages
                     │  │ returns:    [B, L] FloatTensor│ │ ← compute_advantages
                     │  └─────────────────────────────┘  │
                     └──────────────────────────────────┘

Rollout 产出:  states, actions, action_mask, eos_mask, position_ids, llm_logps, rewards
ref_actor 添加: ref_logps
critic 添加:    old_values
actor 添加:     old_logps (if kl.coef > 0 or update_per_rollout > 1)
rank 0 计算:    advantages, returns

cu_seqs: [0, n1, n1+n2, ...] — 每个 prompt 的 response 数量的累积和
  用于将 tensor_dict 按 prompt 分组计算优势
```

---

## 6. 关键算法详解

### 6.1 PPO（Proximal Policy Optimization）

PPO 的核心思想是在策略更新时限制新旧策略的差异，防止策略崩溃。

**Actor Loss**：
$$L^{CLIP}(\theta) = -\mathbb{E}\left[\min\left(r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t\right)\right]$$

其中 $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$

**Critic Loss**：
$$L^{VF}(\phi) = \max\left((V_\phi - V_{targ})^2, (\text{clip}(V_\phi, V_{old}-\epsilon, V_{old}+\epsilon) - V_{targ})^2\right)$$

**RL2 中的 PPO 扩展**：
- **TIS（Truncated Importance Sampling）**：`loss *= exp(logps - llm_logps).clamp(max=tis_coef)`
- **熵正则化**：`loss -= entropy_coef * entropy`
- **KL 惩罚**：三种模式（reward / loss / advantage）
- **Freeze Steps**：前 N 步冻结 actor，只训练 critic

### 6.2 GAE（Generalized Advantage Estimation）

$$\hat{A}_t^{GAE(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$$

其中 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$

- $\lambda = 0$：TD(0)，高偏差低方差
- $\lambda = 1$：MC，低偏差高方差
- RL2 默认 $\gamma = 1.0, \lambda = 1.0$（适合 episode 较短的场景）

### 6.3 REINFORCE Baseline

$$\hat{A}_t = R - b$$

- **Per-prompt baseline**（`global_norm=False`）：$b = \frac{1}{K}\sum_{k=1}^K R_k$（GRPO 风格）
- **Global baseline**（`global_norm=True`）：$b = \frac{1}{N}\sum_{i=1}^N R_i$

### 6.4 KL 散度控制

三种 KL 近似估计器（参考 [Joschu 博客](http://joschu.net/blog/kl-approx.html)）：

| 估计器 | 公式 | 特点 |
|--------|------|------|
| k1 | $\log r$ | 一阶近似，可正可负 |
| k2 | $\frac{1}{2}(\log r)^2$ | 二阶近似，总是非负 |
| k3 | $\log r + e^{-\log r} - 1$ | 精确 KL，总是非负 |

三种应用方式：
- **reward**：$r_t' = r_t - \beta \cdot KL_t$（加到奖励上）
- **loss**：$L' = L + \beta \cdot KL$（加到损失上）
- **advantage**：$A_t' = A_t - \beta \cdot KL_t$（加到优势上）

---

## 7. 并行化实现细节

### 7.1 FSDP（Fully Sharded Data Parallel）

RL2 使用 **HYBRID_SHARD** 策略：
- 节点内：FSDP（参数分片到各 GPU）
- 节点间：DDP（梯度 AllReduce）

```python
FSDP(model,
    sharding_strategy=ShardingStrategy.HYBRID_SHARD,
    device_mesh=device_mesh,  # (ddp, fsdp) 二维 mesh
    auto_wrap_policy=transformer_auto_wrap_policy,
    mixed_precision=MixedPrecision(param_dtype=bfloat16),
    param_init_fn=lambda m: m.to_empty(device="cuda"),
    sync_module_states=True  # rank 0 广播权重
)
```

**显存优化**：
- **模型 Offload**：非训练时将模型参数移到 CPU
- **优化器 Offload**：非更新时将优化器状态移到 CPU
- **Gradient Checkpointing**：减少激活显存

### 7.2 Tensor Parallelism

TP 将模型参数按维度切分到多个 GPU：

| 层 | 并行方式 | 说明 |
|----|---------|------|
| embed_tokens | ColwiseParallel | 词表按列切分 |
| q/k/v_proj | ColwiseParallel | 注意力头按列切分 |
| o_proj | RowwiseParallel | 输出按行切分 |
| gate/up_proj | ColwiseParallel | FFN 按列切分 |
| down_proj | RowwiseParallel | FFN 按行切分 |
| norm | SequenceParallel | 序列维度并行 |
| lm_head | ColwiseParallel | 输出按列切分 |

### 7.3 Context Parallelism（Ring Attention）

CP 将序列长度维度切分到多个 GPU，使用 Ring Attention 实现跨 GPU 的注意力计算。

**Zigzag 模式**：
```
序列: [t0, t1, t2, t3, t4, t5, t6, t7]  (8 tokens, 2 CP ranks)

Rank 0: [t0, t1] + [t6, t7]  (前面 + 后面)
Rank 1: [t2, t3] + [t4, t5]  (中间两段)
```

这种 zigzag 切分确保了 causal mask 下各 rank 的计算量均衡。

### 7.4 序列长度均衡分区

使用 **Karmarkar-Karp 算法**（Largest Differencing Method）解决多路分区问题：

**问题**：将 N 个不等长序列分配到 K 个 minibatch，使最长 minibatch 尽可能短。

**算法**：
1. 将所有序列按长度排序
2. 使用最小堆维护 K 路分区状态
3. 每次取出 spread 最大的两个状态，合并（最大配最小）
4. 重复直到只剩一个状态

这比简单的贪心分配更优，因为它考虑了全局最优性。

---

## 8. 配置系统详解（Hydra）

RL2 使用 Hydra 的 **Structured Configs** + **Config Groups** 实现灵活配置。

### 配置层次

```yaml
# ppo.yaml — 顶层配置
defaults:
- _self_
- actor: fsdp          # 从 actor/ 目录加载 fsdp.yaml
- ref_actor: ${actor}   # 参考 actor 使用同一后端
- critic: ${actor}      # critic 使用同一后端

# 命令行覆盖示例
actor=megatron          # 切换到 Megatron 后端
actor.tp_size=2         # 修改 TP 大小
adv.estimator=reinforce # 切换优势估计器
```

### 配置插值

```yaml
# 跨配置组引用
actor:
  temperature: ${rollout.train.sampling_params.temperature}  # 引用 rollout 配置
  adv_estimator: ${adv.estimator}                            # 引用 adv 配置

rollout:
  server_args:
    model_path: ${actor.model_name}  # 推理引擎使用 actor 的模型
    dtype: ${actor.dtype}

critic:
  update_per_rollout: ${actor.update_per_rollout}  # 与 actor 保持一致
```

---

## 9. 关键工程技巧与最佳实践

### 9.1 显存管理

1. **训练-推理显存复用**：
   - Rollout 时释放训练模型显存（offload to CPU）
   - 训练时释放推理引擎显存（`release_memory_occupation`）
   - 权重更新时分步恢复（先 weights，后 kv_cache）

2. **Bucket 化权重传输**：
   ```python
   if bucket_size + param_size > (self.config.bucket_size << 20):
       _update_tensor_bucket(dtype_to_named_tensors)  # 发送当前 bucket
       dtype_to_named_tensors = defaultdict(list)       # 重置
   ```

3. **Chunked LogSumExp**：避免对整个序列做 logsumexp 导致的显存峰值
   ```python
   for start in range(0, logits.shape[1], chunk_size):
       logsumexp = torch.logsumexp(logits[:, start:start+chunk_size], -1)
   ```

### 9.2 数值稳定性

1. **Float32 Logits**：`logits.to(torch.float32)` — bfloat16 的 logsumexp 不稳定
2. **Epsilon 保护**：`std + torch.finfo(dtype).eps` 防止除零
3. **可微分 AllReduce**：`tensor + detached - tensor.detach()` 保留梯度

### 9.3 Token-in-Token-out

```python
# encode(decode(tokens)) ≠ tokens
# 因此必须直接使用推理引擎返回的 token ids，而不是重新编码文本
logp, action, _ = map(list, zip(*meta_info["output_token_logprobs"]))
sample.state_dict["states"].extend(action)  # 直接使用 token ids
```

### 9.4 GLOO 隔离

```python
# 使用 GLOO 组做 CPU barrier，避免影响 SGLang 的 NCCL 通信
dist.barrier(group=get_gloo_group())
```

### 9.5 动态过滤

```python
# 如果一个 prompt 的所有 response 的 reward 标准差为 0
# （全对或全错），则跳过——这些样本不提供有效的梯度信号
if dynamic_filtering and torch.tensor(rewards).std() == 0:
    filtered_groups += 1
    continue
```

### 9.6 Partial Rollout

支持在 rollout 过程中保存未完成的 sample，下一轮继续生成：
- `ABORTED` 状态的 sample 保留在 `sample_buffer` 中
- 下一轮 rollout 时先调度 buffer 中的 sample
- 通过 `pause_generation` / `continue_generation` 控制推理引擎

---

## 10. 扩展指南

### 10.1 自定义环境

创建一个 Python 文件，实现 `generate` 函数：

```python
# envs/my_env.py
from functools import partial
from RL2.datasets import Sample, base_generate

async def env_step(sample: Sample):
    # 你的评估逻辑
    reward = evaluate(sample.action_text, sample.sample["ground_truth"])
    return {
        "next_state": None,   # None 表示单轮；字符串表示多轮
        "done": True,         # False 表示继续交互
        "reward": reward       # 标量奖励
    }

generate = partial(base_generate, env_step_fn=env_step)
```

然后在命令行指定：`rollout.env_path=envs/my_env.py`

### 10.2 多轮交互环境

```python
async def env_step(sample: Sample):
    if is_final_turn(sample):
        return {"next_state": None, "done": True, "reward": final_reward}
    
    # 构造下一轮的状态（包含环境反馈）
    next_state = sample.state_text + sample.action_text + "\n[Feedback: ...]\n"
    return {
        "next_state": next_state,
        "done": False,
        "reward": step_reward  # 中间奖励
    }
```

### 10.3 切换训练后端

```bash
# 使用 FSDP 后端（默认）
torchrun -m RL2.trainer.ppo actor=fsdp ...

# 使用 Megatron 后端
torchrun -m RL2.trainer.ppo actor=megatron ...
```

### 10.4 切换优势估计器

```bash
# REINFORCE（无需 Critic）
torchrun -m RL2.trainer.ppo adv.estimator=reinforce ...

# GAE（需要 Critic）
torchrun -m RL2.trainer.ppo adv.estimator=gae critic.model_name=... ...
```

### 10.5 GRPO 风格训练

```bash
# GRPO = REINFORCE + per-prompt baseline + 多 response
torchrun -m RL2.trainer.ppo \
    adv.estimator=reinforce \
    adv.global_norm=false \
    rollout.train.responses_per_prompt=64 \
    ...
```

---

> **文档版本**：基于 RL2 仓库 2026 年 3 月版本  
> **生成日期**：2026-03-04
