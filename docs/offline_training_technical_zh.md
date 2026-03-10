# HarmonyOS 离线训练技术文档（详细版）

## 1. 文档目标

本文档面向两类读者：

1. 需要快速接手当前离线训练代码的工程开发者。
2. 需要把当前实现写入技术方案、实验设计或论文方法章节的研究者。

文档范围严格以当前仓库实现为准，不讨论尚未落地的未来版本。本文重点解释以下问题：

- 离线训练的数据从哪里来，如何从 `trace_collector` 进入训练过程。
- 原始 `transitions.jsonl` 与训练时实际使用的 `ReplayTransition` 之间如何转换。
- 当前模型在向量模式和图编码模式下分别如何工作。
- 当前 `bc` 与 `dqfd` 两条训练路径在代码中分别如何实现。
- 每一个损失项、缓存文件、训练指标和可视化文件分别表示什么。
- 当前实现有哪些工程上非常关键、但容易被忽略的细节。

本文对应的核心代码文件包括：

- `src/harmony_rl_graph/train.py`
- `src/harmony_rl_graph/dataset.py`
- `src/harmony_rl_graph/replay_buffer.py`
- `src/harmony_rl_graph/models.py`
- `src/harmony_rl_graph/agent.py`
- `src/harmony_rl_graph/training_visualization.py`

---

## 2. 离线训练在整个项目中的位置

当前项目的整体链路不是“先人工标注，再离线训练”，而是：

1. 使用 `trace_collector` 在真机或 mock 环境中自动游走。
2. 在每一步交互中记录 `(state, action, reward, next_state)`。
3. 将这些记录写入 `trace_xxxx/transitions.jsonl`。
4. 训练入口 `train.py` 读取所有 trace 下的 `transitions.jsonl`。
5. 若 `transitions.jsonl` 是轻量 raw 版本，则训练前自动做离线物化与缓存。
6. 将物化后的 transition 装入优先经验回放。
7. 使用同一套 `DQFDAgent` 执行两种训练模式：
   - `bc`：只做行为克隆。
   - `dqfd`：做 BC warm-start + TD + margin 的混合优化。
8. 输出 `metrics.jsonl`、`checkpoint.pt` 和训练可视化结果。

可以用下面这张图理解当前代码结构：

```mermaid
flowchart TD
    A[trace_collector] --> B[trace_xxxx/transitions.jsonl]
    A --> C[trace_xxxx/ui/step_xxxx_before_after.json]
    B --> D[dataset.ensure_preprocessed_transition_cache]
    C --> D
    D --> E[ReplayTransition 列表]
    E --> F[PrioritizedReplayBuffer]
    F --> G[DQFDAgent.update]
    G --> H[metrics.jsonl]
    G --> I[checkpoint.pt]
    H --> J[training_visualization]
    J --> K[plots/summary.json]
    J --> L[plots/training_dashboard.html]
    J --> M[plots/*.png]
```

---

## 3. 训练入口 `train.py` 的职责

训练主入口在 `src/harmony_rl_graph/train.py`。它的职责不是定义模型，而是完成“训练编排”。它主要做 6 件事：

1. 解析命令行参数或 JSON 配置。
2. 从 trace 根目录加载 transition。
3. 构造 replay buffer。
4. 构造 `DQFDAgent`。
5. 执行 BC 或 DQfD 训练循环。
6. 保存指标、checkpoint 和可视化结果。

### 3.1 CLI 参数层面的设计

训练参数在 `build_arg_parser()` 中定义，覆盖了以下几类内容：

- 数据输入输出：`--input`、`--out`
- 算法选择：`--algo bc|dqfd`
- 训练规模：`--epochs`、`--steps-per-epoch`、`--batch-size`
- 图编码开关：`--use-graph-encoder`
- 离线物化的图编码参数：`--screen-width`、`--screen-height`、`--max-nodes`、`--max-actions`
- 优化与稳定化参数：`--learning-rate`、`--gamma`、`--target-update-interval`
- DQfD 损失参数：`--demo-margin`、`--td-loss-weight`、`--bc-loss-weight`、`--margin-loss-weight`
- 稳定化参数：`--reward-clip-abs`、`--priority-clip-abs`、`--td-huber-delta`
- DQfD warm-start：`--bc-pretrain-steps`
- 可视化控制：`--no-plots`、`--plot-moving-window`

对应代码入口如下：

```python
parser.add_argument("--algo", choices=("bc", "dqfd"), default="bc")
parser.add_argument("--use-graph-encoder", action="store_true")
parser.add_argument("--learning-rate", type=float, default=1e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--target-update-interval", type=int, default=32)
parser.add_argument("--demo-margin", type=float, default=0.8)
parser.add_argument("--td-loss-weight", type=float, default=0.5)
parser.add_argument("--bc-loss-weight", type=float, default=1.0)
parser.add_argument("--margin-loss-weight", type=float, default=1.0)
parser.add_argument("--bc-pretrain-steps", type=int, default=50)
```

这组默认值体现了当前工程的判断：

- 学习率偏保守。
- TD loss 权重被压低到 `0.5`，避免在小样本阶段过早放大 bootstrapping 噪声。
- BC warm-start 默认开启，用来先把策略拉进一个合理区间，再上 Q-learning。

### 3.2 训练主流程的骨架

`main()` 的结构非常清晰，可以压缩为下面这个代码片段：

```python
transitions = load_replay_transitions(...)
buffer = PrioritizedReplayBuffer(...)
for transition in transitions:
    buffer.add(transition, is_demo=True)

agent = DQFDAgent(...)

if args.algo == "dqfd" and args.bc_pretrain_steps > 0:
    # 先做 BC warm-start

for epoch in range(args.epochs):
    for local_step in range(args.steps_per_epoch):
        batch = buffer.sample(...)
        step_metrics = agent.update(batch, bc_only=args.algo == "bc")
        if args.algo == "dqfd":
            priorities = agent.priority_from_batch(batch)
            buffer.update_priorities(batch.refs, priorities)
```

这里有两个非常关键的项目特征：

1. `bc` 和 `dqfd` 都使用同一个 `DQFDAgent` 类。
2. 当前代码把所有 collector 导出的 transition 都作为 `demo=True` 装入 replay buffer。

这意味着：

- 当前离线训练栈本质上是“纯 demo 数据训练”。
- `bc` 模式并不是一套独立的轻量模型，而是同一 Q 网络只优化 BC 损失。
- `demo_ratio` 在当前纯离线场景中更像未来预留接口；因为 `online_store` 为空时，采样几乎全部来自 `demo_store`。

---

## 4. 训练数据的来源与格式

### 4.1 collector 如何导出训练数据

训练样本由 `trace_collector.py` 中的 `serialize_transition()` 导出。当前 collector 支持两种导出模式：

1. **raw 轻量模式**
   - `state` 和 `next_state` 只保存轻量标识信息。
   - 同时依赖 `state_ui_path` / `next_state_ui_path` 指向原始 UI JSON。
   - 训练时再离线物化。

2. **encoded 模式**
   - 在采集阶段就直接把 `state_vector`、`action_features`、图张量写入 `transitions.jsonl`。

当前默认是第一种，即 deferred preprocessing。

### 4.2 `transitions.jsonl` 顶层结构

每一行是一个 transition record，基本结构如下：

```json
{
  "format": "raw_ui_transition_v1",
  "demo": true,
  "done": false,
  "reward": 0.73,
  "reward_components": {...},
  "state": {...},
  "next_state": {...},
  "metadata": {...}
}
```

核心字段含义如下：

- `format`
  - `raw_ui_transition_v1`：轻量 raw 样本，需要训练前离线物化。
  - `encoded_transition_v1`：已编码样本，可直接转 numpy / tensor。
- `demo`
  - 当前 collector 固定写 `true`。
- `done`
  - 当前 transition 是否终止该 trace。
- `reward`
  - collector 计算的代理奖励。
- `reward_components`
  - 奖励拆解项，便于后续分析奖励设计是否合理。
- `state` / `next_state`
  - 交互前后状态。
- `metadata`
  - 动作、页信息、路径和其他训练辅助信息。

### 4.3 `metadata` 中最关键的字段

当前实现里最关键的 `metadata` 字段来自 `dataset.serialize_transition()`：

```python
metadata.update(
    {
        "trace_id": trace_id,
        "step": step,
        "action_type": action.action_type,
        "action_key": action.metadata.get("action_key", action.signature),
        "action_signature": action.signature,
        "action_index": action_index,
        "success": success,
        "effective_changed": assessment.effective_changed,
        "change_reason": assessment.reason,
        "left_target_app": assessment.left_target_app,
        "entered_login_page": assessment.entered_login_page,
        "entered_share_surface": assessment.entered_share_surface,
        "app_before": state.context.bundle_name,
        "page_before": state.context.page_path,
        "app_after": next_state.context.bundle_name,
        "page_after": next_state.context.page_path,
    }
)
```

这些字段中，训练最依赖的是：

- `action_index`
  - 监督标签；BC 直接拿它做分类目标。
- `action_key`
  - 离线重建时用于把动作重新对齐到新的 action candidate 列表。
- `state_ui_path` / `next_state_ui_path`
  - deferred preprocessing 的关键路径。
- `effective_changed` / `change_reason`
  - 虽然当前训练里没有直接进损失，但对清洗样本和分析失败数据非常关键。

---

## 5. deferred preprocessing：为什么训练前还要“再编码一次”

这是当前项目最重要的工程机制之一。

### 5.1 设计动机

如果 collector 在真机侧直接把完整图张量写进 `transitions.jsonl`，会有几个问题：

- 采集阶段更慢。
- JSONL 体积会很大。
- 一旦图特征定义改了，需要重新真机采集。

因此当前默认设计是：

- 真机采集阶段保存 raw transition + 原始 UI JSON。
- 训练前再从 `ui/step_xxxx_before.json` 和 `ui/step_xxxx_after.json` 重构编码结果。

### 5.2 何时触发物化

`dataset._record_needs_materialization()` 的判断逻辑很直接：

```python
def _record_needs_materialization(record, include_graph):
    state_payload = record.get("state", {})
    if "state_vector" not in state_payload:
        return True
    if include_graph and "node_features" not in state_payload:
        return True
    return False
```

也就是说：

- 如果 `state` 里没有 `state_vector`，说明一定还是 raw 版本。
- 如果训练要求图模式，但 `state` 没有 `node_features`，也必须重新物化。

### 5.3 物化流程

训练入口调用 `load_replay_transitions()`，后者会先调用 `ensure_preprocessed_transition_cache()`。这一步会为每个 `trace_xxxx/transitions.jsonl` 生成缓存文件：

- 向量模式：`transitions.preprocessed.vector.jsonl`
- 图模式：`transitions.preprocessed.graph.jsonl`

核心流程如下：

```python
state_runtime = _load_runtime_state(state_ui_path, ...)
next_state_runtime = _load_runtime_state(next_state_ui_path, ...)
metadata["action_index"] = _resolve_action_index(state_runtime.observation, metadata)
return {
    **record,
    "format": ENCODED_TRANSITION_FORMAT,
    "state": serialize_observation(state_runtime.observation, include_graph=include_graph),
    "next_state": serialize_observation(next_state_runtime.observation, include_graph=include_graph),
    "metadata": metadata,
}
```

这里做了三件关键事情：

1. 从 `ui_path` 读取原始 hierarchy。
2. 使用当前版本的 `PureGraphEncoder` 重新编码观测。
3. 根据 `action_key` 把旧动作重新映射到新生成的 `action_index`。

### 5.4 为什么要重新解析 `action_index`

这是当前实现里一个非常容易忽视、但非常重要的点。

因为 collector 当时生成的动作列表顺序，可能和你未来改过编码器后的动作列表顺序不一致。若直接复用旧的 `action_index`，监督目标就会错位。当前实现通过 `_resolve_action_index()` 重新对齐：

```python
def _resolve_action_index(observation, metadata):
    expected_key = str(metadata.get("action_key", "") or "")
    if expected_key:
        for index, action in enumerate(observation.action_candidates):
            action_key = action.metadata.get("action_key", action.signature)
            if action_key == expected_key or action.signature == expected_key:
                return index
    fallback_index = int(metadata.get("action_index", 0))
    if 0 <= fallback_index < len(observation.action_candidates):
        return fallback_index
    raise ValueError(...)
```

这一步保证了“训练标签”和“当前编码器生成的动作空间”仍然一致。

### 5.5 runtime state 缓存

为了避免同一个 UI JSON 被多次重复编码，物化阶段在 `_load_runtime_state()` 中使用了 `cache`：

- key：UI JSON 文件的绝对路径
- value：`UiRuntimeState`

这对长 trace 很重要，因为同一页面可能多次出现。

---

## 6. 从 JSONL 到 `ReplayTransition`

训练时真正进入 buffer 的不是原始 JSON 字典，而是 `ReplayTransition`。

结构定义在 `replay_buffer.py`：

```python
@dataclass(slots=True)
class ReplayTransition:
    state_vector: np.ndarray
    action_features: np.ndarray
    action_mask: np.ndarray
    action_index: int
    reward: float
    next_state_vector: np.ndarray
    next_action_features: np.ndarray
    next_action_mask: np.ndarray
    done: bool
    demo: bool = False
    state_graph: dict[str, np.ndarray] | None = None
    next_state_graph: dict[str, np.ndarray] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    reward_components: dict[str, float] = field(default_factory=dict)
```

### 6.1 字段解释

- `state_vector`
  - 当前状态的全局向量表示。
- `action_features`
  - 当前状态下所有候选动作的特征矩阵，形状通常是 `[max_actions, action_feature_dim]`。
- `action_mask`
  - 当前哪些动作有效，形状通常是 `[max_actions]`。
- `action_index`
  - 专家动作在候选动作列表中的索引。
- `reward`
  - 当前 transition 的即时奖励。
- `next_state_vector` / `next_action_features` / `next_action_mask`
  - 下一状态的同构输入。
- `done`
  - 是否终止。
- `demo`
  - 是否为示范样本。
- `state_graph` / `next_state_graph`
  - 仅在图模式下使用，存放图张量。
- `metadata`
  - 追踪训练错误、诊断数据质量时非常重要。
- `reward_components`
  - 用于分析 reward design 是否合理。

### 6.2 为什么 action 是“矩阵 + index”，而不是单个动作向量

这是当前网络输入设计的核心。

系统不是把“当前动作”单独输入模型，而是把“当前状态下所有候选动作”一次性送进网络，然后由 `action_index` 告诉训练器哪一个动作是专家动作。这种设计有两个优势：

1. 同一次前向传播可以得到当前页上所有动作的 Q 值。
2. BC 本质上可以视为“在当前动作候选集合上的分类问题”。

---

## 7. 回放缓存设计：`PrioritizedReplayBuffer`

### 7.1 双存储结构

当前 buffer 不是单一数组，而是分成两套 `_PriorityStore`：

- `demo_store`
- `online_store`

对应构造：

```python
self.online_store = _PriorityStore(capacity=capacity, alpha=alpha, keep_all=False)
self.demo_store = _PriorityStore(capacity=demo_capacity, alpha=alpha, keep_all=True)
```

设计意图是：

- `demo_store` 保存离线演示数据，不希望被覆盖，因此 `keep_all=True`。
- `online_store` 预留给未来在线交互产生的新经验，可循环覆盖。

### 7.2 当前项目里的实际状态

需要非常明确地说：

**当前 `train.py` 会把所有 transition 都以 `is_demo=True` 加入 buffer。**

对应代码：

```python
for transition in transitions:
    buffer.add(transition, is_demo=True)
```

因此在当前版本下：

- `demo_store` 非空
- `online_store` 基本为空
- `sample()` 时实际采到的几乎都是 demo 样本

换句话说，当前是一个“纯离线 demo 训练栈”，不是“离线 + 在线混合训练栈”。

### 7.3 优先级采样公式

每个 store 内部的采样概率是：

\[
P(i) = \frac{p_i^\alpha}{\sum_j p_j^\alpha}
\]

对应代码：

```python
priorities = np.asarray(self.priorities, dtype=np.float64)
scaled = np.power(np.maximum(priorities, 1e-6), self.alpha)
probs = scaled / scaled.sum()
```

这里：

- `p_i` 是样本优先级。
- `alpha` 控制优先采样强度。
- 最小值用 `1e-6` 截断，避免数值问题。

### 7.4 重要性采样权重

采样后，buffer 会返回 importance sampling weights：

\[
w_i = (N \cdot P(i))^{-\beta}
\]

并再做归一化：

```python
weights = np.power(total * np.maximum(probs, 1e-6), -self.beta)
weights /= weights.max() if weights.max() > 0 else 1.0
```

当前用途：

- 在 TD loss 上做加权平均。
- 用于部分校正优先采样带来的分布偏移。

### 7.5 `beta` 的递增

每次采样之后，`beta` 都会缓慢向 `1.0` 增长：

```python
self.beta = min(1.0, self.beta + self.beta_increment)
```

这是一种标准的 prioritized replay 退火策略：

- 训练前期更重视高优先级样本。
- 后期逐步增强重要性采样修正。

---

## 8. 模型结构：`StateActionQNetwork`

### 8.1 总体输入输出形式

`StateActionQNetwork` 的输入不是单个 `(s, a)`，而是：

- `state_vectors` 或 `graph_batch`
- `action_features`
- `action_mask`

输出是：

- 每个样本当前页所有候选动作的 Q 值，形状为 `[batch, max_actions]`

### 8.2 状态编码分两种模式

#### 模式 A：向量模式

当 `use_graph_encoder=False` 时，状态编码为：

```python
self.state_projector = nn.Sequential(
    nn.Linear(state_vector_dim, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, state_embedding_dim),
)
```

也就是把 `state_vector` 经过两层 MLP 投影成状态嵌入。

#### 模式 B：图编码模式

当 `use_graph_encoder=True` 时，状态编码由 `PaddedGINEncoder` 负责：

```python
self.graph_encoder = PaddedGINEncoder(
    node_feature_dim=node_feature_dim,
    hidden_dim=hidden_dim // 2,
    output_dim=state_embedding_dim,
)
```

这里输入的是 padding 后的批量图张量：

- `node_features`
- `node_mask`
- `edge_index`
- `edge_mask`

### 8.3 图编码器 `PaddedGINEncoder`

当前图编码器是一个 padding-aware 的 GIN 变体，不依赖 PyG，而是手写 batch 版本。

其核心逻辑是：

1. 多层 `PaddedGINLayer` 做邻接聚合。
2. 每层中执行：

\[
h_v' = \text{MLP}((1 + \epsilon) h_v + \sum_{u \in \mathcal{N}(v)} h_u)
\]

对应代码：

```python
aggregated[batch_index].index_add_(0, dst, node_features[batch_index, src])
updated = (1.0 + self.eps) * node_features + aggregated
output = self.mlp(updated)
```

3. 对最终节点特征做 mean pool 和 max pool。
4. 拼接后通过 readout 得到固定长度状态向量。

对应代码：

```python
mean_pool = masked.sum(dim=1) / denom
max_pool = masked.masked_fill(node_mask.unsqueeze(-1) <= 0, -1e9).max(dim=1).values
return self.readout(torch.cat([mean_pool, max_pool], dim=-1))
```

### 8.4 动作编码

动作特征不再重复使用图卷积，而是通过单独的 MLP 投影：

```python
self.action_projector = nn.Sequential(
    nn.Linear(action_feature_dim, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, action_embedding_dim),
)
```

因此当前模型是“状态编码器 + 动作编码器 + 逐动作评分头”的结构。

### 8.5 状态与动作如何融合

当前实现先把状态嵌入扩展到所有动作，再与每个动作嵌入拼接：

```python
state_emb = self.encode_state(...)
action_emb = self.action_projector(action_features)
expanded_state = state_emb.unsqueeze(1).expand(-1, action_emb.shape[1], -1)
trunk_input = torch.cat([expanded_state, action_emb], dim=-1)
```

然后经过 `DenseBlock`。`DenseBlock` 不是简单的串行 MLP，而是带有特征拼接的 dense-style block：

```python
features = [x]
for layer in self.layers:
    hidden = torch.relu(layer(torch.cat(features, dim=-1)))
    features.append(hidden)
return features[-1]
```

这意味着每一层都能看到之前所有层的特征。

### 8.6 头部结构：当前是“dueling-like”而非教科书式 dueling

当前网络末端有两个头：

```python
self.value_head = MLP(self.trunk.output_dim, hidden_dim, 1, depth=2)
self.advantage_head = MLP(self.trunk.output_dim, hidden_dim, 1, depth=2)
```

然后：

```python
values = self.value_head(hidden)
advantages = self.advantage_head(hidden)
advantages = advantages - advantages.mean(dim=1, keepdim=True)
q_values = (values + advantages).squeeze(-1)
```

注意：

- 这里的 `hidden` 已经是逐动作的 hidden tensor。
- 因此 `value_head` 的输出也依赖动作。

这和教科书式 dueling DQN 中“state value 与 action advantage 分离”的严格定义不完全相同。更准确地说，当前实现是一个 **带 advantage 中心化的双头逐动作评分网络**。文档和论文里最好不要把它直接写成“标准 dueling DQN”，否则表述不精确。

### 8.7 `action_mask` 的作用

无效动作会在输出层被屏蔽成极小值：

```python
if action_mask is not None:
    q_values = q_values.masked_fill(action_mask <= 0, -1e9)
```

这样：

- `argmax` 不会选到 padding 动作。
- `cross_entropy` 和 Q 计算都在同一个固定维度动作空间内进行。

---

## 9. `DQFDAgent`：为什么 BC 和 DQfD 共用一个类

### 9.1 统一 Agent 的动机

当前工程没有单独实现一个 `BCAgent`。原因是：

- `bc` 与 `dqfd` 使用的是同一个状态-动作评分网络。
- 二者最大的区别不在模型，而在损失组合。
- 统一类可以减少两套模型代码漂移。

因此 `DQFDAgent.update(batch, bc_only=...)` 负责两种训练路径。

### 9.2 Tensor 转换的一个工程细节

`_to_tensor()` 没有直接走 `torch.from_numpy()`，而是：

```python
if isinstance(value, np.ndarray):
    tensor = torch.tensor(value.tolist(), dtype=dtype, device=self.device)
else:
    tensor = torch.tensor(value, dtype=dtype, device=self.device)
```

这是一个明确的工程兼容性处理。它绕开了部分环境下 `torch` 与 `numpy` C API 版本不匹配时的桥接问题。代价是 tensor 构造稍慢，但换来了更稳的运行行为。

---

## 10. BC 路径的实现

### 10.1 BC 的本质

在当前实现里，BC 被定义为：

> 给定当前状态下所有候选动作的 Q 值，把专家动作的 `action_index` 当作分类标签，做交叉熵训练。

对应实现：

```python
def behavior_clone(self, batch):
    tensors = self._batch_to_tensors(batch)
    q_values = self.online_net(...)
    loss = F.cross_entropy(q_values, tensors["action_indices"])
```

这意味着当前 BC 不是回归专家 Q 值，而是优化“专家动作在候选动作集上得分最高”。

### 10.2 BC 路径的训练过程

当 `train.py` 中设置 `--algo bc` 时，主循环调用：

```python
step_metrics = agent.update(batch, bc_only=True)
```

在 `update()` 内部，会立即进入：

```python
if bc_only:
    metrics = self.behavior_clone(batch)
    self.training_steps += 1
    if self.training_steps % self.config.target_update_interval == 0:
        self.target_net.load_state_dict(self.online_net.state_dict())
    return metrics
```

因此 BC 模式下的特点是：

- 没有 TD target。
- 没有 priority update。
- 没有 margin loss。
- 仍然维护 target net，但 target net 在纯 BC 模式下几乎没有实际作用，只是保留统一的 agent 结构。

---

## 11. DQfD 路径的实现

### 11.1 训练目标

当前 DQfD 实现由三部分组成：

- TD loss
- BC loss
- Margin loss

总损失为：

\[
L = \lambda_{td} L_{td} + \lambda_{bc} L_{bc} + \lambda_{margin} L_{margin}
\]

对应代码：

```python
loss = (
    self.config.td_loss_weight * td_loss
    + self.config.bc_loss_weight * bc_loss
    + self.config.margin_loss_weight * margin_loss
)
```

### 11.2 TD 目标：Double DQN 风格

当前 TD 目标不是普通的 max target，而是 Double DQN 结构：

1. 用 online net 在下一状态上选动作。
2. 用 target net 估值该动作。

对应代码：

```python
next_q_online = self.online_net(...)
next_actions = torch.argmax(next_q_online, dim=1)
next_q_target = self.target_net(...)
next_q = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
td_target = rewards + gamma * (1.0 - dones) * next_q
```

这个设计的直接作用是减少 target overestimation。

### 11.3 TD loss：Huber + importance sampling

TD loss 当前采用 Smooth L1，也就是 Huber loss：

```python
td_loss_unreduced = F.smooth_l1_loss(
    chosen_q,
    td_target,
    reduction="none",
    beta=self.config.td_huber_delta,
)
td_loss = (td_loss_unreduced * tensors["weights"]).mean()
```

这一步包含两个稳定化设计：

1. 用 Huber 替代纯 MSE，降低极端 TD error 的影响。
2. 用 replay buffer 返回的 `weights` 做加权，修正 prioritized replay 带来的偏置。

### 11.4 BC loss：只在 demo 子集上计算

当前 batch 内部区分 demo 与非 demo 样本：

```python
demo_mask = tensors["demo_mask"]
if demo_mask.any():
    bc_loss = F.cross_entropy(q_values[demo_mask], tensors["action_indices"][demo_mask])
```

由于当前全部样本都来自 demo store，因此实际运行时：

- `demo_mask` 基本全是 `True`
- BC loss 通常在整个 batch 上生效

但从代码结构上看，它已经兼容未来在线样本混入的情况。

### 11.5 Margin loss

Margin loss 的目的是：

> 保证专家动作的 Q 值至少比其他动作高一个 margin。

实现如下：

```python
def _margin_loss(self, q_values, action_indices):
    margins = torch.full_like(q_values, self.config.demo_margin)
    margins.scatter_(1, action_indices.unsqueeze(1), 0.0)
    chosen_q = q_values.gather(1, action_indices.unsqueeze(1)).squeeze(1)
    max_margin = (q_values + margins).max(dim=1).values
    return torch.relu(max_margin - chosen_q).mean()
```

如果专家动作还不够“领先”，该项会产生正损失；否则该项为 0。

### 11.6 优先级更新

DQfD 每次更新之后，会根据新的 TD error 更新 replay priority：

```python
priorities = agent.priority_from_batch(batch)
buffer.update_priorities(batch.refs, priorities)
```

`priority_from_batch()` 内部基本重算一遍 TD target，再取：

```python
td_error = (td_target - chosen_q).abs().detach().cpu().float().tolist()
priorities = np.asarray(td_error, dtype=np.float32) + 1e-6
return np.clip(priorities, 1e-6, self.config.priority_clip_abs)
```

这里 `priority_clip_abs` 是非常关键的稳定化参数。

---

## 12. DQfD warm-start：为什么先做一段 BC

当前 `train.py` 在 `dqfd` 模式下会先执行一段 BC warm-start：

```python
if args.algo == "dqfd" and args.bc_pretrain_steps > 0:
    for warm_step in range(args.bc_pretrain_steps):
        batch = buffer.sample(args.batch_size, demo_ratio=1.0)
        step_metrics = agent.update(batch, bc_only=True)
```

这个设计非常重要，尤其对你当前“小样本 + 纯离线 + 图编码器”场景而言。

原因是：

- 网络刚初始化时，Q 值完全不可靠。
- 如果立刻做 TD bootstrapping，`loss_td` 很容易爆炸。
- 先让网络学会“像专家一样选动作”，再启用 TD，可以显著降低前期不稳定。

从你之前遇到的 `loss_td` 飙升现象看，这个 warm-start 不是锦上添花，而是必要的稳定化环节。

---

## 13. Batch 到 Tensor：实际送进模型的张量长什么样

`DQFDAgent._batch_to_tensors()` 把 `ReplayBatch` 转为 torch tensor，核心逻辑如下：

```python
state_vectors = self._to_tensor(np.stack([item.state_vector for item in transitions]), dtype=torch.float32)
action_features = self._to_tensor(np.stack([item.action_features for item in transitions]), dtype=torch.float32)
action_masks = self._to_tensor(np.stack([item.action_mask for item in transitions]), dtype=torch.float32)
...
action_indices = self._to_tensor([item.action_index for item in transitions], dtype=torch.long)
weights = self._to_tensor(batch.weights.tolist() if len(batch.weights) else [1.0] * len(transitions), dtype=torch.float32)
demo_mask = self._to_tensor([bool(item.demo) for item in transitions], dtype=torch.bool)
```

在向量模式下，各张量形状大致为：

- `state_vectors`: `[B, state_dim]`
- `action_features`: `[B, A, action_dim]`
- `action_masks`: `[B, A]`
- `action_indices`: `[B]`
- `rewards`: `[B]`
- `dones`: `[B]`

在图模式下，还会额外构造：

- `state_graph_batch.node_features`: `[B, N, node_dim]`
- `state_graph_batch.node_mask`: `[B, N]`
- `state_graph_batch.edge_index`: `[B, 2, E]`
- `state_graph_batch.edge_mask`: `[B, E]`

图模式要求每个 transition 都有完整图张量，否则 `_stack_graph_batch()` 会直接抛错。

---

## 14. 奖励、done 和训练语义

当前离线训练直接使用 collector 导出的代理奖励，而不是后期重新定义 reward。

训练端做的唯一额外处理是 reward clipping：

```python
clipped_rewards = [
    float(max(-self.config.reward_clip_abs, min(self.config.reward_clip_abs, item.reward)))
    for item in transitions
]
```

因此：

- 训练好不好，和 collector 当时的 reward 设计强相关。
- 如果离线数据 reward 本身偏 noisy，训练端只能通过 clip 缓和，不能从根本修正。

`done` 直接来自 transition 记录：

- `done=True` 时，TD target 中的 bootstrap 项会被清零。

即：

\[
y = r + \gamma (1 - done) Q_{target}(s', a^*)\]

---

## 15. 当前实现的稳定化设计

当前版本已经包含多项显式稳定化措施：

### 15.1 学习率保守

默认：

- `learning_rate = 1e-4`

### 15.2 TD 权重压低

默认：

- `td_loss_weight = 0.5`

这相当于告诉模型：

- 先更相信监督信号
- 再逐步吸收 TD 信号

### 15.3 BC warm-start

默认：

- `bc_pretrain_steps = 50`

### 15.4 Huber TD loss

默认：

- `td_huber_delta = 1.0`

### 15.5 reward clip 与 priority clip

默认：

- `reward_clip_abs = 5.0`
- `priority_clip_abs = 5.0`

### 15.6 梯度裁剪

`AgentConfig` 默认：

- `grad_clip_norm = 10.0`

对应代码：

```python
torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.grad_clip_norm)
```

### 15.7 target network 延迟更新

默认：

- `target_update_interval = 32`

对应代码：

```python
if self.training_steps % self.config.target_update_interval == 0:
    self.target_net.load_state_dict(self.online_net.state_dict())
```

---

## 16. 可视化模块：训练结束后会生成什么

`training_visualization.py` 负责从 `metrics` 生成可视化文件。

### 16.1 输入是什么

可视化模块直接吃 `metrics` 列表，每条记录通常长这样：

```json
{
  "epoch": 0,
  "step": 10,
  "global_step": 10,
  "algo": "dqfd",
  "buffer_size": 2000,
  "demo_size": 2000,
  "loss_total": 3.57,
  "loss_td": 0.39,
  "loss_bc": 2.36,
  "loss_margin": 0.80,
  "td_error_mean": 0.71,
  "priority_mean": 0.72
}
```

### 16.2 输出文件

训练完成后，默认输出目录结构如下：

```text
artifacts/train_run/
  metrics.jsonl
  checkpoint.pt
  plots/
    summary.json
    training_dashboard.html
    losses.png
    losses_smoothed.png
    training_signals.png
    training_dashboard.png
```

### 16.3 HTML 仪表板

即使当前环境里 `matplotlib` 因依赖问题不可用，`training_dashboard.html` 和 `summary.json` 仍然会生成。

### 16.4 指标图内容

当前默认绘制四类图：

1. `Training Losses`
   - `loss_total`
   - `loss_td`
   - `loss_bc`
   - `loss_margin`
2. `Smoothed Losses`
   - 各损失的滑动平均
3. `DQfD Signals`
   - `td_error_mean`
   - `priority_mean`
4. `Replay Buffer`
   - `buffer_size`
   - `demo_size`

### 16.5 为什么这些图重要

对你这个项目来说，最重要的不是看单个 final loss，而是看：

- `loss_td` 是否突然脱离 `loss_bc`
- `priority_mean` 是否快速上升并长期不回落
- `loss_total` 是否主要由 TD 项驱动
- `demo_size` 是否恒定而 `buffer_size` 没变，说明当前仍是纯 demo 训练

---

## 17. 训练输出文件的精确含义

### 17.1 `metrics.jsonl`

每一行对应一次参数更新，而不是一个 epoch。

关键字段：

- `epoch`
  - 当前 epoch 编号。BC warm-start 阶段固定为 `-1`。
- `step`
  - 当前 epoch 内局部步数。
- `global_step`
  - 全局更新步数。
- `algo`
  - `bc`、`dqfd` 或 `bc_warmstart`。
- `loss_total`
  - 最终反向传播的总损失。
- `loss_td`
  - TD loss。
- `loss_bc`
  - 交叉熵行为克隆损失。
- `loss_margin`
  - margin loss。
- `td_error_mean`
  - batch 内平均 TD 绝对误差。
- `priority_mean`
  - 更新 priority 前的平均优先级信号。
- `buffer_size`
  - 当前 replay buffer 总大小。
- `demo_size`
  - demo store 大小。

### 17.2 `checkpoint.pt`

保存内容包括：

```python
torch.save(
    {
        "online_net": agent.online_net.state_dict(),
        "target_net": agent.target_net.state_dict(),
        "agent_config": asdict(agent.config),
        "train_args": vars(args),
        "metrics_path": str(metrics_path),
    },
    checkpoint_path,
)
```

其中：

- `online_net`
  - 实际训练后的主网络权重。
- `target_net`
  - 最后一次同步后的 target 网络权重。
- `agent_config`
  - 训练时的 agent 超参数快照。
- `train_args`
  - CLI 参数快照。
- `metrics_path`
  - 对应指标文件路径。

---

## 18. 当前实现中最容易误解的 10 个点

### 18.1 `bc` 不是单独模型

当前 `bc` 只是 `DQFDAgent.update(..., bc_only=True)`。

### 18.2 当前训练数据全部被当成 demo

因为 `train.py` 里所有 transition 都是 `buffer.add(..., is_demo=True)`。

### 18.3 `demo_ratio` 目前更多是预留参数

因为当前没有 online 样本，采样大多还是 demo。

### 18.4 图模式并不要求 collector 当场写图张量

只要 raw transition 保存了 `state_ui_path` 和 `next_state_ui_path`，训练前就能自动重建图张量。

### 18.5 `action_index` 在训练前可能被重算

这是为了对齐当前版本编码器生成的动作空间。

### 18.6 `StateActionQNetwork` 不是标准教科书式 dueling DQN

它是逐动作 hidden 上的 value/advantage 双头评分结构。

### 18.7 `loss_td` 爆炸通常不是单一超参数问题

更常见的根因是：

- 样本少
- reward noisy
- graph encoder 刚开始不稳
- DQfD 过早引入 bootstrapping

### 18.8 BC loss 低，不代表 Q 学习稳定

因为 `loss_bc` 和 `loss_td` 反映的是两件事。

### 18.9 `metrics.jsonl` 是更新步级别，不是 epoch 级别

画图时应优先用 `global_step`，不要直接把 `epoch` 当横轴。

### 18.10 collector 端的数据质量决定训练上限

训练栈的稳定化只能缓和问题，不能弥补“样本本身无效、重复、错位”的根本缺陷。

---

## 19. 结合你当前项目的训练建议

基于当前实现，我建议你按下面顺序使用训练栈：

### 第一步：先只跑 BC

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo bc
```

目标：

- 验证状态表示、动作对齐和离线样本是否可学。
- 如果 BC 都不收敛，问题优先在数据与表示，不在 DQfD。

### 第二步：再跑 DQfD 向量模式

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo dqfd
```

目标：

- 先验证 TD 路径本身是否稳定。

### 第三步：最后切图模式

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo dqfd --use-graph-encoder
```

目标：

- 只有在向量模式稳定的前提下，再观察图编码是否真正带来收益。

---

## 20. 建议优先监控的训练异常

对你当前项目，建议优先看下面 5 个异常信号：

1. `loss_td` 明显高于 `loss_bc` 且持续上升。
2. `priority_mean` 快速上升并长期居高不下。
3. `loss_margin` 长期接近 0，但 `loss_bc` 不降。
4. `buffer_size == demo_size` 长期不变，说明当前全是 demo 数据，没有新数据流入。
5. BC 稳定但 DQfD 不稳定，说明主要问题在 bootstrapping 而不是表征本身。

---

## 21. 一句话总结当前离线训练栈

当前离线训练系统不是一个抽象的“RL 训练框架”，而是一个**围绕 HarmonyOS UI trace 自动采集结果构建的、支持 raw transition 延迟物化、支持向量/图双输入、支持 BC 与 DQfD 共用网络和统一训练主循环的工程化离线训练栈**。

它的核心优势是：

- 与采集链路强耦合但接口清晰。
- 支持以后修改图特征而不重新真机采集。
- 训练指标与可视化产物完整。
- 当前已经为小样本离线训练做了多项显式稳定化处理。

它当前最重要的限制是：

- 目前本质上仍是“纯 demo 数据离线训练”。
- DQfD 的稳定性仍然高度依赖 trace 质量、reward 设计和样本规模。
- 图模式虽然已实现，但其收益需要在更大规模、更稳定的数据上验证。
