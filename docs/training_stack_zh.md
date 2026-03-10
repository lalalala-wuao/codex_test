# HarmonyOS 离线训练栈说明

## 1. 文档目标

本文档说明当前仓库中的离线训练能力，重点回答五个问题：

- collector 如何导出训练样本
- `transitions.jsonl` 的字段意义是什么
- 短 trace 过滤和原始 UI 落盘是如何工作的
- BC 和 DQfD 的训练流程如何组织
- 训练结束后如何查看 loss 和其他可视化结果

## 2. 训练样本来源

开启 collector 的 `--save-training-data` 选项后，系统会在每条 trace 目录中额外写出 `transitions.jsonl`，同时默认保存每一步的原始 UI JSON。

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle --ability 你的ability --traces 10 --steps 30 --out trace_output --save-training-data
```

如果只想导出向量样本，可以加 `--vector-only-training-data`。如果不想在导出训练样本时额外保存 `step_xxxx_before.json` 和 `step_xxxx_after.json`，可以显式加 `--no-save-step-ui-json-with-training-data`。

## 3. trace 质量控制

当前 collector 默认要求一条有效 trace 至少满足：

- `min_valid_steps = ceil(max_steps_per_trace * 0.9)`

也就是说，当 `--steps 30` 时，默认至少需要 27 步，这条 trace 才会被算作有效样本。短于阈值的 trace 会被丢弃并重新采集，不计入最终 `--traces`。

相关参数如下：

- `--min-valid-steps`
- `--min-valid-steps-ratio`
- `--keep-invalid-traces`
- `--max-collection-attempts-multiplier`

## 4. trace 目录结构

典型目录结构如下：

```text
trace_output/
  trace_0000/
    steps.jsonl
    transitions.jsonl
    ui/
      step_0000_before.json
      step_0000_after.json
      step_0001_before.json
      step_0001_after.json
    screens/
      step_0000.png
```

其中：

- `steps.jsonl`：按 step 记录动作执行前后页面、变化判定和停止原因。
- `transitions.jsonl`：按 `(s, a, r, s')` 记录训练样本。
- `ui/step_xxxx_before.json`：动作前原始 UI 树。
- `ui/step_xxxx_after.json`：动作后原始 UI 树。
- `screens/`：可选截图目录。

## 5. `transitions.jsonl` 字段说明

每一行表示一次 `(s, a, r, s')` 转移，顶层字段包括：

- `demo`：是否为演示样本。
- `done`：是否终止当前 trace。
- `reward`：collector 计算的代理奖励。
- `reward_components`：奖励的分解项。
- `state`：动作前状态。
- `next_state`：动作后状态。
- `metadata`：动作和上下文元数据。

`state` 和 `next_state` 中最重要的字段包括：

- `state_vector`
- `action_features`
- `action_mask`
- `action_keys`
- `fingerprint`
- `coarse_fingerprint`

如果采集时没有使用 `--vector-only-training-data`，还会附带图张量字段：

- `node_features`
- `node_mask`
- `edge_index`
- `edge_type_ids`
- `edge_mask`

`metadata` 中常见字段包括：

- `action_type`
- `action_key`
- `action_index`
- `success`
- `effective_changed`
- `change_reason`
- `left_target_app`
- `app_before` / `page_before`
- `app_after` / `page_after`
- `state_ui_path`
- `next_state_ui_path`
- `trace_id` / `step`

## 6. 核心模块

- [dataset.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/dataset.py)
  - 负责 JSONL 与 numpy 样本之间的转换。
- [replay_buffer.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/replay_buffer.py)
  - 提供 demo 样本池和优先经验回放。
- [models.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/models.py)
  - 提供纯向量状态模式与 `PaddedGINEncoder` 图编码模式。
- [agent.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/agent.py)
  - 实现 BC 和 DQfD 风格的更新逻辑。
- [train.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/train.py)
  - 提供离线训练 CLI。
- [training_visualization.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/training_visualization.py)
  - 负责生成 HTML 仪表板和 PNG 曲线图。

## 7. 运行训练

最小行为克隆示例：

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo bc
```

DQfD 图编码示例：

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo dqfd --use-graph-encoder
```

## 8. 当前默认的稳定化配置

当前训练栈默认采用以下稳定化设置：

- `learning_rate = 1e-4`
- `target_update_interval = 32`
- `td_loss_weight = 0.5`
- `bc_loss_weight = 1.0`
- `margin_loss_weight = 1.0`
- `reward_clip_abs = 5.0`
- `priority_clip_abs = 5.0`
- `bc_pretrain_steps = 50`
- TD loss 使用 Huber loss

如果 DQfD 的 `loss_td` 仍然波动较大，建议优先：

1. 先跑 `--algo bc` 看数据是否可学。
2. 提高 `--bc-pretrain-steps`。
3. 适当降低 `--learning-rate`。
4. 先关闭 `--use-graph-encoder` 跑纯向量模式。
5. 先增加有效 trace 数量，再切回 DQfD。

## 9. 输出文件与可视化

训练输出目录默认包含：

- `metrics.jsonl`
- `checkpoint.pt`
- `plots/summary.json`
- `plots/training_dashboard.html`
- `plots/losses.png`
- `plots/losses_smoothed.png`
- `plots/training_signals.png`
- `plots/training_dashboard.png`

`metrics.jsonl` 中常见字段包括：

- `loss_total`
- `loss_td`
- `loss_bc`
- `loss_margin`
- `td_error_mean`
- `priority_mean`
- `buffer_size`
- `demo_size`

## 10. PyTorch 依赖说明

训练栈采用“可导入，按需报错”的方式。也就是说，在没有 PyTorch 的环境下，collector、demo 和编码器仍然可以正常运行；只有在真正实例化 `DQFDAgent` 或启动训练时，系统才会提示需要安装 PyTorch。
## 11. 延迟特征物化

当前 collector 在开启 `--save-training-data` 时，默认不会把完整 `state_vector`、`action_features`、图张量直接写进原始 `transitions.jsonl`，而是先写入轻量级 raw transition，并通过 `state_ui_path`、`next_state_ui_path` 指向每一步保存下来的原始 UI JSON。

训练或数据加载时，系统会自动执行离线预处理：

- 读取 `ui/step_xxxx_before.json` 和 `ui/step_xxxx_after.json`
- 重新编码图状态与动作特征
- 根据 `action_key` 重新对齐 `action_index`
- 将结果缓存为：
  - `transitions.preprocessed.vector.jsonl`
  - `transitions.preprocessed.graph.jsonl`

这样做的好处是：

- 真机采集阶段更轻，不必在设备侧反复写大体积张量
- 以后调整图特征或动作映射时，不需要重新真机采集
- BC 训练和 DQfD 图训练可以各自生成最合适的缓存文件

如果需要保留旧行为，可以使用 `--eager-training-encoding`。
