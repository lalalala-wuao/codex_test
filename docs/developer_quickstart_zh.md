# 开发者快速上手指南

## 1. 文档目标

本文档面向第一次接触本项目的开发者，重点回答三个问题：

1. 如何在真实 HarmonyOS 设备上运行离线 UI trace 收集器。
2. 如何阅读和分析收集器输出的数据文件。
3. 如何使用已有 trace 直接启动离线训练并查看可视化结果。

如果你想先理解系统原理，请先阅读 [technical_report_zh.md](D:/desktop/graduate/codex_test/docs/technical_report_zh.md) 和 [model_framework_zh.md](D:/desktop/graduate/codex_test/docs/model_framework_zh.md)。

## 2. 运行前准备

项目主目录为：[codex_test](D:/desktop/graduate/codex_test)

核心源码目录为：[src/harmony_rl_graph](D:/desktop/graduate/codex_test/src/harmony_rl_graph)

建议先确认以下条件：

- Python 3.11 或更高版本。
- 已安装项目依赖。
- 已安装并可连接设备的 `hmdriver2`。
- 目标 HarmonyOS 应用已经安装。
- 你知道目标应用的 `bundleName`，必要时也知道 `abilityName`。

本地逻辑层建议先跑：

```powershell
python --version
pytest -q
```

如果 `pytest -q` 能通过，说明 mock 环境和主要逻辑至少是联通的。

## 3. 先确认目标应用信息

真机运行前，最重要的是确认目标应用的 `bundleName`。当前真机模式要求显式传入：

- `--bundle`
- 可选 `--ability`

例如在当前真实样例里，主应用 bundle 为：

- `com.baidu.baiduapp`

如果不传 `--bundle`，系统无法判断什么时候离开目标应用，因此会直接报错退出。

## 4. 真机运行离线采集器

### 4.1 最小命令

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --steps 20 --traces 3 --out trace_output --save-ui-json
```

### 4.2 推荐命令

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --steps 30 --traces 10 --out trace_output --save-ui-json --save-training-data
```

### 4.3 如果还想保存截图

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --steps 30 --traces 10 --out trace_output --save-ui-json --save-screenshot --save-training-data
```

## 5. 关键参数说明

- `--steps`
  - 每条 trace 的最大步数。
- `--traces`
  - 需要得到多少条有效 trace。
- `--save-ui-json`
  - 对有效新状态保存 UI JSON。
- `--save-training-data`
  - 导出 `transitions.jsonl`，并默认保存每一步的原始 `before/after` UI JSON。
- `--min-valid-steps`
  - 显式指定一条 trace 至少多少步才算有效。
- `--min-valid-steps-ratio`
  - 如果不显式指定最小步数，则按 `ceil(max_steps_per_trace * ratio)` 计算，默认 `0.9`。
- `--keep-invalid-traces`
  - 将过短的 trace 保留到 `discarded_traces/`，方便后续分析。
- `--log-level`
  - 设置运行日志级别，建议调试时用 `INFO` 或 `DEBUG`。

## 6. 运行时发生了什么

每条 trace 的流程如下：

1. collector 调用 adapter 执行 reset。
2. `HmDriver2Adapter.reset()` 会先 `stop_app(target_app)`，再 `start_app(target_app)`。
3. 系统抓取当前 hierarchy。
4. hierarchy 被编码为图状态，并生成动作候选。
5. 系统过滤明显广告动作和系统动作。
6. 采集策略选择一个动作执行。
7. 系统抓取动作后的 hierarchy。
8. 系统判断是否发生了有效 UI 变化。
9. 系统判断是否仍停留在目标应用中。
10. 系统将该 step 写入 `steps.jsonl`，并在需要时写入 `transitions.jsonl`、截图和原始 UI JSON。
11. 若离开目标应用、连续失败或连续无效变化过多，则终止当前 trace。
12. 若这条 trace 步数低于最小有效阈值，则该 trace 作废并重新采集。

## 7. 输出目录怎么看

假设输出目录是 `trace_output`，典型结构如下：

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
  discarded_traces/
    trace_0000_时间戳/
```

字段意义如下：

- `trace_0000`
  - 第 0 条有效 trace。
- `steps.jsonl`
  - 该 trace 每一步的主记录文件。
- `transitions.jsonl`
  - 供 BC 或 DQfD 训练使用的转移样本。
- `ui/step_0000_before.json`
  - 第 0 步动作前的原始 hierarchy。
- `ui/step_0000_after.json`
  - 第 0 步动作后的原始 hierarchy。
- `screens/step_0000.png`
  - 第 0 步保存的截图。
- `discarded_traces/`
  - 仅在开启 `--keep-invalid-traces` 时保留的无效短 trace 目录。

## 8. `steps.jsonl` 怎么看

`steps.jsonl` 每一行都是一个 JSON 对象，对应一步交互。优先关注这些字段：

- `trace_id`
- `step`
- `action_type`
- `action_key`
- `app_before` / `page_before`
- `app_after` / `page_after`
- `fingerprint_before` / `fingerprint_after`
- `coarse_fingerprint_before` / `coarse_fingerprint_after`
- `raw_changed`
- `effective_changed`
- `change_reason`
- `left_target_app`
- `ui_before_path`
- `ui_after_path`
- `stop_reason`

建议优先看：

1. `left_target_app` 是否频繁为 `true`。
2. `raw_changed = true` 但 `effective_changed = false` 的比例。
3. `change_reason` 是否大量重复。
4. 触发跳出应用前的 `action_key` 是什么。

## 9. `transitions.jsonl` 怎么看

每一行表示一次 `(s, a, r, s')` 转移，重点字段包括：

- `reward`
- `reward_components`
- `state.state_vector`
- `state.action_features`
- `state.action_mask`
- `state.action_keys`
- `state.node_features`（如果启用图张量导出）
- `metadata.action_type`
- `metadata.action_key`
- `metadata.success`
- `metadata.effective_changed`
- `metadata.left_target_app`
- `metadata.state_ui_path`
- `metadata.next_state_ui_path`

如果后续你要重新设计图特征生成方式，最关键的就是保留这些 `before/after` 原始 UI JSON，这样不需要重新真机采集。

## 10. 短 trace 过滤与重采

当前 collector 默认要求一条有效 trace 至少满足：

- `min_valid_steps = ceil(max_steps_per_trace * 0.9)`

例如当 `--steps 30` 时，默认至少需要 27 步，这条 trace 才会被算作有效样本。短于阈值的 trace 会被丢弃并重新采集，不计入最终 `--traces`。

如果你正在调试阶段，建议：

- 初次联调时先把 `--steps` 设小一些。
- 如果想查看被丢弃的 trace，打开 `--keep-invalid-traces`。
- 如果某个应用本身路径很短，可以显式下调 `--min-valid-steps`。

## 11. 训练快速入门

如果你已经用 collector 采集到 trace，并且开启了 `--save-training-data`，可以直接运行行为克隆：

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo bc
```

如果样本中包含图张量字段，可以继续运行 DQfD 图编码模式：

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo dqfd --use-graph-encoder
```

## 12. 如何理解 DQfD loss 飙升

如果你看到 `loss_total` 上升，先不要只看总 loss，而是拆开看：

- `loss_bc` 是否基本稳定。
- `loss_margin` 是否基本稳定。
- `loss_td` 是否显著抬升。

在当前任务里，最常见的真正问题是 `loss_td`。这通常意味着离线 Q 学习的 bootstrapping 不稳定，而不是行为克隆分支彻底失效。造成它的常见原因包括：

- 有效 trace 数量太少。
- 过短 trace 太多，样本信息量不足。
- 图编码器随机初始化，前期 Q 值噪声大。
- DQfD 从一开始就做 TD 更新，过早放大错误目标值。

## 13. 当前已经加入的稳定化措施

当前代码默认已经加入：

- BC warm-start
- 更小的学习率 `1e-4`
- 更慢的 target update `32`
- Huber TD loss
- reward clip 和 priority clip
- 短 trace 作废重采

如果你观察到 `loss_td` 仍然偏大，建议优先按这个顺序排查：

1. 先跑 `--algo bc`，确认当前数据不是完全不可学。
2. 提高 `--bc-pretrain-steps`，让策略先学动作模仿，再做 TD 更新。
3. 降低 `--learning-rate`，或暂时先关闭 `--use-graph-encoder`。
4. 先扩大有效 trace 数量，再重新训练。

## 14. 训练输出怎么看

训练结束后，重点看这些文件：

- `artifacts/train_run/metrics.jsonl`
- `artifacts/train_run/checkpoint.pt`
- `artifacts/train_run/plots/summary.json`
- `artifacts/train_run/plots/training_dashboard.html`
- `artifacts/train_run/plots/losses.png`
- `artifacts/train_run/plots/losses_smoothed.png`
- `artifacts/train_run/plots/training_signals.png`

其中：

- `training_dashboard.html`
  - 适合快速总览训练是否稳定。
- `losses_smoothed.png`
  - 适合观察总 loss、TD loss、BC loss、margin loss 的整体趋势。
- `training_signals.png`
  - 适合观察 `td_error_mean`、`priority_mean`、buffer size 等训练信号。

## 15. 推荐的调试顺序

建议按以下顺序进行：

1. 先跑 mock 模式，确认 collector 和训练链路联通。
2. 再用真实 `dump_hierarchy()` 样本检查动作候选是否合理。
3. 在真机上先用较小步数运行一条 trace。
4. 手工检查 `steps.jsonl` 和对应的 `before/after` UI JSON。
5. 确认不再频繁离开应用后，再扩大 `steps` 和 `traces`。
6. 先跑 BC，再切 DQfD。
## 16. 采集链路优化说明

当前 collector 已做三项重要优化：

1. 每个 step 只保留两次必要的 hierarchy 抓取。
   - 一次在动作前。
   - 一次在动作后。
2. 目标应用判断优先使用 hierarchy 里解析出的 `bundleName`。
   - 不再在每步额外做一次 `current_app()` 查询。
3. `--save-training-data` 默认采用延迟预处理。
   - 采集时先保存 raw transition 和 `before/after` 原始 UI JSON。
   - 训练前再自动生成 `state_vector`、`action_features` 和图张量缓存。

如果你后续想对编码器做实验，建议保持默认延迟预处理；如果你只是临时兼容旧脚本，再使用 `--eager-training-encoding`。
