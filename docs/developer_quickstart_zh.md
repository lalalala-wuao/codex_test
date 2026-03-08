# 开发者快速上手指南

## 1. 文档目标

本文档面向第一次接触本项目的开发者，重点解决两个问题：

1. 如何在真实 HarmonyOS 设备上运行离线 UI trace 收集器。
2. 如何阅读和分析收集器输出的数据文件。

如果你想先理解系统原理，请先阅读 [technical_report_zh.md](D:/desktop/graduate/codex_test/docs/technical_report_zh.md)。

## 2. 运行前准备

### 2.1 代码位置

项目主目录为：

- [codex_test](D:/desktop/graduate/codex_test)

核心源码目录：

- [src/harmony_rl_graph](D:/desktop/graduate/codex_test/src/harmony_rl_graph)

### 2.2 Python 环境

确保当前环境满足：

- Python 3.11 或更高
- 已安装项目依赖
- 已安装 `hmdriver2`

本项目本地测试使用方式为：

```powershell
python --version
pytest -q
```

如果 `pytest -q` 能通过，说明本地逻辑层和 mock 环境至少是正常的。

### 2.3 设备与 `hmdriver2`

真实设备运行需要满足：

- HarmonyOS 真机已连接。
- `hdc` 可正常使用。
- `hmdriver2` 可正常连接设备。
- 目标应用已安装。
- 你知道目标应用的 `bundleName`，必要时还需要知道 `abilityName`。

## 3. 先确认目标应用信息

运行 collector 之前，最重要的是确认目标应用的 `bundleName`。

本项目当前真机模式要求你显式传入：

- `--bundle`
- 可选 `--ability`

例如，如果目标应用是百度，其真实样例中可见的 bundle 为：

- `com.baidu.baiduapp`

如果你不传 `--bundle`，真机模式会直接报错退出，因为系统无法判断何时离开目标应用。

## 4. 真机运行离线采集器

### 4.1 最小运行命令

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --steps 20 --traces 3 --out trace_output --save-ui-json
```

### 4.2 带 ability 的推荐命令

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --steps 30 --traces 10 --out trace_output --save-ui-json
```

### 4.3 如果还想保存截图

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --steps 30 --traces 10 --out trace_output --save-ui-json --save-screenshot
```

### 4.4 参数说明

- `--mode device`
  - 使用真实设备模式。
- `--bundle`
  - 指定目标应用 bundle，系统会据此判断是否离开目标应用。
- `--ability`
  - 可选，若适配器支持，会用于重新拉起目标应用。
- `--steps`
  - 每条 trace 最大步数。
- `--traces`
  - 总共采集多少条 trace。
- `--out`
  - 输出目录。
- `--save-ui-json`
  - 对有效新状态保存原始 hierarchy JSON。
- `--save-screenshot`
  - 对有效新状态保存截图。

## 5. 运行时发生了什么

每条 trace 的流程如下：

1. collector 重置环境并尝试保证当前在目标应用中。
2. 抓取当前 hierarchy。
3. 将 hierarchy 编码成图状态。
4. 基于覆盖引导式启发式策略选择一个动作。
5. 执行动作。
6. 立即检查当前前台 app 是否还是目标应用。
7. 再次抓取 hierarchy。
8. 判断这一步是否带来了“有效变化”。
9. 写入 `steps.jsonl`。
10. 若离开目标应用、连续失败或连续无效变化过多，则终止当前 trace。

## 6. 输出目录怎么看

假设你的输出目录是 `trace_output`，那么运行后会看到类似结构：

```text
trace_output/
  trace_0000/
    steps.jsonl
    ui/
      step_0000.json
      step_0003.json
    screens/
      step_0000.png
      step_0003.png
  trace_0001/
    steps.jsonl
```

字段意义如下：

- `trace_0000`
  - 第 0 条 trace。
- `steps.jsonl`
  - 该 trace 每一步的主记录文件。
- `ui/step_0003.json`
  - 第 3 步产生有效新状态时保存的原始 hierarchy。
- `screens/step_0003.png`
  - 第 3 步保存的截图。

## 7. `steps.jsonl` 怎么看

`steps.jsonl` 每一行都是一个 JSON 对象，对应一步交互。

建议重点看这些字段。

### 7.1 基础字段

- `trace_id`
  - 当前属于哪条 trace。
- `step`
  - 当前是这条 trace 的第几步。
- `timestamp`
  - 记录写入时间。

### 7.2 动作前页面字段

- `app_before`
  - 动作执行前的主 bundle。
- `page_before`
  - 动作执行前的页面路径。
- `fingerprint_before`
  - 动作前严格指纹。
- `coarse_fingerprint_before`
  - 动作前粗粒度指纹。

### 7.3 动作字段

- `action_type`
  - 动作类型，如 `tap`、`scroll_down`。
- `action_key`
  - 动作名，如 `tap:search-box`。
- `action_metadata`
  - 详细动作信息。

如果你在分析“脚本到底点了哪里”，最重要的就是 `action_key` 和 `action_metadata`。

### 7.4 执行结果字段

- `success`
  - 动作是否成功执行。
- `stop_reason`
  - 当前 trace 的停止原因。
- `screenshot_path`
  - 如果本步保存了截图，这里会给出路径。
- `ui_path`
  - 如果本步保存了 hierarchy，这里会给出路径。

### 7.5 动作后页面字段

- `app_after`
  - 动作后的主 bundle。
- `page_after`
  - 动作后的页面路径。
- `fingerprint_after`
  - 动作后严格指纹。
- `coarse_fingerprint_after`
  - 动作后粗粒度指纹。

### 7.6 变化判定字段

- `raw_changed`
  - 原始严格指纹是否发生变化。
- `effective_changed`
  - 是否发生有效变化。
- `change_reason`
  - 有效变化判定原因。
- `left_target_app`
  - 是否离开了目标应用。
- `action_jaccard`
  - 动作前后动作集合相似度。
- `node_jaccard`
  - 动作前后节点模板集合相似度。
- `new_action_count`
  - 新增动作数量。
- `new_node_count`
  - 新增节点模板数量。

## 8. 如何快速判断这条 trace 质量好不好

看 `steps.jsonl` 时，建议优先关注以下指标。

### 8.1 看是否一直停留在目标应用

重点字段：

- `app_before`
- `app_after`
- `left_target_app`
- `stop_reason`

如果频繁出现：

- `left_target_app = true`
- `stop_reason = left_target_app`

说明当前应用中仍然存在较多广告位、跨应用推广位，或者你的广告过滤规则还不够严格。

### 8.2 看是否产生了有效变化

重点字段：

- `effective_changed`
- `change_reason`
- `new_action_count`
- `new_node_count`

如果多数步都是：

- `effective_changed = false`
- `change_reason = no_effective_change`

说明当前动作选择策略还在做大量低价值点击，需要进一步收紧动作过滤或提升滚动优先级。

### 8.3 看是否陷入停滞

重点字段：

- `stop_reason = stagnant`
- `success = false`
- `effective_changed = false`

如果很多 trace 都以 `stagnant` 结束，通常说明：

- 当前页面控件重复度高。
- 滚动没有带来新内容。
- 目标应用内有大量伪点击目标。

### 8.4 看有效状态数量

collector 结束后会打印每条 trace 的 summary，例如：

```python
{'trace_id': 0, 'steps': 20, 'unique_states': 8, 'effective_changes': 6, 'stop_reason': 'max_steps', 'target_app': 'com.example.app'}
```

这里建议重点看：

- `unique_states`
- `effective_changes`
- `stop_reason`

如果 `unique_states` 很低，说明状态覆盖不足；如果 `effective_changes` 很低，说明大部分动作没有带来真正的新页面结构。

## 9. 常见停止原因如何解释

### `max_steps`

说明 trace 正常跑满了设定步数，没有提前触发终止条件。

### `no_usable_actions`

说明过滤后已经没有可用动作。

可能原因：

- 当前页面动作全被判定为广告或系统动作。
- 当前页面确实没有可交互控件。
- 解析器没有正确识别出可交互节点。

### `left_target_app`

说明动作后前台应用或 hierarchy 主 bundle 不再属于目标应用。

这是最重要的广告/跳转风险信号。

### `action_failed`

说明连续多次动作失败，collector 判定当前 trace 已不具备继续采集价值。

### `stagnant`

说明连续多次动作没有带来有效变化，trace 陷入停滞。

## 10. 如何手工排查问题

### 10.1 如果 collector 一启动就没动作

先检查：

- 目标 app 是否真的在前台。
- `bundleName` 是否传对。
- 设备上的 `dump_hierarchy()` 输出里，节点是否确实含有 `clickable/scrollable` 信息。

你可以直接分析真实 hierarchy：

```powershell
$env:PYTHONPATH="src"
python -c "import json; from pathlib import Path; from harmony_rl_graph.graph_state import PureGraphEncoder, GraphEncodingConfig; h=json.loads(Path('docs/data.json').read_text(encoding='utf-8')); obs=PureGraphEncoder(GraphEncodingConfig(max_nodes=96,max_actions=24)).encode(h,(1216,2688)); print(obs.metadata); print([a.metadata.get('action_key') for a in obs.action_candidates])"
```

### 10.2 如果一直跳出应用

检查：

- `steps.jsonl` 中触发跳转前的 `action_key` 是什么。
- 该动作的 `action_metadata.bundle_name` 是否为空或异常。
- 是否需要把某类控件 id、关键词加入广告过滤黑名单。

### 10.3 如果变化很多但多数无效

检查：

- `raw_changed = true` 但 `effective_changed = false` 的比例。
- `change_reason` 是否大量为 `no_effective_change`。
- 是否存在频繁焦点变化、按钮状态变化、动态文本刷新等情况。

## 11. 推荐的真机调试顺序

建议按以下顺序调试。

1. 先跑 mock 模式，确认 collector 流程正常。
2. 再用真实 `dump_hierarchy()` 样本检查 action 候选是否合理。
3. 在真机上先用较小步数运行：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --steps 5 --traces 1 --out trace_debug --save-ui-json
```

4. 打开 `trace_debug/trace_0000/steps.jsonl` 手工检查每一步。
5. 确认没有频繁离开应用后，再扩大 `steps` 和 `traces`。

## 12. 在线探索器怎么跑

如果你不是要收集离线数据，而是要看在线探索效果，可以运行：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.demo --mode device --bundle 你的bundle名 --ability 你的ability名 --steps 20
```

在线探索的输出更适合看策略行为，例如：

- 当前选了什么动作
- 奖励是多少
- 是否发生了有效变化
- 是否离开目标应用

而离线 collector 更适合长时间采集并落盘供后续分析。

## 13. 当前最重要的两个调参方向

如果你后面要继续改 collector，最值得优先调整的是：

1. 广告过滤规则。
   - 直接影响是否跳出目标应用。
2. 有效变化判定阈值。
   - 直接影响离线数据的质量。

如果这两个部分稳定下来，后续不管是继续做启发式覆盖采集，还是切到强化学习，都可以复用同一套底层图状态编码和日志格式。
