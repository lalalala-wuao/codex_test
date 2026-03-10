# HarmonyOS UI Graph Exploration And Trace Collection

这个仓库当前提供三套可共存的能力：

- 在线探索 demo：面向单应用游走，用纯图状态和轻量级在线策略验证可行性。
- 离线 UI trace 收集器：面向批量采集，用覆盖引导策略把每一步 UI、action 和 change 落到 JSONL。
- 离线训练栈：把 collector 导出的 `transitions.jsonl` 送入 BC 或 DQfD 训练，并生成可视化结果。

## 中文文档入口

- 技术报告（论文风格）：[technical_report_zh.md](D:/desktop/graduate/codex_test/docs/technical_report_zh.md)
- 论文章节版：[technical_report_zh_chapters.md](D:/desktop/graduate/codex_test/docs/technical_report_zh_chapters.md)
- 模型框架说明：[model_framework_zh.md](D:/desktop/graduate/codex_test/docs/model_framework_zh.md)
- 训练栈说明：[training_stack_zh.md](D:/desktop/graduate/codex_test/docs/training_stack_zh.md)
- 开发者快速上手：[developer_quickstart_zh.md](D:/desktop/graduate/codex_test/docs/developer_quickstart_zh.md)
- 英文技术报告：[technical_report.md](D:/desktop/graduate/codex_test/docs/technical_report.md)

## 共享模块

- `graph_encoder.py`：把 UI 树压缩为稳定图状态。
- `graph_utils.py`：解析 HarmonyOS `attributes/children` 结构并继承上下文。
- `runtime_context.py`：构造页面指纹、判定有效变化、过滤广告和跨应用动作。
- `adapters.py`：封装 `hmdriver2` 和 mock 设备适配层。
- `trace_collector.py`：导出 `steps.jsonl`、`transitions.jsonl` 和原始 UI JSON。
- `agent.py`、`train.py`、`training_visualization.py`：实现 BC、DQfD 和训练可视化。

## 真实 `dump_hierarchy()` 适配

当前代码已适配 [data.json](D:/desktop/graduate/codex_test/docs/data.json) 这种真实 HarmonyOS 层级结构：

- 根节点外包一层 `attributes`
- 真实属性位于 `attributes`
- `bundleName`、`abilityName`、`pagePath` 位于上层 root，再向子树继承
- 可交互节点常见标识来自 `id`、`key`、`accessibilityId`

## 在线探索 demo

mock 模式：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.demo --mode mock --steps 12
```

真机模式：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.demo --mode device --bundle 你的bundle名 --ability 你的ability名 --steps 20
```

当前在线探索策略特点：

- `back` 正常参与动作竞争，但会带负奖励。
- `back` 若导致离开目标应用，会触发更大的负惩罚。
- 动作执行后会判定是否发生“有效 UI 变化”，不会把纯噪声变化当成新页面。
- 一旦离开目标应用，当前回合立即结束。

## 离线 UI trace 收集器

mock 模式：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode mock --traces 3 --steps 20 --out trace_output --save-ui-json --save-training-data
```

真机模式：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --traces 10 --steps 30 --out trace_output --save-ui-json --save-training-data
```

collector 当前默认行为：

- 每条 trace 的最小有效步数默认为 `ceil(max_steps_per_trace * 0.9)`。
- 若一条 trace 步数过少，则视为无效 trace，丢弃后重新采集，不计入最终 `--traces`。
- 开启 `--save-training-data` 后，会自动保存每一步的原始 UI：
  - `ui/step_0000_before.json`
  - `ui/step_0000_after.json`
- 若需要覆盖默认阈值，可使用：
  - `--min-valid-steps`
  - `--min-valid-steps-ratio`
  - `--keep-invalid-traces`

输出目录中常见文件：

- `trace_output/trace_0000/steps.jsonl`
- `trace_output/trace_0000/transitions.jsonl`
- `trace_output/trace_0000/ui/step_0000_before.json`
- `trace_output/trace_0000/ui/step_0000_after.json`
- `trace_output/trace_0000/screens/step_0000.png`（如果打开截图）

## 有效变化判定

当前不是简单地用 `fingerprint != next_fingerprint` 判定变化，而是组合判断：

- `bundleName` 是否变化
- `pagePath` 是否变化
- `coarse_fingerprint` 是否变化
- 可执行 action 集合是否出现新增
- 节点模板集合是否出现新增
- `scroll` 后是否暴露出新的内容模板

只有这些结构性变化满足条件时，才记为 `effective_changed=true`。

## 避免广告和跳转应用

系统做了两层防护：

1. 动作前过滤。
   - 过滤明显广告关键词、系统视图关键词、太小的可点击区域。
   - 如果节点继承到的 `bundleName` 不是目标应用，也会过滤。
2. 动作后兜底。
   - 检查当前前台 app 和新 UI 树中的主 bundle。
   - 如果不是目标应用，直接结束当前 trace 或探索回合。

## JSON 配置

`demo` 和 `trace_collector` 都支持把当前运行参数保存成 JSON，并在下次直接加载。

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --traces 10 --steps 30 --out trace_output --save-training-data --save-config configs/collector.device.json
python -m harmony_rl_graph.trace_collector --config configs/collector.device.json
```

如果同时提供 `--config` 和命令行参数，则命令行参数优先覆盖 JSON 中同名字段。

## 离线训练

使用你当前的 PyTorch 环境：

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo bc
```

DQfD 图编码模式：

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo dqfd --use-graph-encoder
```

当前训练稳定化默认值：

- `learning_rate = 1e-4`
- `target_update_interval = 32`
- `td_loss_weight = 0.5`
- `reward_clip_abs = 5.0`
- `priority_clip_abs = 5.0`
- `bc_pretrain_steps = 50`
- TD 损失使用 Huber loss

训练结束后会在 `artifacts/<run>/plots/` 下输出：

- `summary.json`
- `training_dashboard.html`
- `losses.png`
- `losses_smoothed.png`
- `training_signals.png`
- `training_dashboard.png`

如果 `matplotlib` 因环境问题无法导入，仍会至少生成 `training_dashboard.html` 和 `summary.json`。

## 测试

```powershell
pytest -q
```

当前本地回归结果：`15 passed`。
## 近期采集优化

当前版本新增了三项采集链路优化：

- 每个 step 只保留必要的两次 `dump_hierarchy()`：动作前一次，动作后一次。
- `collector` 和 `explorer` 会优先复用 hierarchy 中解析出的 `bundleName`，不再在每步额外调用一次 `current_app()` 做前台守卫。
- `--save-training-data` 默认写入轻量级 raw transition，并保留 `ui/step_xxxx_before.json`、`ui/step_xxxx_after.json`；真正的图张量和状态向量会在训练前自动离线预处理并缓存。

如果你确实需要在采集时就把编码后的张量直接写进 `transitions.jsonl`，可以显式加：

```powershell
python -m harmony_rl_graph.trace_collector --save-training-data --eager-training-encoding
```

## 登录约束

当前默认启用了登录相关约束：

- 动作前会过滤明显带有 `登录`、`signin`、`账号登录`、`手机号登录` 等语义的候选动作。
- 动作后会检查新页面是否呈现登录页特征，例如：
  - 页面路径含 `login`
  - 页面中同时出现账号/手机号、密码、验证码等输入语义
  - 存在明显的登录提交按钮
- 一旦误入登录页，当前 step 会记录 `entered_login_page=true`，并终止当前探索或采集回合。
- collector 的启发式策略新增了 scroll 抑制规则：正常阶段降低 scroll 基础分，惩罚同一容器上的反向 scroll，并在 scroll 后优先尝试非 scroll 动作。
