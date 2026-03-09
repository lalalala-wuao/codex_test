# HarmonyOS UI Graph Exploration And Trace Collection

这个仓库现在同时提供两套可共存的能力：

- 在线探索 demo：面向单应用游走，用图状态 + 在线探索策略验证可行性。
- 离线 UI trace 收集器：面向批量采集，用覆盖引导启发式策略把每一步 UI/action/change 落到 JSONL。

中文文档入口：

- 技术报告（论文风格）： [technical_report_zh.md](D:/desktop/graduate/codex_test/docs/technical_report_zh.md)
- 论文章节版： [technical_report_zh_chapters.md](D:/desktop/graduate/codex_test/docs/technical_report_zh_chapters.md)
- 开发者快速上手： [developer_quickstart_zh.md](D:/desktop/graduate/codex_test/docs/developer_quickstart_zh.md)
- 英文技术报告： [technical_report.md](D:/desktop/graduate/codex_test/docs/technical_report.md)

两者共用：

- `graph_encoder.py`：UI 树压缩成稳定图状态。
- `graph_utils.py`：HarmonyOS `attributes/children` 解析、上下文继承。
- `runtime_context.py`：目标应用识别、有效变化判定、广告/系统动作过滤。
- `adapters.py`：`hmdriver2` 和 mock 适配层。

## 真实 `dump_hierarchy()` 适配

当前代码已经适配你放入的 [data.json](D:/desktop/graduate/codex_test/docs/data.json) 这种结构：

- 根节点外包一层空 `attributes`
- 真实属性在 `attributes`
- `bundleName/abilityName/pagePath` 位于上层 root，再向子树继承
- 可交互节点常见字段在 `id/key/accessibilityId`

## 1. 在线探索 demo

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

说明：

- 默认不启用全局 `back`。
- 默认会过滤明显广告/系统动作。
- action 后会判定是否发生“有效 UI 变化”，不再把纯噪声变化算成新页面。
- 如果 action 后离开目标应用，会直接停止当前探索。

## 2. 离线 UI trace 收集器

mock 模式：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode mock --traces 3 --steps 20 --out trace_output --save-ui-json
```

真机模式：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --traces 10 --steps 30 --out trace_output --save-ui-json
```

输出结构：

- `trace_output/trace_0000/steps.jsonl`
- `trace_output/trace_0000/ui/step_0003.json`
- `trace_output/trace_0000/screens/step_0003.png`（如果打开截图）

每条 step 会记录：

- 动作类型与动作 key
- action 前后 app/page/fingerprint
- `raw_changed`
- `effective_changed`
- `change_reason`
- `left_target_app`
- 可选的截图和原始 UI JSON 路径

## 3. 有效变化判定

当前不再只用 `fingerprint != next_fingerprint` 来判定变化，而是组合判断：

- `bundleName` 是否变化
- `pagePath` 是否变化
- `coarse_fingerprint` 是否变化
- 可执行 action 集合是否出现新增
- 节点模板集合是否出现新增
- `scroll` 后是否暴露出新的内容模板

只有这些结构性变化满足条件时，才记为 `effective_changed=true`。

## 4. 避免广告和跳转应用

当前做了两层防护：

1. 动作前过滤：
   - 过滤明显广告关键词、系统视图关键词、太小的可点击区域。
   - 如果节点继承到的 `bundleName` 不是目标应用，也会过滤。
2. 动作后兜底：
   - 检查当前前台 app / 新 UI 树中的主 bundle。
   - 如果不是目标应用，直接结束当前 trace，并进入下一轮采集。

## 5. 测试

```powershell
pytest -q
```

当前本地测试：`8 passed`


## 6. JSON 配置

`demo` 和 `trace_collector` 都支持把当前运行参数保存成 JSON，并在下次直接加载。

保存一份 demo 配置：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.demo --mode device --bundle 你的bundle名 --ability 你的ability名 --steps 20 --save-config configs/demo.device.json
```

下次直接加载：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.demo --config configs/demo.device.json
```

离线采集器同理：

```powershell
$env:PYTHONPATH="src"
python -m harmony_rl_graph.trace_collector --mode device --bundle 你的bundle名 --ability 你的ability名 --traces 10 --steps 30 --out trace_output --save-ui-json --save-config configs/collector.device.json
python -m harmony_rl_graph.trace_collector --config configs/collector.device.json
```

如果同时提供 `--config` 和命令行参数，则命令行参数优先，会覆盖 JSON 中的同名字段。
