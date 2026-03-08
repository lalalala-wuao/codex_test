# HarmonyOS UI Pure-Graph Exploration Demo

这个仓库实现了一个面向 `hmdriver2`/HarmonyOS UI 自动探索的最小可运行方案，重点解决两个问题：

1. `dump_hierarchy()` 的 JSON 很大且噪声很多，如何压缩成强化学习可用、稳定、固定维度的状态输入。
2. 没有离线数据时，如何在短时间内先跑出“单应用内自动游走探索”的 demo。

核心思路：

- 输入只使用 UI 树，不依赖截图。
- 把原始层级树压缩成一个“保留动作节点 + 祖先骨架 + 局部空间关系”的纯图状态。
- 用稳定指纹和在线内在奖励驱动探索，不依赖离线日志。
- 策略侧先用线性 Q-learning + 新颖度奖励跑 demo，后续可以无缝替换成 GNN-DQN / PPO。
- 默认不启用全局 `back`，避免真实设备上退回桌面或进入无意义循环。

## 目录

- `src/harmony_rl_graph/graph_state.py`
  - 对外导出的图状态接口。
- `src/harmony_rl_graph/graph_encoder.py`
  - UI 树解析、图压缩、节点/动作特征、状态指纹。
- `src/harmony_rl_graph/adapters.py`
  - `hmdriver2` 适配器接口和 mock 适配器。
- `src/harmony_rl_graph/explorer.py`
  - 在线探索器，使用图状态和内在奖励更新 Q 值。
- `src/harmony_rl_graph/demo.py`
  - mock / device 双模式运行入口。

## 快速运行

运行 mock demo：

```bash
$env:PYTHONPATH="src"
python -m harmony_rl_graph.demo --mode mock --steps 12
```

运行真机 demo：

```bash
$env:PYTHONPATH="src"
python -m harmony_rl_graph.demo --mode device --bundle your.bundle.name --steps 20
```

如果你确实要允许全局返回键参与动作空间，再显式打开：

```bash
$env:PYTHONPATH="src"
python -m harmony_rl_graph.demo --mode device --bundle your.bundle.name --enable-back
```

运行测试：

```bash
pytest
```

## 为什么之前会一直 `back`

真实设备上如果输出一直是 `back:global_back`，通常是两个原因之一：

1. 没有指定目标应用，脚本可能根本不在你要探索的 app 里。
2. `dump_hierarchy()` 的字段结构和解析器不匹配，导致可点击/可滚动节点一个都没识别出来，动作空间只剩下全局返回键。

当前版本已经修复这两个点：

- 真机模式必须传 `--bundle`。
- 解析器支持从 `attributes/attrs/props` 这类嵌套字段里读属性。
- 默认不启用全局 `back`。
- 如果当前页面没有可用动作，会直接停在 `no_actions` 或 `back_only`，方便你定位问题。
