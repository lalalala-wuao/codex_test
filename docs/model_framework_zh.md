# HarmonyOS UI 模型框架说明

## 1. 文档目标

本文档用于说明当前项目的整体模型框架，包括设备侧 UI 采集、图状态编码、离线 trace 导出、BC warm-start、DQfD 训练与结果可视化。

## 2. 总体框架图

<div style="overflow:auto; padding:12px; border:1px solid #d7dee9; border-radius:14px; background:linear-gradient(180deg,#f7fbff 0%,#eef4fb 100%);">
  <div style="font-family:'Segoe UI',sans-serif; min-width:1180px; color:#18324a;">
    <div style="display:flex; align-items:center; gap:18px; margin-bottom:18px;">
      <div style="padding:12px 16px; border-radius:12px; background:#17324d; color:white; font-weight:700;">HarmonyOS App</div>
      <div style="font-size:28px; color:#3b4c5f;">&#8594;</div>
      <div style="padding:12px 16px; border-radius:12px; background:#24577a; color:white; font-weight:700;">HmDriver2Adapter</div>
      <div style="font-size:28px; color:#3b4c5f;">&#8594;</div>
      <div style="padding:12px 16px; border-radius:12px; background:#2d6a73; color:white; font-weight:700;">Hierarchy / Runtime Context</div>
      <div style="font-size:28px; color:#3b4c5f;">&#8594;</div>
      <div style="padding:12px 16px; border-radius:12px; background:#3a7a4f; color:white; font-weight:700;">Pure Graph Encoder</div>
    </div>
    <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:16px; margin-bottom:16px;">
      <div style="padding:14px; border-radius:12px; background:white; border:1px solid #d7dee9;">
        <div style="font-weight:700; margin-bottom:6px;">在线探索</div>
        <div style="font-size:13px; line-height:1.6;">图状态 + 动作候选 + 在线奖励</div>
        <div style="font-size:12px; color:#5f5f5f; margin-top:6px;">back 参与竞争，但附带惩罚；离开目标应用时立即终止</div>
      </div>
      <div style="padding:14px; border-radius:12px; background:white; border:1px solid #d7dee9;">
        <div style="font-weight:700; margin-bottom:6px;">离线采集</div>
        <div style="font-size:13px; line-height:1.6;">steps.jsonl + transitions.jsonl + raw UI before/after JSON</div>
        <div style="font-size:12px; color:#5f5f5f; margin-top:6px;">短 trace 作废重采，默认阈值为 max_steps 的 90%</div>
      </div>
      <div style="padding:14px; border-radius:12px; background:white; border:1px solid #d7dee9;">
        <div style="font-weight:700; margin-bottom:6px;">离线训练</div>
        <div style="font-size:13px; line-height:1.6;">BC warm-start + DQfD + 图编码器</div>
        <div style="font-size:12px; color:#5f5f5f; margin-top:6px;">Huber TD + reward clip + priority clip + HTML/PNG 可视化</div>
      </div>
    </div>
    <div style="display:flex; align-items:center; gap:18px;">
      <div style="padding:12px 16px; border-radius:12px; background:#3a7a4f; color:white; font-weight:700;">transitions.jsonl</div>
      <div style="font-size:28px; color:#3b4c5f;">&#8594;</div>
      <div style="padding:12px 16px; border-radius:12px; background:#8a5a1f; color:white; font-weight:700;">Replay Buffer</div>
      <div style="font-size:28px; color:#3b4c5f;">&#8594;</div>
      <div style="padding:12px 16px; border-radius:12px; background:#904c28; color:white; font-weight:700;">BC / DQfD Agent</div>
      <div style="font-size:28px; color:#3b4c5f;">&#8594;</div>
      <div style="padding:12px 16px; border-radius:12px; background:#7b2f36; color:white; font-weight:700;">metrics + plots + checkpoint</div>
    </div>
  </div>
</div>

## 3. 主要模块分工

- `adapters.py`：封装 `dump_hierarchy`、`current_app`、`stop_app`、`start_app` 和点击、滑动、返回等设备动作。
- `graph_utils.py` 与 `graph_encoder.py`：将大规模 UI 层级树压缩为固定维度的图状态和动作候选。
- `runtime_context.py`：识别主 bundle、页面路径、严格指纹、粗粒度指纹和有效变化。
- `trace_collector.py`：导出 `steps.jsonl`、`transitions.jsonl` 和 `ui/step_xxxx_before.json`、`ui/step_xxxx_after.json`。
- `agent.py` 与 `train.py`：实现 BC warm-start、DQfD 更新和训练入口。
- `training_visualization.py`：输出 loss、TD 信号、replay 信号和总览仪表板。

## 4. 数据流与文件产物

### 4.1 采集阶段

`trace_collector` 对每一步交互同时生成：

- `steps.jsonl`：用于调试、标注和行为回放分析。
- `transitions.jsonl`：用于 BC 和 DQfD 训练。
- `ui/step_xxxx_before.json`：动作前原始 UI 树。
- `ui/step_xxxx_after.json`：动作后原始 UI 树。
- `screens/step_xxxx.png`：可选截图。

默认情况下，有效 trace 的步数下限为 `ceil(max_steps_per_trace * 0.9)`。如果一条 trace 步数过少，则会被丢弃并重新采集，不计入最终 `max_traces`。

### 4.2 训练阶段

`train.py` 读取 `transitions.jsonl` 后，按如下顺序执行：

1. 将 demo 样本装载进 replay buffer。
2. 先进行若干步 BC warm-start。
3. 再进行 DQfD 主训练。
4. 将 `metrics.jsonl`、`checkpoint.pt` 和可视化产物落盘。

## 5. 为什么 DQfD loss 会飙升

从你给出的日志看，主问题不在 `loss_bc`，而在 `loss_td`：

- `loss_bc` 基本稳定在 2.0 到 2.4 之间。
- `loss_margin` 也没有明显失控。
- 真正抬升的是 `loss_td`，从 0.39 上升到 3.6 以上。

这说明主要是离线 Q 学习的 bootstrapping 不稳定，而不是行为克隆分支出问题。当前任务又同时具备三种放大因素：

- 数据量较小，很多 trace 覆盖不足或过短。
- 图编码器随机初始化，前期 Q 值估计噪声大。
- DQfD 一开始就带 TD 更新，容易把错误的目标值继续放大。

## 6. 当前已经实装的稳定化手段

- BC warm-start：DQfD 前先做 50 步 BC 预热。
- 更小的默认学习率：`1e-4`。
- 更慢的 target network 更新：`32` 步。
- TD loss 改为 Huber loss。
- reward clip：默认 `[-5, 5]`。
- priority clip：默认上限 `5.0`，避免 PER 放大异常样本。
- 短 trace 作废重采：提高数据质量，减少低信息样本。

## 7. 建议的训练顺序

1. 先用 `--algo bc` 检查当前数据是否可学。
2. 再切 `--algo dqfd --use-graph-encoder`。
3. 如果 TD 仍有波动，优先提高 `--bc-pretrain-steps`、降低 `--learning-rate`，或先关闭 `--use-graph-encoder` 跑纯向量版。
4. 样本量较小时不要过早追求 DQfD 收敛速度，先扩大有效 trace 数量。

## 8. 可视化产物

训练结束后，`artifacts/<run>/plots/` 下默认会生成：

- `summary.json`
- `training_dashboard.html`
- `losses.png`
- `losses_smoothed.png`
- `training_signals.png`
- `training_dashboard.png`

如果当前 Python 环境中的 `matplotlib` 因 `numpy` 版本不匹配而无法导入，仍然会至少生成 `training_dashboard.html` 和 `summary.json`。

## 9. 对应源码入口

- [trace_collector.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/trace_collector.py)
- [agent.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/agent.py)
- [train.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/train.py)
- [training_visualization.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/training_visualization.py)