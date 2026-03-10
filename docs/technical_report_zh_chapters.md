# HarmonyOS 单应用 UI 探索系统论文章节版说明

## 方法设计

本研究面向 HarmonyOS 应用内自动游走与离线 UI trace 采集任务，提出一套以纯图表示为核心的统一方法框架。系统以 `hmdriver2.dump_hierarchy()` 返回的原始 UI 层级树为输入，通过结构压缩、动作抽取、状态指纹构造和变化评估四个环节，将大规模、动态且噪声较强的层级 JSON 转换为适用于自动探索和离线采样的稳定状态表示。

在状态表示方面，系统不直接使用原始 JSON 作为强化学习输入，而是先将 UI 树扁平化为内部节点集合。每个节点保留控件类型、资源标识、文本语义、几何范围、交互属性以及继承得到的 `bundleName`、`abilityName`、`pagePath` 等上下文信息。系统优先保留可交互节点、具有语义信息的叶子节点以及关键祖先骨架节点，并对列表页中的重复模板进行裁剪，从而将上万行原始 JSON 压缩为固定规模图结构。图中同时保留父子边、兄弟顺序边和空间近邻边，以兼顾层级结构、布局顺序和空间关系。

在动作建模方面，系统从图节点中派生 `tap`、`long_tap`、`scroll_*`、`input_text` 和 `back` 等候选动作，并使用 `action_key` 和 `template_key` 对动作进行稳定命名与模板级去重。当前实现允许 `back` 正常参与动作竞争，但会施加负激励；若 `back` 导致退出目标应用，则会施加更大的负惩罚，以避免策略在无效回退中循环。

在状态判定方面，系统设计了严格指纹 `fingerprint` 与粗粒度指纹 `coarse_fingerprint`。严格指纹由节点模板、图边集合和动作集合联合构成，用于精确区分状态；粗粒度指纹则弱化数字、时间戳和局部文本抖动，用于辅助判断界面是否发生了真正有意义的变化。状态变化判定并不只依赖指纹差异，而是结合主应用、页面路径、动作集合差异、节点模板差异以及滚动是否暴露新内容等因素，区分“原始变化”和“有效变化”。

## 系统实现

系统实现位于 `src/harmony_rl_graph/`，采用分层模块化结构。`adapters.py` 提供设备适配层，封装真实 HarmonyOS 设备与 mock 场景。`HmDriver2Adapter` 负责调用 `hmdriver2` 完成 hierarchy 抓取、点击、长按、滑动、返回、文本输入、目标应用拉起和前台应用查询；针对真机不稳定问题，底层调用已加入异常捕获、日志输出和有限次重试。`reset()` 逻辑按照“先 `stop_app(target_app)`，再 `start_app(target_app)`”执行，确保 collector 每次从干净入口开始。

`graph_utils.py` 与 `graph_encoder.py` 共同完成 UI 树到图状态的编码。前者兼容 HarmonyOS 中常见的 `attributes` 嵌套结构、`children` 变体结构以及上下文继承；后者负责节点筛选、重复模板裁剪、图边构建、特征拼接和状态指纹生成。最终输出 `GraphObservation`，其中包含节点特征矩阵、边索引、动作特征矩阵、全局状态向量和指纹信息。

`trace_collector.py` 实现离线 UI trace 收集器。采集器按 trace 组织数据，每条 trace 从目标应用首页或指定页面开始，按照覆盖引导式启发式策略依次选择动作。系统默认要求有效 trace 的步数不低于 `ceil(max_steps_per_trace * 0.9)`；若步数过少，则整条 trace 作废并重新采集，不计入最终样本数。开启 `--save-training-data` 后，collector 除 `steps.jsonl` 外还会同步导出 `transitions.jsonl` 以及每一步的 `ui/step_xxxx_before.json`、`ui/step_xxxx_after.json`，以保证后续修改图特征生成方式时无需重新真机采集。

在离线训练方面，仓库已经补充“采集 trace -> 导出 transitions -> 离线 BC / DQfD 训练”的工程链路。`dataset.py` 负责将 JSONL 转换为训练样本，`replay_buffer.py` 提供 demo 样本池和优先经验回放，`models.py` 提供纯向量和图编码两种网络结构，`agent.py` 实现 BC 和 DQfD 更新。为缓解小数据集下 DQfD 的 TD 爆炸问题，当前实现已加入 BC warm-start、更小学习率、更慢 target update、Huber TD loss、reward clip 与 priority clip 等稳定化手段。

## 实验设置

当前系统的实验设置分为 mock 验证、真机采集和离线训练三部分。mock 验证主要用于检查图编码、动作生成、在线探索与离线采集链路是否正确连通。真机验证依赖 `hmdriver2` 与目标 HarmonyOS 应用，运行时需要显式指定 `--bundle`，必要时补充 `--ability`，保证系统只在指定应用内探索或采集。离线采集实验可使用如下命令：`python -m harmony_rl_graph.trace_collector --mode device --bundle <bundle> --ability <ability> --traces 10 --steps 30 --out trace_output --save-training-data`。若需要查看运行过程，可额外设置 `--log-level INFO` 或 `--log-level DEBUG`。

离线训练实验建议先使用行为克隆作为基线，再切换到 DQfD。推荐命令分别为：`& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo bc` 和 `& "D:\anaconda\envs\pytorch\python.exe" -m harmony_rl_graph.train --input trace_output --out artifacts/train_run --algo dqfd --use-graph-encoder`。训练过程中应重点关注 `loss_total`、`loss_td`、`loss_bc`、`loss_margin`、`td_error_mean` 和 `priority_mean` 等指标。若 `loss_td` 持续快速上升，而 `loss_bc` 相对稳定，则通常说明问题来自离线 Q 学习的 bootstrapping 不稳定，而非动作模仿本身失效。

训练结束后，系统会在 `artifacts/<run>/plots/` 下输出 `summary.json`、`training_dashboard.html`、`losses.png`、`losses_smoothed.png`、`training_signals.png` 和 `training_dashboard.png` 等结果文件。即使当前 Python 环境中的 `matplotlib` 因依赖问题无法导入，系统仍会保底生成 HTML 仪表板和汇总 JSON，从而保证训练结果至少具备基础可视化与可复盘性。