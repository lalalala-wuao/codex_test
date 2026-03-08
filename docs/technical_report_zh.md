# HarmonyOS 单应用 UI 探索与离线 Trace 采集系统技术报告

## 摘要

本文面向 HarmonyOS 场景下的单应用自动探索与离线 UI trace 数据采集任务，设计并实现了一套基于 `hmdriver2` 的工程化原型系统。系统的核心问题在于：HarmonyOS 的 `dump_hierarchy()` 输出规模大、结构深、动态噪声强，无法直接作为强化学习状态或离线采集状态使用。为此，本文提出一套“UI 树解析 - 图状态压缩 - 动作候选生成 - 有效变化判定 - 目标应用约束”的统一框架，在同一套底层表示上同时支持在线探索与离线轨迹采集。

系统通过对原始 UI 层级结构进行归一化解析、节点筛选、关系边构建和状态指纹计算，将大规模层级 JSON 压缩为固定维度图状态；在动作层面，系统通过语义标识、模板约束和广告过滤机制构造可执行动作集合；在状态转移层面，系统不再将“层级 JSON 任何变化”视为有效变化，而是引入应用上下文、页面路径、动作集合变化、节点模板变化等多重指标，判定一次交互是否真的带来了结构性页面变化。与此同时，系统在动作执行前后均引入跨应用广告跳转检测与目标应用约束机制，从而提升采集质量与安全性。

本文实现的系统既可作为后续图神经网络强化学习方法的状态编码基础，也可直接用于生成可标注的 UI trace 数据，为鸿蒙环境下的自动化流量标签构建提供数据采集支撑。

## 1. 研究背景与问题定义

在鸿蒙应用自动探索任务中，UI 自动化脚本通常需要依赖控件树完成点击、滚动、返回等操作。相比截图输入，UI 树包含更明确的结构信息和交互语义，因此在需要快速构建原型系统、且缺乏大规模离线数据时，使用 UI 树作为主状态输入更具工程可行性。

然而，直接使用 `hmdriver2.dump_hierarchy()` 存在以下问题：

1. 原始 JSON 规模大。
2. 结构深、节点多，状态维度不固定。
3. 文本、计数器、时间戳等动态信息会引起大量伪变化。
4. 同构列表项过多，会淹没真正有价值的操作对象。
5. 点击广告或推广位可能跳出目标应用，影响采集质量。

因此，本项目解决的是如下问题：

- 如何将大规模 HarmonyOS UI 层级树压缩为稳定、固定维度、可计算的图状态。
- 如何从图状态中生成可执行动作，并避免无意义的动作膨胀。
- 如何判断一次 action 后界面是否发生了“有效变化”而非仅仅是噪声变化。
- 如何保证探索与采集尽量停留在指定目标应用内部。
- 如何在无离线数据条件下先跑出一个可用的在线探索与离线采集原型。

## 2. 系统总体架构

本系统分为五个核心层次。

### 2.1 设备适配层

文件： [adapters.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/adapters.py)

作用如下：

- 封装真实设备与 mock 环境。
- 提供 UI 树抓取接口。
- 提供 tap、scroll、back、input 等动作执行接口。
- 提供当前前台应用查询能力。
- 提供目标应用激活能力。
- 提供可选截图能力。

当前包含两个适配器实现：

- `HmDriver2Adapter`：真实 HarmonyOS 设备适配器。
- `MockUiAdapter`：本地测试与单元测试专用模拟适配器。

### 2.2 UI 解析与图编码层

文件：

- [graph_utils.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_utils.py)
- [graph_encoder.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_encoder.py)
- [graph_types.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_types.py)

作用如下：

- 解析 HarmonyOS 的原始层级树。
- 将树结构扁平化为内部节点集合。
- 继承并传播 `bundleName`、`abilityName`、`pagePath` 等上下文。
- 根据重要性保留部分节点并构建图结构。
- 生成候选动作集合。
- 计算严格指纹与粗粒度指纹。

### 2.3 运行时上下文层

文件： [runtime_context.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/runtime_context.py)

作用如下：

- 从 hierarchy 中推断当前主应用、主页面。
- 将 hierarchy 和图状态封装为运行时状态对象。
- 评估一次交互后的变化是否有效。
- 判断候选动作是否疑似广告动作、系统动作或跨应用动作。

### 2.4 在线探索层

文件： [explorer.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/explorer.py)

作用如下：

- 基于统一图状态执行在线探索。
- 对候选动作进行过滤与排序。
- 使用轻量级在线策略选择动作。
- 根据有效变化与新颖度构造奖励。

### 2.5 离线采集层

文件： [trace_collector.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/trace_collector.py)

作用如下：

- 按 trace 为单位循环采集离线 UI 交互数据。
- 使用覆盖引导式启发式策略选择动作。
- 将每一步交互记录为 JSONL。
- 可选保存截图和原始 UI JSON。
- 当离开目标应用、长期停滞或无可用动作时终止当前 trace。

## 3. 真实 HarmonyOS 层级树适配

### 3.1 原始数据特点

本项目以 [data.json](D:/desktop/graduate/codex_test/docs/data.json) 作为真实样例进行适配。该数据反映出 HarmonyOS UI 树具有如下特点：

1. 大部分属性不直接位于节点根层，而是位于 `attributes` 中。
2. 树结构通过 `children` 组织。
3. `bundleName`、`abilityName`、`pagePath` 往往只出现在上层节点，需要向下继承。
4. 大量节点没有显式文本，交互标识更多依赖 `id`、`key`、`accessibilityId`。
5. 系统层与目标应用层可能共存，例如 `com.ohos.sceneboard` 与目标应用 bundle 同时出现。

### 3.2 兼容性解析策略

在 `graph_utils.py` 中，系统并不假设字段必然位于某一层，而是采用分层容错读取：

- `get_value(raw_node, key)`：先查当前节点，再查 `attributes/attrs/attr/properties/props`。
- `pick_children(raw_node)`：兼容 `children/childNodes/nodes/items/child`。
- `flatten_hierarchy()`：在解析每个节点时，将父节点的 `bundle_name`、`ability_name`、`page_path` 传递给子节点。

这种做法确保了动作节点即使本身没有显式记录 `bundleName`，也能继承出正确的应用上下文，从而支持后续广告过滤和跨应用跳转检测。

## 4. 核心数据结构设计

### 4.1 `UiNode`

`UiNode` 是系统内部统一的 UI 节点表示，定义于 [graph_types.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_types.py)。

其核心字段含义如下：

- `node_id`：扁平化后的内部节点编号。
- `parent_id`：父节点编号。
- `depth`：树深度。
- `child_index`：兄弟序号。
- `class_name`：控件类型，如 `List`、`Row`、`Text`、`Image`。
- `resource_id`：优先从 `resourceId/id/key/viewId/accessibilityId` 中选出的语义标识。
- `text`：节点文本内容。
- `description`：描述性文本，如 hint、accessibility description。
- `bounds`：节点矩形区域，格式为 `(x1, y1, x2, y2)`。
- `visible`、`enabled`、`clickable`、`scrollable` 等：标准化布尔交互属性。
- `bundle_name`：节点所属应用 bundle。
- `ability_name`：节点所属 ability。
- `page_path`：节点所属页面路径。
- `children_ids`：子节点编号列表。

### 4.2 `ActionCandidate`

`ActionCandidate` 表示从某个节点派生出的一个具体动作候选。

关键字段包括：

- `action_type`：动作类型。
- `node_id`：来源节点编号。
- `center`：动作中心点。
- `bounds`：动作作用范围。
- `signature`：内部稳定动作签名。
- `feature_vector`：固定维度动作特征。
- `metadata`：动作语义信息。

其中 `metadata` 中最关键的字段为：

- `action_key`：可读动作名，例如 `tap:search-box`。
- `template_key`：模板级动作名，用于粗粒度去重。
- `label`：动作标签名。
- `priority`：动作启发式优先级。
- `resource_id`、`text`、`class_name`：来源节点的语义属性。
- `bundle_name`、`ability_name`、`page_path`：来源节点继承到的上下文信息。

### 4.3 `GraphObservation`

`GraphObservation` 是最终输出给在线探索器与离线采集器的图状态对象。

其包含：

- `kept_nodes`：压缩后保留的节点集合。
- `node_features`：节点特征矩阵。
- `node_mask`：有效节点掩码。
- `edge_index`：图边索引。
- `edge_type_ids`：边类型编号。
- `edge_mask`：有效边掩码。
- `action_candidates`：动作候选集合。
- `action_features`：动作特征矩阵。
- `action_mask`：有效动作掩码。
- `state_vector`：全局状态向量。
- `fingerprint`：严格状态指纹。
- `coarse_fingerprint`：粗粒度状态指纹。
- `metadata`：状态摘要信息。

## 5. UI 树到图状态的转换方法

### 5.1 扁平化

系统首先使用 `flatten_hierarchy()` 对原始层级树进行迭代式深度优先遍历。相比直接递归，迭代实现更安全，也更适合处理大规模深层树结构。

每个原始节点在扁平化阶段会被转换为一个 `UiNode`，并保留下列信息：

- 结构位置
- 几何位置
- 交互属性
- 文本语义
- 应用上下文

### 5.2 节点保留策略

原始 UI 树中的节点数量可能很大，因此系统不会保留所有节点，而是通过 `_select_nodes()` 对节点进行压缩筛选。

优先保留的节点包括：

1. 可交互节点。
2. 带有语义文本的可见叶子节点。
3. 可交互节点的祖先骨架节点。
4. 显著性较高的节点。

节点显著性由 `node_salience()` 计算，主要考虑以下因素：

- 是否可见
- 是否可用
- 是否可点击/可勾选
- 是否可编辑
- 是否可长按
- 是否可滚动
- 是否具有文本或描述
- 是否具有语义 id
- 是否为叶子节点

### 5.3 重复模板裁剪

在资讯流、商品流等列表页面中，大量列表项结构相似。若不做约束，图状态会被重复模板占据。

为此，系统按“父节点 + 粗粒度模板签名”对节点进行分组，只保留每组中最多 `max_duplicate_templates` 个代表性节点。该策略可以在保留页面主体结构的同时，显著降低状态维度。

### 5.4 图边构建

系统构造三类边：

- `parent_child`：层级边。
- `sibling_next`：兄弟顺序边。
- `spatial`：空间近邻边。

其中：

- 层级边用于保留组件树结构。
- 顺序边用于保留同级组件的排列顺序。
- 空间边用于保留上下左右布局关系。

这三类边共同构成了兼顾结构、顺序与空间信息的图表示。

## 6. 节点特征设计

节点特征由四部分拼接而成。

### 6.1 Token 特征

系统对节点的文本类信息进行归一化并哈希编码，来源包括：

- 控件类型
- 资源 id
- 文本内容
- 描述内容
- bundle/page 标签
- 可点击、可滚动、可编辑等标志位

采用哈希桶的好处在于：

- 无需维护词表。
- 可直接输出固定维度向量。
- 可容忍词汇种类不断变化。

### 6.2 几何特征

包括：

- 左上右下坐标归一化
- 宽高归一化
- 中心点坐标归一化

几何特征有助于区分顶部搜索框、底部导航栏、中部列表卡片等不同布局位置的节点。

### 6.3 结构特征

包括：

- 深度归一化
- 子节点数归一化
- 兄弟序号归一化
- 是否叶子节点

### 6.4 布尔交互特征

包括节点的所有布尔状态位，例如：

- `visible`
- `enabled`
- `clickable`
- `scrollable`
- `editable`
- `checkable`
- `selected`
- `focused`

## 7. 动作候选生成机制

### 7.1 动作类型映射

在 `action_types_for_node()` 中，系统根据节点属性派生动作：

- 可点击、可勾选、可编辑节点 -> `tap`
- 可长按节点 -> `long_tap`
- 可滚动节点 -> 对应方向的 `scroll_*`
- 可编辑节点在开启输入时 -> `input_text`

默认情况下，离线采集器和推荐真机运行方式都不启用全局 `back` 动作，以降低跳出应用和产生无效数据的风险。

### 7.2 动作命名

每个动作都拥有一个稳定的 `action_key`，例如：

- `tap:search-box`
- `tap:search-box-search-button`
- `scroll_down:feed_list_<num>`

动作命名使用 `primary_label()` 生成，优先级如下：

1. `resource_id`
2. 归一化文本
3. 控件类型

### 7.3 动作约束与裁剪

候选动作生成后，还会经历以下处理：

1. 按 `template_key` 分组。
2. 每个模板最多保留 `max_actions_per_template` 个动作。
3. 按优先级和位置排序。
4. 若存在滚动动作，则保证至少保留一个滚动动作。
5. 按 `action_key` 去重。
6. 截断到 `max_actions` 个动作。

该过程可以防止少数重复列表项过度占用动作预算。

## 8. 状态指纹生成方法

### 8.1 模板签名

系统通过 `template_signature()` 为每个节点生成模板签名。模板签名包含：

- 控件类型
- 归一化 id
- 归一化文本或粗粒度 `has_text`
- 归一化描述或粗粒度 `has_desc`
- 基于边界框的布局桶
- 交互标志位模式

在此过程中，文本中的数字与 hex 串会被统一归一化，以降低动态文本的干扰。

### 8.2 严格指纹

严格指纹 `fingerprint` 由以下三部分构成：

- 排序后的节点模板签名集合
- 排序后的带类型边集合
- 排序后的动作键集合

之后对该结构化 payload 做稳定序列化，再进行 SHA1 哈希，得到最终指纹。

### 8.3 粗粒度指纹

粗粒度指纹 `coarse_fingerprint` 使用粗粒度节点模板与粗粒度动作模板构造，相比严格指纹更不容易受到局部文本抖动的影响。

粗粒度指纹主要用于“是否发生有效变化”的判定，而严格指纹更适合精确去重。

## 9. UI 有效变化判定方法

### 9.1 问题动机

如果直接使用 `fingerprint_before != fingerprint_after` 作为页面变化依据，会出现大量误判。例如：

- 焦点变化
- 按钮状态变化
- 时间戳刷新
- 计数文本变化
- 推荐流内容轻微替换

这些变化并不一定意味着页面结构和可交互空间真的发生了有意义的变化。

### 9.2 判定输入

`UiChangeDetector.assess()` 比较两个 `UiRuntimeState`，每个状态包含：

- 原始 hierarchy
- 图状态 observation
- 推断出的应用与页面上下文
- 当前动作集合
- 当前动作模板集合
- 当前节点模板集合

### 9.3 计算指标

变化判定阶段会计算：

- `raw_changed`：严格指纹是否变化。
- `app_changed`：主 bundle 是否变化。
- `page_changed`：页面路径是否变化。
- `left_target_app`：是否离开了目标应用。
- `action_jaccard`：动作集合的 Jaccard 相似度。
- `node_jaccard`：节点模板集合的 Jaccard 相似度。
- `new_action_count`：新增动作数量。
- `new_node_count`：新增节点模板数量。
- `coarse_changed`：粗粒度指纹是否变化。

### 9.4 判定逻辑

当前判定优先级如下：

1. 若离开目标应用，则直接标记 `left_target_app`。
2. 若主应用变化，则标记为 `app_changed`。
3. 若页面路径变化，则标记为 `page_changed`。
4. 若粗粒度指纹变化，且动作集合或节点模板集合也出现显著差异，则标记为 `structural_change`。
5. 若当前动作为滚动，且滚动暴露出新的内容模板，则标记为 `scroll_exposed_new_content`。
6. 若当前动作为点击，且点击后出现新动作或新节点模板，则标记为 `tap_changed_interaction_set`。
7. 否则，记为 `no_effective_change`。

该方法显著降低了无效变化对探索器和采集器的误导。

## 10. 广告与跨应用跳转控制机制

### 10.1 动作前过滤

在 `looks_like_ad_action()` 中，系统会将以下动作视为高风险动作：

- `action_key`、`resource_id`、`text`、`label` 中包含广告、推广、开屏、下载、安装、直播等关键词。
- 控件名称疑似系统视图，例如 `StatusBarBridgeView`。
- 节点继承到的 `bundle_name` 不属于目标应用且不属于系统允许名单。
- 可点击区域过小，疑似浮层关闭按钮或噪声控件。

### 10.2 动作后兜底检测

即使动作前过滤通过，系统仍会在动作执行后立即检测当前前台应用：

- 若前台应用已经不是目标应用，则当前 trace 或探索 episode 直接终止。
- 若 hierarchy 主 bundle 也显示不属于目标应用，则变化原因标记为 `left_target_app`。

这两层保护分别对应“预防误点”和“事后兜底”，共同提高了采集质量。

## 11. 在线探索器设计

### 11.1 运行流程

在线探索器每一步执行如下流程：

1. 抓取 hierarchy。
2. 编码为图状态。
3. 构造运行时状态。
4. 过滤无效候选动作。
5. 选择动作并执行。
6. 抓取下一状态。
7. 判定有效变化。
8. 计算奖励并更新线性 Q 参数。

### 11.2 动作筛选

在 `_candidate_indices()` 中，系统优先过滤：

- `back` 动作。
- 广告或系统动作。

若过滤后没有动作可用，才会退回到 `back`。若仍然只剩下 `back`，则可根据配置直接停止探索。

### 11.3 动作选择策略

当前在线策略并不是重型深度强化学习，而是一个轻量级近似探索器。其动作选择过程如下：

1. 对每个动作计算线性 Q 值。
2. 按 `epsilon` 概率做随机探索。
3. 非随机时优先考虑非滚动动作。
4. 优先选择当前状态中未尝试过的动作。
5. 最终按如下打分排序：

`score = q_value + unseen_bonus - repeat_penalty`

其中：

- `unseen_bonus = unseen_action_bonus / sqrt(count + 1)`
- `repeat_penalty = 0.6 * count`

### 11.4 奖励设计

奖励由以下因素组成：

- 新状态访问奖励
- 新状态动作对奖励
- 新转移奖励
- 有效变化奖励
- 仅原始变化但无效的惩罚
- 完全无变化惩罚
- 动作失败惩罚
- 死胡同惩罚
- 离开目标应用惩罚

这一奖励设计不是任务驱动型奖励，而是探索驱动型奖励，目标是尽快让系统学会“更有价值的页面变化”。

## 12. 离线 UI Trace 收集器设计

### 12.1 运行流程

离线采集器以 trace 为单位执行。每条 trace 的执行流程为：

1. 重置或重新激活目标应用。
2. 抓取初始状态。
3. 根据覆盖引导启发式策略选择一个动作。
4. 执行动作并等待 UI 稳定。
5. 检查前台应用是否仍为目标应用。
6. 抓取下一状态。
7. 判定变化是否有效。
8. 将该步写入 `steps.jsonl`。
9. 必要时保存截图与原始 UI JSON。
10. 根据终止条件结束当前 trace 或继续下一步。

### 12.2 覆盖引导式动作策略

离线采集器不做强化学习，而使用 `CoverageHeuristicPolicy`。

对每个候选动作，系统计算以下启发式分数：

- 全局新颖度项：`100 / (1 + global_action_count)`
- 当前状态内新颖度项：`30 / (1 + state_action_count)`
- 滚动激励项：`+20`
- 停滞后额外滚动激励：`+12 * stagnation_steps`
- 冷却窗口惩罚：`-80`
- 跨应用强惩罚：`-10000`
- 点击小幅鼓励：`+5`
- 非停滞状态下滚动轻微抑制：`-5`

该策略的直觉是：

- 尽量覆盖未尝试过的动作。
- 页面停滞时优先尝试滚动暴露新内容。
- 避免短时间内反复点击同一个动作。
- 尽量不触发跨应用动作。

### 12.3 Trace 终止条件

一条 trace 会在以下条件下终止：

- 无可用动作：`no_usable_actions`
- 离开目标应用：`left_target_app`
- 多次失败后判为动作失败：`action_failed`
- 连续无效变化过多：`stagnant`
- 达到最大步数：`max_steps`

值得注意的是，系统不会因为一次动作失败立即结束 trace，而是将失败累积为停滞信号，只有多次失败或长时间无效变化才终止当前采集。

## 13. 输出数据文件说明

### 13.1 输出目录结构

离线采集输出目录形如：

- `trace_output/trace_0000/steps.jsonl`
- `trace_output/trace_0000/ui/step_0003.json`
- `trace_output/trace_0000/screens/step_0003.png`

其中：

- `steps.jsonl`：主轨迹数据文件。
- `ui/`：可选保存的新状态原始 hierarchy。
- `screens/`：可选保存的新状态截图。

### 13.2 `TraceSummary` 字段说明

每条 trace 在内存中还会生成一个 `TraceSummary` 对象，其字段含义为：

- `trace_id`：trace 编号。
- `steps`：该 trace 实际采集步数。
- `unique_states`：trace 内观测到的不同严格指纹数量。
- `effective_changes`：被判定为有效变化的步数。
- `stop_reason`：trace 结束原因。
- `target_app`：当前采集配置中的目标 bundle。

### 13.3 `steps.jsonl` 字段逐项解释

每一行是一步交互记录，主要字段如下。

#### 基础索引字段

- `trace_id`：当前 trace 的编号。
- `step`：该 trace 内的步号，从 0 开始。
- `timestamp`：写入该条记录时的 Unix 时间戳。

#### 动作前上下文字段

- `app_before`：动作执行前推断出的主应用 bundle。
- `page_before`：动作执行前推断出的主页面路径。
- `fingerprint_before`：动作执行前的严格指纹。
- `coarse_fingerprint_before`：动作执行前的粗粒度指纹。

#### 动作描述字段

- `action_type`：动作类型，如 `tap`、`scroll_down`。
- `action_key`：动作名，如 `tap:search-box`。
- `action_metadata`：该动作的完整元数据。

`action_metadata` 当前包括：

- `action_key`
- `template_key`
- `label`
- `priority`
- `resource_id`
- `text`
- `bundle_name`
- `ability_name`
- `page_path`
- `class_name`
- `text_value`（仅输入动作时可出现）

#### 动作执行结果字段

- `success`：动作是否执行成功。
- `stop_reason`：写入该条记录时 trace 的终止原因。
- `screenshot_path`：截图保存路径，若未保存则为 `null`。
- `ui_path`：原始 UI JSON 保存路径，若未保存则为 `null`。

#### 动作后上下文字段

若动作后成功抓取到下一状态，则还会包含：

- `app_after`：动作后的主应用 bundle。
- `page_after`：动作后的主页面路径。
- `fingerprint_after`：动作后的严格指纹。
- `coarse_fingerprint_after`：动作后的粗粒度指纹。

#### 变化评估字段

- `raw_changed`：严格指纹是否变化。
- `effective_changed`：是否被判定为有效变化。
- `change_reason`：有效变化判定原因，如 `page_changed`、`structural_change`、`scroll_exposed_new_content`、`no_effective_change`、`left_target_app`。
- `left_target_app`：该步是否导致离开目标应用。
- `action_jaccard`：动作前后动作集合的 Jaccard 相似度。
- `node_jaccard`：动作前后节点模板集合的 Jaccard 相似度。
- `new_action_count`：新增动作数。
- `new_node_count`：新增节点模板数。

## 14. 在线探索输出字段说明

在线探索器每一步输出 `StepRecord`，其字段如下：

- `step`：全局步号。
- `action_type`：动作类型。
- `action_key`：动作名。
- `reward`：该步的奖励值。
- `changed`：该步是否发生有效变化。
- `success`：动作是否执行成功。
- `fingerprint`：动作前严格指纹。
- `next_fingerprint`：动作后严格指纹。
- `q_value`：动作选择前的 Q 值估计。
- `metadata`：辅助信息。

`metadata` 中当前主要包含：

- `action_signature`
- `node_count`
- `action_count`
- `current_app`
- `current_page`
- `raw_changed`
- `effective_changed`
- `change_reason`
- `left_target_app`
- `available_actions`

## 15. 真实 `data.json` 对当前实现的意义

真实 [data.json](D:/desktop/graduate/codex_test/docs/data.json) 验证了当前系统设计的几个关键假设：

1. HarmonyOS 节点属性确实以 `attributes` 嵌套结构出现。
2. `bundleName` 与 `pagePath` 的继承机制是必要的。
3. `id`、`key`、`accessibilityId` 是重要的语义补充标识。
4. 系统层 bundle 与目标应用 bundle 会同时出现，必须做主应用筛选。
5. `List`、`Scroll`、`Swiper`、`Refresh` 等滚动容器需要统一映射为滚动动作。

如果没有这份真实数据，系统虽然能在 mock 场景中工作，但很难保证真实设备上的解析与过滤逻辑正确。

## 16. 系统优势与局限性

### 16.1 优势

- 已适配真实 HarmonyOS hierarchy 结构。
- 使用固定维度图状态而非原始 JSON。
- 将“原始变化”与“有效变化”区分开来。
- 同时具备动作前广告过滤和动作后跨应用终止机制。
- 在线探索与离线采集共享底层表示，便于后续统一升级。
- 输出日志具有较强可解释性，适合后续标注与分析。

### 16.2 局限性

- 广告过滤仍然是启发式规则，并非完全可靠。
- `current_app()` 的准确性受具体设备与 driver 实现影响，部分设备可能仍需补适配。
- 截图能力受真实 `hmdriver2` 版本与设备环境约束。
- 有效变化判定阈值目前是经验参数，不同应用可能需要单独校准。
- 当前在线探索器仍属于轻量级近似策略，而非完整图神经网络强化学习方法。

## 17. 结论

本文实现了一套面向 HarmonyOS 单应用 UI 探索与离线 trace 采集的工程化系统。该系统的核心思想是：不直接使用原始大规模 UI 树，而是先将其压缩为稳定图状态，再在图状态基础上执行动作生成、变化判定与应用约束控制。基于这一统一抽象，系统既支持在线探索原型，也支持离线 trace 数据采集，为后续构建更强的图神经网络探索器或 UI-流量联合标注系统提供了坚实的数据与状态表示基础。
