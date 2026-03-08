# HarmonyOS UI Graph Exploration And Trace Collection Technical Report

## 1. Project Goal

This project targets two closely related tasks on HarmonyOS using `hmdriver2`:

1. Online single-app UI exploration.
2. Offline UI trace collection for later labeling and analysis.

The common assumption behind both tasks is that raw `dump_hierarchy()` JSON is too large, too unstable, and too noisy to be used directly. The project therefore introduces a shared graph-state abstraction and builds both an online explorer and an offline collector on top of it.

The current implementation focuses on the following practical constraints:

- It must run without pre-collected offline trajectories.
- It must work with real HarmonyOS UI trees where most attributes are nested inside `attributes`.
- It must avoid collecting low-value transitions caused only by dynamic text, focus changes, or other UI noise.
- It must stop or recover when an action leaves the target application, for example after tapping ads or cross-app promotions.

## 2. System Overview

The codebase is organized around five shared layers.

### 2.1 Adapter Layer

File: [adapters.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/adapters.py)

Responsibilities:

- Talk to `hmdriver2` or a mock environment.
- Capture current UI hierarchy.
- Execute actions such as tap, long tap, scroll, back, and optional text input.
- Query the current foreground app.
- Optionally reactivate the target app.
- Optionally save screenshots.

There are two concrete adapters:

- `HmDriver2Adapter`: real-device adapter.
- `MockUiAdapter`: deterministic local test adapter.

### 2.2 UI Parsing And Graph Encoding Layer

Files:

- [graph_utils.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_utils.py)
- [graph_encoder.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_encoder.py)
- [graph_types.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_types.py)

Responsibilities:

- Parse HarmonyOS hierarchy JSON.
- Flatten the tree into nodes.
- Inherit app/page context from ancestors.
- Build a compressed graph representation.
- Generate candidate actions.
- Compute stable state fingerprints.

### 2.3 Runtime Context Layer

File: [runtime_context.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/runtime_context.py)

Responsibilities:

- Infer the main app/page context from the hierarchy.
- Convert a hierarchy plus graph observation into a runtime state.
- Judge whether a UI transition is effective or only noisy.
- Detect suspicious ad/system actions before execution.

### 2.4 Online Exploration Layer

File: [explorer.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/explorer.py)

Responsibilities:

- Use the shared graph state as RL-like input.
- Filter risky or irrelevant actions.
- Select actions using a lightweight online policy.
- Reward effective exploration and penalize useless transitions.

### 2.5 Offline Trace Collection Layer

File: [trace_collector.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/trace_collector.py)

Responsibilities:

- Repeatedly launch or reset the target app.
- Use a coverage-guided heuristic policy to select actions.
- Write each interaction step to JSONL.
- Optionally save raw UI JSON and screenshots.
- End the current trace when the app is left, the trace becomes stagnant, or usable actions disappear.

## 3. Real HarmonyOS Hierarchy Handling

A key engineering detail is that real HarmonyOS hierarchies are not flat dictionaries. In the provided real example [data.json](D:/desktop/graduate/codex_test/docs/data.json), most fields appear under `attributes`, while the top-level structure consists of nested `children`.

The parser therefore does not assume direct fields like `node["clickable"]` or `node["bounds"]`. Instead, `graph_utils.py` uses these rules:

- `get_value(raw_node, key)` first checks the raw node itself.
- If not found, it checks nested containers such as `attributes`, `attrs`, `attr`, `properties`, and `props`.
- `pick_children()` reads child lists from `children`, `childNodes`, `nodes`, `items`, or `child`.
- `flatten_hierarchy()` propagates `bundleName`, `abilityName`, and `pagePath` from parent to child if the child does not explicitly contain them.

This inheritance is critical because many clickable descendants in real HarmonyOS trees do not directly store the app/page metadata. Without inheritance, action-level bundle filtering would be unreliable.

## 4. Core Data Structures

### 4.1 `UiNode`

Defined in [graph_types.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_types.py).

A `UiNode` is the normalized internal representation of a UI element.

Main fields:

- `node_id`: internal sequential node id after flattening.
- `parent_id`: parent node id.
- `depth`: depth in the tree.
- `child_index`: sibling order under parent.
- `class_name`: HarmonyOS component type, for example `List`, `Row`, `Text`, `Image`.
- `resource_id`: best available semantic id from `resourceId`, `id`, `key`, `viewId`, or `accessibilityId`.
- `text`: visible semantic text if present.
- `description`: descriptive content such as accessibility description or hint.
- `bounds`: normalized rectangle `(x1, y1, x2, y2)`.
- `visible`, `enabled`, `clickable`, `long_clickable`, `scrollable`, `editable`, `checkable`, `checked`, `selected`, `focused`: normalized interaction flags.
- `bundle_name`, `ability_name`, `page_path`: runtime app context inherited from ancestors if necessary.
- `children_ids`: ids of kept direct children after flattening.

### 4.2 `ActionCandidate`

Also defined in [graph_types.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_types.py).

An `ActionCandidate` represents one executable action attached to a node or a global action.

Main fields:

- `action_type`: one of `tap`, `long_tap`, `scroll_up`, `scroll_down`, `scroll_left`, `scroll_right`, `input_text`, `back`.
- `node_id`: source node id, or `None` for global actions such as `back`.
- `center`: action anchor point.
- `bounds`: source node bounds.
- `signature`: stable internal action signature.
- `feature_vector`: fixed-dimensional action feature vector.
- `metadata`: human-readable and filtering-oriented fields.

Important `metadata` keys:

- `action_key`: concise action identifier such as `tap:search-box`.
- `template_key`: coarse action template based on action type and coarse node template.
- `label`: best human-readable label used in action naming.
- `priority`: heuristic base score.
- `resource_id`, `text`, `class_name`: original node semantics.
- `bundle_name`, `ability_name`, `page_path`: inherited app/page context.
- `text_value`: optional input text when `input_text` is enabled.

### 4.3 `GraphObservation`

Defined in [graph_types.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_types.py).

This is the fixed-size encoded state sent to the online explorer or used by the offline collector.

It contains:

- `kept_nodes`: tuple of selected nodes after compression.
- `node_features`: padded node feature matrix.
- `node_mask`: mask of valid node slots.
- `edge_index`: padded edge index matrix.
- `edge_type_ids`: edge type ids.
- `edge_mask`: valid edge mask.
- `action_candidates`: tuple of candidate actions.
- `action_features`: padded action feature matrix.
- `action_mask`: valid action mask.
- `state_vector`: global fixed-dimensional summary vector.
- `fingerprint`: strict state fingerprint.
- `coarse_fingerprint`: coarser state fingerprint for stable change detection.
- `metadata`: summary metadata for logging and diagnostics.

## 5. How UI Trees Become Graph States

### 5.1 Flattening

The first step is tree flattening in `flatten_hierarchy()`.

Algorithm:

1. Locate the effective root using `locate_root()`.
2. Traverse iteratively using a stack instead of recursion.
3. Normalize every raw node into a `UiNode`.
4. Propagate app/page context from parent to child.
5. Record parent-child relations and sibling order.

This produces a full internal tree representation, but the later graph state only keeps the most useful nodes.

### 5.2 Node Retention Strategy

The encoder does not keep every node. It keeps a compressed subset in `_select_nodes()`.

A node is prioritized if:

- It is directly actionable.
- It is a textual visible leaf that may carry semantics.
- It is an ancestor of an actionable node.
- It has high salience.

The salience score is computed in `node_salience()` and rewards:

- visibility
- enabled state
- clickability or checkability
- editability
- long-clickability
- scrollability
- presence of text or description
- presence of a resource id
- leaf status

This compression is necessary because real `dump_hierarchy()` output can contain thousands or even tens of thousands of lines, while online reasoning must remain bounded.

### 5.3 Duplicate Template Control

Large list pages often contain many structurally identical items. Keeping all of them would make the state unstable and waste action budget.

To control this, `_select_nodes()` groups nodes by:

- parent id
- coarse template signature

Only a bounded number of duplicates per template are retained, controlled by `max_duplicate_templates`.

This preserves representative list structure without letting repeated cards dominate the state.

### 5.4 Edge Construction

The graph contains three edge types:

- `parent_child`
- `sibling_next`
- `spatial`

Construction logic:

- `parent_child`: connects a retained node to the nearest retained ancestor.
- `sibling_next`: preserves order among retained siblings.
- `spatial`: links nearby high-salience nodes in up/down/left/right directions.

These three relations preserve hierarchy, ordering, and layout locality at the same time.

## 6. Node Features

Node features are constructed in `_node_feature()`.

Each node feature vector is a concatenation of four parts.

### 6.1 Token Features

Text-like attributes are normalized and hashed into a fixed-dimensional bag-of-features.

Source tokens include:

- class name
- resource id tokens
- text tokens
- description tokens
- bundle/page tags
- binary interaction flags such as clickable, scrollable, editable, leaf

Hashing is implemented by `hashed_tokens()` and uses SHA1-based signed bucket accumulation.

This design avoids needing a growing vocabulary while keeping the feature dimension fixed.

### 6.2 Geometry Features

The geometry part includes:

- normalized left, top, right, bottom
- normalized width, height
- normalized center x, center y

These features let the system distinguish toolbar buttons, bottom navigation tabs, main feed items, and other position-dependent controls.

### 6.3 Structure Features

The structure part includes:

- normalized depth
- normalized child count
- normalized child index
- whether it is a leaf

### 6.4 Interaction Flag Features

This includes all normalized booleans:

- visible
- enabled
- clickable
- long_clickable
- scrollable
- editable
- checkable
- checked
- selected
- focused

## 7. How Candidate Actions Are Generated

Candidate action generation happens in `_build_actions()` and `_make_action()`.

### 7.1 Action Types

For each node, action types are derived using `action_types_for_node()`:

- clickable, checkable, or editable node -> `tap`
- long-clickable node -> `long_tap`
- scrollable node -> directional scroll actions
- editable node and enabled config -> `input_text`

By default, global `back` is disabled in the collector and in current recommended usage because it often causes low-value transitions or app exit.

### 7.2 Action Naming

Each action gets a stable readable key:

- `tap:search-box`
- `tap:search-box-search-button`
- `scroll_down:feed_list_<num>`

The label is computed using `primary_label()` with preference order:

1. resource id
2. normalized text
3. class name

### 7.3 Action Pruning

Raw actions are pruned in several steps:

1. Group by `template_key`.
2. Keep at most `max_actions_per_template` actions from the same template group.
3. Sort globally by heuristic priority and position.
4. Ensure at least one scroll action is preserved if any scroll action exists.
5. Deduplicate by `action_key`.
6. Truncate to `max_actions`.

This is important because a page may have dozens of clickable elements, but only a limited action set can be considered each step.

## 8. How State Fingerprints Are Generated

Fingerprint generation is implemented in `_fingerprint()` and relies on `template_signature()`.

### 8.1 Template Signature

A node template signature consists of:

- normalized class name
- normalized resource id
- normalized text or `has_text` in coarse mode
- normalized description or `has_desc` in coarse mode
- coarse layout bucket derived from bounds
- interaction flag pattern

This design intentionally weakens direct dependence on raw text. Numbers and hex-like substrings are normalized first, so timestamps, counters, and ids do not create a new state every time they change.

### 8.2 Strict Fingerprint

`fingerprint` is built from:

- sorted retained node signatures
- sorted typed edges between retained node signatures
- sorted action keys

The payload is serialized deterministically and hashed with SHA1.

This fingerprint is useful for precise deduplication.

### 8.3 Coarse Fingerprint

`coarse_fingerprint` uses coarse node templates and coarse action templates instead of exact action keys.

This is more robust to small textual or local widget fluctuations and is central to effective-change detection.

## 9. How The Project Decides Whether UI Changed

A major improvement in the current code is that it does not equate "raw state difference" with "meaningful UI change".

This logic is implemented in `UiChangeDetector.assess()`.

### 9.1 Inputs To Change Detection

The detector compares two `UiRuntimeState` objects, each of which contains:

- original hierarchy
- encoded graph observation
- inferred app/page context
- sorted non-back action keys
- sorted non-back action templates
- sorted node templates

### 9.2 Quantities Compared

The detector computes:

- `raw_changed`: whether strict fingerprints differ
- `app_changed`: whether main bundle changed
- `page_changed`: whether page path changed
- `left_target_app`: whether current app is not the configured target app
- `action_jaccard`: Jaccard similarity of action-key sets
- `node_jaccard`: Jaccard similarity of node-template sets
- `new_action_count`: number of newly exposed actions
- `new_node_count`: number of newly exposed node templates
- `coarse_changed`: whether coarse fingerprints differ

### 9.3 Decision Rules

The decision priority is:

1. If the target app was left, mark `left_target_app` and treat it as not an effective in-app change.
2. If the main bundle changed, count it as an app-level effective change.
3. If the page path changed, count it as an effective change.
4. If the coarse fingerprint changed and there is sufficient structural evidence, count it as `structural_change`.
5. If the action was a scroll and it exposed new content or lowered node-set similarity enough, count it as `scroll_exposed_new_content`.
6. If the action was a tap and it exposed new actions or new node templates, count it as `tap_changed_interaction_set`.
7. Otherwise, treat it as `no_effective_change`.

This prevents the collector from overcounting changes caused only by focus toggles, dynamic text values, or similar noise.

## 10. How The Project Avoids Ads And Cross-App Jumps

Ad and system-action filtering is implemented in `looks_like_ad_action()`.

The logic flags an action as suspicious if any of the following is true:

- Its action key or semantic metadata contains ad-related keywords such as `广告`, `推广`, `开屏`, `下载`, `安装`, `直播`, or English ad terms.
- Its label or id resembles known system-view tokens such as `StatusBarBridgeView`.
- Its inherited `bundle_name` is not the target app and is not in the system allowlist.
- Its clickable area is extremely small, suggesting a close icon, overlay element, or noisy system control.

This is a pre-execution filter. There is also a post-execution guard:

- After action execution, the adapter checks the current foreground app.
- If the current app is not the target app, the current trace or exploration episode is terminated.

This two-stage design is necessary because ad detection from UI semantics alone is imperfect.

## 11. Online Explorer Design

The online explorer is intended as a light demonstration of graph-driven exploration, not a fully trained deep RL system.

### 11.1 State Capture

Each step captures a `UiRuntimeState` using:

1. `adapter.capture_hierarchy()`
2. `encoder.encode()`
3. `build_runtime_state()`

### 11.2 Candidate Filtering

Before selection, `_candidate_indices()` removes:

- `back` actions by default
- ad-like or system-like actions if `block_ad_actions=True`

If nothing remains, it falls back to `back` only if such actions exist.

### 11.3 Action Selection

Selection logic in `_select_action()` is:

1. Compute linear Q-values for all remaining actions.
2. With probability `epsilon`, choose randomly among candidate actions.
3. Otherwise, prefer non-scroll actions first.
4. Prefer actions never tried in the current fingerprint.
5. Score each action as:

`score = q_value + unseen_bonus - repeat_penalty`

where:

- `unseen_bonus = unseen_action_bonus / sqrt(count + 1)`
- `repeat_penalty = 0.6 * count`

This gives a practical exploration bias without needing an offline dataset.

### 11.4 Reward Design

Reward is computed in `_reward()` using:

- intrinsic reward for low-visit next states
- intrinsic reward for low-visit state-action pairs
- bonus for unseen transitions
- bonus for effective change
- mild penalty for raw-but-ineffective change
- penalty for no change
- penalty for failed action
- penalty for dead-end states
- penalty for leaving the target app

This reward is intentionally designed around useful interaction progress rather than external task completion.

## 12. Offline Trace Collector Design

The offline collector is the main data-generation component.

### 12.1 Collector Workflow

For each trace:

1. Reset or relaunch the target app.
2. Capture the initial state.
3. Repeatedly select and execute actions.
4. Check foreground app immediately after action.
5. Capture the next state.
6. Assess whether the transition is effective.
7. Save the step record.
8. Stop if the trace becomes invalid or stagnant.

### 12.2 Heuristic Policy

The collector does not use RL. It uses `CoverageHeuristicPolicy`.

For each candidate action, the score includes:

- novelty across all traces: `100 / (1 + global_action_count)`
- novelty within current fingerprint: `30 / (1 + state_action_count)`
- scroll encouragement: `+20`
- extra scroll encouragement after stagnation: `+12 * stagnation_steps`
- cooldown penalty if the same action was recently chosen: `-80`
- strong penalty for actions bound to another app: `-10000`
- small tap bonus: `+5`
- small initial scroll suppression when no stagnation exists: `-5`

This policy is simple but operationally effective for collecting diverse traces quickly.

### 12.3 Trace Termination Conditions

A trace may terminate for these reasons:

- `no_usable_actions`
- `left_target_app`
- `action_failed`
- `stagnant`
- `max_steps`

Termination is conservative. A single failed action does not immediately terminate the trace; instead the collector accumulates stagnation and only stops after repeated failure or ineffective transitions.

## 13. Output Data Format

The offline collector writes one JSON object per line into `steps.jsonl`.

Path pattern:

- `trace_output/trace_0000/steps.jsonl`
- optional `trace_output/trace_0000/ui/step_0003.json`
- optional `trace_output/trace_0000/screens/step_0003.png`

### 13.1 Trace Summary Fields

Each completed trace also has an in-memory `TraceSummary` with these fields:

- `trace_id`: sequential trace index.
- `steps`: number of lines written into `steps.jsonl`.
- `unique_states`: number of distinct strict fingerprints observed in the trace.
- `effective_changes`: number of steps whose transition was judged meaningful.
- `stop_reason`: why the trace stopped.
- `target_app`: configured target bundle name.

### 13.2 `steps.jsonl` Fields

Each JSONL line currently includes the following fields.

#### Basic Trace Position

- `trace_id`: integer id of the current trace.
- `step`: zero-based step index within the trace.
- `timestamp`: Unix timestamp when the line was written.

#### Pre-Action Context

- `app_before`: inferred main bundle name before the action.
- `page_before`: inferred page path before the action.
- `fingerprint_before`: strict pre-action fingerprint.
- `coarse_fingerprint_before`: coarse pre-action fingerprint.

#### Action Description

- `action_type`: low-level action type such as `tap` or `scroll_down`.
- `action_key`: human-readable action identifier.
- `action_metadata`: full metadata copied from the selected `ActionCandidate`.

`action_metadata` currently contains:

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
- optional `text_value`

#### Execution Result

- `success`: whether the adapter reported successful action execution.
- `stop_reason`: collector stop reason at the time this line was written.
- `screenshot_path`: saved screenshot path for this step, or `null`.
- `ui_path`: saved raw UI JSON path for this step, or `null`.

#### Post-Action Context

These fields are present when a next state was captured:

- `app_after`: inferred main bundle after the action.
- `page_after`: inferred page path after the action.
- `fingerprint_after`: strict post-action fingerprint.
- `coarse_fingerprint_after`: coarse post-action fingerprint.

#### Change-Assessment Fields

- `raw_changed`: whether strict fingerprints differ.
- `effective_changed`: whether the change detector judged the transition meaningful.
- `change_reason`: textual reason such as `page_changed`, `structural_change`, `scroll_exposed_new_content`, `no_effective_change`, or `left_target_app`.
- `left_target_app`: whether the step caused the foreground app to leave the target app.
- `action_jaccard`: similarity between pre/post non-back action sets.
- `node_jaccard`: similarity between pre/post node-template sets.
- `new_action_count`: number of newly exposed action keys.
- `new_node_count`: number of newly exposed node templates.

## 14. Online Explorer Output Meaning

The online explorer prints one `StepRecord` per step.

Fields:

- `step`: global step id.
- `action_type`: low-level action type.
- `action_key`: human-readable action identifier.
- `reward`: scalar reward used for online learning.
- `changed`: whether the transition was judged an effective UI change.
- `success`: whether action execution succeeded.
- `fingerprint`: pre-action strict fingerprint.
- `next_fingerprint`: post-action strict fingerprint.
- `q_value`: pre-update Q estimate of the selected action.
- `metadata`: auxiliary information.

The `metadata` dictionary currently includes:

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

At the end, `summary()` returns:

- `steps`
- `unique_states`
- `changed_steps`
- `successful_actions`
- `last_epsilon`
- `stop_reason`
- `target_app`

## 15. Why The Real `data.json` Matters

The provided [data.json](D:/desktop/graduate/codex_test/docs/data.json) validates several important implementation choices:

- HarmonyOS nodes indeed store real metadata under `attributes`.
- `bundleName` and `pagePath` appear only on upper-level nodes and must be inherited downward.
- Many clickable items do not carry useful text, so `id`, `key`, and `accessibilityId` are essential fallback identifiers.
- System bundle noise such as `com.ohos.sceneboard` can coexist with the target app bundle and must be filtered when determining the main app.
- Scroll containers such as `List`, `Scroll`, `Swiper`, and `Refresh` coexist and need normalization into scroll actions.

Without these real-data-driven adjustments, the system would either generate too few usable actions or misclassify system UI as part of the target app.

## 16. Current Strengths And Known Limits

### 16.1 Strengths

- Works with real HarmonyOS hierarchy structure.
- Uses a fixed-size graph state rather than raw JSON.
- Separates strict change from meaningful change.
- Adds both pre-action and post-action protection against leaving the target app.
- Supports online exploration and offline trace collection with shared infrastructure.
- Produces interpretable output logs suitable for later labeling.

### 16.2 Current Limits

- Ad filtering is heuristic, not guaranteed.
- `current_app()` depends on available driver methods or hierarchy context; some devices may require adapter-specific patching.
- Screenshot support depends on the concrete `hmdriver2` environment.
- Effective-change thresholds are heuristic and may need per-app calibration.
- The online explorer uses a lightweight linear policy, not a full graph neural network RL model.

## 17. Recommended Reading Order For New Developers

A new developer can understand the whole project quickly in this order:

1. Read [trace_collector.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/trace_collector.py) to understand the practical collection loop.
2. Read [runtime_context.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/runtime_context.py) to understand app context, change detection, and ad filtering.
3. Read [graph_encoder.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_encoder.py) to understand graph-state generation and fingerprints.
4. Read [graph_utils.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/graph_utils.py) to understand HarmonyOS hierarchy parsing.
5. Read [explorer.py](D:/desktop/graduate/codex_test/src/harmony_rl_graph/explorer.py) to understand the online exploration variant.

## 18. Practical Conclusion

This project is not just a UI automation script. It is a small exploration-and-collection framework built around one central idea:

- Convert unstable, oversized HarmonyOS UI trees into stable graph states.
- Use those graph states to decide which actions are safe and useful.
- Record only transitions that are structurally meaningful.
- Stop collection when the exploration leaves the target app.

That design is what allows the same codebase to support both online exploration experiments and offline dataset construction.
