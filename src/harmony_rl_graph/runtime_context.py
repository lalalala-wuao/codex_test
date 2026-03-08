from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from .graph_types import ActionCandidate, GraphObservation
from .graph_utils import choose_primary_value, normalize_identifier, template_signature, walk_raw_nodes


@dataclass(slots=True)
class HierarchyContext:
    bundle_name: str = ""
    ability_name: str = ""
    page_path: str = ""
    bundle_candidates: tuple[str, ...] = ()
    ability_candidates: tuple[str, ...] = ()
    page_candidates: tuple[str, ...] = ()


@dataclass(slots=True)
class UiRuntimeState:
    hierarchy: dict[str, Any] | list[Any]
    observation: GraphObservation
    context: HierarchyContext
    action_keys: tuple[str, ...]
    action_templates: tuple[str, ...]
    node_templates: tuple[str, ...]


@dataclass(slots=True)
class UiChangeAssessment:
    raw_changed: bool
    effective_changed: bool
    app_changed: bool
    page_changed: bool
    left_target_app: bool
    action_jaccard: float
    node_jaccard: float
    new_action_count: int
    new_node_count: int
    reason: str


SYSTEM_BUNDLES = {"com.ohos.sceneboard"}
AD_KEYWORDS = (
    "ad",
    "ads",
    "advert",
    "广告",
    "推广",
    "开屏",
    "跳过",
    "下载",
    "安装",
    "红包",
    "福利",
    "赚钱",
    "直播",
)
SYSTEM_VIEW_KEYWORDS = (
    "statusbarbridgeview",
    "navigationbar",
    "systemui",
)


def extract_hierarchy_context(hierarchy: dict[str, Any] | list[Any]) -> HierarchyContext:
    bundle_counter: Counter[str] = Counter()
    ability_counter: Counter[str] = Counter()
    page_counter: Counter[str] = Counter()
    for raw_node in walk_raw_nodes(hierarchy):
        for key, counter in (("bundleName", bundle_counter), ("abilityName", ability_counter), ("pagePath", page_counter)):
            value = None
            if key in raw_node:
                value = raw_node.get(key)
            attrs = raw_node.get("attributes") if isinstance(raw_node, dict) else None
            if not value and isinstance(attrs, dict):
                value = attrs.get(key)
            if isinstance(value, str) and value.strip():
                counter[value.strip()] += 1
    return HierarchyContext(
        bundle_name=choose_primary_value(bundle_counter),
        ability_name=choose_primary_value(ability_counter),
        page_path=choose_primary_value(page_counter),
        bundle_candidates=tuple(sorted(bundle_counter)),
        ability_candidates=tuple(sorted(ability_counter)),
        page_candidates=tuple(sorted(page_counter)),
    )


def build_runtime_state(hierarchy: dict[str, Any] | list[Any], observation: GraphObservation) -> UiRuntimeState:
    context = extract_hierarchy_context(hierarchy)
    action_keys = tuple(
        sorted(
            action.metadata.get("action_key", action.signature)
            for action in observation.action_candidates
            if action.action_type != "back"
        )
    )
    action_templates = tuple(
        sorted(
            action.metadata.get("template_key", action.signature)
            for action in observation.action_candidates
            if action.action_type != "back"
        )
    )
    node_templates = tuple(sorted(template_signature(node, coarse=True) for node in observation.kept_nodes))
    return UiRuntimeState(
        hierarchy=hierarchy,
        observation=observation,
        context=context,
        action_keys=action_keys,
        action_templates=action_templates,
        node_templates=node_templates,
    )


def jaccard(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / max(1, len(left_set | right_set))


class UiChangeDetector:
    def assess(
        self,
        previous: UiRuntimeState,
        current: UiRuntimeState,
        action: ActionCandidate,
        target_app: str | None = None,
    ) -> UiChangeAssessment:
        raw_changed = previous.observation.fingerprint != current.observation.fingerprint
        app_changed = bool(previous.context.bundle_name and current.context.bundle_name and previous.context.bundle_name != current.context.bundle_name)
        page_changed = bool(previous.context.page_path and current.context.page_path and previous.context.page_path != current.context.page_path)
        left_target_app = bool(target_app and current.context.bundle_name and current.context.bundle_name != target_app)
        action_jaccard = jaccard(previous.action_keys, current.action_keys)
        node_jaccard = jaccard(previous.node_templates, current.node_templates)
        new_action_count = len(set(current.action_keys) - set(previous.action_keys))
        new_node_count = len(set(current.node_templates) - set(previous.node_templates))
        coarse_changed = previous.observation.coarse_fingerprint != current.observation.coarse_fingerprint

        if left_target_app:
            return UiChangeAssessment(raw_changed, False, app_changed, page_changed, True, action_jaccard, node_jaccard, new_action_count, new_node_count, "left_target_app")
        if app_changed:
            return UiChangeAssessment(raw_changed, True, True, page_changed, False, action_jaccard, node_jaccard, new_action_count, new_node_count, "app_changed")
        if page_changed:
            return UiChangeAssessment(raw_changed, True, app_changed, True, False, action_jaccard, node_jaccard, new_action_count, new_node_count, "page_changed")
        if coarse_changed and (new_action_count > 0 or new_node_count > 0 or action_jaccard < 0.92 or node_jaccard < 0.95):
            return UiChangeAssessment(raw_changed, True, app_changed, page_changed, False, action_jaccard, node_jaccard, new_action_count, new_node_count, "structural_change")
        if action.action_type.startswith("scroll_") and (new_action_count > 0 or new_node_count > 0 or node_jaccard < 0.85):
            return UiChangeAssessment(raw_changed, True, app_changed, page_changed, False, action_jaccard, node_jaccard, new_action_count, new_node_count, "scroll_exposed_new_content")
        if action.action_type == "tap" and (new_action_count > 0 or new_node_count > 0):
            return UiChangeAssessment(raw_changed, True, app_changed, page_changed, False, action_jaccard, node_jaccard, new_action_count, new_node_count, "tap_changed_interaction_set")
        return UiChangeAssessment(raw_changed, False, app_changed, page_changed, False, action_jaccard, node_jaccard, new_action_count, new_node_count, "no_effective_change")


def looks_like_ad_action(action: ActionCandidate, target_app: str | None) -> bool:
    metadata = action.metadata
    text_parts = [
        str(metadata.get("action_key", "")),
        str(metadata.get("resource_id", "")),
        str(metadata.get("text", "")),
        str(metadata.get("label", "")),
        str(metadata.get("class_name", "")),
    ]
    merged = normalize_identifier(" ".join(text_parts))
    if any(keyword in merged for keyword in AD_KEYWORDS):
        return True
    if any(keyword in merged for keyword in SYSTEM_VIEW_KEYWORDS):
        return True
    node_bundle = str(metadata.get("bundle_name", "") or "")
    if target_app and node_bundle and node_bundle not in {target_app, *SYSTEM_BUNDLES}:
        return True
    x1, y1, x2, y2 = action.bounds
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    if width <= 12 or height <= 12:
        return True
    return False
