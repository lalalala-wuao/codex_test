from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha1
import math
import re
from typing import Any, Iterable

import numpy as np

from .graph_types import UiNode

_NUMBER_RE = re.compile(r"\d+")
_HEX_RE = re.compile(r"\b[0-9a-f]{6,}\b", flags=re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zA-Z_]+|<num>|<hex>")
_BOUNDS_RE = re.compile(
    r"\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]?\s*"
    r"\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]?"
)
_NESTED_CONTAINERS = ("attributes", "attrs", "attr", "properties", "props")
_SYSTEM_BUNDLE_PREFIXES = ("com.ohos.", "ohos.")


def locate_root(hierarchy: dict[str, Any] | list[Any]) -> dict[str, Any]:
    if isinstance(hierarchy, list):
        if not hierarchy:
            return {}
        return hierarchy[0] if isinstance(hierarchy[0], dict) else {}
    if not isinstance(hierarchy, dict):
        return {}
    for key in ("root", "hierarchy", "result", "data"):
        value = hierarchy.get(key)
        if isinstance(value, dict):
            return value
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return value[0]
    return hierarchy


def nested_dicts(raw_node: dict[str, Any]) -> list[dict[str, Any]]:
    nested: list[dict[str, Any]] = []
    for key in _NESTED_CONTAINERS:
        value = raw_node.get(key)
        if isinstance(value, dict):
            nested.append(value)
    return nested


def get_value(raw_node: dict[str, Any], key: str) -> Any:
    if key in raw_node:
        return raw_node[key]
    for nested in nested_dicts(raw_node):
        if key in nested:
            return nested[key]
    return None


def pick_children(raw_node: dict[str, Any]) -> list[Any]:
    for key in ("children", "childNodes", "nodes", "items", "child"):
        value = get_value(raw_node, key)
        if isinstance(value, list):
            return value
    return []


def walk_raw_nodes(hierarchy: dict[str, Any] | list[Any]) -> Iterable[dict[str, Any]]:
    root = locate_root(hierarchy)
    stack: list[dict[str, Any]] = [root]
    while stack:
        raw_node = stack.pop()
        if not isinstance(raw_node, dict):
            continue
        yield raw_node
        for child in reversed(pick_children(raw_node)):
            if isinstance(child, dict):
                stack.append(child)


def pick_string(raw_node: dict[str, Any], keys: tuple[str, ...], default: str = "") -> str:
    for key in keys:
        value = get_value(raw_node, key)
        if value is None:
            continue
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (int, float)):
            return str(value)
    return default


def pick_bool(raw_node: dict[str, Any], keys: tuple[str, ...], default: bool) -> bool:
    for key in keys:
        value = get_value(raw_node, key)
        if value is None:
            continue
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes"}:
                return True
            if lowered in {"false", "0", "no"}:
                return False
    return default


def normalize_box(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def parse_bounds(raw_node: dict[str, Any]) -> tuple[float, float, float, float]:
    for candidate in (
        get_value(raw_node, "bounds"),
        get_value(raw_node, "rect"),
        get_value(raw_node, "frame"),
        get_value(raw_node, "boundsInScreen"),
    ):
        if candidate is None:
            continue
        if isinstance(candidate, str):
            match = _BOUNDS_RE.search(candidate)
            if match:
                values = [float(match.group(i)) for i in range(1, 5)]
                return normalize_box(*values)
        if isinstance(candidate, dict):
            if {"left", "top", "right", "bottom"} <= candidate.keys():
                return normalize_box(
                    float(candidate["left"]),
                    float(candidate["top"]),
                    float(candidate["right"]),
                    float(candidate["bottom"]),
                )
            if {"x", "y", "width", "height"} <= candidate.keys():
                x = float(candidate["x"])
                y = float(candidate["y"])
                w = float(candidate["width"])
                h = float(candidate["height"])
                return normalize_box(x, y, x + w, y + h)
        if isinstance(candidate, (list, tuple)) and len(candidate) == 4:
            return normalize_box(*(float(v) for v in candidate))
    return (0.0, 0.0, 0.0, 0.0)


def flatten_hierarchy(hierarchy: dict[str, Any] | list[Any]) -> list[UiNode]:
    root = locate_root(hierarchy)
    stack: list[tuple[dict[str, Any], int | None, int, int, str, str, str]] = [
        (root, None, 0, 0, "", "", "")
    ]
    nodes: list[UiNode] = []
    child_map: dict[int | None, list[int]] = defaultdict(list)
    while stack:
        raw_node, parent_id, depth, child_index, inherited_bundle, inherited_ability, inherited_page = stack.pop()
        node_id = len(nodes)
        bundle_name = pick_string(raw_node, ("bundleName", "bundle_name", "packageName"), inherited_bundle)
        ability_name = pick_string(raw_node, ("abilityName", "ability_name"), inherited_ability)
        page_path = pick_string(raw_node, ("pagePath", "page_path", "routeName"), inherited_page)
        nodes.append(
            UiNode(
                node_id=node_id,
                parent_id=parent_id,
                depth=depth,
                child_index=child_index,
                class_name=pick_string(raw_node, ("type", "class", "className", "tag", "componentType", "name", "accessibilityId"), "Unknown"),
                resource_id=pick_string(raw_node, ("resourceId", "resource-id", "id", "key", "viewId", "accessibilityId")),
                text=pick_string(raw_node, ("text", "label", "value", "title", "name", "content", "contentDescription")),
                description=pick_string(raw_node, ("description", "contentDescription", "content-desc", "hint")),
                bounds=parse_bounds(raw_node),
                visible=pick_bool(raw_node, ("visible", "isVisible", "displayed", "shown"), True),
                enabled=pick_bool(raw_node, ("enabled", "isEnabled"), True),
                clickable=pick_bool(raw_node, ("clickable", "isClickable", "click-able"), False),
                long_clickable=pick_bool(raw_node, ("longClickable", "long_clickable", "isLongClickable"), False),
                scrollable=pick_bool(raw_node, ("scrollable", "isScrollable"), False),
                editable=pick_bool(raw_node, ("editable", "isEditable", "focusable", "isFocusable"), False),
                checkable=pick_bool(raw_node, ("checkable", "isCheckable"), False),
                checked=pick_bool(raw_node, ("checked", "isChecked"), False),
                selected=pick_bool(raw_node, ("selected", "isSelected"), False),
                focused=pick_bool(raw_node, ("focused", "isFocused"), False),
                bundle_name=bundle_name,
                ability_name=ability_name,
                page_path=page_path,
            )
        )
        child_map[parent_id].append(node_id)
        for next_child_index, child in reversed(list(enumerate(pick_children(raw_node)))):
            if isinstance(child, dict):
                stack.append((child, node_id, depth + 1, next_child_index, bundle_name, ability_name, page_path))
    finalized: list[UiNode] = []
    for node in nodes:
        finalized.append(
            UiNode(
                node_id=node.node_id,
                parent_id=node.parent_id,
                depth=node.depth,
                child_index=node.child_index,
                class_name=node.class_name,
                resource_id=node.resource_id,
                text=node.text,
                description=node.description,
                bounds=node.bounds,
                visible=node.visible,
                enabled=node.enabled,
                clickable=node.clickable,
                long_clickable=node.long_clickable,
                scrollable=node.scrollable,
                editable=node.editable,
                checkable=node.checkable,
                checked=node.checked,
                selected=node.selected,
                focused=node.focused,
                bundle_name=node.bundle_name,
                ability_name=node.ability_name,
                page_path=node.page_path,
                children_ids=tuple(child_map.get(node.node_id, ())),
            )
        )
    return finalized


def infer_screen_size(nodes: list[UiNode]) -> tuple[int, int]:
    if not nodes:
        return (1, 1)
    return (
        max(1, int(round(max(node.bounds[2] for node in nodes)))),
        max(1, int(round(max(node.bounds[3] for node in nodes)))),
    )


def normalize_text(value: str) -> str:
    if not value:
        return ""
    lowered = value.strip().lower()
    lowered = _HEX_RE.sub("<hex>", lowered)
    lowered = _NUMBER_RE.sub("<num>", lowered)
    return re.sub(r"\s+", " ", lowered)[:80]


def normalize_identifier(value: str) -> str:
    return normalize_text(value).replace(":", "_").replace("/", "_")


def tokenize(value: str) -> list[str]:
    normalized = normalize_text(value)
    return _TOKEN_RE.findall(normalized)[:8]


def primary_label(node: UiNode) -> str:
    return normalize_identifier(node.resource_id) or normalize_identifier(node.text) or node.class_name.lower()


def template_signature(node: UiNode, coarse: bool) -> str:
    text = normalize_text(node.text)
    desc = normalize_text(node.description)
    x1, y1, x2, y2 = node.bounds
    width = int(max(0.0, x2 - x1) // 48)
    height = int(max(0.0, y2 - y1) // 48)
    layout = f"{int(x1 // 64)}:{int(y1 // 64)}:{width}:{height}"
    text = "has_text" if coarse and text else text or "no_text"
    desc = "has_desc" if coarse and desc else desc or "no_desc"
    rid = normalize_identifier(node.resource_id) or "no_id"
    flags = f"{int(node.clickable)}{int(node.scrollable)}{int(node.editable)}{int(node.checkable)}"
    return "|".join([node.class_name.lower(), rid, text, desc, layout, f"flags:{flags}"])


def node_tokens(node: UiNode) -> list[str]:
    tokens = [f"class:{node.class_name.lower()}"]
    tokens.extend(f"rid:{t}" for t in tokenize(node.resource_id))
    tokens.extend(f"text:{t}" for t in tokenize(node.text))
    tokens.extend(f"desc:{t}" for t in tokenize(node.description))
    if node.bundle_name:
        tokens.append(f"bundle:{normalize_identifier(node.bundle_name)}")
    if node.page_path:
        tokens.append(f"page:{normalize_identifier(node.page_path)}")
    for flag_name, is_on in (("click", node.clickable), ("long", node.long_clickable), ("scroll", node.scrollable), ("edit", node.editable), ("check", node.checkable), ("leaf", not node.children_ids)):
        if is_on:
            tokens.append(f"flag:{flag_name}")
    return tokens


def hashed_tokens(tokens: list[str], dim: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vector
    for token in tokens:
        digest = sha1(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        vector[bucket] += 1.0 if digest[4] % 2 == 0 else -1.0
    vector /= math.sqrt(len(tokens))
    return vector.astype(np.float32)


def node_salience(node: UiNode) -> float:
    score = 0.0
    score += 0.6 if node.visible else 0.0
    score += 0.4 if node.enabled else 0.0
    score += 3.0 if (node.clickable or node.checkable) else 0.0
    score += 3.5 if node.editable else 0.0
    score += 1.5 if node.long_clickable else 0.0
    score += 2.5 if node.scrollable else 0.0
    score += 1.5 if (node.text or node.description) else 0.0
    score += 0.8 if node.resource_id else 0.0
    score += 0.4 if not node.children_ids else 0.0
    return score


def action_priority(node: UiNode, action_type: str) -> float:
    bonus = {
        "tap": 2.0,
        "scroll_down": 1.8,
        "scroll_up": 1.2,
        "scroll_right": 1.1,
        "scroll_left": 1.0,
        "long_tap": 0.7,
        "input_text": 0.5,
    }.get(action_type, 0.0)
    return node_salience(node) + bonus


def action_types_for_node(node: UiNode, enable_input_action: bool) -> tuple[str, ...]:
    action_types: list[str] = []
    if node.clickable or node.checkable or node.editable:
        action_types.append("tap")
    if node.long_clickable:
        action_types.append("long_tap")
    if node.scrollable:
        x1, y1, x2, y2 = node.bounds
        if (y2 - y1) >= (x2 - x1):
            action_types.extend(("scroll_down", "scroll_up"))
        else:
            action_types.extend(("scroll_right", "scroll_left"))
    if enable_input_action and node.editable:
        action_types.append("input_text")
    return tuple(action_types)


def center(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bounds
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def is_in_direction(src: tuple[float, float], dst: tuple[float, float], direction: str) -> bool:
    if direction == "up":
        return dst[1] < src[1]
    if direction == "down":
        return dst[1] > src[1]
    if direction == "left":
        return dst[0] < src[0]
    return dst[0] > src[0]


def ancestor_chain(nodes: list[UiNode], node_id: int) -> list[int]:
    chain: list[int] = []
    parent_id = nodes[node_id].parent_id
    while parent_id is not None:
        chain.append(parent_id)
        parent_id = nodes[parent_id].parent_id
    return chain


def choose_primary_value(counter: Counter[str]) -> str:
    if not counter:
        return ""
    non_system = [(value, count) for value, count in counter.items() if not value.startswith(_SYSTEM_BUNDLE_PREFIXES)]
    candidates = non_system or list(counter.items())
    candidates.sort(key=lambda item: (-item[1], len(item[0]), item[0]))
    return candidates[0][0]
