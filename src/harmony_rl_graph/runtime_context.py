from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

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
    entered_login_page: bool
    entered_share_surface: bool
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
    "拼多多",
    "\u5e7f\u544a",
    "\u63a8\u5e7f",
    "\u5f00\u5c4f",
    "\u8df3\u8fc7",
    "\u4e0b\u8f7d",
    "\u5b89\u88c5",
    "\u7ea2\u5305",
    "\u798f\u5229",
    "\u8d5a\u94b1",
    "\u76f4\u64ad",
)
SYSTEM_VIEW_KEYWORDS = (
    "statusbarbridgeview",
    "navigationbar",
    "systemui",
)
LOGIN_ACTION_KEYWORDS = (
    "login",
    "log_in",
    "signin",
    "sign_in",
    "signon",
    "\u767b\u5f55",
    "\u53bb\u767b\u5f55",
    "\u7acb\u5373\u767b\u5f55",
    "\u8d26\u53f7\u767b\u5f55",
    "\u624b\u673a\u53f7\u767b\u5f55",
    "\u4e00\u952e\u767b\u5f55",
    "\u6ce8\u518c\u767b\u5f55",
)
LOGIN_PAGE_HINT_KEYWORDS = LOGIN_ACTION_KEYWORDS + (
    "register",
    "signup",
    "sign_up",
    "\u6ce8\u518c",
    "\u6ce8\u518c\u9875",
)
LOGIN_FIELD_KEYWORDS = (
    "password",
    "passwd",
    "pwd",
    "username",
    "account",
    "phone",
    "mobile",
    "email",
    "otp",
    "sms",
    "\u9a8c\u8bc1\u7801",
    "\u5bc6\u7801",
    "\u7528\u6237\u540d",
    "\u8d26\u53f7",
    "\u624b\u673a\u53f7",
    "\u90ae\u7bb1",
)
INPUT_CLASS_KEYWORDS = (
    "input",
    "edit",
    "textfield",
    "textinput",
    "password",
)
SHARE_ACTION_KEYWORDS = (
    "share",
    "sharebtn",
    "sharebutton",
    "shareicon",
    "action_share",
    "menu_share",
    "forward",
    "sendto",
    "send_to",
    "提交",
    "\u5206\u4eab",
    "\u8f6c\u53d1",
    "\u53d1\u9001",
)
SHARE_PAGE_HINT_KEYWORDS = SHARE_ACTION_KEYWORDS + (
    "chooser",
    "share_sheet",
    "sharepanel",
    "share_panel",
    "\u5206\u4eab\u9762\u677f",
    "\u5206\u4eab\u5230",
)
SHARE_TARGET_HINT_KEYWORDS = (
    "wechat",
    "weixin",
    "qq",
    "qzone",
    "weibo",
    "dingtalk",
    "\u5fae\u4fe1",
    "\u670b\u53cb\u5708",
    "\u817e\u8bafqq",
    "\u6263\u6263",
    "\u65b0\u6d6a\u5fae\u535a",
    "\u9489\u9489",
)
TOOLBAR_ICON_CLASS_KEYWORDS = (
    "image",
    "icon",
    "glyph",
    "symbol",
    "imageview",
    "button",
)


def _raw_attributes(raw_node: Any) -> dict[str, Any]:
    if not isinstance(raw_node, dict):
        return {}
    attrs = raw_node.get("attributes")
    if isinstance(attrs, dict):
        merged = dict(raw_node)
        merged.update(attrs)
        merged.pop("attributes", None)
        return merged
    return raw_node


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _normalized_blob(parts: list[str]) -> str:
    return normalize_identifier(" ".join(part for part in parts if part))


def extract_hierarchy_context(hierarchy: dict[str, Any] | list[Any]) -> HierarchyContext:
    bundle_counter: Counter[str] = Counter()
    ability_counter: Counter[str] = Counter()
    page_counter: Counter[str] = Counter()
    for raw_node in walk_raw_nodes(hierarchy):
        attrs = _raw_attributes(raw_node)
        for key, counter in (("bundleName", bundle_counter), ("abilityName", ability_counter), ("pagePath", page_counter)):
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


def _action_blob(action: ActionCandidate) -> str:
    metadata = action.metadata
    return _normalized_blob(
        [
            str(metadata.get("action_key", "")),
            str(metadata.get("resource_id", "")),
            str(metadata.get("text", "")),
            str(metadata.get("label", "")),
            str(metadata.get("description", "")),
            str(metadata.get("class_name", "")),
            str(metadata.get("page_path", "")),
        ]
    )


def _looks_like_top_right_toolbar_icon(action: ActionCandidate, screen_size: tuple[int, int] | None) -> bool:
    if not screen_size or screen_size[0] <= 0 or screen_size[1] <= 0:
        return False
    x1, y1, x2, y2 = action.bounds
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return (
        width <= screen_size[0] * 0.18
        and height <= screen_size[1] * 0.12
        and cx >= screen_size[0] * 0.72
        and cy <= screen_size[1] * 0.18
    )


def looks_like_login_action(action: ActionCandidate) -> bool:
    return any(keyword in _action_blob(action) for keyword in LOGIN_ACTION_KEYWORDS)


def looks_like_share_action(action: ActionCandidate, screen_size: tuple[int, int] | None = None) -> bool:
    merged = _action_blob(action)
    if any(keyword in merged for keyword in SHARE_ACTION_KEYWORDS):
        return True
    if action.action_type not in {"tap", "long_tap"}:
        return False
    metadata = action.metadata
    class_blob = _normalized_blob([str(metadata.get("class_name", ""))])
    content_blob = _normalized_blob(
        [
            str(metadata.get("resource_id", "")),
            str(metadata.get("text", "")),
            str(metadata.get("label", "")),
            str(metadata.get("description", "")),
        ]
    )
    generic_content = {"", class_blob, "button", "imagebutton", "icon", "image", "imageview"}
    if _looks_like_top_right_toolbar_icon(action, screen_size):
        if any(keyword in class_blob for keyword in TOOLBAR_ICON_CLASS_KEYWORDS) and content_blob in generic_content:
            return True
    return False


def looks_like_login_page(hierarchy: dict[str, Any] | list[Any], context: HierarchyContext | None = None) -> bool:
    context = context or extract_hierarchy_context(hierarchy)
    page_blob = _normalized_blob([context.page_path, context.ability_name])
    page_hint = any(keyword in page_blob for keyword in LOGIN_PAGE_HINT_KEYWORDS)
    keyword_hits = 1 if page_hint else 0
    credential_hits = 0
    editable_count = 0
    login_button_hits = 0
    for raw_node in walk_raw_nodes(hierarchy):
        attrs = _raw_attributes(raw_node)
        merged = _normalized_blob(
            [
                str(attrs.get("id", "")),
                str(attrs.get("key", "")),
                str(attrs.get("resourceId", "")),
                str(attrs.get("text", "")),
                str(attrs.get("label", "")),
                str(attrs.get("description", "")),
                str(attrs.get("contentDescription", "")),
                str(attrs.get("hint", "")),
                str(attrs.get("type", attrs.get("class", ""))),
            ]
        )
        if any(keyword in merged for keyword in LOGIN_PAGE_HINT_KEYWORDS):
            keyword_hits += 1
        if any(keyword in merged for keyword in LOGIN_FIELD_KEYWORDS):
            credential_hits += 1
        clickable = _coerce_bool(attrs.get("clickable"))
        if clickable and any(keyword in merged for keyword in LOGIN_ACTION_KEYWORDS):
            login_button_hits += 1
        class_blob = _normalized_blob([str(attrs.get("type", attrs.get("class", "")))])
        if _coerce_bool(attrs.get("editable")) or any(keyword in class_blob for keyword in INPUT_CLASS_KEYWORDS):
            editable_count += 1
    if page_hint and (editable_count >= 1 or credential_hits >= 1 or login_button_hits >= 1):
        return True
    if login_button_hits >= 1 and credential_hits >= 1:
        return True
    if editable_count >= 2 and credential_hits >= 2:
        return True
    if keyword_hits >= 3 and (editable_count >= 1 or credential_hits >= 1):
        return True
    return False


def looks_like_share_surface(hierarchy: dict[str, Any] | list[Any], context: HierarchyContext | None = None) -> bool:
    context = context or extract_hierarchy_context(hierarchy)
    page_blob = _normalized_blob([context.page_path, context.ability_name])
    keyword_hits = 1 if any(keyword in page_blob for keyword in SHARE_PAGE_HINT_KEYWORDS) else 0
    target_hits = 0
    clickable_share_hits = 0
    for raw_node in walk_raw_nodes(hierarchy):
        attrs = _raw_attributes(raw_node)
        merged = _normalized_blob(
            [
                str(attrs.get("id", "")),
                str(attrs.get("key", "")),
                str(attrs.get("resourceId", "")),
                str(attrs.get("text", "")),
                str(attrs.get("label", "")),
                str(attrs.get("description", "")),
                str(attrs.get("contentDescription", "")),
                str(attrs.get("hint", "")),
                str(attrs.get("type", attrs.get("class", ""))),
            ]
        )
        if any(keyword in merged for keyword in SHARE_PAGE_HINT_KEYWORDS):
            keyword_hits += 1
        if any(keyword in merged for keyword in SHARE_TARGET_HINT_KEYWORDS):
            target_hits += 1
        if _coerce_bool(attrs.get("clickable")) and any(keyword in merged for keyword in SHARE_TARGET_HINT_KEYWORDS):
            clickable_share_hits += 1
    if keyword_hits >= 2 and target_hits >= 1:
        return True
    if clickable_share_hits >= 2:
        return True
    if target_hits >= 3:
        return True
    return False


def is_action_in_blocked_region(
    action: ActionCandidate,
    screen_size: tuple[int, int] | None,
    blocked_regions: Sequence[Sequence[float]] | None,
) -> bool:
    if not blocked_regions or not screen_size or screen_size[0] <= 0 or screen_size[1] <= 0:
        return False
    cx = action.center[0] / max(1.0, float(screen_size[0]))
    cy = action.center[1] / max(1.0, float(screen_size[1]))
    for region in blocked_regions:
        if len(region) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in region)
        except (TypeError, ValueError):
            continue
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if left <= cx <= right and top <= cy <= bottom:
            return True
    return False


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
        entered_login_page = looks_like_login_page(current.hierarchy, current.context)
        entered_share_surface = looks_like_share_surface(current.hierarchy, current.context)
        action_jaccard = jaccard(previous.action_keys, current.action_keys)
        node_jaccard = jaccard(previous.node_templates, current.node_templates)
        new_action_count = len(set(current.action_keys) - set(previous.action_keys))
        new_node_count = len(set(current.node_templates) - set(previous.node_templates))
        coarse_changed = previous.observation.coarse_fingerprint != current.observation.coarse_fingerprint

        if left_target_app:
            return UiChangeAssessment(
                raw_changed=raw_changed,
                effective_changed=False,
                app_changed=app_changed,
                page_changed=page_changed,
                left_target_app=True,
                entered_login_page=False,
                entered_share_surface=False,
                action_jaccard=action_jaccard,
                node_jaccard=node_jaccard,
                new_action_count=new_action_count,
                new_node_count=new_node_count,
                reason="left_target_app",
            )
        if entered_login_page:
            return UiChangeAssessment(
                raw_changed=raw_changed,
                effective_changed=False,
                app_changed=app_changed,
                page_changed=page_changed,
                left_target_app=False,
                entered_login_page=True,
                entered_share_surface=False,
                action_jaccard=action_jaccard,
                node_jaccard=node_jaccard,
                new_action_count=new_action_count,
                new_node_count=new_node_count,
                reason="entered_login_page",
            )
        if entered_share_surface:
            return UiChangeAssessment(
                raw_changed=raw_changed,
                effective_changed=False,
                app_changed=app_changed,
                page_changed=page_changed,
                left_target_app=False,
                entered_login_page=False,
                entered_share_surface=True,
                action_jaccard=action_jaccard,
                node_jaccard=node_jaccard,
                new_action_count=new_action_count,
                new_node_count=new_node_count,
                reason="entered_share_surface",
            )
        if app_changed:
            return UiChangeAssessment(
                raw_changed=raw_changed,
                effective_changed=True,
                app_changed=True,
                page_changed=page_changed,
                left_target_app=False,
                entered_login_page=False,
                entered_share_surface=False,
                action_jaccard=action_jaccard,
                node_jaccard=node_jaccard,
                new_action_count=new_action_count,
                new_node_count=new_node_count,
                reason="app_changed",
            )
        if page_changed:
            return UiChangeAssessment(
                raw_changed=raw_changed,
                effective_changed=True,
                app_changed=app_changed,
                page_changed=True,
                left_target_app=False,
                entered_login_page=False,
                entered_share_surface=False,
                action_jaccard=action_jaccard,
                node_jaccard=node_jaccard,
                new_action_count=new_action_count,
                new_node_count=new_node_count,
                reason="page_changed",
            )
        if coarse_changed and (new_action_count > 0 or new_node_count > 0 or action_jaccard < 0.92 or node_jaccard < 0.95):
            return UiChangeAssessment(
                raw_changed=raw_changed,
                effective_changed=True,
                app_changed=app_changed,
                page_changed=page_changed,
                left_target_app=False,
                entered_login_page=False,
                entered_share_surface=False,
                action_jaccard=action_jaccard,
                node_jaccard=node_jaccard,
                new_action_count=new_action_count,
                new_node_count=new_node_count,
                reason="structural_change",
            )
        if action.action_type.startswith("scroll_") and (new_action_count > 0 or new_node_count > 0 or node_jaccard < 0.85):
            return UiChangeAssessment(
                raw_changed=raw_changed,
                effective_changed=True,
                app_changed=app_changed,
                page_changed=page_changed,
                left_target_app=False,
                entered_login_page=False,
                entered_share_surface=False,
                action_jaccard=action_jaccard,
                node_jaccard=node_jaccard,
                new_action_count=new_action_count,
                new_node_count=new_node_count,
                reason="scroll_exposed_new_content",
            )
        if action.action_type == "tap" and (new_action_count > 0 or new_node_count > 0):
            return UiChangeAssessment(
                raw_changed=raw_changed,
                effective_changed=True,
                app_changed=app_changed,
                page_changed=page_changed,
                left_target_app=False,
                entered_login_page=False,
                entered_share_surface=False,
                action_jaccard=action_jaccard,
                node_jaccard=node_jaccard,
                new_action_count=new_action_count,
                new_node_count=new_node_count,
                reason="tap_changed_interaction_set",
            )
        return UiChangeAssessment(
            raw_changed=raw_changed,
            effective_changed=False,
            app_changed=app_changed,
            page_changed=page_changed,
            left_target_app=False,
            entered_login_page=False,
            entered_share_surface=False,
            action_jaccard=action_jaccard,
            node_jaccard=node_jaccard,
            new_action_count=new_action_count,
            new_node_count=new_node_count,
            reason="no_effective_change",
        )


def looks_like_ad_action(action: ActionCandidate, target_app: str | None) -> bool:
    metadata = action.metadata
    text_parts = [
        str(metadata.get("action_key", "")),
        str(metadata.get("resource_id", "")),
        str(metadata.get("text", "")),
        str(metadata.get("label", "")),
        str(metadata.get("class_name", "")),
        str(metadata.get("description", "")),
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

