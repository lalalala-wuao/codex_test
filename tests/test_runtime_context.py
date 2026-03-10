from pathlib import Path
import json

from harmony_rl_graph.graph_state import GraphEncodingConfig, PureGraphEncoder
from harmony_rl_graph.runtime_context import (
    UiChangeDetector,
    build_runtime_state,
    extract_hierarchy_context,
    looks_like_login_action,
    looks_like_login_page,
    looks_like_share_action,
    looks_like_share_surface,
)


def test_extract_hierarchy_context_prefers_target_bundle() -> None:
    hierarchy = {
        "children": [
            {"attributes": {"bundleName": "com.ohos.sceneboard", "type": "WindowScene"}},
            {
                "attributes": {
                    "bundleName": "com.example.target",
                    "abilityName": "EntryAbility",
                    "pagePath": "pages/Home",
                    "type": "root",
                },
                "children": [],
            },
        ]
    }
    context = extract_hierarchy_context(hierarchy)
    assert context.bundle_name == "com.example.target"
    assert context.ability_name == "EntryAbility"
    assert context.page_path == "pages/Home"


def test_change_detector_filters_ineffective_change() -> None:
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8))
    before = {
        "attributes": {"bundleName": "com.example.target", "pagePath": "pages/Home", "type": "root", "bounds": "[0,0][1080,2400]", "visible": "true", "enabled": "true"},
        "children": [
            {"attributes": {"type": "Button", "id": "login_btn", "text": "Login 100", "bounds": "[100,200][980,340]", "clickable": "true", "visible": "true", "enabled": "true"}},
        ],
    }
    after = {
        "attributes": {"bundleName": "com.example.target", "pagePath": "pages/Home", "type": "root", "bounds": "[0,0][1080,2400]", "visible": "true", "enabled": "true"},
        "children": [
            {"attributes": {"type": "Button", "id": "login_btn", "text": "Login 101", "bounds": "[100,200][980,340]", "clickable": "true", "visible": "true", "enabled": "true", "focused": "true"}},
        ],
    }
    prev_obs = encoder.encode(before, screen_size=(1080, 2400))
    next_obs = encoder.encode(after, screen_size=(1080, 2400))
    prev_state = build_runtime_state(before, prev_obs)
    next_state = build_runtime_state(after, next_obs)
    action = prev_obs.action_candidates[0]
    assessment = UiChangeDetector().assess(prev_state, next_state, action, target_app="com.example.target")
    assert assessment.effective_changed is False


def test_login_action_and_login_page_detection() -> None:
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8))
    home = {
        "attributes": {"bundleName": "com.example.target", "pagePath": "pages/Home", "type": "root", "bounds": "[0,0][1080,2400]", "visible": "true", "enabled": "true"},
        "children": [
            {"attributes": {"type": "Button", "id": "login_btn", "text": "\u7acb\u5373\u767b\u5f55", "bounds": "[100,200][980,340]", "clickable": "true", "visible": "true", "enabled": "true"}},
        ],
    }
    login_page = {
        "attributes": {"bundleName": "com.example.target", "pagePath": "pages/Login", "type": "root", "bounds": "[0,0][1080,2400]", "visible": "true", "enabled": "true"},
        "children": [
            {"attributes": {"type": "TextInput", "id": "phone_input", "text": "", "hint": "\u624b\u673a\u53f7", "bounds": "[100,260][980,360]", "editable": "true", "visible": "true", "enabled": "true"}},
            {"attributes": {"type": "TextInput", "id": "password_input", "text": "", "hint": "\u5bc6\u7801", "bounds": "[100,400][980,500]", "editable": "true", "visible": "true", "enabled": "true"}},
            {"attributes": {"type": "Button", "id": "submit_login", "text": "\u767b\u5f55", "bounds": "[100,560][980,680]", "clickable": "true", "visible": "true", "enabled": "true"}},
        ],
    }
    obs = encoder.encode(home, screen_size=(1080, 2400))
    assert looks_like_login_action(obs.action_candidates[0]) is True
    assert looks_like_login_page(login_page) is True
    home_state = build_runtime_state(home, obs)
    login_state = build_runtime_state(login_page, encoder.encode(login_page, screen_size=(1080, 2400)))
    assessment = UiChangeDetector().assess(home_state, login_state, obs.action_candidates[0], target_app="com.example.target")
    assert assessment.entered_login_page is True
    assert assessment.reason == "entered_login_page"


def test_share_action_and_share_surface_detection() -> None:
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8))
    home = {
        "attributes": {"bundleName": "com.example.target", "pagePath": "pages/Home", "type": "root", "bounds": "[0,0][1080,2400]", "visible": "true", "enabled": "true"},
        "children": [
            {"attributes": {"type": "ImageButton", "id": "", "text": "", "bounds": "[930,40][1030,140]", "clickable": "true", "visible": "true", "enabled": "true"}},
        ],
    }
    share_surface = {
        "attributes": {"bundleName": "com.example.target", "pagePath": "pages/Home", "type": "root", "bounds": "[0,0][1080,2400]", "visible": "true", "enabled": "true"},
        "children": [
            {"attributes": {"type": "Button", "id": "wechat_target", "text": "WeChat", "bounds": "[80,1650][280,1850]", "clickable": "true", "visible": "true", "enabled": "true"}},
            {"attributes": {"type": "Button", "id": "qq_target", "text": "QQ", "bounds": "[320,1650][520,1850]", "clickable": "true", "visible": "true", "enabled": "true"}},
        ],
    }
    home_obs = encoder.encode(home, screen_size=(1080, 2400))
    share_obs = encoder.encode(share_surface, screen_size=(1080, 2400))
    share_action = home_obs.action_candidates[0]
    assert looks_like_share_action(share_action, screen_size=(1080, 2400)) is True
    assert looks_like_share_surface(share_surface) is True
    home_state = build_runtime_state(home, home_obs)
    share_state = build_runtime_state(share_surface, share_obs)
    assessment = UiChangeDetector().assess(home_state, share_state, share_action, target_app="com.example.target")
    assert assessment.entered_share_surface is True
    assert assessment.reason == "entered_share_surface"


def test_real_data_generates_non_back_actions() -> None:
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=96, max_actions=24))
    hierarchy = json.loads(Path("docs/data.json").read_text(encoding="utf-8"))
    obs = encoder.encode(hierarchy, screen_size=(1216, 2688))
    action_keys = [action.metadata["action_key"] for action in obs.action_candidates]
    assert any(not key.startswith("back:") for key in action_keys)
    assert any("search-box" in key or "feed_list_1" in key for key in action_keys)
