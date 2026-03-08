from pathlib import Path

from harmony_rl_graph.graph_state import GraphEncodingConfig, PureGraphEncoder
from harmony_rl_graph.runtime_context import UiChangeDetector, build_runtime_state, extract_hierarchy_context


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


def test_real_data_generates_non_back_actions() -> None:
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=96, max_actions=24))
    hierarchy = __import__('json').loads(Path('docs/data.json').read_text(encoding='utf-8'))
    obs = encoder.encode(hierarchy, screen_size=(1216, 2688))
    action_keys = [action.metadata["action_key"] for action in obs.action_candidates]
    assert any(not key.startswith("back:") for key in action_keys)
    assert any("search-box" in key or "feed_list_1" in key for key in action_keys)
