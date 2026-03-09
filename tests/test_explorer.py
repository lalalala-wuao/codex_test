from harmony_rl_graph.adapters import MockUiAdapter
from harmony_rl_graph.demo import build_mock_adapter
from harmony_rl_graph.explorer import ExplorerConfig, OnlineGraphExplorer
from harmony_rl_graph.graph_state import GraphEncodingConfig, PureGraphEncoder


def test_online_explorer_discovers_multiple_states() -> None:
    adapter = build_mock_adapter()
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=64, max_actions=16))
    explorer = OnlineGraphExplorer(
        adapter=adapter,
        encoder=encoder,
        config=ExplorerConfig(max_steps=10, seed=11, target_app="mock.app"),
    )
    records = explorer.run(max_steps=10)
    unique_states = {record.next_fingerprint for record in records}
    assert len(records) > 0
    assert len(unique_states) >= 3
    assert explorer.total_steps == len(records)
    assert explorer.summary(records)["stop_reason"] in {"max_steps", "no_steps", "back_only", "no_actions", "no_usable_actions"}


def test_online_explorer_uses_back_to_escape_dead_end() -> None:
    states = {
        "home": {
            "class": "Column",
            "bounds": [0, 0, 1080, 2400],
            "resourceId": "root_home",
            "enabled": True,
            "visible": True,
            "children": [
                {
                    "class": "Button",
                    "bounds": [100, 200, 900, 400],
                    "resourceId": "open_detail",
                    "text": "Open Detail",
                    "clickable": True,
                    "enabled": True,
                    "visible": True,
                    "children": [],
                }
            ],
        },
        "detail": {
            "class": "Column",
            "bounds": [0, 0, 1080, 2400],
            "resourceId": "root_detail",
            "enabled": True,
            "visible": True,
            "children": [
                {
                    "class": "Text",
                    "bounds": [120, 220, 600, 320],
                    "text": "Detail Page",
                    "enabled": True,
                    "visible": True,
                    "children": [],
                }
            ],
        },
    }
    transitions = {("home", "tap:open_detail"): "detail"}
    adapter = MockUiAdapter(states=states, transitions=transitions, start_state="home", app_id="mock.app")
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=32, max_actions=8, include_back_action=True))
    explorer = OnlineGraphExplorer(
        adapter=adapter,
        encoder=encoder,
        config=ExplorerConfig(
            max_steps=4,
            seed=1,
            epsilon_start=0.0,
            epsilon_end=0.0,
            target_app="mock.app",
            backtrack_stagnation_threshold=1,
            backtrack_failure_threshold=1,
            stop_on_back_only=False,
        ),
    )
    records = explorer.run(max_steps=4)
    action_keys = [record.action_key for record in records]
    assert "tap:open_detail" in action_keys
    assert "back:global_back" in action_keys

