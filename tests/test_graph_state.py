from harmony_rl_graph.graph_state import GraphEncodingConfig, PureGraphEncoder


def build_large_hierarchy(timestamp_text: str) -> dict:
    cards = []
    y = 240
    for index in range(120):
        cards.append(
            {
                "class": "ListItem",
                "resourceId": f"news_card_{index}",
                "text": f"Article {index}",
                "bounds": [40, y, 1040, y + 150],
                "clickable": True,
                "visible": True,
                "enabled": True,
                "children": [],
            }
        )
        y += 160
    return {
        "class": "Column",
        "bounds": [0, 0, 1080, 2400],
        "resourceId": "root",
        "visible": True,
        "enabled": True,
        "children": [
            {
                "class": "Text",
                "resourceId": "toolbar_clock",
                "text": timestamp_text,
                "bounds": [40, 40, 500, 120],
                "visible": True,
                "enabled": True,
                "children": [],
            },
            {
                "class": "List",
                "resourceId": "feed_list",
                "scrollable": True,
                "bounds": [0, 180, 1080, 2300],
                "visible": True,
                "enabled": True,
                "children": cards,
            },
        ],
    }


def test_encoder_clips_large_hierarchy_and_stabilizes_digits() -> None:
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=48, max_actions=20))
    obs_a = encoder.encode(build_large_hierarchy("2026-03-08 18:44:21"), screen_size=(1080, 2400))
    obs_b = encoder.encode(build_large_hierarchy("2026-03-09 01:11:05"), screen_size=(1080, 2400))
    assert obs_a.metadata["node_count"] <= 48
    assert obs_a.metadata["action_count"] <= 20
    assert int(obs_a.node_mask.sum()) == obs_a.metadata["node_count"]
    assert int(obs_a.edge_mask.sum()) > 0
    assert obs_a.fingerprint == obs_b.fingerprint


def test_encoder_generates_scroll_and_optional_back_actions() -> None:
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=32, max_actions=12, include_back_action=True))
    obs = encoder.encode(build_large_hierarchy("2026-03-08 18:44:21"), screen_size=(1080, 2400))
    action_keys = {action.metadata["action_key"] for action in obs.action_candidates}
    assert "scroll_down:feed_list" in action_keys
    assert "back:global_back" in action_keys


def test_encoder_reads_nested_attributes() -> None:
    hierarchy = {
        "root": {
            "attributes": {
                "class": "Column",
                "bounds": "[0,0][1080,2400]",
                "visible": "true",
                "enabled": "true",
            },
            "children": [
                {
                    "attributes": {
                        "class": "Button",
                        "resourceId": "login_btn",
                        "text": "Login",
                        "bounds": "[100,200][980,340]",
                        "clickable": "true",
                        "visible": "true",
                        "enabled": "true",
                    }
                }
            ],
        }
    }
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8))
    obs = encoder.encode(hierarchy, screen_size=(1080, 2400))
    action_keys = {action.metadata["action_key"] for action in obs.action_candidates}
    assert "tap:login_btn" in action_keys
