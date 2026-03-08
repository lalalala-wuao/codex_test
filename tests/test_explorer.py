from harmony_rl_graph.demo import build_mock_adapter
from harmony_rl_graph.explorer import ExplorerConfig, OnlineGraphExplorer
from harmony_rl_graph.graph_state import GraphEncodingConfig, PureGraphEncoder


def test_online_explorer_discovers_multiple_states() -> None:
    adapter = build_mock_adapter()
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=64, max_actions=16))
    explorer = OnlineGraphExplorer(
        adapter=adapter,
        encoder=encoder,
        config=ExplorerConfig(max_steps=10, seed=3, epsilon_start=0.0, epsilon_end=0.0, target_app="mock.app"),
    )
    records = explorer.run(max_steps=10)
    unique_states = {record.next_fingerprint for record in records}
    assert len(records) > 0
    assert len(unique_states) >= 3
    assert explorer.total_steps == len(records)
    assert explorer.summary(records)["stop_reason"] in {"max_steps", "no_steps", "back_only", "no_actions", "no_usable_actions"}
