from pathlib import Path

from harmony_rl_graph.adapters import MockUiAdapter
from harmony_rl_graph.graph_state import GraphEncodingConfig, PureGraphEncoder
from harmony_rl_graph.trace_collector import CollectorConfig, UiTraceCollector


def _node(class_name: str, bounds: tuple[int, int, int, int], *, resource_id: str = "", text: str = "", clickable: bool = False, scrollable: bool = False, children=None):
    return {
        "class": class_name,
        "bounds": list(bounds),
        "resourceId": resource_id,
        "text": text,
        "clickable": clickable,
        "scrollable": scrollable,
        "enabled": True,
        "visible": True,
        "children": children or [],
    }


def test_trace_collector_stops_when_leaving_target_app(tmp_path: Path) -> None:
    states = {
        "home": _node("Column", (0, 0, 1080, 2400), children=[_node("Button", (100, 200, 900, 400), resource_id="open_offer", text="Open Offer", clickable=True)]),
        "external": _node("Column", (0, 0, 1080, 2400), children=[_node("Text", (100, 200, 500, 260), text="Other app")]),
    }
    transitions = {("home", "tap:open_offer"): "external"}
    adapter = MockUiAdapter(
        states=states,
        transitions=transitions,
        start_state="home",
        state_apps={"home": "mock.app", "external": "other.app"},
        state_pages={"home": "pages/Home", "external": "pages/Offer"},
    )
    collector = UiTraceCollector(
        adapter,
        PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8)),
        CollectorConfig(output_dir=str(tmp_path), max_traces=1, max_steps_per_trace=5, target_app="mock.app"),
    )
    summary = collector.collect()[0]
    assert summary.stop_reason == "left_target_app"
    steps_text = (tmp_path / "trace_0000" / "steps.jsonl").read_text(encoding="utf-8")
    assert "left_target_app" in steps_text
