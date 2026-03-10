from pathlib import Path

from harmony_rl_graph.adapters import BaseUiAdapter, MockUiAdapter
from harmony_rl_graph.graph_state import GraphEncodingConfig, PureGraphEncoder
from harmony_rl_graph.runtime_context import build_runtime_state
from harmony_rl_graph.trace_collector import CollectorConfig, CoverageHeuristicPolicy, UiTraceCollector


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
        CollectorConfig(output_dir=str(tmp_path), max_traces=1, max_steps_per_trace=5, min_valid_steps=1, target_app="mock.app"),
    )
    summary = collector.collect()[0]
    assert summary.stop_reason == "left_target_app"
    steps_text = (tmp_path / "trace_0000" / "steps.jsonl").read_text(encoding="utf-8")
    assert "left_target_app" in steps_text


class _AlternatingTraceAdapter(BaseUiAdapter):
    def __init__(self) -> None:
        self.reset_count = 0
        self.phase = "short"
        self.state = "short_home"
        self.states = {
            "short_home": _node("Column", (0, 0, 1080, 2400), children=[_node("Button", (100, 200, 900, 400), resource_id="open_short", text="Open Short", clickable=True)]),
            "short_end": _node("Column", (0, 0, 1080, 2400), children=[_node("Text", (120, 260, 500, 340), text="Done")]),
            "long_a": _node("Column", (0, 0, 1080, 2400), children=[_node("Button", (100, 200, 900, 400), resource_id="to_b", text="To B", clickable=True)]),
            "long_b": _node("Column", (0, 0, 1080, 2400), children=[_node("Button", (100, 200, 900, 400), resource_id="to_c", text="To C", clickable=True)]),
            "long_c": _node("Column", (0, 0, 1080, 2400), children=[_node("Button", (100, 200, 900, 400), resource_id="to_a", text="To A", clickable=True)]),
        }

    def reset(self) -> None:
        self.reset_count += 1
        if self.reset_count == 1:
            self.phase = "short"
            self.state = "short_home"
        else:
            self.phase = "long"
            self.state = "long_a"

    def capture_hierarchy(self):
        payload = dict(self.states[self.state])
        payload["bundleName"] = "mock.app"
        return payload

    def screen_size(self):
        return (1080, 2400)

    def execute_action(self, action):
        action_key = action.metadata.get("action_key", action.signature)
        if self.phase == "short":
            if self.state == "short_home" and action_key == "tap:open_short":
                self.state = "short_end"
                return True
            return False
        transitions = {
            ("long_a", "tap:to_b"): "long_b",
            ("long_b", "tap:to_c"): "long_c",
            ("long_c", "tap:to_a"): "long_a",
        }
        next_state = transitions.get((self.state, action_key))
        if next_state is None:
            return False
        self.state = next_state
        return True


class _CountingCollectorAdapter(BaseUiAdapter):
    def __init__(self) -> None:
        self.state = "home"
        self.capture_calls = 0
        self.current_app_calls = 0
        self.states = {
            "home": _node("Column", (0, 0, 1080, 2400), children=[_node("Button", (100, 200, 900, 400), resource_id="to_a", text="To A", clickable=True)]),
            "a": _node("Column", (0, 0, 1080, 2400), children=[_node("Button", (100, 200, 900, 400), resource_id="to_b", text="To B", clickable=True)]),
            "b": _node("Column", (0, 0, 1080, 2400), children=[_node("Text", (100, 200, 400, 260), text="Leaf")]),
        }
        self.transitions = {
            ("home", "tap:to_a"): "a",
            ("a", "tap:to_b"): "b",
        }

    def reset(self) -> None:
        self.state = "home"

    def capture_hierarchy(self):
        self.capture_calls += 1
        payload = dict(self.states[self.state])
        payload["bundleName"] = "mock.app"
        payload["pagePath"] = f"pages/{self.state}"
        return payload

    def screen_size(self):
        return (1080, 2400)

    def current_app(self, hierarchy=None):
        self.current_app_calls += 1
        return "mock.app"

    def execute_action(self, action):
        action_key = action.metadata.get("action_key", action.signature)
        next_state = self.transitions.get((self.state, action_key))
        if next_state is None:
            return False
        self.state = next_state
        return True


def test_trace_collector_discards_short_traces_and_recollects(tmp_path: Path) -> None:
    collector = UiTraceCollector(
        _AlternatingTraceAdapter(),
        PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8)),
        CollectorConfig(
            output_dir=str(tmp_path),
            max_traces=1,
            max_steps_per_trace=3,
            max_collection_attempts_multiplier=3,
        ),
    )
    summaries = collector.collect()
    assert len(summaries) == 1
    assert summaries[0].steps == 3
    assert not (tmp_path / "discarded_traces").exists()
    assert (tmp_path / "trace_0000" / "steps.jsonl").exists()


def test_trace_collector_uses_hierarchy_context_without_current_app_probe(tmp_path: Path) -> None:
    adapter = _CountingCollectorAdapter()
    collector = UiTraceCollector(
        adapter,
        PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8)),
        CollectorConfig(
            output_dir=str(tmp_path),
            max_traces=1,
            max_steps_per_trace=2,
            min_valid_steps=1,
            target_app="mock.app",
        ),
    )
    summaries = collector.collect()
    assert len(summaries) == 1
    assert adapter.capture_calls == 3
    assert adapter.current_app_calls == 0

class _LoginAwareAdapter(BaseUiAdapter):
    def __init__(self) -> None:
        self.state = "home"
        self.states = {
            "home": _node(
                "Column",
                (0, 0, 1080, 2400),
                children=[
                    _node("Button", (100, 160, 900, 320), resource_id="login_btn", text="????", clickable=True),
                    _node("Button", (100, 360, 900, 520), resource_id="safe_entry", text="????", clickable=True),
                ],
            ),
            "safe": _node("Column", (0, 0, 1080, 2400), children=[_node("Text", (120, 260, 500, 340), text="Safe")]),
            "login": _node(
                "Column",
                (0, 0, 1080, 2400),
                children=[
                    _node("TextInput", (100, 260, 980, 360), resource_id="phone_input", text="???", clickable=False),
                    _node("TextInput", (100, 400, 980, 500), resource_id="password_input", text="??", clickable=False),
                    _node("Button", (100, 560, 980, 680), resource_id="submit_login", text="??", clickable=True),
                ],
            ),
        }
        self.transitions = {
            ("home", "tap:login_btn"): "login",
            ("home", "tap:safe_entry"): "safe",
        }

    def reset(self) -> None:
        self.state = "home"

    def capture_hierarchy(self):
        payload = dict(self.states[self.state])
        payload["bundleName"] = "mock.app"
        payload["pagePath"] = f"pages/{self.state.title()}"
        return payload

    def screen_size(self):
        return (1080, 2400)

    def execute_action(self, action):
        action_key = action.metadata.get("action_key", action.signature)
        next_state = self.transitions.get((self.state, action_key))
        if next_state is None:
            return False
        self.state = next_state
        return True


def test_trace_collector_blocks_login_actions_and_picks_safe_path(tmp_path: Path) -> None:
    collector = UiTraceCollector(
        _LoginAwareAdapter(),
        PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8)),
        CollectorConfig(
            output_dir=str(tmp_path),
            max_traces=1,
            max_steps_per_trace=1,
            min_valid_steps=1,
            target_app="mock.app",
        ),
    )
    summaries = collector.collect()
    assert len(summaries) == 1
    steps_text = (tmp_path / "trace_0000" / "steps.jsonl").read_text(encoding="utf-8")
    assert "tap:safe_entry" in steps_text
    assert "tap:login_btn" not in steps_text



def test_policy_avoids_immediate_reverse_scroll_when_tap_is_available() -> None:
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=24, max_actions=12))
    home = _node(
        "Column",
        (0, 0, 1080, 2400),
        children=[
            _node(
                "List",
                (0, 300, 1080, 2140),
                resource_id="feed_list",
                scrollable=True,
                children=[
                    _node("Card", (40, 340, 1040, 620), resource_id="item_a", text="A", clickable=True),
                    _node("Card", (40, 660, 1040, 940), resource_id="item_b", text="B", clickable=True),
                ],
            )
        ],
    )
    scrolled = _node(
        "Column",
        (0, 0, 1080, 2400),
        children=[
            _node(
                "List",
                (0, 300, 1080, 2140),
                resource_id="feed_list",
                scrollable=True,
                children=[
                    _node("Card", (40, 340, 1040, 620), resource_id="item_c", text="C", clickable=True),
                    _node("Card", (40, 660, 1040, 940), resource_id="item_d", text="D", clickable=True),
                ],
            )
        ],
    )
    home_state = build_runtime_state(home, encoder.encode(home, screen_size=(1080, 2400)))
    scrolled_state = build_runtime_state(scrolled, encoder.encode(scrolled, screen_size=(1080, 2400)))
    policy = CoverageHeuristicPolicy(target_app=None)
    scroll_down = next(action for action in home_state.observation.action_candidates if action.action_type == "scroll_down")
    policy.update(home_state, scroll_down)
    policy.observe_outcome(scroll_down, success=True, effective_changed=True)
    action_index = policy.choose_action(
        scrolled_state,
        cooldown_s=4.0,
        stagnation_steps=0,
        failure_steps=0,
        prefer_scroll_after_stagnation=True,
        min_action_area=48.0 * 48.0,
        allow_backtrack=True,
        backtrack_stagnation_threshold=2,
        backtrack_failure_threshold=2,
        back_action_score_penalty=90.0,
        back_score_stagnation_bonus=25.0,
        back_score_failure_bonus=35.0,
        block_login_actions=True,
        block_share_actions=True,
        tap_action_bonus=16.0,
        base_scroll_bonus=4.0,
        scroll_fresh_penalty=14.0,
        scroll_stagnation_bonus=12.0,
        reverse_scroll_penalty=120.0,
        repeat_scroll_penalty=28.0,
        continue_scroll_bonus=10.0,
        post_scroll_non_scroll_bonus=12.0,
    )
    assert action_index is not None
    chosen_action = scrolled_state.observation.action_candidates[action_index]
    assert chosen_action.action_type != "scroll_up"


class _ShareAwareAdapter(BaseUiAdapter):
    def __init__(self) -> None:
        self.state = "home"
        self.states = {
            "home": _node(
                "Column",
                (0, 0, 1080, 2400),
                children=[
                    _node("ImageButton", (930, 40, 1030, 140), resource_id="", text="", clickable=True),
                    _node("Button", (100, 360, 900, 520), resource_id="safe_entry", text="Open Details", clickable=True),
                ],
            ),
            "safe": _node("Column", (0, 0, 1080, 2400), children=[_node("Text", (120, 260, 500, 340), text="Safe")]),
            "share_surface": _node(
                "Column",
                (0, 0, 1080, 2400),
                children=[
                    _node("Button", (80, 1650, 280, 1850), resource_id="wechat_target", text="WeChat", clickable=True),
                    _node("Button", (320, 1650, 520, 1850), resource_id="qq_target", text="QQ", clickable=True),
                ],
            ),
        }
        self.transitions = {
            ("home", "tap:imagebutton"): "share_surface",
            ("home", "tap:safe_entry"): "safe",
        }

    def reset(self) -> None:
        self.state = "home"

    def capture_hierarchy(self):
        payload = dict(self.states[self.state])
        payload["bundleName"] = "mock.app"
        payload["pagePath"] = "pages/Home"
        return payload

    def screen_size(self):
        return (1080, 2400)

    def execute_action(self, action):
        action_key = action.metadata.get("action_key", action.signature)
        next_state = self.transitions.get((self.state, action_key))
        if next_state is None:
            return False
        self.state = next_state
        return True


def test_trace_collector_blocks_share_actions_and_picks_safe_path(tmp_path: Path) -> None:
    collector = UiTraceCollector(
        _ShareAwareAdapter(),
        PureGraphEncoder(GraphEncodingConfig(max_nodes=16, max_actions=8)),
        CollectorConfig(
            output_dir=str(tmp_path),
            max_traces=1,
            max_steps_per_trace=1,
            min_valid_steps=1,
            target_app="mock.app",
        ),
    )
    summaries = collector.collect()
    assert len(summaries) == 1
    steps_text = (tmp_path / "trace_0000" / "steps.jsonl").read_text(encoding="utf-8")
    assert "tap:safe_entry" in steps_text
    assert '"stop_reason": "entered_share_surface"' not in steps_text

