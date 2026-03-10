from importlib import import_module
import json
from pathlib import Path

from harmony_rl_graph.dataset import PREPROCESSED_GRAPH_FILENAME, TRANSITION_FILENAME, load_replay_transitions
from harmony_rl_graph.demo import build_mock_adapter
from harmony_rl_graph.graph_state import GraphEncodingConfig, PureGraphEncoder
from harmony_rl_graph.replay_buffer import PrioritizedReplayBuffer
from harmony_rl_graph.trace_collector import CollectorConfig, UiTraceCollector
from harmony_rl_graph.training_visualization import render_training_artifacts


def _build_records(tmp_path: Path):
    collector = UiTraceCollector(
        build_mock_adapter(),
        PureGraphEncoder(GraphEncodingConfig(max_nodes=32, max_actions=12, include_back_action=True)),
        CollectorConfig(
            output_dir=str(tmp_path),
            max_traces=1,
            max_steps_per_trace=2,
            save_training_data=True,
        ),
    )
    collector.collect()
    return load_replay_transitions(tmp_path)


def test_trace_collector_exports_training_transitions(tmp_path: Path) -> None:
    records = _build_records(tmp_path)
    trace_dir = tmp_path / "trace_0000"
    transitions_path = trace_dir / TRANSITION_FILENAME
    assert transitions_path.exists()
    raw_records = [json.loads(line) for line in transitions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert raw_records
    assert "state_vector" not in raw_records[0]["state"]
    assert (trace_dir / PREPROCESSED_GRAPH_FILENAME).exists()
    assert len(records) == 2
    assert records[0].action_features.shape[0] == 12
    assert records[0].state_vector.ndim == 1
    assert records[0].metadata["action_key"]
    assert records[0].metadata["state_ui_path"].endswith("step_0000_before.json")
    assert records[0].metadata["next_state_ui_path"].endswith("step_0000_after.json")
    assert (trace_dir / "ui" / "step_0000_before.json").exists()
    assert (trace_dir / "ui" / "step_0000_after.json").exists()


def test_prioritized_replay_buffer_samples_and_updates(tmp_path: Path) -> None:
    records = _build_records(tmp_path)
    buffer = PrioritizedReplayBuffer(capacity=16, demo_capacity=16, demo_fraction=0.5)
    for record in records:
        buffer.add(record, is_demo=True)
    batch = buffer.sample(batch_size=2)
    assert len(batch.transitions) >= 1
    assert len(batch.refs) == len(batch.transitions)
    buffer.update_priorities(batch.refs, [1.5] * len(batch.refs))


def test_training_modules_import_without_torch() -> None:
    models = import_module("harmony_rl_graph.models")
    agent = import_module("harmony_rl_graph.agent")
    train = import_module("harmony_rl_graph.train")
    assert hasattr(models, "StateActionQNetwork")
    assert hasattr(agent, "DQFDAgent")
    assert hasattr(train, "build_arg_parser")


def test_training_visualization_generates_summary_and_html(tmp_path: Path) -> None:
    outputs = render_training_artifacts(
        [
            {"global_step": 0, "loss_total": 2.0, "loss_td": 1.2, "loss_bc": 0.8, "loss_margin": 0.1, "td_error_mean": 0.7, "priority_mean": 0.8, "buffer_size": 4, "demo_size": 4},
            {"global_step": 1, "loss_total": 1.8, "loss_td": 1.0, "loss_bc": 0.7, "loss_margin": 0.1, "td_error_mean": 0.6, "priority_mean": 0.7, "buffer_size": 4, "demo_size": 4},
            {"global_step": 2, "loss_total": 1.6, "loss_td": 0.9, "loss_bc": 0.6, "loss_margin": 0.1, "td_error_mean": 0.5, "priority_mean": 0.6, "buffer_size": 4, "demo_size": 4},
        ],
        tmp_path,
        moving_window=2,
    )
    assert (tmp_path / "plots" / "summary.json").exists()
    assert (tmp_path / "plots" / "training_dashboard.html").exists()
    assert outputs