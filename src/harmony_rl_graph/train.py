from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from .agent import AgentConfig, DQFDAgent
from .config_utils import parse_args_with_json_config, save_args_to_json
from .dataset import load_replay_transitions
from .graph_types import GraphEncodingConfig
from .logging_utils import configure_logging, get_logger
from .replay_buffer import PrioritizedReplayBuffer
from .training_visualization import render_training_artifacts

logger = get_logger("harmony_rl_graph.train")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline BC / DQfD training for HarmonyOS UI traces")
    parser.add_argument("--config", help="Load runtime config from JSON file")
    parser.add_argument("--save-config", help="Save resolved runtime config to JSON file")
    parser.add_argument("--input", default="trace_output", help="Trace root directory containing trace_*/transitions.jsonl")
    parser.add_argument("--out", default="artifacts/train_run", help="Output directory for checkpoints and metrics")
    parser.add_argument("--algo", choices=("bc", "dqfd"), default="bc")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--demo-ratio", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--use-graph-encoder", action="store_true")
    parser.add_argument("--screen-width", type=int, default=1216, help="Screen width used for offline preprocessing from raw UI JSON")
    parser.add_argument("--screen-height", type=int, default=2688, help="Screen height used for offline preprocessing from raw UI JSON")
    parser.add_argument("--max-nodes", type=int, default=96, help="Encoder max_nodes for offline preprocessing")
    parser.add_argument("--max-actions", type=int, default=24, help="Encoder max_actions for offline preprocessing")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target-update-interval", type=int, default=32)
    parser.add_argument("--demo-margin", type=float, default=0.8)
    parser.add_argument("--td-loss-weight", type=float, default=0.5)
    parser.add_argument("--bc-loss-weight", type=float, default=1.0)
    parser.add_argument("--margin-loss-weight", type=float, default=1.0)
    parser.add_argument("--reward-clip-abs", type=float, default=5.0)
    parser.add_argument("--priority-clip-abs", type=float, default=5.0)
    parser.add_argument("--td-huber-delta", type=float, default=1.0)
    parser.add_argument("--bc-pretrain-steps", type=int, default=50, help="Warm-start BC updates before DQfD TD learning")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--no-plots", action="store_true", help="Skip training plot generation")
    parser.add_argument("--plot-moving-window", type=int, default=5, help="Moving average window for training plots")
    return parser


def _save_metrics(path: Path, metrics: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in metrics:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args_with_json_config(build_arg_parser())
    configure_logging(args.log_level)
    if args.save_config:
        saved_path = save_args_to_json(args, args.save_config)
        logger.info("saved training config to %s", saved_path)

    transitions = load_replay_transitions(
        args.input,
        include_graph=args.use_graph_encoder,
        screen_size=(args.screen_width, args.screen_height),
        encoding_config=GraphEncodingConfig(max_nodes=args.max_nodes, max_actions=args.max_actions, include_back_action=True),
    )
    if not transitions:
        raise SystemExit(f"no transitions found under {args.input}; rerun collector with --save-training-data")

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    checkpoint_path = output_dir / "checkpoint.pt"

    buffer = PrioritizedReplayBuffer(
        capacity=max(1024, len(transitions)),
        demo_capacity=max(1024, len(transitions)),
        demo_fraction=args.demo_ratio,
    )
    for transition in transitions:
        buffer.add(transition, is_demo=True)

    sample = transitions[0]
    node_feature_dim = None
    if args.use_graph_encoder:
        if not sample.state_graph or "node_features" not in sample.state_graph:
            raise SystemExit("graph encoder mode requires collector transitions with serialized graph tensors")
        node_feature_dim = int(sample.state_graph["node_features"].shape[-1])

    try:
        agent = DQFDAgent(
            state_vector_dim=int(sample.state_vector.shape[-1]),
            action_feature_dim=int(sample.action_features.shape[-1]),
            node_feature_dim=node_feature_dim,
            config=AgentConfig(
                gamma=args.gamma,
                learning_rate=args.learning_rate,
                target_update_interval=args.target_update_interval,
                demo_margin=args.demo_margin,
                td_loss_weight=args.td_loss_weight,
                bc_loss_weight=args.bc_loss_weight,
                margin_loss_weight=args.margin_loss_weight,
                reward_clip_abs=args.reward_clip_abs,
                priority_clip_abs=args.priority_clip_abs,
                td_huber_delta=args.td_huber_delta,
                use_graph_encoder=args.use_graph_encoder,
            ),
            device=args.device,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    metrics: list[dict[str, Any]] = []
    global_step = 0
    if args.algo == "dqfd" and args.bc_pretrain_steps > 0:
        logger.info("starting BC warm-start steps=%d", args.bc_pretrain_steps)
        for warm_step in range(args.bc_pretrain_steps):
            batch = buffer.sample(args.batch_size, demo_ratio=1.0)
            if not batch.transitions:
                break
            step_metrics = agent.update(batch, bc_only=True)
            record = {
                "epoch": -1,
                "step": warm_step,
                "global_step": global_step,
                "algo": "bc_warmstart",
                "buffer_size": len(buffer),
                "demo_size": buffer.demo_size,
                **step_metrics,
            }
            metrics.append(record)
            global_step += 1
        logger.info("finished BC warm-start steps=%d", min(args.bc_pretrain_steps, global_step))
    for epoch in range(args.epochs):
        for local_step in range(args.steps_per_epoch):
            batch = buffer.sample(args.batch_size, demo_ratio=args.demo_ratio)
            if not batch.transitions:
                continue
            step_metrics = agent.update(batch, bc_only=args.algo == "bc")
            if args.algo == "dqfd":
                priorities = agent.priority_from_batch(batch)
                buffer.update_priorities(batch.refs, priorities)
            record = {
                "epoch": epoch,
                "step": local_step,
                "global_step": global_step,
                "algo": args.algo,
                "buffer_size": len(buffer),
                "demo_size": buffer.demo_size,
                **step_metrics,
            }
            metrics.append(record)
            global_step += 1
            if global_step % 10 == 0:
                logger.info("train step=%d loss_total=%.4f loss_td=%.4f loss_bc=%.4f loss_margin=%.4f", global_step, record.get("loss_total", 0.0), record.get("loss_td", 0.0), record.get("loss_bc", 0.0), record.get("loss_margin", 0.0))

    _save_metrics(metrics_path, metrics)
    import torch  # local import so the module stays importable without torch until runtime

    torch.save(
        {
            "online_net": agent.online_net.state_dict(),
            "target_net": agent.target_net.state_dict(),
            "agent_config": asdict(agent.config),
            "train_args": vars(args),
            "metrics_path": str(metrics_path),
        },
        checkpoint_path,
    )
    if not args.no_plots:
        render_training_artifacts(metrics, output_dir, moving_window=args.plot_moving_window, logger=logger)
    logger.info("saved checkpoint to %s", checkpoint_path)
    logger.info("saved metrics to %s", metrics_path)


if __name__ == "__main__":
    main()

