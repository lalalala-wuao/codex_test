from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

from .adapters import BaseUiAdapter, HmDriver2Adapter
from .config_utils import parse_args_with_json_config, save_args_to_json
from .demo import build_mock_adapter
from .graph_encoder import PureGraphEncoder
from .graph_types import ActionCandidate, GraphEncodingConfig
from .logging_utils import configure_logging, get_logger, silence_logger_tree
from .runtime_context import UiChangeDetector, UiRuntimeState, build_runtime_state, looks_like_ad_action

logger = get_logger("harmony_rl_graph.trace_collector")


@dataclass(slots=True)
class CollectorConfig:
    output_dir: str = "trace_output"
    max_traces: int = 3
    max_steps_per_trace: int = 40
    target_app: str | None = None
    target_ability: str | None = None
    save_ui_json_on_new_state: bool = True
    save_screenshot_on_new_state: bool = False
    screenshot_method: str = "snapshot_display"
    settle_sleep_s: float = 0.3
    stagnant_limit: int = 5
    action_cooldown_s: float = 4.0
    prefer_scroll_after_stagnation: bool = True
    min_action_area: float = 48.0 * 48.0
    allow_backtrack: bool = True
    backtrack_stagnation_threshold: int = 2
    backtrack_failure_threshold: int = 2


@dataclass(slots=True)
class TraceSummary:
    trace_id: int
    steps: int
    unique_states: int
    effective_changes: int
    stop_reason: str
    target_app: str | None


class CoverageHeuristicPolicy:
    def __init__(self, target_app: str | None = None) -> None:
        self.target_app = target_app
        self.global_action_counts: Counter[str] = Counter()
        self.global_state_action_counts: Counter[tuple[str, str]] = Counter()
        self.last_action_time: dict[str, float] = {}

    def choose_action(
        self,
        state: UiRuntimeState,
        cooldown_s: float,
        stagnation_steps: int,
        failure_steps: int,
        prefer_scroll_after_stagnation: bool,
        min_action_area: float,
        allow_backtrack: bool,
        backtrack_stagnation_threshold: int,
        backtrack_failure_threshold: int,
    ) -> int | None:
        candidates: list[tuple[float, int]] = []
        back_candidates: list[tuple[float, int]] = []
        now = time.time()
        for index, action in enumerate(state.observation.action_candidates):
            action_key = action.metadata.get("action_key", action.signature)
            if action.action_type == "back":
                if allow_backtrack and (stagnation_steps >= backtrack_stagnation_threshold or failure_steps >= backtrack_failure_threshold):
                    score = 1000.0 + 10.0 * stagnation_steps + 15.0 * failure_steps
                    back_candidates.append((score, index))
                continue
            if looks_like_ad_action(action, self.target_app):
                continue
            x1, y1, x2, y2 = action.bounds
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if action.action_type == "tap" and area < min_action_area:
                continue
            score = 0.0
            score += 100.0 / (1 + self.global_action_counts[action_key])
            score += 30.0 / (1 + self.global_state_action_counts[(state.observation.fingerprint, action_key)])
            if action.action_type.startswith("scroll_"):
                score += 20.0
                if prefer_scroll_after_stagnation and stagnation_steps > 0:
                    score += 12.0 * stagnation_steps
            if action.metadata.get("bundle_name") and self.target_app and action.metadata.get("bundle_name") != self.target_app:
                score -= 10000.0
            last_ts = self.last_action_time.get(action_key)
            if last_ts is not None and now - last_ts < cooldown_s:
                score -= 80.0
            if stagnation_steps == 0 and action.action_type.startswith("scroll_"):
                score -= 5.0
            if action.action_type == "tap":
                score += 5.0
            candidates.append((score, index))
        if not candidates:
            if allow_backtrack and back_candidates:
                back_candidates.sort(key=lambda item: (-item[0], item[1]))
                return back_candidates[0][1]
            return None
        if back_candidates:
            back_candidates.sort(key=lambda item: (-item[0], item[1]))
            return back_candidates[0][1]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return candidates[0][1]

    def update(self, state: UiRuntimeState, action: ActionCandidate) -> None:
        action_key = action.metadata.get("action_key", action.signature)
        self.global_action_counts[action_key] += 1
        self.global_state_action_counts[(state.observation.fingerprint, action_key)] += 1
        self.last_action_time[action_key] = time.time()


class UiTraceCollector:
    def __init__(
        self,
        adapter: BaseUiAdapter,
        encoder: PureGraphEncoder,
        config: CollectorConfig | None = None,
    ) -> None:
        self.adapter = adapter
        self.encoder = encoder
        self.config = config or CollectorConfig()
        self.policy = CoverageHeuristicPolicy(self.config.target_app)
        self.change_detector = UiChangeDetector()
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def collect(self) -> list[TraceSummary]:
        summaries: list[TraceSummary] = []
        logger.info(
            "collector start traces=%d steps_per_trace=%d target_app=%s output=%s",
            self.config.max_traces,
            self.config.max_steps_per_trace,
            self.config.target_app,
            self.output_dir,
        )
        for trace_id in range(self.config.max_traces):
            summaries.append(self.collect_trace(trace_id))
        logger.info("collector finished traces=%d", len(summaries))
        return summaries

    def collect_trace(self, trace_id: int) -> TraceSummary:
        trace_dir = self.output_dir / f"trace_{trace_id:04d}"
        trace_dir.mkdir(parents=True, exist_ok=True)
        steps_path = trace_dir / "steps.jsonl"
        screens_dir = trace_dir / "screens"
        ui_dir = trace_dir / "ui"
        screens_dir.mkdir(exist_ok=True)
        ui_dir.mkdir(exist_ok=True)

        self.adapter.reset()
        self._ensure_target_app()
        state = self._capture_state()
        seen_states = {state.observation.fingerprint}
        effective_changes = 0
        stagnation_steps = 0
        failure_steps = 0
        stop_reason = "max_steps"

        logger.info(
            "trace=%04d start app=%s page=%s fingerprint=%s actions=%d",
            trace_id,
            state.context.bundle_name,
            state.context.page_path,
            state.observation.fingerprint,
            int(state.observation.action_mask.sum()),
        )
        with steps_path.open("w", encoding="utf-8") as handle:
            for step in range(self.config.max_steps_per_trace):
                action_index = self.policy.choose_action(
                    state,
                    cooldown_s=self.config.action_cooldown_s,
                    stagnation_steps=stagnation_steps,
                    failure_steps=failure_steps,
                    prefer_scroll_after_stagnation=self.config.prefer_scroll_after_stagnation,
                    min_action_area=self.config.min_action_area,
                    allow_backtrack=self.config.allow_backtrack,
                    backtrack_stagnation_threshold=self.config.backtrack_stagnation_threshold,
                    backtrack_failure_threshold=self.config.backtrack_failure_threshold,
                )
                if action_index is None:
                    stop_reason = "no_usable_actions"
                    logger.info("trace=%04d stop step=%d reason=%s", trace_id, step, stop_reason)
                    break
                action = state.observation.action_candidates[action_index]
                action_key = action.metadata.get("action_key", action.signature)
                logger.info(
                    "trace=%04d step=%02d action=%s app=%s page=%s stagnation=%d failures=%d",
                    trace_id,
                    step,
                    action_key,
                    state.context.bundle_name,
                    state.context.page_path,
                    stagnation_steps,
                    failure_steps,
                )
                self.policy.update(state, action)
                success = self.adapter.execute_action(action)
                time.sleep(self.config.settle_sleep_s)
                current_app_before_guard = self.adapter.current_app()
                if self.config.target_app and current_app_before_guard not in {None, self.config.target_app}:
                    stop_reason = "left_target_app"
                    logger.warning(
                        "trace=%04d step=%02d left target app before recapture current_app=%s target_app=%s",
                        trace_id,
                        step,
                        current_app_before_guard,
                        self.config.target_app,
                    )
                    self._write_step(handle, trace_id, step, state, action, success, None, None, stop_reason)
                    break
                next_state = self._capture_state()
                assessment = self.change_detector.assess(state, next_state, action, self.config.target_app)
                if assessment.left_target_app:
                    stop_reason = "left_target_app"
                elif not success:
                    stagnation_steps += 1
                    failure_steps += 1
                    if failure_steps >= self.config.stagnant_limit:
                        stop_reason = "action_failed"
                elif not assessment.effective_changed:
                    stagnation_steps += 1
                    failure_steps = 0
                    if stagnation_steps >= self.config.stagnant_limit:
                        stop_reason = "stagnant"
                else:
                    effective_changes += 1
                    stagnation_steps = 0
                    failure_steps = 0
                    seen_states.add(next_state.observation.fingerprint)

                screenshot_path = None
                ui_path = None
                if assessment.effective_changed and self.config.save_screenshot_on_new_state:
                    screenshot_path = str(screens_dir / f"step_{step:04d}.png")
                    screenshot_path = self.adapter.capture_screenshot(screenshot_path, method=self.config.screenshot_method)
                if assessment.effective_changed and self.config.save_ui_json_on_new_state:
                    ui_path = str(ui_dir / f"step_{step:04d}.json")
                    Path(ui_path).write_text(json.dumps(next_state.hierarchy, ensure_ascii=False, indent=2), encoding="utf-8")

                logger.info(
                    "trace=%04d step=%02d success=%s effective_changed=%s reason=%s next_app=%s next_page=%s next_stagnation=%d next_failures=%d",
                    trace_id,
                    step,
                    success,
                    assessment.effective_changed,
                    assessment.reason,
                    next_state.context.bundle_name,
                    next_state.context.page_path,
                    stagnation_steps,
                    failure_steps,
                )
                self._write_step(handle, trace_id, step, state, action, success, next_state, assessment, stop_reason, screenshot_path, ui_path)
                state = next_state
                if stop_reason != "max_steps":
                    logger.info("trace=%04d stop step=%d reason=%s", trace_id, step, stop_reason)
                    break

        summary = TraceSummary(
            trace_id=trace_id,
            steps=sum(1 for _ in steps_path.open("r", encoding="utf-8")),
            unique_states=len(seen_states),
            effective_changes=effective_changes,
            stop_reason=stop_reason,
            target_app=self.config.target_app,
        )
        logger.info("trace=%04d summary=%s", trace_id, asdict(summary))
        return summary

    def _capture_state(self) -> UiRuntimeState:
        hierarchy = self.adapter.capture_hierarchy()
        observation = self.encoder.encode(hierarchy, screen_size=self.adapter.screen_size())
        return build_runtime_state(hierarchy, observation)

    def _ensure_target_app(self) -> None:
        if not self.config.target_app:
            return
        current_app = self.adapter.current_app()
        if current_app == self.config.target_app:
            return
        logger.info("collector reactivate target app current_app=%s target_app=%s", current_app, self.config.target_app)
        self.adapter.activate_app(self.config.target_app, self.config.target_ability)

    def _write_step(
        self,
        handle: Any,
        trace_id: int,
        step: int,
        state: UiRuntimeState,
        action: ActionCandidate,
        success: bool,
        next_state: UiRuntimeState | None,
        assessment: Any,
        stop_reason: str,
        screenshot_path: str | None = None,
        ui_path: str | None = None,
    ) -> None:
        payload = {
            "trace_id": trace_id,
            "step": step,
            "timestamp": time.time(),
            "app_before": state.context.bundle_name,
            "page_before": state.context.page_path,
            "fingerprint_before": state.observation.fingerprint,
            "coarse_fingerprint_before": state.observation.coarse_fingerprint,
            "action_type": action.action_type,
            "action_key": action.metadata.get("action_key", action.signature),
            "action_metadata": action.metadata,
            "success": success,
            "stop_reason": stop_reason,
            "screenshot_path": screenshot_path,
            "ui_path": ui_path,
        }
        if next_state is not None and assessment is not None:
            payload.update(
                {
                    "app_after": next_state.context.bundle_name,
                    "page_after": next_state.context.page_path,
                    "fingerprint_after": next_state.observation.fingerprint,
                    "coarse_fingerprint_after": next_state.observation.coarse_fingerprint,
                    "raw_changed": assessment.raw_changed,
                    "effective_changed": assessment.effective_changed,
                    "change_reason": assessment.reason,
                    "left_target_app": assessment.left_target_app,
                    "action_jaccard": assessment.action_jaccard,
                    "node_jaccard": assessment.node_jaccard,
                    "new_action_count": assessment.new_action_count,
                    "new_node_count": assessment.new_node_count,
                }
            )
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect offline UI traces")
    parser.add_argument("--config", help="Load runtime config from JSON file")
    parser.add_argument("--save-config", help="Save resolved runtime config to JSON file")
    parser.add_argument("--mode", choices=("mock", "device"), default="mock")
    parser.add_argument("--bundle", help="Target HarmonyOS bundle name")
    parser.add_argument("--ability", help="Target HarmonyOS ability name")
    parser.add_argument("--width", type=int, default=1216)
    parser.add_argument("--height", type=int, default=2688)
    parser.add_argument("--traces", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", default="trace_output")
    parser.add_argument("--save-ui-json", action="store_true")
    parser.add_argument("--save-screenshot", action="store_true")
    parser.add_argument("--log-level", default="INFO", help="Python logging level")
    return parser


def build_device_adapter(args: argparse.Namespace) -> HmDriver2Adapter:
    from hmdriver2.driver import Driver

    silence_logger_tree("hmdriver2")
    driver = Driver()
    return HmDriver2Adapter(
        driver=driver,
        screen_size=(args.width, args.height),
        target_app=args.bundle,
        target_ability=args.ability,
    )


def main() -> None:
    args = parse_args_with_json_config(build_arg_parser())
    configure_logging(args.log_level)
    if args.save_config:
        saved_path = save_args_to_json(args, args.save_config)
        logger.info("saved collector config to %s", saved_path)
    if args.mode == "device" and not args.bundle:
        raise SystemExit("device mode requires --bundle")
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=96, max_actions=24, include_back_action=True))
    adapter: BaseUiAdapter = build_mock_adapter() if args.mode == "mock" else build_device_adapter(args)
    collector = UiTraceCollector(
        adapter,
        encoder,
        CollectorConfig(
            output_dir=args.out,
            max_traces=args.traces,
            max_steps_per_trace=args.steps,
            target_app=args.bundle,
            target_ability=args.ability,
            save_ui_json_on_new_state=args.save_ui_json,
            save_screenshot_on_new_state=args.save_screenshot,
        ),
    )
    summaries = collector.collect()
    for summary in summaries:
        print(asdict(summary))


if __name__ == "__main__":
    main()
