from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

from .adapters import BaseUiAdapter, HmDriver2Adapter
from .config_utils import parse_args_with_json_config, save_args_to_json
from .dataset import TRANSITION_FILENAME, serialize_transition
from .demo import build_mock_adapter
from .graph_encoder import PureGraphEncoder
from .graph_types import ActionCandidate, GraphEncodingConfig
from .logging_utils import configure_logging, get_logger, silence_logger_tree
from .runtime_context import UiChangeAssessment, UiChangeDetector, UiRuntimeState, build_runtime_state, looks_like_ad_action, looks_like_login_action, looks_like_share_action

logger = get_logger("harmony_rl_graph.trace_collector")


@dataclass(slots=True)
class CollectorConfig:
    output_dir: str = "trace_output"
    max_traces: int = 3
    max_steps_per_trace: int = 40
    min_valid_steps_ratio: float = 0.9
    min_valid_steps: int | None = None
    max_collection_attempts_multiplier: int = 5
    keep_invalid_traces: bool = False
    target_app: str | None = None
    target_ability: str | None = None
    save_ui_json_on_new_state: bool = True
    save_screenshot_on_new_state: bool = False
    save_training_data: bool = False
    training_data_filename: str = TRANSITION_FILENAME
    training_include_graph: bool = True
    defer_training_preprocessing: bool = True
    save_step_ui_json_with_training_data: bool = True
    screenshot_method: str = "snapshot_display"
    settle_sleep_s: float = 0.3
    stagnant_limit: int = 5
    action_cooldown_s: float = 4.0
    prefer_scroll_after_stagnation: bool = True
    min_action_area: float = 48.0 * 48.0
    tap_action_bonus: float = 16.0
    base_scroll_bonus: float = 4.0
    scroll_fresh_penalty: float = 14.0
    scroll_stagnation_bonus: float = 12.0
    reverse_scroll_penalty: float = 120.0
    repeat_scroll_penalty: float = 28.0
    continue_scroll_bonus: float = 10.0
    post_scroll_non_scroll_bonus: float = 12.0
    allow_backtrack: bool = True
    backtrack_stagnation_threshold: int = 2
    backtrack_failure_threshold: int = 2
    back_action_score_penalty: float = 90.0
    back_score_stagnation_bonus: float = 25.0
    back_score_failure_bonus: float = 35.0
    back_reward_penalty: float = -0.35
    back_exit_target_app_penalty: float = -12.0
    block_login_actions: bool = True
    block_share_actions: bool = True
    login_page_penalty: float = -8.0
    share_surface_penalty: float = -6.0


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
        self.recent_action_keys: deque[str] = deque(maxlen=6)
        self.last_action_info: dict[str, Any] | None = None
        self.last_action_success: bool = True
        self.last_action_effective_changed: bool = False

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
        back_action_score_penalty: float,
        back_score_stagnation_bonus: float,
        back_score_failure_bonus: float,
        block_login_actions: bool,
        block_share_actions: bool,
        tap_action_bonus: float,
        base_scroll_bonus: float,
        scroll_fresh_penalty: float,
        scroll_stagnation_bonus: float,
        reverse_scroll_penalty: float,
        repeat_scroll_penalty: float,
        continue_scroll_bonus: float,
        post_scroll_non_scroll_bonus: float,
    ) -> int | None:
        candidates: list[tuple[float, int]] = []
        now = time.time()
        filtered_indices: list[int] = []
        screen_size = tuple(int(value) for value in state.observation.metadata.get("screen_size", (0, 0)))
        for index, action in enumerate(state.observation.action_candidates):
            if action.action_type != "back" and looks_like_ad_action(action, self.target_app):
                continue
            if action.action_type != "back" and block_login_actions and looks_like_login_action(action):
                continue
            if action.action_type != "back" and block_share_actions and looks_like_share_action(action, screen_size=screen_size):
                continue
            x1, y1, x2, y2 = action.bounds
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if action.action_type == "tap" and area < min_action_area:
                continue
            if action.action_type == "back" and not allow_backtrack:
                continue
            filtered_indices.append(index)

        if not filtered_indices:
            return None

        has_non_scroll_actions = any(
            state.observation.action_candidates[index].action_type not in {"back"}
            and not state.observation.action_candidates[index].action_type.startswith("scroll_")
            for index in filtered_indices
        )
        for index in filtered_indices:
            action = state.observation.action_candidates[index]
            action_key = action.metadata.get("action_key", action.signature)
            score = 0.0
            score += 100.0 / (1 + self.global_action_counts[action_key])
            score += 30.0 / (1 + self.global_state_action_counts[(state.observation.fingerprint, action_key)])
            if action.action_type.startswith("scroll_"):
                score += base_scroll_bonus
                if prefer_scroll_after_stagnation and stagnation_steps > 0:
                    score += scroll_stagnation_bonus * stagnation_steps
                else:
                    score -= scroll_fresh_penalty
                if has_non_scroll_actions and stagnation_steps == 0:
                    score -= scroll_fresh_penalty * 0.8
                if self._is_reverse_scroll(action):
                    score -= reverse_scroll_penalty
                    if stagnation_steps > 0:
                        score += min(reverse_scroll_penalty * 0.5, scroll_stagnation_bonus * stagnation_steps)
                if self._is_same_scroll_target(action):
                    if self.last_action_effective_changed and self.last_action_success:
                        score += continue_scroll_bonus
                    else:
                        score -= repeat_scroll_penalty
            if action.action_type == "back":
                score -= back_action_score_penalty
                if stagnation_steps >= backtrack_stagnation_threshold:
                    score += back_score_stagnation_bonus * stagnation_steps
                if failure_steps >= backtrack_failure_threshold:
                    score += back_score_failure_bonus * failure_steps
            if action.metadata.get("bundle_name") and self.target_app and action.metadata.get("bundle_name") != self.target_app:
                score -= 10000.0
            last_ts = self.last_action_time.get(action_key)
            if last_ts is not None and now - last_ts < cooldown_s:
                score -= 80.0
            if action_key in self.recent_action_keys:
                score -= 8.0 * self.recent_action_keys.count(action_key)
            if action.action_type == "tap":
                score += tap_action_bonus
                if self.last_action_info and self.last_action_info.get("action_type", "").startswith("scroll_"):
                    score += post_scroll_non_scroll_bonus
            candidates.append((score, index))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return candidates[0][1]

    def update(self, state: UiRuntimeState, action: ActionCandidate) -> None:
        action_key = action.metadata.get("action_key", action.signature)
        self.global_action_counts[action_key] += 1
        self.global_state_action_counts[(state.observation.fingerprint, action_key)] += 1
        self.last_action_time[action_key] = time.time()
        self.recent_action_keys.append(action_key)
        self.last_action_info = self._action_info(action)
        self.last_action_success = True
        self.last_action_effective_changed = False

    def observe_outcome(self, action: ActionCandidate, success: bool, effective_changed: bool) -> None:
        if self.last_action_info is None:
            self.last_action_info = self._action_info(action)
        self.last_action_success = success
        self.last_action_effective_changed = effective_changed

    def _action_info(self, action: ActionCandidate) -> dict[str, Any]:
        return {
            "action_type": action.action_type,
            "action_key": action.metadata.get("action_key", action.signature),
            "scroll_target": self._scroll_target(action),
        }

    def _scroll_target(self, action: ActionCandidate) -> str:
        if not action.action_type.startswith("scroll_"):
            return ""
        return str(
            action.metadata.get("resource_id")
            or action.metadata.get("label")
            or action.metadata.get("template_key")
            or action.metadata.get("action_key", action.signature)
        )

    def _is_reverse_scroll(self, action: ActionCandidate) -> bool:
        if not action.action_type.startswith("scroll_") or self.last_action_info is None:
            return False
        last_type = str(self.last_action_info.get("action_type", ""))
        if not last_type.startswith("scroll_"):
            return False
        if self.last_action_info.get("scroll_target") != self._scroll_target(action):
            return False
        reverse_pairs = {
            ("scroll_up", "scroll_down"),
            ("scroll_down", "scroll_up"),
            ("scroll_left", "scroll_right"),
            ("scroll_right", "scroll_left"),
        }
        return (last_type, action.action_type) in reverse_pairs

    def _is_same_scroll_target(self, action: ActionCandidate) -> bool:
        if not action.action_type.startswith("scroll_") or self.last_action_info is None:
            return False
        return (
            self.last_action_info.get("action_type") == action.action_type
            and self.last_action_info.get("scroll_target") == self._scroll_target(action)
        )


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
        if self.config.save_training_data and self.config.defer_training_preprocessing and not self.config.save_step_ui_json_with_training_data:
            raise ValueError("deferred training preprocessing requires step-level raw UI JSON snapshots")
        self.policy = CoverageHeuristicPolicy(self.config.target_app)
        self.change_detector = UiChangeDetector()
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def collect(self) -> list[TraceSummary]:
        summaries: list[TraceSummary] = []
        attempts = 0
        min_valid_steps = self._min_valid_steps()
        max_attempts = max(self.config.max_traces, self.config.max_traces * max(1, self.config.max_collection_attempts_multiplier))
        logger.info(
            "collector start traces=%d steps_per_trace=%d min_valid_steps=%d target_app=%s output=%s max_attempts=%d",
            self.config.max_traces,
            self.config.max_steps_per_trace,
            min_valid_steps,
            self.config.target_app,
            self.output_dir,
            max_attempts,
        )
        while len(summaries) < self.config.max_traces and attempts < max_attempts:
            trace_id = len(summaries)
            summary = self.collect_trace(trace_id)
            attempts += 1
            if summary.steps < min_valid_steps:
                logger.warning(
                    "discard short trace trace_id=%04d steps=%d min_valid_steps=%d attempt=%d/%d",
                    trace_id,
                    summary.steps,
                    min_valid_steps,
                    attempts,
                    max_attempts,
                )
                self._handle_invalid_trace(trace_id)
                continue
            summaries.append(summary)
        if len(summaries) < self.config.max_traces:
            logger.warning(
                "collector finished early valid_traces=%d requested=%d attempts=%d max_attempts=%d",
                len(summaries),
                self.config.max_traces,
                attempts,
                max_attempts,
            )
        logger.info("collector finished traces=%d attempts=%d", len(summaries), attempts)
        return summaries

    def _min_valid_steps(self) -> int:
        if self.config.min_valid_steps is not None:
            return max(1, int(self.config.min_valid_steps))
        return max(1, int(math.ceil(self.config.max_steps_per_trace * self.config.min_valid_steps_ratio)))

    def _handle_invalid_trace(self, trace_id: int) -> None:
        trace_dir = self.output_dir / f"trace_{trace_id:04d}"
        if self.config.keep_invalid_traces:
            invalid_dir = self.output_dir / "discarded_traces"
            invalid_dir.mkdir(parents=True, exist_ok=True)
            target_dir = invalid_dir / f"trace_{trace_id:04d}_{int(time.time() * 1000)}"
            if target_dir.exists():
                shutil.rmtree(target_dir)
            if trace_dir.exists():
                trace_dir.replace(target_dir)
            return
        if trace_dir.exists():
            shutil.rmtree(trace_dir)

    def collect_trace(self, trace_id: int) -> TraceSummary:
        trace_dir = self.output_dir / f"trace_{trace_id:04d}"
        if trace_dir.exists():
            shutil.rmtree(trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
        steps_path = trace_dir / "steps.jsonl"
        transitions_path = trace_dir / self.config.training_data_filename
        screens_dir = trace_dir / "screens"
        ui_dir = trace_dir / "ui"
        screens_dir.mkdir(exist_ok=True)
        ui_dir.mkdir(exist_ok=True)

        self.adapter.reset()
        state = self._capture_state()
        state = self._ensure_target_app_state(state)
        seen_states = {state.observation.fingerprint}
        reward_states = {state.observation.fingerprint}
        reward_pages = {state.context.page_path} if state.context.page_path else set()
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
        with steps_path.open("w", encoding="utf-8") as steps_handle:
            transition_handle = transitions_path.open("w", encoding="utf-8") if self.config.save_training_data else None
            try:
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
                        back_action_score_penalty=self.config.back_action_score_penalty,
                        back_score_stagnation_bonus=self.config.back_score_stagnation_bonus,
                        back_score_failure_bonus=self.config.back_score_failure_bonus,
                        block_login_actions=self.config.block_login_actions,
                        block_share_actions=self.config.block_share_actions,
                        tap_action_bonus=self.config.tap_action_bonus,
                        base_scroll_bonus=self.config.base_scroll_bonus,
                        scroll_fresh_penalty=self.config.scroll_fresh_penalty,
                        scroll_stagnation_bonus=self.config.scroll_stagnation_bonus,
                        reverse_scroll_penalty=self.config.reverse_scroll_penalty,
                        repeat_scroll_penalty=self.config.repeat_scroll_penalty,
                        continue_scroll_bonus=self.config.continue_scroll_bonus,
                        post_scroll_non_scroll_bonus=self.config.post_scroll_non_scroll_bonus,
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
                    ui_before_path = self._save_ui_json_snapshot(ui_dir, step, "before", state.hierarchy) if self._should_save_step_ui_json() else None
                    self.policy.update(state, action)
                    success = self.adapter.execute_action(action)
                    time.sleep(self.config.settle_sleep_s)
                    next_state = self._capture_state()
                    ui_after_path = self._save_ui_json_snapshot(ui_dir, step, "after", next_state.hierarchy) if self._should_save_step_ui_json() else None
                    assessment = self.change_detector.assess(state, next_state, action, self.config.target_app)
                    next_stagnation = stagnation_steps
                    next_failures = failure_steps
                    if assessment.left_target_app:
                        stop_reason = "left_target_app"
                    elif assessment.entered_login_page:
                        stop_reason = "entered_login_page"
                    elif assessment.entered_share_surface:
                        stop_reason = "entered_share_surface"
                    elif not success:
                        next_stagnation += 1
                        next_failures += 1
                        if next_failures >= self.config.stagnant_limit:
                            stop_reason = "action_failed"
                    elif not assessment.effective_changed:
                        next_stagnation += 1
                        next_failures = 0
                        if next_stagnation >= self.config.stagnant_limit:
                            stop_reason = "stagnant"
                    else:
                        effective_changes += 1
                        next_stagnation = 0
                        next_failures = 0
                        seen_states.add(next_state.observation.fingerprint)

                    reward_total, reward_components = self._compute_proxy_reward(
                        next_fingerprint=next_state.observation.fingerprint,
                        next_page=next_state.context.page_path,
                        left_target_app=assessment.left_target_app,
                        entered_login_page=assessment.entered_login_page,
                        entered_share_surface=assessment.entered_share_surface,
                        success=success,
                        effective_changed=assessment.effective_changed,
                        stagnation_steps=next_stagnation,
                        reward_states=reward_states,
                        reward_pages=reward_pages,
                        action_type=action.action_type,
                    )

                    screenshot_path = None
                    ui_after_export_path = ui_after_path
                    if assessment.effective_changed and self.config.save_screenshot_on_new_state:
                        screenshot_path = str(screens_dir / f"step_{step:04d}.png")
                        screenshot_path = self.adapter.capture_screenshot(screenshot_path, method=self.config.screenshot_method)
                    if ui_after_export_path is None and assessment.effective_changed and self.config.save_ui_json_on_new_state:
                        ui_after_export_path = str(ui_dir / f"step_{step:04d}.json")
                        Path(ui_after_export_path).write_text(json.dumps(next_state.hierarchy, ensure_ascii=False, indent=2), encoding="utf-8")

                    self.policy.observe_outcome(action, success=success, effective_changed=assessment.effective_changed)
                    logger.info(
                        "trace=%04d step=%02d success=%s effective_changed=%s reason=%s reward=%.2f next_app=%s next_page=%s next_stagnation=%d next_failures=%d",
                        trace_id,
                        step,
                        success,
                        assessment.effective_changed,
                        assessment.reason,
                        reward_total,
                        next_state.context.bundle_name,
                        next_state.context.page_path,
                        next_stagnation,
                        next_failures,
                    )
                    self._write_step(
                        steps_handle,
                        trace_id,
                        step,
                        state,
                        action,
                        success,
                        next_state,
                        assessment,
                        stop_reason,
                        screenshot_path=screenshot_path,
                        ui_before_path=ui_before_path,
                        ui_after_path=ui_after_export_path,
                        reward_total=reward_total,
                        reward_components=reward_components,
                    )

                    if transition_handle is not None:
                        transition_record = serialize_transition(
                            trace_id=trace_id,
                            step=step,
                            state=state,
                            action=action,
                            action_index=action_index,
                            reward=reward_total,
                            reward_components=reward_components,
                            success=success,
                            next_state=next_state,
                            assessment=assessment,
                            done=stop_reason != "max_steps" or step + 1 >= self.config.max_steps_per_trace,
                            include_graph=self.config.training_include_graph,
                            include_observation_payload=not self.config.defer_training_preprocessing,
                            extra_metadata={
                                "stagnation_steps": next_stagnation,
                                "failure_steps": next_failures,
                                "trace_stop_reason": stop_reason,
                                "state_ui_path": ui_before_path,
                                "next_state_ui_path": ui_after_export_path,
                                "screen_size": list(self.adapter.screen_size()),
                                "encoding_config": asdict(self.encoder.config),
                            },
                        )
                        transition_handle.write(json.dumps(transition_record, ensure_ascii=False) + "\n")

                    state = next_state
                    stagnation_steps = next_stagnation
                    failure_steps = next_failures
                    if stop_reason != "max_steps":
                        logger.info("trace=%04d stop step=%d reason=%s", trace_id, step, stop_reason)
                        break
            finally:
                if transition_handle is not None:
                    transition_handle.close()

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

    def _should_save_step_ui_json(self) -> bool:
        return self.config.save_training_data and self.config.save_step_ui_json_with_training_data

    def _save_ui_json_snapshot(self, ui_dir: Path, step: int, phase: str, hierarchy: dict[str, Any] | list[Any]) -> str:
        path = ui_dir / f"step_{step:04d}_{phase}.json"
        path.write_text(json.dumps(hierarchy, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)

    def _capture_state(self) -> UiRuntimeState:
        hierarchy = self.adapter.capture_hierarchy()
        observation = self.encoder.encode(hierarchy, screen_size=self.adapter.screen_size())
        return build_runtime_state(hierarchy, observation)

    def _resolve_current_app(self, state: UiRuntimeState | None = None) -> str | None:
        if state is not None and state.context.bundle_name:
            return state.context.bundle_name
        hierarchy = state.hierarchy if state is not None else None
        try:
            return self.adapter.current_app(hierarchy)
        except TypeError:
            return self.adapter.current_app()

    def _ensure_target_app_state(self, state: UiRuntimeState) -> UiRuntimeState:
        if not self.config.target_app:
            return state
        current_app = self._resolve_current_app(state)
        if current_app == self.config.target_app:
            return state
        logger.info("collector reactivate target app current_app=%s target_app=%s", current_app, self.config.target_app)
        self.adapter.activate_app(self.config.target_app, self.config.target_ability)
        return self._capture_state()

    def _compute_proxy_reward(
        self,
        next_fingerprint: str,
        next_page: str,
        left_target_app: bool,
        entered_login_page: bool,
        entered_share_surface: bool,
        success: bool,
        effective_changed: bool,
        stagnation_steps: int,
        reward_states: set[str],
        reward_pages: set[str],
        action_type: str,
    ) -> tuple[float, dict[str, float]]:
        components = {
            "new_state": 1.0 if next_fingerprint not in reward_states else 0.0,
            "new_page": 2.0 if next_page and next_page not in reward_pages else 0.0,
            "out_of_app": -5.0 if left_target_app else 0.0,
            "login_page": self.config.login_page_penalty if entered_login_page else 0.0,
            "share_surface": self.config.share_surface_penalty if entered_share_surface else 0.0,
            "step": -0.01,
            "failure": -0.25 if not success else 0.0,
            "no_effective_change": -0.20 if not effective_changed else 0.0,
            "stuck": -1.0 if stagnation_steps >= self.config.stagnant_limit else 0.0,
            "back": self.config.back_reward_penalty if action_type == "back" else 0.0,
            "back_out_of_app": self.config.back_exit_target_app_penalty if action_type == "back" and left_target_app else 0.0,
        }
        reward_states.add(next_fingerprint)
        if next_page:
            reward_pages.add(next_page)
        return sum(components.values()), components

    def _write_step(
        self,
        handle: Any,
        trace_id: int,
        step: int,
        state: UiRuntimeState,
        action: ActionCandidate,
        success: bool,
        next_state: UiRuntimeState | None,
        assessment: UiChangeAssessment | None,
        stop_reason: str,
        screenshot_path: str | None = None,
        ui_before_path: str | None = None,
        ui_after_path: str | None = None,
        reward_total: float | None = None,
        reward_components: dict[str, float] | None = None,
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
            "ui_before_path": ui_before_path,
            "ui_after_path": ui_after_path,
            "ui_path": ui_after_path,
            "reward_total": reward_total,
            "reward_components": reward_components,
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
                    "entered_login_page": assessment.entered_login_page,
                    "entered_share_surface": assessment.entered_share_surface,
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
    parser.add_argument("--min-valid-steps", type=int, help="Minimum number of steps required for a trace to be counted as valid")
    parser.add_argument("--min-valid-steps-ratio", type=float, default=0.9, help="Default valid-trace threshold as a ratio of --steps")
    parser.add_argument("--max-collection-attempts-multiplier", type=int, default=5, help="Maximum recollection attempts as a multiple of requested traces")
    parser.add_argument("--keep-invalid-traces", action="store_true", help="Keep discarded short traces under discarded_traces/")
    parser.add_argument("--save-ui-json", action="store_true")
    parser.add_argument("--save-screenshot", action="store_true")
    parser.add_argument("--save-training-data", action="store_true", help="Export transitions.jsonl for BC/DQfD training")
    parser.add_argument("--vector-only-training-data", action="store_true", help="Do not serialize graph tensors into transitions.jsonl")
    parser.add_argument("--eager-training-encoding", action="store_true", help="Serialize encoded observation tensors during collection instead of deferring to offline preprocessing")
    parser.add_argument("--no-save-step-ui-json-with-training-data", action="store_true", help="Do not save step_xxxx_before/after.json when --save-training-data is enabled")
    parser.add_argument("--allow-share-actions", action="store_true", help="Do not filter likely share buttons or share panels")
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
    if args.save_training_data and not args.eager_training_encoding and args.no_save_step_ui_json_with_training_data:
        raise SystemExit("deferred training preprocessing requires raw step UI JSON; remove --no-save-step-ui-json-with-training-data or use --eager-training-encoding")
    if args.save_training_data:
        logger.info(
            "collector training export mode=%s raw_step_ui_json=%s",
            "eager" if args.eager_training_encoding else "deferred",
            "off" if args.no_save_step_ui_json_with_training_data else "on",
        )
        if not args.no_save_step_ui_json_with_training_data:
            logger.info("step_xxxx_before/after.json is enabled by design; add --eager-training-encoding --no-save-step-ui-json-with-training-data to disable it")
    encoder = PureGraphEncoder(GraphEncodingConfig(max_nodes=96, max_actions=24, include_back_action=True))
    adapter: BaseUiAdapter = build_mock_adapter() if args.mode == "mock" else build_device_adapter(args)
    collector = UiTraceCollector(
        adapter,
        encoder,
        CollectorConfig(
            output_dir=args.out,
            max_traces=args.traces,
            max_steps_per_trace=args.steps,
            min_valid_steps=args.min_valid_steps,
            min_valid_steps_ratio=args.min_valid_steps_ratio,
            max_collection_attempts_multiplier=args.max_collection_attempts_multiplier,
            keep_invalid_traces=args.keep_invalid_traces,
            target_app=args.bundle,
            target_ability=args.ability,
            save_ui_json_on_new_state=args.save_ui_json,
            save_screenshot_on_new_state=args.save_screenshot,
            save_training_data=args.save_training_data,
            training_include_graph=not args.vector_only_training_data,
            defer_training_preprocessing=not args.eager_training_encoding,
            save_step_ui_json_with_training_data=not args.no_save_step_ui_json_with_training_data,
            block_share_actions=not args.allow_share_actions,
        ),
    )
    summaries = collector.collect()
    for summary in summaries:
        print(asdict(summary))


if __name__ == "__main__":
    main()

