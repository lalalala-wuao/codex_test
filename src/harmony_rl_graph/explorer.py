from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .adapters import BaseUiAdapter
from .graph_encoder import PureGraphEncoder
from .graph_types import GraphObservation
from .logging_utils import get_logger
from .runtime_context import UiChangeAssessment, UiChangeDetector, UiRuntimeState, build_runtime_state, looks_like_ad_action, looks_like_login_action, looks_like_share_action

logger = get_logger(__name__)


@dataclass(slots=True)
class ExplorerConfig:
    learning_rate: float = 0.08
    discount: float = 0.92
    epsilon_start: float = 0.18
    epsilon_end: float = 0.03
    epsilon_decay: float = 0.985
    intrinsic_state_bonus: float = 1.2
    unseen_action_bonus: float = 0.35
    new_transition_bonus: float = 0.6
    screen_change_bonus: float = 0.25
    effective_change_bonus: float = 0.4
    stagnation_penalty: float = -0.4
    ineffective_change_penalty: float = -0.3
    failure_penalty: float = -0.7
    back_penalty: float = -0.35
    back_exit_target_app_penalty: float = -12.0
    back_selection_penalty: float = 0.45
    back_stagnation_selection_bonus: float = 0.20
    back_failure_selection_bonus: float = 0.35
    dead_end_penalty: float = -0.2
    exit_target_app_penalty: float = -2.5
    interaction_dim: int = 24
    max_steps: int = 40
    seed: int = 7
    target_app: str | None = None
    target_ability: str | None = None
    stop_on_back_only: bool = True
    block_ad_actions: bool = True
    block_login_actions: bool = True
    block_share_actions: bool = True
    login_page_penalty: float = -8.0
    share_surface_penalty: float = -6.0
    always_allow_back: bool = False
    backtrack_on_dead_end: bool = True
    backtrack_stagnation_threshold: int = 2
    backtrack_failure_threshold: int = 2


@dataclass(slots=True)
class StepRecord:
    step: int
    action_type: str
    action_key: str
    reward: float
    changed: bool
    success: bool
    fingerprint: str
    next_fingerprint: str
    q_value: float
    metadata: dict[str, Any]


class OnlineGraphExplorer:
    def __init__(self, adapter: BaseUiAdapter, encoder: PureGraphEncoder, config: ExplorerConfig | None = None) -> None:
        self.adapter = adapter
        self.encoder = encoder
        self.config = config or ExplorerConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.epsilon = self.config.epsilon_start
        self.weights: np.ndarray | None = None
        self.state_visit_counts: Counter[str] = Counter()
        self.state_action_counts: Counter[tuple[str, str]] = Counter()
        self.transition_counts: Counter[tuple[str, str, str]] = Counter()
        self.total_steps = 0
        self.current_observation: GraphObservation | None = None
        self.current_state: UiRuntimeState | None = None
        self.last_stop_reason: str | None = None
        self.change_detector = UiChangeDetector()

    def _capture_state(self) -> UiRuntimeState:
        hierarchy = self.adapter.capture_hierarchy()
        observation = self.encoder.encode(hierarchy, screen_size=self.adapter.screen_size())
        return build_runtime_state(hierarchy, observation)

    def reset(self) -> GraphObservation:
        self.adapter.reset()
        self.current_state = self._capture_state()
        self.current_state = self._ensure_target_app_state(self.current_state)
        self.current_observation = self.current_state.observation
        self.last_stop_reason = None
        logger.info(
            "explorer reset app=%s page=%s fingerprint=%s actions=%d",
            self.current_state.context.bundle_name,
            self.current_state.context.page_path,
            self.current_state.observation.fingerprint,
            int(self.current_state.observation.action_mask.sum()),
        )
        return self.current_observation

    def run(self, max_steps: int | None = None, reset: bool = True) -> list[StepRecord]:
        if reset or self.current_state is None:
            self.reset()
        assert self.current_state is not None
        state = self.current_state
        records: list[StepRecord] = []
        self.last_stop_reason = None
        limit = max_steps or self.config.max_steps
        stagnation_steps = 0
        failure_steps = 0
        ineffective_back_only_steps = 0
        logger.info("explorer run start max_steps=%d target_app=%s", limit, self.config.target_app)
        for step_index in range(limit):
            action_count = int(state.observation.action_mask.sum())
            if action_count <= 0:
                self.last_stop_reason = "no_actions"
                logger.info("explorer stop step=%d reason=%s", step_index, self.last_stop_reason)
                break
            candidate_indices = self._candidate_indices(state, stagnation_steps, failure_steps)
            if not candidate_indices:
                self.last_stop_reason = "no_usable_actions"
                logger.info("explorer stop step=%d reason=%s", step_index, self.last_stop_reason)
                break
            if self.config.stop_on_back_only and self._is_back_only(state, candidate_indices) and ineffective_back_only_steps >= 1:
                self.last_stop_reason = "back_only"
                logger.info("explorer stop step=%d reason=%s", step_index, self.last_stop_reason)
                break

            action_index, q_values = self._select_action(state, candidate_indices, stagnation_steps, failure_steps)
            action = state.observation.action_candidates[action_index]
            action_key = action.metadata.get("action_key", action.signature)
            feature = self._feature(state.observation, action_index)
            current_q = float(q_values[action_index])
            logger.info(
                "explorer step=%d action=%s q=%.3f epsilon=%.3f app=%s page=%s stagnation=%d failures=%d",
                self.total_steps + step_index,
                action_key,
                current_q,
                self.epsilon,
                state.context.bundle_name,
                state.context.page_path,
                stagnation_steps,
                failure_steps,
            )
            success = self.adapter.execute_action(action)
            next_state = self._capture_state()
            assessment = self.change_detector.assess(state, next_state, action, self.config.target_app)
            reward = self._reward(state, action_index, next_state, success, assessment)
            self._learn(feature, reward, next_state.observation)
            if assessment.effective_changed:
                stagnation_steps = 0
                failure_steps = 0
            else:
                stagnation_steps += 1
                failure_steps = failure_steps + 1 if not success else 0
            if action.action_type == "back" and not assessment.effective_changed:
                ineffective_back_only_steps += 1
            else:
                ineffective_back_only_steps = 0
            logger.info(
                "explorer result step=%d success=%s effective_changed=%s reason=%s reward=%.2f next_app=%s next_page=%s next_stagnation=%d next_failures=%d",
                self.total_steps + step_index,
                success,
                assessment.effective_changed,
                assessment.reason,
                reward,
                next_state.context.bundle_name,
                next_state.context.page_path,
                stagnation_steps,
                failure_steps,
            )
            records.append(
                StepRecord(
                    step=self.total_steps + step_index,
                    action_type=action.action_type,
                    action_key=action_key,
                    reward=reward,
                    changed=assessment.effective_changed,
                    success=success,
                    fingerprint=state.observation.fingerprint,
                    next_fingerprint=next_state.observation.fingerprint,
                    q_value=current_q,
                    metadata={
                        "action_signature": action.signature,
                        "node_count": next_state.observation.metadata["node_count"],
                        "action_count": next_state.observation.metadata["action_count"],
                        "current_app": next_state.context.bundle_name,
                        "current_page": next_state.context.page_path,
                        "raw_changed": assessment.raw_changed,
                        "effective_changed": assessment.effective_changed,
                        "change_reason": assessment.reason,
                        "left_target_app": assessment.left_target_app,
                        "entered_login_page": assessment.entered_login_page,
                        "entered_share_surface": assessment.entered_share_surface,
                        "available_actions": [a.metadata.get("action_key", a.signature) for a in state.observation.action_candidates],
                        "stagnation_steps": stagnation_steps,
                        "failure_steps": failure_steps,
                    },
                )
            )
            state = next_state
            self.current_state = next_state
            self.current_observation = next_state.observation
            self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)
            if assessment.left_target_app:
                self.last_stop_reason = "left_target_app"
                logger.info("explorer stop step=%d reason=%s", step_index, self.last_stop_reason)
                break
            if assessment.entered_login_page:
                self.last_stop_reason = "entered_login_page"
                logger.info("explorer stop step=%d reason=%s", step_index, self.last_stop_reason)
                break
            if assessment.entered_share_surface:
                self.last_stop_reason = "entered_share_surface"
                logger.info("explorer stop step=%d reason=%s", step_index, self.last_stop_reason)
                break
        if self.last_stop_reason is None:
            self.last_stop_reason = "max_steps" if records else "no_steps"
        self.total_steps += len(records)
        logger.info("explorer run finished steps=%d stop_reason=%s", len(records), self.last_stop_reason)
        return records

    def summary(self, records: list[StepRecord]) -> dict[str, Any]:
        return {
            "steps": len(records),
            "unique_states": len({record.next_fingerprint for record in records}),
            "changed_steps": sum(1 for record in records if record.changed),
            "successful_actions": sum(1 for record in records if record.success),
            "last_epsilon": self.epsilon,
            "stop_reason": self.last_stop_reason,
            "target_app": self.config.target_app,
        }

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
        logger.info("current app is %s, reactivate target app %s", current_app, self.config.target_app)
        self.adapter.activate_app(self.config.target_app, self.config.target_ability)
        return self._capture_state()

    def _candidate_indices(self, state: UiRuntimeState, stagnation_steps: int, failure_steps: int) -> list[int]:
        action_count = int(state.observation.action_mask.sum())
        indices = list(range(action_count))
        usable: list[int] = []
        back_count = 0
        screen_size = tuple(int(value) for value in state.observation.metadata.get("screen_size", (0, 0)))
        for index in indices:
            action = state.observation.action_candidates[index]
            if action.action_type == "back":
                usable.append(index)
                back_count += 1
                continue
            if self.config.block_ad_actions and looks_like_ad_action(action, self.config.target_app):
                continue
            if self.config.block_login_actions and looks_like_login_action(action):
                continue
            if self.config.block_share_actions and looks_like_share_action(action, screen_size=screen_size):
                continue
            usable.append(index)
        logger.debug(
            "candidate actions total=%d usable=%d back=%d app=%s page=%s",
            action_count,
            len(usable),
            back_count,
            state.context.bundle_name,
            state.context.page_path,
        )
        return usable

    def _should_allow_back(self, usable: list[int], back_indices: list[int], stagnation_steps: int, failure_steps: int) -> bool:
        if not back_indices:
            return False
        if self.config.always_allow_back:
            return True
        if self.config.backtrack_on_dead_end and not usable:
            return True
        if stagnation_steps >= self.config.backtrack_stagnation_threshold:
            return True
        if failure_steps >= self.config.backtrack_failure_threshold:
            return True
        return False

    def _is_back_only(self, state: UiRuntimeState, candidate_indices: list[int]) -> bool:
        return bool(candidate_indices) and all(state.observation.action_candidates[index].action_type == "back" for index in candidate_indices)

    def _select_action(self, state: UiRuntimeState, candidate_indices: list[int], stagnation_steps: int, failure_steps: int) -> tuple[int, np.ndarray]:
        observation = state.observation
        q_values = self._q_values(observation)
        if self.rng.random() < self.epsilon:
            weights = []
            for action_index in candidate_indices:
                action = observation.action_candidates[action_index]
                weight = 1.0
                if action.action_type == "back":
                    weight = 0.2 + 0.15 * stagnation_steps + 0.25 * failure_steps
                weights.append(max(0.05, weight))
            probs = np.asarray(weights, dtype=np.float64)
            probs /= probs.sum()
            selected = int(self.rng.choice(candidate_indices, p=probs))
            logger.debug("epsilon exploration selected action=%s", observation.action_candidates[selected].metadata.get("action_key", observation.action_candidates[selected].signature))
            return selected, q_values

        ranked_indices = list(candidate_indices)
        non_scroll = [i for i in ranked_indices if not observation.action_candidates[i].action_type.startswith("scroll_")]
        ranked_indices = non_scroll or ranked_indices
        untried = [
            i for i in ranked_indices
            if self.state_action_counts[(observation.fingerprint, observation.action_candidates[i].metadata.get("action_key", observation.action_candidates[i].signature))] == 0
        ]
        ranked_indices = untried or ranked_indices

        best_index = ranked_indices[0]
        best_score = -float("inf")
        for action_index in ranked_indices:
            action = observation.action_candidates[action_index]
            key = (observation.fingerprint, action.metadata.get("action_key", action.signature))
            repeat_penalty = 0.6 * self.state_action_counts[key]
            bonus = self.config.unseen_action_bonus / math.sqrt(self.state_action_counts[key] + 1)
            score = float(q_values[action_index]) + bonus - repeat_penalty
            if action.action_type == "back":
                score -= self.config.back_selection_penalty
                score += self.config.back_stagnation_selection_bonus * stagnation_steps
                score += self.config.back_failure_selection_bonus * failure_steps
            if score > best_score:
                best_score = score
                best_index = action_index
        return best_index, q_values

    def _q_values(self, observation: GraphObservation) -> np.ndarray:
        action_count = int(observation.action_mask.sum())
        if action_count <= 0:
            return np.zeros(0, dtype=np.float32)
        if self.weights is None:
            self.weights = np.zeros(len(self._feature(observation, 0)), dtype=np.float32)
        q_values = np.zeros(action_count, dtype=np.float32)
        for action_index in range(action_count):
            q_values[action_index] = float(self.weights @ self._feature(observation, action_index))
        return q_values

    def _feature(self, observation: GraphObservation, action_index: int) -> np.ndarray:
        state_vector = observation.state_vector.astype(np.float32)
        action_vector = observation.action_features[action_index].astype(np.float32)
        size = min(self.config.interaction_dim, len(state_vector), len(action_vector))
        interaction = state_vector[:size] * action_vector[:size]
        return np.concatenate([state_vector, action_vector, interaction]).astype(np.float32)

    def _reward(
        self,
        state: UiRuntimeState,
        action_index: int,
        next_state: UiRuntimeState,
        success: bool,
        assessment: UiChangeAssessment,
    ) -> float:
        observation = state.observation
        action = observation.action_candidates[action_index]
        action_key = action.metadata.get("action_key", action.signature)
        sa_key = (observation.fingerprint, action_key)
        transition_key = (observation.fingerprint, action_key, next_state.observation.fingerprint)
        reward = 0.0
        reward += self.config.intrinsic_state_bonus / math.sqrt(self.state_visit_counts[next_state.observation.fingerprint] + 1)
        reward += self.config.unseen_action_bonus / math.sqrt(self.state_action_counts[sa_key] + 1)
        if self.transition_counts[transition_key] == 0:
            reward += self.config.new_transition_bonus
        if assessment.effective_changed:
            reward += self.config.screen_change_bonus + self.config.effective_change_bonus
        elif assessment.raw_changed:
            reward += self.config.ineffective_change_penalty
        else:
            reward += self.config.stagnation_penalty
        reward += self.config.failure_penalty if not success else 0.0
        if action.action_type == "back":
            reward += self.config.back_penalty
            if assessment.left_target_app:
                reward += self.config.back_exit_target_app_penalty
        reward += self.config.dead_end_penalty if int(next_state.observation.action_mask.sum()) <= 0 else 0.0
        reward += self.config.exit_target_app_penalty if assessment.left_target_app else 0.0
        reward += self.config.login_page_penalty if assessment.entered_login_page else 0.0
        reward += self.config.share_surface_penalty if assessment.entered_share_surface else 0.0
        self.state_visit_counts[next_state.observation.fingerprint] += 1
        self.state_action_counts[sa_key] += 1
        self.transition_counts[transition_key] += 1
        return reward

    def _learn(self, feature: np.ndarray, reward: float, next_observation: GraphObservation) -> None:
        if self.weights is None:
            self.weights = np.zeros(len(feature), dtype=np.float32)
        prediction = float(self.weights @ feature)
        next_q_values = self._q_values(next_observation)
        target = reward + self.config.discount * (float(next_q_values.max()) if len(next_q_values) else 0.0)
        self.weights += self.config.learning_rate * (target - prediction) * feature

