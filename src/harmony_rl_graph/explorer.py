from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .adapters import BaseUiAdapter
from .graph_encoder import PureGraphEncoder
from .graph_types import GraphObservation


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
    stagnation_penalty: float = -0.4
    failure_penalty: float = -0.7
    back_penalty: float = -0.15
    dead_end_penalty: float = -0.2
    exit_target_app_penalty: float = -2.5
    interaction_dim: int = 24
    max_steps: int = 40
    seed: int = 7
    target_app: str | None = None
    target_ability: str | None = None
    stop_on_back_only: bool = True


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
        self.last_stop_reason: str | None = None

    def reset(self) -> GraphObservation:
        self.adapter.reset()
        self._ensure_target_app()
        self.current_observation = self.encoder.encode(
            self.adapter.capture_hierarchy(),
            screen_size=self.adapter.screen_size(),
        )
        self.last_stop_reason = None
        return self.current_observation

    def run(self, max_steps: int | None = None, reset: bool = True) -> list[StepRecord]:
        observation = self.reset() if reset or self.current_observation is None else self.current_observation
        records: list[StepRecord] = []
        self.last_stop_reason = None
        for step_index in range(max_steps or self.config.max_steps):
            action_count = int(observation.action_mask.sum())
            if action_count <= 0:
                self.last_stop_reason = "no_actions"
                break
            candidate_indices = self._candidate_indices(observation)
            if not candidate_indices:
                self.last_stop_reason = "no_usable_actions"
                break
            if self.config.stop_on_back_only and self._is_back_only(observation, candidate_indices):
                self.last_stop_reason = "back_only"
                break

            action_index, q_values = self._select_action(observation, candidate_indices)
            action = observation.action_candidates[action_index]
            feature = self._feature(observation, action_index)
            current_q = float(q_values[action_index])
            success = self.adapter.execute_action(action)
            self._ensure_target_app()
            next_observation = self.encoder.encode(
                self.adapter.capture_hierarchy(),
                screen_size=self.adapter.screen_size(),
            )
            reward = self._reward(observation, action_index, next_observation, success)
            self._learn(feature, reward, next_observation)
            records.append(
                StepRecord(
                    step=self.total_steps + step_index,
                    action_type=action.action_type,
                    action_key=action.metadata.get("action_key", action.signature),
                    reward=reward,
                    changed=observation.fingerprint != next_observation.fingerprint,
                    success=success,
                    fingerprint=observation.fingerprint,
                    next_fingerprint=next_observation.fingerprint,
                    q_value=current_q,
                    metadata={
                        "action_signature": action.signature,
                        "node_count": next_observation.metadata["node_count"],
                        "action_count": next_observation.metadata["action_count"],
                        "current_app": self.adapter.current_app(),
                        "available_actions": [a.metadata.get("action_key", a.signature) for a in observation.action_candidates],
                    },
                )
            )
            observation = next_observation
            self.current_observation = next_observation
            self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)
        if self.last_stop_reason is None:
            self.last_stop_reason = "max_steps" if records else "no_steps"
        self.total_steps += len(records)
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

    def _ensure_target_app(self) -> None:
        if not self.config.target_app:
            return
        current_app = self.adapter.current_app()
        if current_app == self.config.target_app:
            return
        self.adapter.activate_app(self.config.target_app, self.config.target_ability)

    def _candidate_indices(self, observation: GraphObservation) -> list[int]:
        action_count = int(observation.action_mask.sum())
        indices = list(range(action_count))
        non_back = [i for i in indices if observation.action_candidates[i].action_type != "back"]
        if non_back:
            return non_back
        return indices

    def _is_back_only(self, observation: GraphObservation, candidate_indices: list[int]) -> bool:
        return bool(candidate_indices) and all(
            observation.action_candidates[index].action_type == "back"
            for index in candidate_indices
        )

    def _select_action(self, observation: GraphObservation, candidate_indices: list[int]) -> tuple[int, np.ndarray]:
        q_values = self._q_values(observation)
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(candidate_indices)), q_values

        non_scroll = [i for i in candidate_indices if not observation.action_candidates[i].action_type.startswith("scroll_")]
        ranked_indices = non_scroll or candidate_indices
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

    def _reward(self, observation: GraphObservation, action_index: int, next_observation: GraphObservation, success: bool) -> float:
        action = observation.action_candidates[action_index]
        action_key = action.metadata.get("action_key", action.signature)
        sa_key = (observation.fingerprint, action_key)
        transition_key = (observation.fingerprint, action_key, next_observation.fingerprint)
        reward = 0.0
        reward += self.config.intrinsic_state_bonus / math.sqrt(self.state_visit_counts[next_observation.fingerprint] + 1)
        reward += self.config.unseen_action_bonus / math.sqrt(self.state_action_counts[sa_key] + 1)
        if self.transition_counts[transition_key] == 0:
            reward += self.config.new_transition_bonus
        reward += self.config.screen_change_bonus if observation.fingerprint != next_observation.fingerprint else self.config.stagnation_penalty
        reward += self.config.failure_penalty if not success else 0.0
        reward += self.config.back_penalty if action.action_type == "back" else 0.0
        reward += self.config.dead_end_penalty if int(next_observation.action_mask.sum()) <= 0 else 0.0
        if self.config.target_app and self.adapter.current_app() not in {None, self.config.target_app}:
            reward += self.config.exit_target_app_penalty
        self.state_visit_counts[next_observation.fingerprint] += 1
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
