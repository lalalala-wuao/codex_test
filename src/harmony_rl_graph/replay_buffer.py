from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class ReplayTransition:
    state_vector: np.ndarray
    action_features: np.ndarray
    action_mask: np.ndarray
    action_index: int
    reward: float
    next_state_vector: np.ndarray
    next_action_features: np.ndarray
    next_action_mask: np.ndarray
    done: bool
    demo: bool = False
    state_graph: dict[str, np.ndarray] | None = None
    next_state_graph: dict[str, np.ndarray] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    reward_components: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class ReplayBatch:
    transitions: list[ReplayTransition]
    weights: np.ndarray
    refs: list[tuple[str, int]]


class _PriorityStore:
    def __init__(self, capacity: int, alpha: float, keep_all: bool = False) -> None:
        self.capacity = max(1, int(capacity))
        self.alpha = float(alpha)
        self.keep_all = keep_all
        self.storage: list[ReplayTransition] = []
        self.priorities: list[float] = []
        self.position = 0

    def __len__(self) -> int:
        return len(self.storage)

    def add(self, transition: ReplayTransition, priority: float | None = None) -> int:
        value = float(priority if priority is not None else self.max_priority())
        if self.keep_all or len(self.storage) < self.capacity:
            self.storage.append(transition)
            self.priorities.append(value)
            return len(self.storage) - 1
        index = self.position
        self.storage[index] = transition
        self.priorities[index] = value
        self.position = (self.position + 1) % self.capacity
        return index

    def max_priority(self) -> float:
        return max(self.priorities, default=1.0)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[list[ReplayTransition], np.ndarray, np.ndarray]:
        if not self.storage or batch_size <= 0:
            return [], np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        size = min(batch_size, len(self.storage))
        priorities = np.asarray(self.priorities, dtype=np.float64)
        scaled = np.power(np.maximum(priorities, 1e-6), self.alpha)
        probs = scaled / scaled.sum()
        replace = len(self.storage) < size
        indices = rng.choice(len(self.storage), size=size, replace=replace, p=probs)
        return [self.storage[int(index)] for index in indices], indices.astype(np.int64), probs[indices].astype(np.float32)

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        for index, priority in zip(indices.tolist(), priorities.tolist()):
            if 0 <= int(index) < len(self.priorities):
                self.priorities[int(index)] = float(max(priority, 1e-6))


class PrioritizedReplayBuffer:
    def __init__(
        self,
        capacity: int = 20000,
        demo_capacity: int = 5000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_increment: float = 1e-4,
        demo_fraction: float = 0.2,
        seed: int = 7,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta_start)
        self.beta_increment = float(beta_increment)
        self.demo_fraction = float(demo_fraction)
        self.rng = np.random.default_rng(seed)
        self.online_store = _PriorityStore(capacity=capacity, alpha=alpha, keep_all=False)
        self.demo_store = _PriorityStore(capacity=demo_capacity, alpha=alpha, keep_all=True)

    def __len__(self) -> int:
        return len(self.online_store) + len(self.demo_store)

    @property
    def online_size(self) -> int:
        return len(self.online_store)

    @property
    def demo_size(self) -> int:
        return len(self.demo_store)

    def add(self, transition: ReplayTransition, is_demo: bool | None = None, priority: float | None = None) -> tuple[str, int]:
        demo_flag = transition.demo if is_demo is None else bool(is_demo)
        if demo_flag:
            index = self.demo_store.add(transition, priority=priority)
            return ("demo", index)
        index = self.online_store.add(transition, priority=priority)
        return ("online", index)

    def sample(self, batch_size: int, demo_ratio: float | None = None) -> ReplayBatch:
        if batch_size <= 0 or len(self) == 0:
            return ReplayBatch([], np.zeros(0, dtype=np.float32), [])
        ratio = self.demo_fraction if demo_ratio is None else float(demo_ratio)
        demo_target = min(int(round(batch_size * ratio)), self.demo_size)
        online_target = min(batch_size - demo_target, self.online_size)
        shortfall = batch_size - demo_target - online_target
        if shortfall > 0 and self.online_size > online_target:
            online_target = min(self.online_size, online_target + shortfall)
            shortfall = batch_size - demo_target - online_target
        if shortfall > 0 and self.demo_size > demo_target:
            demo_target = min(self.demo_size, demo_target + shortfall)

        demo_transitions, demo_indices, demo_probs = self.demo_store.sample(demo_target, self.rng)
        online_transitions, online_indices, online_probs = self.online_store.sample(online_target, self.rng)

        transitions = demo_transitions + online_transitions
        refs = [("demo", int(index)) for index in demo_indices.tolist()] + [("online", int(index)) for index in online_indices.tolist()]
        probs = np.concatenate([demo_probs, online_probs]).astype(np.float32) if transitions else np.zeros(0, dtype=np.float32)
        total = max(1, len(self))
        if len(probs):
            weights = np.power(total * np.maximum(probs, 1e-6), -self.beta)
            weights /= weights.max() if weights.max() > 0 else 1.0
        else:
            weights = np.zeros(0, dtype=np.float32)
        self.beta = min(1.0, self.beta + self.beta_increment)
        return ReplayBatch(transitions=transitions, weights=weights.astype(np.float32), refs=refs)

    def update_priorities(self, refs: list[tuple[str, int]], priorities: np.ndarray | list[float]) -> None:
        demo_indices: list[int] = []
        demo_priorities: list[float] = []
        online_indices: list[int] = []
        online_priorities: list[float] = []
        for ref, priority in zip(refs, list(priorities)):
            store_name, index = ref
            if store_name == "demo":
                demo_indices.append(int(index))
                demo_priorities.append(float(priority))
            else:
                online_indices.append(int(index))
                online_priorities.append(float(priority))
        if demo_indices:
            self.demo_store.update_priorities(np.asarray(demo_indices, dtype=np.int64), np.asarray(demo_priorities, dtype=np.float32))
        if online_indices:
            self.online_store.update_priorities(np.asarray(online_indices, dtype=np.int64), np.asarray(online_priorities, dtype=np.float32))
