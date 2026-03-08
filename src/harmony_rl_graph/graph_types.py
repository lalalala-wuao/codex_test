from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

ACTION_TYPES = (
    "tap",
    "long_tap",
    "scroll_up",
    "scroll_down",
    "scroll_left",
    "scroll_right",
    "input_text",
    "back",
)

EDGE_TYPE_TO_ID = {
    "parent_child": 0,
    "sibling_next": 1,
    "spatial": 2,
}


@dataclass(slots=True)
class GraphEncodingConfig:
    max_nodes: int = 96
    max_edges: int = 256
    max_actions: int = 32
    token_hash_dim: int = 24
    max_duplicate_templates: int = 3
    max_actions_per_template: int = 2
    spatial_neighbors_per_direction: int = 1
    enable_input_action: bool = False
    include_back_action: bool = True
    text_input_value: str = "test"


@dataclass(slots=True)
class UiNode:
    node_id: int
    parent_id: int | None
    depth: int
    child_index: int
    class_name: str
    resource_id: str
    text: str
    description: str
    bounds: tuple[float, float, float, float]
    visible: bool
    enabled: bool
    clickable: bool
    long_clickable: bool
    scrollable: bool
    editable: bool
    checkable: bool
    checked: bool
    selected: bool
    focused: bool
    bundle_name: str = ""
    ability_name: str = ""
    page_path: str = ""
    children_ids: tuple[int, ...] = ()


@dataclass(slots=True)
class ActionCandidate:
    action_type: str
    node_id: int | None
    center: tuple[float, float]
    bounds: tuple[float, float, float, float]
    signature: str
    feature_vector: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GraphObservation:
    kept_nodes: tuple[UiNode, ...]
    node_features: np.ndarray
    node_mask: np.ndarray
    edge_index: np.ndarray
    edge_type_ids: np.ndarray
    edge_mask: np.ndarray
    action_candidates: tuple[ActionCandidate, ...]
    action_features: np.ndarray
    action_mask: np.ndarray
    state_vector: np.ndarray
    fingerprint: str
    coarse_fingerprint: str
    metadata: dict[str, Any]
