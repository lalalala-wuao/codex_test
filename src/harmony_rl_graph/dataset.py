from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from .graph_encoder import PureGraphEncoder
from .graph_types import ActionCandidate, GraphEncodingConfig, GraphObservation
from .runtime_context import UiChangeAssessment, UiRuntimeState, build_runtime_state

TRANSITION_FILENAME = "transitions.jsonl"
PREPROCESSED_VECTOR_FILENAME = "transitions.preprocessed.vector.jsonl"
PREPROCESSED_GRAPH_FILENAME = "transitions.preprocessed.graph.jsonl"
RAW_TRANSITION_FORMAT = "raw_ui_transition_v1"
ENCODED_TRANSITION_FORMAT = "encoded_transition_v1"
DEFAULT_PREPROCESS_SCREEN_SIZE = (1216, 2688)


def _coerce_encoding_config(value: GraphEncodingConfig | dict[str, Any] | None) -> GraphEncodingConfig:
    if isinstance(value, GraphEncodingConfig):
        return value
    if isinstance(value, dict):
        return GraphEncodingConfig(**value)
    return _default_encoding_config()


def _default_encoding_config() -> GraphEncodingConfig:
    return GraphEncodingConfig(max_nodes=96, max_actions=24, include_back_action=True)


def _to_float_list(array: np.ndarray) -> list[Any]:
    return np.asarray(array).tolist()


def _action_keys(observation: GraphObservation) -> list[str]:
    return [action.metadata.get("action_key", action.signature) for action in observation.action_candidates]


def serialize_observation(observation: GraphObservation, include_graph: bool = True) -> dict[str, Any]:
    payload = {
        "fingerprint": observation.fingerprint,
        "coarse_fingerprint": observation.coarse_fingerprint,
        "state_vector": _to_float_list(observation.state_vector.astype(np.float32)),
        "action_features": _to_float_list(observation.action_features.astype(np.float32)),
        "action_mask": _to_float_list(observation.action_mask.astype(np.float32)),
        "action_keys": _action_keys(observation),
        "metadata": observation.metadata,
    }
    if include_graph:
        payload.update(
            {
                "node_features": _to_float_list(observation.node_features.astype(np.float32)),
                "node_mask": _to_float_list(observation.node_mask.astype(np.float32)),
                "edge_index": _to_float_list(observation.edge_index.astype(np.int32)),
                "edge_type_ids": _to_float_list(observation.edge_type_ids.astype(np.int32)),
                "edge_mask": _to_float_list(observation.edge_mask.astype(np.float32)),
            }
        )
    return payload


def _serialize_light_observation(state: UiRuntimeState, ui_path: str | None) -> dict[str, Any]:
    return {
        "fingerprint": state.observation.fingerprint,
        "coarse_fingerprint": state.observation.coarse_fingerprint,
        "ui_path": ui_path,
        "bundle_name": state.context.bundle_name,
        "page_path": state.context.page_path,
    }


def serialize_transition(
    trace_id: int,
    step: int,
    state: UiRuntimeState,
    action: ActionCandidate,
    action_index: int,
    reward: float,
    reward_components: dict[str, float],
    success: bool,
    next_state: UiRuntimeState,
    assessment: UiChangeAssessment,
    done: bool,
    include_graph: bool = True,
    include_observation_payload: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = dict(extra_metadata or {})
    metadata.update(
        {
            "trace_id": trace_id,
            "step": step,
            "action_type": action.action_type,
            "action_key": action.metadata.get("action_key", action.signature),
            "action_signature": action.signature,
            "action_index": action_index,
            "success": success,
            "effective_changed": assessment.effective_changed,
            "change_reason": assessment.reason,
            "left_target_app": assessment.left_target_app,
            "entered_login_page": assessment.entered_login_page,
            "entered_share_surface": assessment.entered_share_surface,
            "app_before": state.context.bundle_name,
            "page_before": state.context.page_path,
            "app_after": next_state.context.bundle_name,
            "page_after": next_state.context.page_path,
        }
    )
    state_ui_path = metadata.get("state_ui_path")
    next_state_ui_path = metadata.get("next_state_ui_path")
    record = {
        "format": ENCODED_TRANSITION_FORMAT if include_observation_payload else RAW_TRANSITION_FORMAT,
        "demo": True,
        "done": done,
        "reward": float(reward),
        "reward_components": {key: float(value) for key, value in reward_components.items()},
        "state": serialize_observation(state.observation, include_graph=include_graph)
        if include_observation_payload
        else _serialize_light_observation(state, state_ui_path),
        "next_state": serialize_observation(next_state.observation, include_graph=include_graph)
        if include_observation_payload
        else _serialize_light_observation(next_state, next_state_ui_path),
        "metadata": metadata,
    }
    return record


def _iter_transition_sources(root: str | Path, filename: str = TRANSITION_FILENAME) -> Iterator[Path]:
    root_path = Path(root)
    if root_path.is_file():
        if root_path.name == filename or root_path.suffix == ".jsonl":
            yield root_path
        return
    for path in sorted(root_path.glob(f"trace_*/{filename}")):
        yield path


def _read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(json.loads(line))
    return records


def iter_transition_records(root: str | Path, filename: str = TRANSITION_FILENAME) -> Iterator[dict[str, Any]]:
    for path in _iter_transition_sources(root, filename=filename):
        for record in _read_records(path):
            yield record


def observation_payload_to_numpy(payload: dict[str, Any]) -> dict[str, np.ndarray | dict[str, Any] | list[str] | str]:
    converted: dict[str, np.ndarray | dict[str, Any] | list[str] | str] = {
        "fingerprint": str(payload.get("fingerprint", "")),
        "coarse_fingerprint": str(payload.get("coarse_fingerprint", "")),
        "state_vector": np.asarray(payload.get("state_vector", []), dtype=np.float32),
        "action_features": np.asarray(payload.get("action_features", []), dtype=np.float32),
        "action_mask": np.asarray(payload.get("action_mask", []), dtype=np.float32),
        "action_keys": list(payload.get("action_keys", [])),
        "metadata": dict(payload.get("metadata", {})),
    }
    if "node_features" in payload:
        converted.update(
            {
                "node_features": np.asarray(payload.get("node_features", []), dtype=np.float32),
                "node_mask": np.asarray(payload.get("node_mask", []), dtype=np.float32),
                "edge_index": np.asarray(payload.get("edge_index", []), dtype=np.int64),
                "edge_type_ids": np.asarray(payload.get("edge_type_ids", []), dtype=np.int64),
                "edge_mask": np.asarray(payload.get("edge_mask", []), dtype=np.float32),
            }
        )
    return converted


def load_transition_records(root: str | Path, filename: str = TRANSITION_FILENAME) -> list[dict[str, Any]]:
    return list(iter_transition_records(root, filename=filename))


def _cache_filename(include_graph: bool) -> str:
    return PREPROCESSED_GRAPH_FILENAME if include_graph else PREPROCESSED_VECTOR_FILENAME


def _record_needs_materialization(record: dict[str, Any], include_graph: bool) -> bool:
    state_payload = record.get("state", {})
    if "state_vector" not in state_payload:
        return True
    if include_graph and "node_features" not in state_payload:
        return True
    return False


def _resolve_ui_path(path_value: str | None, trace_dir: Path) -> Path:
    if not path_value:
        raise FileNotFoundError("missing ui path for deferred preprocessing")
    raw_path = Path(path_value)
    candidates = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.extend(
            [
                raw_path,
                trace_dir / raw_path,
                trace_dir.parent / raw_path,
                Path.cwd() / raw_path,
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"unable to resolve UI path: {path_value}")


def _load_runtime_state(
    ui_path: str | None,
    trace_dir: Path,
    encoder: PureGraphEncoder,
    screen_size: tuple[int, int],
    cache: dict[str, UiRuntimeState],
) -> UiRuntimeState:
    resolved = _resolve_ui_path(ui_path, trace_dir)
    cache_key = str(resolved)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    hierarchy = json.loads(resolved.read_text(encoding="utf-8"))
    observation = encoder.encode(hierarchy, screen_size=screen_size)
    runtime_state = build_runtime_state(hierarchy, observation)
    cache[cache_key] = runtime_state
    return runtime_state


def _resolve_action_index(observation: GraphObservation, metadata: dict[str, Any]) -> int:
    expected_key = str(metadata.get("action_key", "") or "")
    if expected_key:
        for index, action in enumerate(observation.action_candidates):
            action_key = action.metadata.get("action_key", action.signature)
            if action_key == expected_key or action.signature == expected_key:
                return index
    fallback_index = int(metadata.get("action_index", 0))
    if 0 <= fallback_index < len(observation.action_candidates):
        return fallback_index
    raise ValueError(f"unable to align action {expected_key!r} with regenerated action candidates")


def materialize_transition_record(
    record: dict[str, Any],
    trace_dir: Path,
    encoder: PureGraphEncoder,
    screen_size: tuple[int, int],
    include_graph: bool,
    cache: dict[str, UiRuntimeState] | None = None,
) -> dict[str, Any]:
    if not _record_needs_materialization(record, include_graph):
        return record
    cache = cache if cache is not None else {}
    metadata = dict(record.get("metadata", {}))
    state_payload = dict(record.get("state", {}))
    next_state_payload = dict(record.get("next_state", {}))
    state_runtime = _load_runtime_state(
        state_payload.get("ui_path") or metadata.get("state_ui_path"),
        trace_dir,
        encoder,
        screen_size,
        cache,
    )
    next_state_runtime = _load_runtime_state(
        next_state_payload.get("ui_path") or metadata.get("next_state_ui_path"),
        trace_dir,
        encoder,
        screen_size,
        cache,
    )
    metadata["action_index"] = _resolve_action_index(state_runtime.observation, metadata)
    metadata["materialized_from_raw_ui"] = True
    return {
        **record,
        "format": ENCODED_TRANSITION_FORMAT,
        "state": serialize_observation(state_runtime.observation, include_graph=include_graph),
        "next_state": serialize_observation(next_state_runtime.observation, include_graph=include_graph),
        "metadata": metadata,
    }


def ensure_preprocessed_transition_cache(
    root: str | Path,
    filename: str = TRANSITION_FILENAME,
    include_graph: bool = True,
    screen_size: tuple[int, int] | None = None,
    encoding_config: GraphEncodingConfig | dict[str, Any] | None = None,
    force: bool = False,
) -> list[Path]:
    output_paths: list[Path] = []
    for source_path in _iter_transition_sources(root, filename=filename):
        cache_path = source_path.with_name(_cache_filename(include_graph))
        if not force and cache_path.exists() and cache_path.stat().st_mtime >= source_path.stat().st_mtime:
            output_paths.append(cache_path)
            continue
        source_records = _read_records(source_path)
        if not source_records:
            continue
        source_metadata = dict(source_records[0].get("metadata", {}))
        resolved_screen_size = screen_size or tuple(source_metadata.get("screen_size", DEFAULT_PREPROCESS_SCREEN_SIZE))
        encoder_config_value = encoding_config if encoding_config is not None else source_metadata.get("encoding_config")
        encoder = PureGraphEncoder(_coerce_encoding_config(encoder_config_value))
        state_cache: dict[str, UiRuntimeState] = {}
        processed = [
            materialize_transition_record(
                record,
                trace_dir=source_path.parent,
                encoder=encoder,
                screen_size=resolved_screen_size,
                include_graph=include_graph,
                cache=state_cache,
            )
            for record in source_records
        ]
        dump_transition_records(processed, cache_path)
        output_paths.append(cache_path)
    return output_paths


def load_replay_transitions(
    root: str | Path,
    filename: str = TRANSITION_FILENAME,
    include_graph: bool = True,
    screen_size: tuple[int, int] | None = None,
    encoding_config: GraphEncodingConfig | dict[str, Any] | None = None,
) -> list[Any]:
    from .replay_buffer import ReplayTransition

    transitions: list[ReplayTransition] = []
    cache_paths = ensure_preprocessed_transition_cache(
        root,
        filename=filename,
        include_graph=include_graph,
        screen_size=screen_size,
        encoding_config=encoding_config,
    )
    source_paths = list(_iter_transition_sources(root, filename=filename))
    if not source_paths:
        return transitions
    use_cache = bool(cache_paths)
    record_paths = cache_paths if use_cache else source_paths
    for path in record_paths:
        for record in _read_records(path):
            state = observation_payload_to_numpy(record["state"])
            next_state = observation_payload_to_numpy(record["next_state"])
            transitions.append(
                ReplayTransition(
                    state_vector=np.asarray(state["state_vector"], dtype=np.float32),
                    action_features=np.asarray(state["action_features"], dtype=np.float32),
                    action_mask=np.asarray(state["action_mask"], dtype=np.float32),
                    action_index=int(record["metadata"]["action_index"]),
                    reward=float(record.get("reward", 0.0)),
                    next_state_vector=np.asarray(next_state["state_vector"], dtype=np.float32),
                    next_action_features=np.asarray(next_state["action_features"], dtype=np.float32),
                    next_action_mask=np.asarray(next_state["action_mask"], dtype=np.float32),
                    done=bool(record.get("done", False)),
                    demo=bool(record.get("demo", True)),
                    state_graph={
                        key: value
                        for key, value in state.items()
                        if key in {"node_features", "node_mask", "edge_index", "edge_type_ids", "edge_mask"}
                    }
                    or None,
                    next_state_graph={
                        key: value
                        for key, value in next_state.items()
                        if key in {"node_features", "node_mask", "edge_index", "edge_type_ids", "edge_mask"}
                    }
                    or None,
                    metadata=dict(record.get("metadata", {})),
                    reward_components={key: float(value) for key, value in record.get("reward_components", {}).items()},
                )
            )
    return transitions


def dump_transition_records(records: Iterable[dict[str, Any]], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path
