from __future__ import annotations

from collections import defaultdict
from hashlib import sha1
import json

import numpy as np

from .graph_types import ACTION_TYPES, EDGE_TYPE_TO_ID, ActionCandidate, GraphEncodingConfig, GraphObservation, UiNode
from .graph_utils import (
    action_priority,
    action_types_for_node,
    ancestor_chain,
    center,
    distance,
    flatten_hierarchy,
    hashed_tokens,
    infer_screen_size,
    is_in_direction,
    node_salience,
    node_tokens,
    normalize_text,
    primary_label,
    template_signature,
)


class PureGraphEncoder:
    def __init__(self, config: GraphEncodingConfig | None = None) -> None:
        self.config = config or GraphEncodingConfig()
        self.node_feature_dim = self.config.token_hash_dim + 8 + 4 + 10
        self.global_feature_dim = 8
        self.state_vector_dim = self.node_feature_dim * 2 + self.global_feature_dim
        self.action_feature_dim = self.node_feature_dim + len(ACTION_TYPES) + 4

    def encode(self, hierarchy: dict | list, screen_size: tuple[int, int] | None = None) -> GraphObservation:
        nodes = flatten_hierarchy(hierarchy)
        screen = screen_size or infer_screen_size(nodes)
        actions = self._build_actions(nodes, screen)
        kept_ids = self._select_nodes(nodes, actions)
        kept_nodes = tuple(nodes[i] for i in kept_ids)
        id_map = {old_id: new_id for new_id, old_id in enumerate(kept_ids)}
        edges = self._build_edges(nodes, kept_ids, id_map)

        node_features = np.zeros((self.config.max_nodes, self.node_feature_dim), dtype=np.float32)
        node_mask = np.zeros(self.config.max_nodes, dtype=np.float32)
        if kept_nodes:
            raw = np.vstack([self._node_feature(node, screen) for node in kept_nodes]).astype(np.float32)
            node_features[: len(kept_nodes)] = raw
            node_mask[: len(kept_nodes)] = 1.0
            mean_features = raw.mean(axis=0)
            max_features = raw.max(axis=0)
        else:
            mean_features = np.zeros(self.node_feature_dim, dtype=np.float32)
            max_features = np.zeros(self.node_feature_dim, dtype=np.float32)
        global_features = self._global_features(kept_nodes, actions)
        state_vector = np.concatenate([mean_features, max_features, global_features]).astype(np.float32)

        edge_index = np.full((2, self.config.max_edges), -1, dtype=np.int32)
        edge_type_ids = np.full(self.config.max_edges, -1, dtype=np.int32)
        edge_mask = np.zeros(self.config.max_edges, dtype=np.float32)
        for slot, (src, dst, edge_name) in enumerate(edges[: self.config.max_edges]):
            edge_index[:, slot] = [src, dst]
            edge_type_ids[slot] = EDGE_TYPE_TO_ID[edge_name]
            edge_mask[slot] = 1.0

        actions = tuple(actions[: self.config.max_actions])
        action_features = np.zeros((self.config.max_actions, self.action_feature_dim), dtype=np.float32)
        action_mask = np.zeros(self.config.max_actions, dtype=np.float32)
        for slot, action in enumerate(actions):
            action_features[slot] = action.feature_vector
            action_mask[slot] = 1.0

        fingerprint = self._fingerprint(kept_nodes, edges, actions, coarse=False)
        coarse_fingerprint = self._fingerprint(kept_nodes, edges, actions, coarse=True)
        bundle_names = sorted({node.bundle_name for node in kept_nodes if node.bundle_name})
        page_paths = sorted({node.page_path for node in kept_nodes if node.page_path})
        metadata = {
            "screen_size": screen,
            "node_count": len(kept_nodes),
            "edge_count": min(len(edges), self.config.max_edges),
            "action_count": len(actions),
            "unique_action_keys": sorted({a.metadata.get("action_key", a.signature) for a in actions}),
            "bundle_name": bundle_names[0] if bundle_names else "",
            "page_path": page_paths[0] if page_paths else "",
            "action_bundles": sorted({a.metadata.get("bundle_name", "") for a in actions if a.metadata.get("bundle_name", "")}),
            "action_pages": sorted({a.metadata.get("page_path", "") for a in actions if a.metadata.get("page_path", "")}),
        }
        return GraphObservation(
            kept_nodes=kept_nodes,
            node_features=node_features,
            node_mask=node_mask,
            edge_index=edge_index,
            edge_type_ids=edge_type_ids,
            edge_mask=edge_mask,
            action_candidates=actions,
            action_features=action_features,
            action_mask=action_mask,
            state_vector=state_vector,
            fingerprint=fingerprint,
            coarse_fingerprint=coarse_fingerprint,
            metadata=metadata,
        )

    def _build_actions(self, nodes: list[UiNode], screen: tuple[int, int]) -> list[ActionCandidate]:
        grouped: dict[str, list[tuple[float, ActionCandidate]]] = defaultdict(list)
        for node in nodes:
            if not (node.visible and node.enabled):
                continue
            for action_type in action_types_for_node(node, self.config.enable_input_action):
                action = self._make_action(node, action_type, screen)
                grouped[action.metadata["template_key"]].append((action.metadata["priority"], action))
        actions: list[ActionCandidate] = []
        for group in grouped.values():
            group.sort(key=lambda item: (-item[0], item[1].center[1], item[1].center[0], item[1].signature))
            actions.extend(action for _, action in group[: self.config.max_actions_per_template])
        actions.sort(key=lambda a: (-a.metadata["priority"], a.center[1], a.center[0], a.signature))

        limit = self.config.max_actions - (1 if self.config.include_back_action else 0)
        selected = actions[: max(0, limit)]
        if any(action.action_type.startswith("scroll_") for action in actions) and not any(action.action_type.startswith("scroll_") for action in selected):
            best_scroll = next(action for action in actions if action.action_type.startswith("scroll_"))
            if selected:
                selected[-1] = best_scroll
            else:
                selected.append(best_scroll)

        deduped: list[ActionCandidate] = []
        seen_keys: set[str] = set()
        for action in selected:
            key = action.metadata.get("action_key", action.signature)
            if key in seen_keys:
                continue
            deduped.append(action)
            seen_keys.add(key)
        if self.config.include_back_action:
            deduped.append(self._back_action())
        return deduped[: self.config.max_actions]

    def _make_action(self, node: UiNode, action_type: str, screen: tuple[int, int]) -> ActionCandidate:
        x1, y1, x2, y2 = node.bounds
        cx, cy = center(node.bounds)
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        node_feature = self._node_feature(node, screen)
        action_type_vec = np.zeros(len(ACTION_TYPES), dtype=np.float32)
        action_type_vec[ACTION_TYPES.index(action_type)] = 1.0
        extras = np.array([
            node_salience(node) / 10.0,
            cx / max(1.0, float(screen[0])),
            cy / max(1.0, float(screen[1])),
            (width * height) / max(1.0, float(screen[0] * screen[1])),
        ], dtype=np.float32)
        label = primary_label(node)
        meta = {
            "action_key": f"{action_type}:{label}",
            "template_key": f"{action_type}:{template_signature(node, coarse=True)}",
            "label": label,
            "priority": action_priority(node, action_type),
            "resource_id": node.resource_id,
            "text": normalize_text(node.text),
            "description": normalize_text(node.description),
            "bundle_name": node.bundle_name,
            "ability_name": node.ability_name,
            "page_path": node.page_path,
            "class_name": node.class_name,
        }
        if action_type == "input_text":
            meta["text_value"] = self.config.text_input_value
        signature = f"{action_type}:{template_signature(node, coarse=False)}:{int(cx // 32)}:{int(cy // 32)}"
        feature = np.concatenate([node_feature, action_type_vec, extras]).astype(np.float32)
        return ActionCandidate(action_type, node.node_id, (cx, cy), node.bounds, signature, feature, meta)

    def _back_action(self) -> ActionCandidate:
        vec = np.zeros(len(ACTION_TYPES), dtype=np.float32)
        vec[ACTION_TYPES.index("back")] = 1.0
        feature = np.concatenate([
            np.zeros(self.node_feature_dim, dtype=np.float32),
            vec,
            np.array([0.05, 0.5, 0.95, 0.0], dtype=np.float32),
        ]).astype(np.float32)
        return ActionCandidate(
            "back",
            None,
            (0.5, 0.95),
            (0.0, 0.0, 0.0, 0.0),
            "back:global",
            feature,
            {"action_key": "back:global_back", "template_key": "back:global", "label": "global_back", "priority": -1.0},
        )

    def _select_nodes(self, nodes: list[UiNode], actions: list[ActionCandidate]) -> list[int]:
        required = {0} if nodes else set()
        action_ids = {a.node_id for a in actions if a.node_id is not None}
        for node_id in action_ids:
            required.add(node_id)
            required.update(ancestor_chain(nodes, node_id))
        candidates = set(required)
        for node in nodes:
            if node_salience(node) >= 2.0 or (node.visible and normalize_text(node.text or node.description)):
                candidates.add(node.node_id)
                candidates.update(ancestor_chain(nodes, node.node_id))
        grouped: dict[tuple[int | None, str], list[int]] = defaultdict(list)
        for node_id in candidates:
            grouped[(nodes[node_id].parent_id, template_signature(nodes[node_id], coarse=True))].append(node_id)
        kept = set(required)
        for ids in grouped.values():
            ids.sort(key=lambda i: (i not in required, -node_salience(nodes[i]), nodes[i].depth, nodes[i].child_index))
            extra = 0
            for node_id in ids:
                if node_id in required:
                    kept.add(node_id)
                elif extra < self.config.max_duplicate_templates:
                    kept.add(node_id)
                    extra += 1
        ordered_required = sorted(required)
        ordered_optional = sorted(
            kept - required,
            key=lambda i: (-(node_salience(nodes[i]) + (10.0 if i in action_ids else 0.0)), i),
        )
        return sorted((ordered_required + ordered_optional)[: self.config.max_nodes])

    def _build_edges(self, nodes: list[UiNode], kept_ids: list[int], id_map: dict[int, int]) -> list[tuple[int, int, str]]:
        kept_set = set(kept_ids)
        edges: set[tuple[int, int, str]] = set()
        for old_id in kept_ids:
            parent = nodes[old_id].parent_id
            while parent is not None and parent not in kept_set:
                parent = nodes[parent].parent_id
            if parent is not None:
                edges.add((id_map[parent], id_map[old_id], "parent_child"))
        by_parent: dict[int | None, list[int]] = defaultdict(list)
        for old_id in kept_ids:
            parent = nodes[old_id].parent_id
            while parent is not None and parent not in kept_set:
                parent = nodes[parent].parent_id
            by_parent[parent].append(old_id)
        for child_ids in by_parent.values():
            child_ids.sort(key=lambda old_id: nodes[old_id].child_index)
            for i in range(len(child_ids) - 1):
                edges.add((id_map[child_ids[i]], id_map[child_ids[i + 1]], "sibling_next"))
        spatial = [nodes[old_id] for old_id in kept_ids if node_salience(nodes[old_id]) >= 2.0]
        for src in spatial:
            src_center = center(src.bounds)
            for direction in ("up", "down", "left", "right"):
                candidates: list[tuple[float, UiNode]] = []
                for dst in spatial:
                    if dst.node_id == src.node_id:
                        continue
                    dst_center = center(dst.bounds)
                    if is_in_direction(src_center, dst_center, direction):
                        candidates.append((distance(src_center, dst_center), dst))
                candidates.sort(key=lambda item: item[0])
                for _, dst in candidates[: self.config.spatial_neighbors_per_direction]:
                    edges.add((id_map[src.node_id], id_map[dst.node_id], "spatial"))
        return sorted(edges, key=lambda item: (item[2], item[0], item[1]))[: self.config.max_edges]

    def _node_feature(self, node: UiNode, screen: tuple[int, int]) -> np.ndarray:
        x1, y1, x2, y2 = node.bounds
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        cx, cy = center(node.bounds)
        tokens = hashed_tokens(node_tokens(node), self.config.token_hash_dim)
        geometry = np.array([x1 / screen[0], y1 / screen[1], x2 / screen[0], y2 / screen[1], width / screen[0], height / screen[1], cx / screen[0], cy / screen[1]], dtype=np.float32)
        structure = np.array([min(node.depth, 10) / 10.0, min(len(node.children_ids), 20) / 20.0, min(node.child_index, 20) / 20.0, 1.0 if not node.children_ids else 0.0], dtype=np.float32)
        flags = np.array([float(node.visible), float(node.enabled), float(node.clickable), float(node.long_clickable), float(node.scrollable), float(node.editable), float(node.checkable), float(node.checked), float(node.selected), float(node.focused)], dtype=np.float32)
        return np.concatenate([tokens, geometry, structure, flags]).astype(np.float32)

    def _global_features(self, nodes: tuple[UiNode, ...], actions: list[ActionCandidate]) -> np.ndarray:
        if not nodes:
            return np.zeros(self.global_feature_dim, dtype=np.float32)
        count = len(nodes)
        unique_templates = {template_signature(node, coarse=True) for node in nodes}
        return np.array([
            count / max(1.0, float(self.config.max_nodes)),
            len(actions) / max(1.0, float(self.config.max_actions)),
            sum(1 for node in nodes if node.scrollable) / count,
            sum(1 for node in nodes if node.editable) / count,
            sum(1 for node in nodes if node.visible and node.enabled) / count,
            len(unique_templates) / count,
            min(sum(node.depth for node in nodes) / count, 10.0) / 10.0,
            sum(1 for node in nodes if node.clickable) / count,
        ], dtype=np.float32)

    def _fingerprint(self, nodes: tuple[UiNode, ...], edges: list[tuple[int, int, str]], actions: tuple[ActionCandidate, ...], coarse: bool) -> str:
        if not nodes:
            return "empty"
        payload = {
            "nodes": sorted(template_signature(node, coarse=coarse) for node in nodes),
            "edges": sorted(f"{kind}:{template_signature(nodes[src], coarse=coarse)}->{template_signature(nodes[dst], coarse=coarse)}" for src, dst, kind in edges if src < len(nodes) and dst < len(nodes)),
            "actions": sorted(action.metadata.get("template_key" if coarse else "action_key", action.signature) for action in actions),
        }
        return sha1(json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()



