from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from .models import GraphBatch, StateActionQNetwork, TORCH_AVAILABLE, TORCH_IMPORT_ERROR, torch, nn, F
from .replay_buffer import ReplayBatch


@dataclass(slots=True)
class AgentConfig:
    gamma: float = 0.99
    learning_rate: float = 1e-4
    target_update_interval: int = 32
    demo_margin: float = 0.8
    td_loss_weight: float = 0.5
    bc_loss_weight: float = 1.0
    margin_loss_weight: float = 1.0
    grad_clip_norm: float = 10.0
    reward_clip_abs: float = 5.0
    priority_clip_abs: float = 5.0
    td_huber_delta: float = 1.0
    use_graph_encoder: bool = False
    state_embedding_dim: int = 96
    action_embedding_dim: int = 96
    hidden_dim: int = 256
    dense_depth: int = 4
    epsilon_eval: float = 0.05


class DQFDAgent:
    def _to_tensor(self, value: Any, *, dtype: Any, unsqueeze: bool = False) -> Any:
        if isinstance(value, np.ndarray):
            tensor = torch.tensor(value.tolist(), dtype=dtype, device=self.device)
        else:
            tensor = torch.tensor(value, dtype=dtype, device=self.device)
        return tensor.unsqueeze(0) if unsqueeze else tensor

    def __init__(
        self,
        state_vector_dim: int,
        action_feature_dim: int,
        node_feature_dim: int | None = None,
        config: AgentConfig | None = None,
        device: str = "cpu",
    ) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is required for DQFDAgent. Install the optional training dependency first."
            ) from TORCH_IMPORT_ERROR
        self.config = config or AgentConfig()
        self.device = torch.device(device)
        self.online_net = StateActionQNetwork(
            state_vector_dim=state_vector_dim,
            action_feature_dim=action_feature_dim,
            node_feature_dim=node_feature_dim,
            state_embedding_dim=self.config.state_embedding_dim,
            action_embedding_dim=self.config.action_embedding_dim,
            hidden_dim=self.config.hidden_dim,
            dense_depth=self.config.dense_depth,
            use_graph_encoder=self.config.use_graph_encoder,
        ).to(self.device)
        self.target_net = StateActionQNetwork(
            state_vector_dim=state_vector_dim,
            action_feature_dim=action_feature_dim,
            node_feature_dim=node_feature_dim,
            state_embedding_dim=self.config.state_embedding_dim,
            action_embedding_dim=self.config.action_embedding_dim,
            hidden_dim=self.config.hidden_dim,
            dense_depth=self.config.dense_depth,
            use_graph_encoder=self.config.use_graph_encoder,
        ).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.config.learning_rate)
        self.training_steps = 0

    def select_action(
        self,
        state_vector: np.ndarray,
        action_features: np.ndarray,
        action_mask: np.ndarray,
        graph_payload: dict[str, np.ndarray] | None = None,
        epsilon: float | None = None,
    ) -> int:
        if np.random.random() < (self.config.epsilon_eval if epsilon is None else epsilon):
            valid = np.flatnonzero(action_mask > 0)
            if len(valid) == 0:
                return 0
            return int(np.random.choice(valid))
        self.online_net.eval()
        with torch.no_grad():
            state_tensor = self._to_tensor(state_vector, dtype=torch.float32, unsqueeze=True)
            action_tensor = self._to_tensor(action_features, dtype=torch.float32, unsqueeze=True)
            mask_tensor = self._to_tensor(action_mask, dtype=torch.float32, unsqueeze=True)
            graph_batch = self._graph_batch_from_single(graph_payload) if graph_payload is not None else None
            q_values = self.online_net(state_tensor, action_tensor, mask_tensor, graph_batch=graph_batch)
            return int(torch.argmax(q_values, dim=1).item())

    def behavior_clone(self, batch: ReplayBatch) -> dict[str, float]:
        tensors = self._batch_to_tensors(batch)
        q_values = self.online_net(
            tensors["state_vectors"],
            tensors["action_features"],
            tensors["action_masks"],
            graph_batch=tensors["state_graph_batch"],
        )
        loss = F.cross_entropy(q_values, tensors["action_indices"])
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        return {"loss_total": float(loss.item()), "loss_bc": float(loss.item()), "loss_td": 0.0, "loss_margin": 0.0}

    def update(self, batch: ReplayBatch, bc_only: bool = False) -> dict[str, float]:
        if bc_only:
            metrics = self.behavior_clone(batch)
            self.training_steps += 1
            if self.training_steps % self.config.target_update_interval == 0:
                self.target_net.load_state_dict(self.online_net.state_dict())
            return metrics

        tensors = self._batch_to_tensors(batch)
        q_values = self.online_net(
            tensors["state_vectors"],
            tensors["action_features"],
            tensors["action_masks"],
            graph_batch=tensors["state_graph_batch"],
        )
        chosen_q = q_values.gather(1, tensors["action_indices"].unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_online = self.online_net(
                tensors["next_state_vectors"],
                tensors["next_action_features"],
                tensors["next_action_masks"],
                graph_batch=tensors["next_state_graph_batch"],
            )
            next_actions = torch.argmax(next_q_online, dim=1)
            next_q_target = self.target_net(
                tensors["next_state_vectors"],
                tensors["next_action_features"],
                tensors["next_action_masks"],
                graph_batch=tensors["next_state_graph_batch"],
            )
            next_q = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            td_target = tensors["rewards"] + self.config.gamma * (1.0 - tensors["dones"]) * next_q

        td_error = td_target - chosen_q
        td_loss_unreduced = F.smooth_l1_loss(chosen_q, td_target, reduction="none", beta=self.config.td_huber_delta)
        td_loss = (td_loss_unreduced * tensors["weights"]).mean()

        demo_mask = tensors["demo_mask"]
        if demo_mask.any():
            bc_loss = F.cross_entropy(q_values[demo_mask], tensors["action_indices"][demo_mask])
            margin_loss = self._margin_loss(q_values[demo_mask], tensors["action_indices"][demo_mask])
        else:
            bc_loss = torch.zeros((), device=self.device)
            margin_loss = torch.zeros((), device=self.device)

        loss = (
            self.config.td_loss_weight * td_loss
            + self.config.bc_loss_weight * bc_loss
            + self.config.margin_loss_weight * margin_loss
        )
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        self.training_steps += 1
        if self.training_steps % self.config.target_update_interval == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())
        return {
            "loss_total": float(loss.item()),
            "loss_td": float(td_loss.item()),
            "loss_bc": float(bc_loss.item()),
            "loss_margin": float(margin_loss.item()),
            "td_error_mean": float(td_error.abs().mean().item()),
            "priority_mean": float((td_error.abs() + 1e-6).mean().item()),
        }

    def priority_from_batch(self, batch: ReplayBatch) -> np.ndarray:
        tensors = self._batch_to_tensors(batch)
        with torch.no_grad():
            q_values = self.online_net(
                tensors["state_vectors"],
                tensors["action_features"],
                tensors["action_masks"],
                graph_batch=tensors["state_graph_batch"],
            )
            chosen_q = q_values.gather(1, tensors["action_indices"].unsqueeze(1)).squeeze(1)
            next_q_online = self.online_net(
                tensors["next_state_vectors"],
                tensors["next_action_features"],
                tensors["next_action_masks"],
                graph_batch=tensors["next_state_graph_batch"],
            )
            next_actions = torch.argmax(next_q_online, dim=1)
            next_q_target = self.target_net(
                tensors["next_state_vectors"],
                tensors["next_action_features"],
                tensors["next_action_masks"],
                graph_batch=tensors["next_state_graph_batch"],
            )
            next_q = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            td_target = tensors["rewards"] + self.config.gamma * (1.0 - tensors["dones"]) * next_q
            td_error = (td_target - chosen_q).abs().detach().cpu().float().tolist()
        priorities = np.asarray(td_error, dtype=np.float32) + 1e-6
        return np.clip(priorities, 1e-6, self.config.priority_clip_abs)

    def _margin_loss(self, q_values: torch.Tensor, action_indices: torch.Tensor) -> torch.Tensor:
        margins = torch.full_like(q_values, self.config.demo_margin)
        margins.scatter_(1, action_indices.unsqueeze(1), 0.0)
        chosen_q = q_values.gather(1, action_indices.unsqueeze(1)).squeeze(1)
        max_margin = (q_values + margins).max(dim=1).values
        return torch.relu(max_margin - chosen_q).mean()

    def _graph_batch_from_single(self, graph_payload: dict[str, np.ndarray] | None) -> GraphBatch | None:
        if graph_payload is None or not self.config.use_graph_encoder:
            return None
        return GraphBatch(
            node_features=self._to_tensor(graph_payload["node_features"], dtype=torch.float32, unsqueeze=True),
            node_mask=self._to_tensor(graph_payload["node_mask"], dtype=torch.float32, unsqueeze=True),
            edge_index=self._to_tensor(graph_payload["edge_index"], dtype=torch.long, unsqueeze=True),
            edge_mask=self._to_tensor(graph_payload["edge_mask"], dtype=torch.float32, unsqueeze=True),
        )

    def _batch_to_tensors(self, batch: ReplayBatch) -> dict[str, Any]:
        transitions = batch.transitions
        state_vectors = self._to_tensor(np.stack([item.state_vector for item in transitions]), dtype=torch.float32)
        action_features = self._to_tensor(np.stack([item.action_features for item in transitions]), dtype=torch.float32)
        action_masks = self._to_tensor(np.stack([item.action_mask for item in transitions]), dtype=torch.float32)
        next_state_vectors = self._to_tensor(np.stack([item.next_state_vector for item in transitions]), dtype=torch.float32)
        next_action_features = self._to_tensor(np.stack([item.next_action_features for item in transitions]), dtype=torch.float32)
        next_action_masks = self._to_tensor(np.stack([item.next_action_mask for item in transitions]), dtype=torch.float32)
        clipped_rewards = [float(max(-self.config.reward_clip_abs, min(self.config.reward_clip_abs, item.reward))) for item in transitions]
        rewards = self._to_tensor(clipped_rewards, dtype=torch.float32)
        dones = self._to_tensor([float(item.done) for item in transitions], dtype=torch.float32)
        action_indices = self._to_tensor([item.action_index for item in transitions], dtype=torch.long)
        weights = self._to_tensor(batch.weights.tolist() if len(batch.weights) else [1.0] * len(transitions), dtype=torch.float32)
        demo_mask = self._to_tensor([bool(item.demo) for item in transitions], dtype=torch.bool)
        state_graph_batch = self._stack_graph_batch([item.state_graph for item in transitions])
        next_state_graph_batch = self._stack_graph_batch([item.next_state_graph for item in transitions])
        return {
            "state_vectors": state_vectors,
            "action_features": action_features,
            "action_masks": action_masks,
            "next_state_vectors": next_state_vectors,
            "next_action_features": next_action_features,
            "next_action_masks": next_action_masks,
            "rewards": rewards,
            "dones": dones,
            "action_indices": action_indices,
            "weights": weights,
            "demo_mask": demo_mask,
            "state_graph_batch": state_graph_batch,
            "next_state_graph_batch": next_state_graph_batch,
        }

    def _stack_graph_batch(self, graph_payloads: list[dict[str, np.ndarray] | None]) -> GraphBatch | None:
        if not self.config.use_graph_encoder:
            return None
        if not graph_payloads or any(payload is None for payload in graph_payloads):
            raise ValueError("Graph encoder mode requires graph payloads for every transition")
        node_features = self._to_tensor(np.stack([payload["node_features"] for payload in graph_payloads if payload is not None]), dtype=torch.float32)
        node_mask = self._to_tensor(np.stack([payload["node_mask"] for payload in graph_payloads if payload is not None]), dtype=torch.float32)
        edge_index = self._to_tensor(np.stack([payload["edge_index"] for payload in graph_payloads if payload is not None]), dtype=torch.long)
        edge_mask = self._to_tensor(np.stack([payload["edge_mask"] for payload in graph_payloads if payload is not None]), dtype=torch.float32)
        return GraphBatch(node_features=node_features, node_mask=node_mask, edge_index=edge_index, edge_mask=edge_mask)
