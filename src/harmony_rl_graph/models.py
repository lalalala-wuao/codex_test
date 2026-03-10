from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TORCH_AVAILABLE = False
TORCH_IMPORT_ERROR: Exception | None = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception as exc:  # pragma: no cover - exercised only when torch is unavailable
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_IMPORT_ERROR = exc


class TorchModuleBase(nn.Module if TORCH_AVAILABLE else object):
    def _require_torch(self) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is required for training modules. Install the optional training dependency first."
            ) from TORCH_IMPORT_ERROR


class DenseBlock(TorchModuleBase):
    def __init__(self, input_dim: int, hidden_dim: int = 256, depth: int = 4) -> None:
        self._require_torch()
        super().__init__()
        self.layers = nn.ModuleList()
        current_dim = input_dim
        for _ in range(max(1, depth)):
            self.layers.append(nn.Linear(current_dim, hidden_dim))
            current_dim += hidden_dim
        self.output_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._require_torch()
        features = [x]
        for layer in self.layers:
            hidden = torch.relu(layer(torch.cat(features, dim=-1)))
            features.append(hidden)
        return features[-1]


class MLP(TorchModuleBase):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, depth: int = 2) -> None:
        self._require_torch()
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for _ in range(max(1, depth - 1)):
            layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._require_torch()
        return self.net(x)


class PaddedGINLayer(TorchModuleBase):
    def __init__(self, feature_dim: int, hidden_dim: int) -> None:
        self._require_torch()
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_mask: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        self._require_torch()
        batch_size, max_nodes, _ = node_features.shape
        aggregated = torch.zeros_like(node_features)
        for batch_index in range(batch_size):
            valid_edges = edge_mask[batch_index] > 0
            if valid_edges.any():
                src = edge_index[batch_index, 0, valid_edges].long()
                dst = edge_index[batch_index, 1, valid_edges].long()
                valid = (src >= 0) & (src < max_nodes) & (dst >= 0) & (dst < max_nodes)
                if valid.any():
                    src = src[valid]
                    dst = dst[valid]
                    aggregated[batch_index].index_add_(0, dst, node_features[batch_index, src])
        updated = (1.0 + self.eps) * node_features + aggregated
        output = self.mlp(updated)
        return output * node_mask.unsqueeze(-1)


class PaddedGINEncoder(TorchModuleBase):
    def __init__(self, node_feature_dim: int, hidden_dim: int = 128, depth: int = 3, output_dim: int = 96) -> None:
        self._require_torch()
        super().__init__()
        layers: list[PaddedGINLayer] = []
        current_dim = node_feature_dim
        for _ in range(max(1, depth)):
            layers.append(PaddedGINLayer(current_dim, hidden_dim))
            current_dim = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        node_mask: torch.Tensor,
        edge_index: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        self._require_torch()
        hidden = node_features
        for layer in self.layers:
            hidden = layer(hidden, edge_index, edge_mask, node_mask)
        masked = hidden * node_mask.unsqueeze(-1)
        denom = node_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_pool = masked.sum(dim=1) / denom
        max_pool = masked.masked_fill(node_mask.unsqueeze(-1) <= 0, -1e9).max(dim=1).values
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))
        return self.readout(torch.cat([mean_pool, max_pool], dim=-1))


@dataclass(slots=True)
class GraphBatch:
    node_features: Any
    node_mask: Any
    edge_index: Any
    edge_mask: Any


class StateActionQNetwork(TorchModuleBase):
    def __init__(
        self,
        state_vector_dim: int,
        action_feature_dim: int,
        node_feature_dim: int | None = None,
        state_embedding_dim: int = 96,
        action_embedding_dim: int = 96,
        hidden_dim: int = 256,
        dense_depth: int = 4,
        use_graph_encoder: bool = False,
    ) -> None:
        self._require_torch()
        super().__init__()
        self.use_graph_encoder = use_graph_encoder
        if use_graph_encoder:
            if node_feature_dim is None:
                raise ValueError("node_feature_dim is required when use_graph_encoder=True")
            self.graph_encoder = PaddedGINEncoder(node_feature_dim=node_feature_dim, hidden_dim=hidden_dim // 2, output_dim=state_embedding_dim)
            self.state_projector = None
        else:
            self.graph_encoder = None
            self.state_projector = nn.Sequential(
                nn.Linear(state_vector_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, state_embedding_dim),
            )
        self.action_projector = nn.Sequential(
            nn.Linear(action_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_embedding_dim),
        )
        self.trunk = DenseBlock(state_embedding_dim + action_embedding_dim, hidden_dim=hidden_dim, depth=dense_depth)
        self.value_head = MLP(self.trunk.output_dim, hidden_dim, 1, depth=2)
        self.advantage_head = MLP(self.trunk.output_dim, hidden_dim, 1, depth=2)

    def encode_state(
        self,
        state_vectors: torch.Tensor | None = None,
        graph_batch: GraphBatch | None = None,
    ) -> torch.Tensor:
        self._require_torch()
        if self.use_graph_encoder:
            if graph_batch is None:
                raise ValueError("graph_batch is required when use_graph_encoder=True")
            return self.graph_encoder(
                graph_batch.node_features,
                graph_batch.node_mask,
                graph_batch.edge_index,
                graph_batch.edge_mask,
            )
        if state_vectors is None:
            raise ValueError("state_vectors are required when use_graph_encoder=False")
        return self.state_projector(state_vectors)

    def forward(
        self,
        state_vectors: torch.Tensor | None,
        action_features: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        graph_batch: GraphBatch | None = None,
    ) -> torch.Tensor:
        self._require_torch()
        state_emb = self.encode_state(state_vectors=state_vectors, graph_batch=graph_batch)
        action_emb = self.action_projector(action_features)
        expanded_state = state_emb.unsqueeze(1).expand(-1, action_emb.shape[1], -1)
        trunk_input = torch.cat([expanded_state, action_emb], dim=-1)
        hidden = self.trunk(trunk_input)
        values = self.value_head(hidden)
        advantages = self.advantage_head(hidden)
        advantages = advantages - advantages.mean(dim=1, keepdim=True)
        q_values = (values + advantages).squeeze(-1)
        if action_mask is not None:
            q_values = q_values.masked_fill(action_mask <= 0, -1e9)
        return q_values
