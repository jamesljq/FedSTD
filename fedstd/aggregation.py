from __future__ import annotations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import torch

@dataclass
class LayerDiagnostics:
    weights: tuple[float, ...]
    bandwidth: float | None

    def as_dict(self) -> dict[str, Any]:
        return {'weights': list(self.weights), 'bandwidth': self.bandwidth}

def _pairwise_cosine_distances(increments: torch.Tensor, eps: float) -> torch.Tensor:
    k = increments.shape[0]
    vectors = increments.reshape(k, -1).to(torch.float64)
    dots = vectors @ vectors.transpose(0, 1)
    norms = torch.linalg.vector_norm(vectors, ord=2, dim=1)
    denom = norms[:, None] * norms[None, :] + eps
    cosine_similarity = (dots / denom).clamp(min=-1.0, max=1.0)
    distances = 1.0 - cosine_similarity
    distances.fill_diagonal_(0.0)
    return distances.clamp(min=0.0, max=2.0)

def kde_layer_weights(increments: Sequence[torch.Tensor] | torch.Tensor, *, eps: float=1e-08) -> tuple[torch.Tensor, dict[str, Any]]:
    if isinstance(increments, torch.Tensor):
        stacked = increments
    else:
        if len(increments) == 0:
            raise ValueError('At least one client increment is required')
        first = torch.as_tensor(increments[0])
        if any((tuple(torch.as_tensor(x).shape) != tuple(first.shape) for x in increments)):
            raise ValueError('All client increments must have the same shape')
        stacked = torch.stack([torch.as_tensor(x) for x in increments], dim=0)
    if stacked.ndim == 0 or stacked.shape[0] == 0:
        raise ValueError('Increments must have a non-empty leading client dimension')
    if eps <= 0:
        raise ValueError('eps must be positive')
    k = int(stacked.shape[0])
    original_device = stacked.device
    if k == 1:
        weights = torch.ones(1, dtype=torch.float64, device=original_device)
        distances = torch.zeros((1, 1), dtype=torch.float64, device=original_device)
        return (weights, {'distance': distances, 'bandwidth': 0.0, 'affinity': torch.ones_like(distances), 'density': torch.ones_like(weights)})
    distances = _pairwise_cosine_distances(stacked, eps)
    off_diagonal = ~torch.eye(k, dtype=torch.bool, device=distances.device)
    bandwidth = distances[off_diagonal].mean()
    affinity = torch.exp(-(distances.square() / (bandwidth.square() + eps)))
    density = affinity.sum(dim=1)
    inverse_density = density.reciprocal()
    weights = inverse_density / inverse_density.sum()
    if not torch.isfinite(weights).all():
        raise FloatingPointError('Non-finite KDE weights')
    return (weights, {'distance': distances, 'bandwidth': float(bandwidth.item()), 'affinity': affinity, 'density': density})

def _aggregate_one_layer(base: torch.Tensor, client_updates: Sequence[torch.Tensor], *, method: str, eps: float) -> tuple[torch.Tensor, LayerDiagnostics]:
    if method not in {'kde', 'fedavg'}:
        raise ValueError("method must be 'kde' or 'fedavg'")
    if not client_updates:
        raise ValueError('At least one client update is required')
    base_tensor = torch.as_tensor(base)
    for update in client_updates:
        if tuple(update.shape) != tuple(base_tensor.shape):
            raise ValueError(f'Client update shape {tuple(update.shape)} does not match base shape {tuple(base_tensor.shape)}')
    k = len(client_updates)
    increments = torch.stack([update.to(device=base_tensor.device, dtype=torch.float64) - base_tensor.to(torch.float64) for update in client_updates], dim=0)
    if method == 'fedavg':
        weights = torch.full((k,), 1.0 / k, dtype=torch.float64, device=increments.device)
        bandwidth: float | None = None
    else:
        weights, diagnostics = kde_layer_weights(increments, eps=eps)
        bandwidth = float(diagnostics['bandwidth'])
    new_weight = base_tensor.to(torch.float64) + torch.einsum('k,k...->...', weights, increments)
    return (new_weight.to(dtype=base_tensor.dtype), LayerDiagnostics(weights=tuple((float(x) for x in weights.detach().cpu().tolist())), bandwidth=bandwidth))

def aggregate_layerwise(base_state: Mapping[str, torch.Tensor], client_states: Sequence[Mapping[str, torch.Tensor]], *, method: str='kde', eps: float=1e-08) -> tuple[dict[str, torch.Tensor], dict[str, LayerDiagnostics]]:
    if not client_states:
        raise ValueError('At least one client state is required')
    if eps <= 0:
        raise ValueError('eps must be positive')
    expected_keys = set(base_state)
    for index, state in enumerate(client_states):
        if set(state) != expected_keys:
            missing = sorted(expected_keys - set(state))
            extra = sorted(set(state) - expected_keys)
            raise ValueError(f'Client {index} state keys differ from base state (missing={missing[:3]}, extra={extra[:3]})')
    new_state: dict[str, torch.Tensor] = {}
    diagnostics: dict[str, LayerDiagnostics] = {}
    for name in sorted(expected_keys):
        base = torch.as_tensor(base_state[name])
        updates = [torch.as_tensor(state[name]).to(device=base.device) for state in client_states]
        new_state[name], diagnostics[name] = _aggregate_one_layer(base, updates, method=method, eps=eps)
    return (new_state, diagnostics)
