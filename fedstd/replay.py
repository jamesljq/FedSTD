from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
import torch

@dataclass
class ReplayEntry:
    sample: Any
    stage: int
    priority: float
    embedding: torch.Tensor

def _as_float_matrix(value: torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.ndim != 2:
        raise ValueError(f'{name} must be a 2-D matrix')
    if not torch.isfinite(tensor).all():
        raise ValueError(f'{name} contains non-finite values')
    return tensor

def _normalize_rows(matrix: torch.Tensor, eps: float=1e-12) -> torch.Tensor:
    return matrix / torch.linalg.vector_norm(matrix, dim=1, keepdim=True).clamp_min(eps)

def select_blindspot_replay(existing: list[ReplayEntry], *, stage: int, candidates: list[Any], losses: torch.Tensor, embeddings: torch.Tensor, budget: int, beta: float=0.5, eps: float=1e-08) -> list[ReplayEntry]:
    if stage < 1:
        raise ValueError('stage must be at least 1')
    if budget < 0:
        raise ValueError('budget must be non-negative')
    if not 0.0 <= beta <= 1.0:
        raise ValueError('beta must lie in [0, 1]')
    if eps <= 0:
        raise ValueError('eps must be positive')
    quota = int(budget) // int(stage)
    if quota == 0:
        return []
    by_stage: dict[int, list[tuple[int, ReplayEntry]]] = defaultdict(list)
    for index, entry in enumerate(existing):
        by_stage[int(entry.stage)].append((index, entry))
    retained: list[ReplayEntry] = []
    for old_stage in sorted(by_stage):
        ranked = sorted(by_stage[old_stage], key=lambda pair: (-float(pair[1].priority), pair[0]))
        retained.extend((entry for _, entry in ranked[:quota]))
    if not candidates:
        return retained
    if len(candidates) != len(losses):
        raise ValueError('candidates and losses must have the same length')
    if len(candidates) != len(embeddings):
        raise ValueError('candidates and embeddings must have the same length')
    raw_losses = torch.as_tensor(losses, dtype=torch.float32).flatten()
    if raw_losses.numel() != len(candidates):
        raise ValueError('losses must contain one scalar per candidate')
    if not torch.isfinite(raw_losses).all():
        raise ValueError('losses contain non-finite values')
    if bool((raw_losses < 0).any()):
        raise ValueError('losses must be non-negative')
    candidate_embeddings = _normalize_rows(_as_float_matrix(embeddings, 'embeddings')).to('cpu')
    if candidate_embeddings.shape[0] != len(candidates):
        raise ValueError('embeddings must contain one row per candidate')
    if retained:
        reference = _normalize_rows(torch.stack([entry.embedding.to('cpu', dtype=torch.float32) for entry in retained]))
        if reference.shape[1] != candidate_embeddings.shape[1]:
            raise ValueError('existing replay embeddings have a different dimension')
    else:
        reference = None
    normalized_losses = raw_losses / (raw_losses.max() + eps)
    existing_current = sum((1 for entry in retained if int(entry.stage) == int(stage)))
    additions_left = max(0, quota - existing_current)
    selected: list[ReplayEntry] = []
    unselected = torch.ones(len(candidates), dtype=torch.bool)
    best_similarity: torch.Tensor | None = None
    if reference is not None:
        best_similarity = (candidate_embeddings @ reference.transpose(0, 1)).max(dim=1).values
    if reference is None and additions_left > 0 and bool(unselected.any()):
        seed = int(torch.argmax(normalized_losses).item())
        priority = float(beta * normalized_losses[seed].item())
        selected.append(ReplayEntry(sample=candidates[seed], stage=int(stage), priority=priority, embedding=candidate_embeddings[seed].clone()))
        unselected[seed] = False
        additions_left -= 1
        best_similarity = candidate_embeddings @ candidate_embeddings[seed]
    while additions_left > 0 and bool(unselected.any()):
        if best_similarity is None:
            best_similarity = torch.full((len(candidates),), -1.0, dtype=torch.float32)
        diversity = 1.0 - best_similarity.clamp(min=-1.0, max=1.0)
        priority_scores = beta * normalized_losses + (1.0 - beta) * diversity
        masked_scores = priority_scores.masked_fill(~unselected, float('-inf'))
        chosen = int(torch.argmax(masked_scores).item())
        if not bool(unselected[chosen]):
            break
        selected.append(ReplayEntry(sample=candidates[chosen], stage=int(stage), priority=float(priority_scores[chosen].item()), embedding=candidate_embeddings[chosen].clone()))
        unselected[chosen] = False
        additions_left -= 1
        new_similarities = candidate_embeddings @ candidate_embeddings[chosen]
        best_similarity = torch.maximum(best_similarity, new_similarities)
    return retained + selected
