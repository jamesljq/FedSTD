from __future__ import annotations
import torch
import torch.nn.functional as F

def active_answer_positions(labels: torch.Tensor, ignore_index: int=-100) -> tuple[torch.Tensor, torch.Tensor]:
    if labels.ndim != 2:
        raise ValueError('labels must have shape [batch, sequence]')
    if labels.shape[1] < 2:
        raise ValueError('labels must contain at least two positions')
    active = labels[:, 1:].ne(ignore_index)
    positions = torch.nonzero(active.any(dim=0), as_tuple=False).flatten()
    return (positions, active[:, positions])

def targets_for_positions(labels: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    if positions.ndim != 1:
        raise ValueError('positions must be one-dimensional')
    if labels.shape[1] < 2:
        raise ValueError('labels must contain at least two positions')
    if positions.numel() and (int(positions.min()) < 0 or int(positions.max()) >= labels.shape[1] - 1):
        raise IndexError('A logit position must be in [0, sequence_length - 2]')
    return labels[:, positions.to(labels.device) + 1]

def token_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, positions: torch.Tensor, *, ignore_index: int=-100) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError('logits must have shape [batch, positions, vocabulary]')
    targets = targets_for_positions(labels, positions)
    if logits.shape[:2] != targets.shape:
        raise ValueError(f'logits batch/position shape {tuple(logits.shape[:2])} does not match targets {tuple(targets.shape)}')
    valid = targets.ne(ignore_index)
    if not bool(valid.any()):
        return logits.float().sum() * 0.0
    return F.cross_entropy(logits.float()[valid], targets[valid], reduction='mean', ignore_index=ignore_index)

def per_sample_token_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, positions: torch.Tensor, *, ignore_index: int=-100) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError('logits must have shape [batch, positions, vocabulary]')
    targets = targets_for_positions(labels, positions)
    if logits.shape[:2] != targets.shape:
        raise ValueError('logits and targets have incompatible batch/position shapes')
    b, p, vocab = logits.shape
    per_token = F.cross_entropy(logits.float().reshape(-1, vocab), targets.reshape(-1), reduction='none', ignore_index=ignore_index).reshape(b, p)
    valid = targets.ne(ignore_index)
    denominator = valid.sum(dim=1).clamp_min(1).to(per_token.dtype)
    return (per_token * valid).sum(dim=1) / denominator

def response_kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, active_mask: torch.Tensor, *, temperature: float=1.0) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise ValueError('student and teacher logits must be [B, P, V]')
    if student_logits.shape != teacher_logits.shape:
        raise ValueError('student and teacher logits must have the same shape')
    if active_mask.shape != student_logits.shape[:2]:
        raise ValueError('active_mask must have shape [B, P]')
    if active_mask.dtype != torch.bool:
        raise TypeError('active_mask must be boolean')
    if not bool(active_mask.any()):
        return student_logits.float().sum() * 0.0
    student = student_logits.float()
    teacher = teacher_logits.detach().float()
    student_log_probs = F.log_softmax(student / temperature, dim=-1)
    teacher_log_probs = F.log_softmax(teacher / temperature, dim=-1)
    teacher_probs = teacher_log_probs.exp()
    per_token_kl = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    loss = (per_token_kl * active_mask).sum() / active_mask.sum()
    return loss * (temperature * temperature)
