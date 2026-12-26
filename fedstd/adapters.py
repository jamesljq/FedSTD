from __future__ import annotations
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
ADAPTER_HEADS = ('student', 'spatial', 'temporal')
BASE_ADAPTER = 'base'

class UpOnlyLoRALinear(nn.Module):

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError('UpOnlyLoRALinear expects an nn.Linear base layer')
        if rank <= 0:
            raise ValueError('rank must be positive')
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.active_adapter = 'student'
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        down = torch.empty(rank, self.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(down, a=math.sqrt(5))
        self.register_buffer('down', down)
        self.student = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32))
        self.register_buffer('spatial', torch.zeros(self.out_features, rank, dtype=torch.float32))
        self.register_buffer('temporal', torch.zeros(self.out_features, rank, dtype=torch.float32))

    def set_adapter(self, name: str) -> None:
        if name not in ADAPTER_HEADS and name != BASE_ADAPTER:
            raise ValueError(f'Unknown adapter head: {name!r}')
        self.active_adapter = name

    def _active_b(self) -> torch.Tensor:
        if self.active_adapter == 'student':
            return self.student
        if self.active_adapter == 'spatial':
            return self.spatial
        if self.active_adapter == 'temporal':
            return self.temporal
        if self.active_adapter == BASE_ADAPTER:
            raise RuntimeError('The base view has no trainable B tensor')
        raise RuntimeError(f'Invalid active adapter: {self.active_adapter!r}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active_adapter == BASE_ADAPTER:
            return out
        down = self.down.to(device=x.device, dtype=torch.float32)
        b = self._active_b().to(device=x.device, dtype=torch.float32)
        delta = F.linear(F.linear(x.float(), down), b) * self.scaling
        return out + delta.to(dtype=out.dtype)

    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, rank={self.rank}, scaling={self.scaling:g}, active_adapter={self.active_adapter!r}'

def iter_up_only_layers(model: nn.Module) -> Iterator[tuple[str, UpOnlyLoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, UpOnlyLoRALinear):
            yield (name, module)

def set_active_adapter(model: nn.Module, name: str) -> None:
    layers = list(iter_up_only_layers(model))
    if not layers:
        raise RuntimeError('No UpOnlyLoRALinear layers are mounted')
    for _, layer in layers:
        layer.set_adapter(name)

def selected_linear_paths(model: nn.Module, target_modules: Iterable[str], target_layer_indices: Iterable[int] | None=None, adapt_connector: bool=True) -> tuple[list[str], list[str]]:
    targets = set(target_modules)
    allowed_layers = None if target_layer_indices is None else {int(i) for i in target_layer_indices}
    language_paths: list[str] = []
    observed_layers: set[int] = set()
    merger_linear_paths: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if '.visual.merger.' in f'.{name}.':
            merger_linear_paths.append(name)
            continue
        match = re.search('(?:^|\\.)layers\\.(\\d+)\\.', name)
        if match is None:
            continue
        layer_index = int(match.group(1))
        observed_layers.add(layer_index)
        leaf = name.rsplit('.', 1)[-1]
        if leaf not in targets:
            continue
        if allowed_layers is not None and layer_index not in allowed_layers:
            continue
        language_paths.append(name)
    if allowed_layers is not None:
        missing = sorted(allowed_layers - observed_layers)
        if missing:
            raise ValueError(f'Requested target layer indices do not exist: {missing}')
    if adapt_connector and (not merger_linear_paths):
        raise ValueError('adapt_connector=True but no nn.Linear was found under visual.merger')
    connector_paths = merger_linear_paths[-1:] if adapt_connector else []
    return (language_paths, connector_paths)

def mount_up_only_lora(model: nn.Module, target_modules: Iterable[str], target_layer_indices: Iterable[int] | None=None, adapt_connector: bool=True, rank: int=8, alpha: float=16.0) -> dict[str, Any]:
    language_paths, connector_paths = selected_linear_paths(model, target_modules=target_modules, target_layer_indices=target_layer_indices, adapt_connector=adapt_connector)
    target_paths = language_paths + connector_paths
    if not target_paths:
        raise RuntimeError('No target linear layers were found; check target_modules')
    for path in target_paths:
        parent_path, _, leaf = path.rpartition('.')
        parent = model.get_submodule(parent_path) if parent_path else model
        current = getattr(parent, leaf)
        if isinstance(current, UpOnlyLoRALinear):
            raise RuntimeError(f'Layer is already wrapped: {path}')
        if not isinstance(current, nn.Linear):
            raise TypeError(f'Target is not nn.Linear: {path}')
        setattr(parent, leaf, UpOnlyLoRALinear(current, rank=rank, alpha=alpha))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for _, layer in iter_up_only_layers(model):
        layer.student.requires_grad_(True)
    layer_indices = sorted({int(match.group(1)) for path in language_paths if (match := re.search('(?:^|\\.)layers\\.(\\d+)\\.', path)) is not None})
    return {'language_paths': language_paths, 'connector_paths': connector_paths, 'layer_indices': layer_indices, 'rank': rank, 'alpha': alpha}

def _copy_state(model: nn.Module, state: Mapping[str, torch.Tensor], *, targets: Iterable[str], context: str) -> None:
    layers = list(iter_up_only_layers(model))
    if not layers:
        raise RuntimeError('No UpOnlyLoRALinear layers are mounted')
    expected = {name for name, _ in layers}
    provided = set(state)
    missing = sorted(expected - provided)
    extra = sorted(provided - expected)
    if missing or extra:
        raise ValueError(f'{context} adapter state does not match the mounted layers (missing={missing[:3]}, extra={extra[:3]})')
    with torch.no_grad():
        for name, layer in layers:
            value = state[name]
            if tuple(value.shape) != (layer.out_features, layer.rank):
                raise ValueError(f'Bad shape for {name}: {tuple(value.shape)}, expected {(layer.out_features, layer.rank)}')
            for target in targets:
                destination = layer.student if target == 'student' else getattr(layer, target)
                destination.copy_(value.to(device=destination.device, dtype=torch.float32))

def get_up_only_state(model: nn.Module, head: str='student') -> dict[str, torch.Tensor]:
    if head not in ADAPTER_HEADS:
        raise ValueError(f'Unknown adapter head: {head!r}')
    result: dict[str, torch.Tensor] = {}
    for name, layer in iter_up_only_layers(model):
        tensor = layer.student if head == 'student' else getattr(layer, head)
        result[name] = tensor.detach().to('cpu', dtype=torch.float32).clone()
    return result

def load_up_only_state(model: nn.Module, state: Mapping[str, torch.Tensor], *, targets: Iterable[str]=('student',), context: str='up-only') -> None:
    _copy_state(model, state, targets=targets, context=context)

def get_down_projection_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: layer.down.detach().to('cpu', dtype=torch.float32).clone() for name, layer in iter_up_only_layers(model)}
