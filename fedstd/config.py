from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

def _only_known(cls: type, values: dict[str, Any], section: str) -> dict[str, Any]:
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {', '.join(unknown)}")
    return values

@dataclass
class ModelConfig:
    model_id: str = 'Qwen/Qwen2.5-VL-3B-Instruct'
    device: str = 'cuda'
    dtype: str = 'bfloat16'
    lora_rank: int = 8
    lora_alpha: float = 16.0
    target_modules: list[str] = field(default_factory=lambda: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
    target_layer_indices: list[int] | None = None
    adapt_connector: bool = True
    attn_implementation: str | None = None
    gradient_checkpointing: bool = False
    image_min_pixels: int = 3136
    image_max_pixels: int = 401408

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError('model.model_id is required')
        if self.lora_rank <= 0:
            raise ValueError('model.lora_rank must be positive')
        if self.lora_alpha <= 0:
            raise ValueError('model.lora_alpha must be positive')
        if self.image_min_pixels <= 0 or self.image_max_pixels < self.image_min_pixels:
            raise ValueError('require 0 < image_min_pixels <= image_max_pixels')
        if self.dtype not in {'float32', 'float16', 'bfloat16'}:
            raise ValueError('model.dtype must be float32, float16, or bfloat16')

@dataclass
class DataConfig:
    root: str = '../FedSTD-data/federated_real_available'

@dataclass
class FederatedConfig:
    num_clients: int = 2
    num_stages: int = 3

    def __post_init__(self) -> None:
        if self.num_clients <= 0 or self.num_stages <= 0:
            raise ValueError('federated.num_clients and num_stages must be positive')

@dataclass
class TrainingConfig:
    rounds: int = 1
    local_steps: int = 10
    batch_size: int = 1
    replay_batch_size: int = 1
    learning_rate: float = 1e-05
    weight_decay: float = 0.0
    grad_clip: float = 1.0

    def __post_init__(self) -> None:
        if self.rounds <= 0 or self.local_steps <= 0:
            raise ValueError('training.rounds and local_steps must be positive')
        if self.batch_size <= 0 or self.replay_batch_size <= 0:
            raise ValueError('training batch sizes must be positive')
        if self.learning_rate <= 0:
            raise ValueError('training.learning_rate must be positive')

@dataclass
class ReplayConfig:
    budget: int = 20
    beta: float = 0.5
    eps: float = 1e-08

    def __post_init__(self) -> None:
        if self.budget < 0:
            raise ValueError('replay.budget must be non-negative')
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError('replay.beta must be in [0, 1]')

@dataclass
class DistillationConfig:
    lambda_temporal: float = 0.5
    lambda_spatial: float = 0.5
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.lambda_temporal < 0 or self.lambda_spatial < 0:
            raise ValueError('distillation lambdas must be non-negative')
        if self.temperature <= 0:
            raise ValueError('distillation.temperature must be positive')

@dataclass
class AggregationConfig:
    method: str = 'kde'
    eps: float = 1e-08

    def __post_init__(self) -> None:
        if self.method not in {'kde', 'fedavg'}:
            raise ValueError("aggregation.method must be 'kde' or 'fedavg'")

@dataclass
class ExperimentConfig:
    seed: int = 42
    output_dir: str = 'runs/fedstd'
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> 'ExperimentConfig':
        raw = _only_known(cls, raw, 'config')
        sections = {'model': ModelConfig, 'data': DataConfig, 'federated': FederatedConfig, 'training': TrainingConfig, 'replay': ReplayConfig, 'distillation': DistillationConfig, 'aggregation': AggregationConfig}
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key in sections:
                if not isinstance(value, dict):
                    raise ValueError(f"Config section '{key}' must be an object")
                section_cls = sections[key]
                kwargs[key] = section_cls(**_only_known(section_cls, value, key))
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> 'ExperimentConfig':
        with Path(path).open('r', encoding='utf-8') as handle:
            raw = json.load(handle)
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
