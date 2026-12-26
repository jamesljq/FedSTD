from __future__ import annotations
from collections.abc import Sequence
from typing import Any
import torch
from .adapters import BASE_ADAPTER, get_down_projection_state, get_up_only_state, iter_up_only_layers, load_up_only_state, mount_up_only_lora, set_active_adapter
from .config import ExperimentConfig, ModelConfig
from .data import QwenVLCollator, VQASample
from .distillation import per_sample_token_cross_entropy
_MODEL_INPUT_KEYS = ('input_ids', 'attention_mask', 'pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw', 'second_per_grid_ts')

def _torch_dtype(name: str) -> torch.dtype:
    return {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}[name]

class QwenVLBackend:

    def __init__(self, model: torch.nn.Module, processor: Any, collator: QwenVLCollator, *, device: torch.device | str, mount_info: dict[str, Any]) -> None:
        self.model = model
        self.processor = processor
        self.collator = collator
        self.device = torch.device(device)
        self.mount_info = mount_info
        self.model.eval()

    @property
    def adapter_names(self) -> list[str]:
        return [name for name, _ in iter_up_only_layers(self.model)]

    def set_active_adapter(self, name: str) -> None:
        set_active_adapter(self.model, name)

    def to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        return {key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}

    def collate(self, samples: Sequence[VQASample]) -> dict[str, Any]:
        return self.to_device(self.collator(samples))

    def load_global_round(self, global_state: dict[str, torch.Tensor]) -> None:
        load_up_only_state(self.model, global_state, targets=('student', 'spatial'), context='global round')
        self.set_active_adapter('student')

    def load_temporal_teacher(self, state: dict[str, torch.Tensor] | None) -> None:
        if state is None:
            state = {name: torch.zeros(layer.out_features, layer.rank) for name, layer in iter_up_only_layers(self.model)}
        load_up_only_state(self.model, state, targets=('temporal',), context='temporal teacher')

    def student_state(self) -> dict[str, torch.Tensor]:
        return get_up_only_state(self.model, 'student')

    def down_projection_state(self) -> dict[str, torch.Tensor]:
        return get_down_projection_state(self.model)

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [layer.student for _, layer in iter_up_only_layers(self.model) if layer.student.requires_grad]

    def forward_answer_logits(self, batch: dict[str, Any], adapter: str) -> torch.Tensor:
        self.set_active_adapter(adapter)
        kwargs = {key: batch[key] for key in _MODEL_INPUT_KEYS if key in batch}
        outputs = self.model(**kwargs, use_cache=False, return_dict=True, logits_to_keep=batch['positions'])
        return outputs.logits

    def visual_embeddings(self, batch: dict[str, Any]) -> torch.Tensor:
        with torch.no_grad():
            previous_adapter = next(iter_up_only_layers(self.model))[1].active_adapter
            self.set_active_adapter(BASE_ADAPTER)
            try:
                image_features = self.model.model.get_image_features(pixel_values=batch['pixel_values'], image_grid_thw=batch['image_grid_thw'])
                counts = batch['image_counts'].detach().cpu().tolist()
                if sum((int(count) for count in counts)) != len(image_features):
                    raise RuntimeError('Image grid count does not match Qwen processor output')
                pooled: list[torch.Tensor] = []
                offset = 0
                for count in counts:
                    group = image_features[offset:offset + int(count)]
                    offset += int(count)
                    if not group:
                        raise RuntimeError('Every sample must have at least one image')
                    pooled.append(torch.cat(group, dim=0).float().mean(dim=0))
                return torch.stack(pooled, dim=0)
            finally:
                self.set_active_adapter(previous_adapter)

    @torch.no_grad()
    def score_replay_candidates(self, samples: Sequence[VQASample], *, batch_size: int=1) -> tuple[torch.Tensor, torch.Tensor]:
        if not samples:
            raise ValueError('No replay candidates to score')
        losses_out: list[torch.Tensor] = []
        embeddings_out: list[torch.Tensor] = []
        for start in range(0, len(samples), batch_size):
            chunk = list(samples[start:start + batch_size])
            batch = self.collate(chunk)
            logits = self.forward_answer_logits(batch, 'temporal')
            per_sample_loss = per_sample_token_cross_entropy(logits, batch['labels'], batch['positions'])
            embeddings = self.visual_embeddings(batch)
            losses_out.append(per_sample_loss.detach().to('cpu', torch.float32))
            embeddings_out.append(embeddings.detach().to('cpu', torch.float32))
        return (torch.cat(losses_out), torch.cat(embeddings_out, dim=0))

def _build_processor(model_config: ModelConfig) -> Any:
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(model_config.model_id)

def build_backend(config: ExperimentConfig) -> QwenVLBackend:
    from transformers import Qwen2_5_VLForConditionalGeneration
    model_config = config.model
    dtype = _torch_dtype(model_config.dtype)
    device = torch.device(model_config.device)
    processor = _build_processor(model_config)
    load_kwargs: dict[str, Any] = {'dtype': dtype}
    if model_config.attn_implementation:
        load_kwargs['attn_implementation'] = model_config.attn_implementation
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_config.model_id, **load_kwargs)
    model.to(device)
    mount_info = mount_up_only_lora(model, target_modules=model_config.target_modules, target_layer_indices=model_config.target_layer_indices, adapt_connector=model_config.adapt_connector, rank=model_config.lora_rank, alpha=model_config.lora_alpha)
    if model_config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if hasattr(model, 'config'):
            model.config.use_cache = False
    collator = QwenVLCollator(processor, min_pixels=model_config.image_min_pixels, max_pixels=model_config.image_max_pixels)
    mount_info['model_id'] = model_config.model_id
    return QwenVLBackend(model=model, processor=processor, collator=collator, device=device, mount_info=mount_info)
