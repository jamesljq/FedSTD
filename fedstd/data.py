from __future__ import annotations
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import torch
from PIL import Image
from .distillation import active_answer_positions

@dataclass(frozen=True)
class VQASample:
    id: str
    images: tuple[Path, ...]
    question: str
    answer: str

def _load_jsonl(path: Path, *, stage: int, client: int) -> list[VQASample]:
    samples: list[VQASample] = []
    image_cache: dict[str, Path] = {}
    base_dir = path.parent
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'Invalid JSON at {path}:{line_number}: {error}') from error
            if not isinstance(record, dict):
                raise ValueError(f'Record at {path}:{line_number} is not an object')
            for required in ('question', 'answer'):
                if not isinstance(record.get(required), str) or not record[required].strip():
                    raise ValueError(f'Record at {path}:{line_number} has no valid {required!r}')
            images_value = record.get('images')
            if isinstance(images_value, str):
                image_names = [images_value]
            elif isinstance(images_value, list) and images_value:
                image_names = images_value
            else:
                raise ValueError(f"Record at {path}:{line_number} needs a non-empty 'images' list")
            image_paths: list[Path] = []
            for image_name in image_names:
                if not isinstance(image_name, str) or not image_name:
                    raise ValueError(f'Bad image path at {path}:{line_number}')
                image_path = image_cache.get(image_name)
                if image_path is None:
                    candidate = Path(image_name)
                    if not candidate.is_absolute():
                        candidate = base_dir / candidate
                    image_path = candidate.resolve()
                    if not image_path.is_file():
                        raise FileNotFoundError(f'Image not found: {image_path}')
                    image_cache[image_name] = image_path
                image_paths.append(image_path)
            sample_id = str(record.get('id', f'stage{stage}_client{client}_{line_number:05d}'))
            samples.append(VQASample(id=sample_id, images=tuple(image_paths), question=record['question'].strip(), answer=record['answer'].strip()))
    if not samples:
        raise ValueError(f'No samples found in {path}')
    return samples

def load_federated_stages(root: str | Path, *, num_clients: int, num_stages: int) -> list[dict[int, list[VQASample]]]:
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f'Data root does not exist: {root_path}')
    if num_clients <= 0 or num_stages <= 0:
        raise ValueError('num_clients and num_stages must be positive')
    stage_dirs: dict[int, Path] = {}
    for child in root_path.iterdir():
        if not child.is_dir():
            continue
        match = re.fullmatch('stage_(\\d+)', child.name)
        if match:
            index = int(match.group(1))
            if index in stage_dirs:
                raise ValueError(f'Duplicate stage index {index} under {root_path}')
            stage_dirs[index] = child
    expected_stage_indices = list(range(num_stages))
    if sorted(stage_dirs) != expected_stage_indices:
        raise ValueError(f'Expected contiguous stages 0..{num_stages - 1}, found {sorted(stage_dirs)}')
    stages: list[dict[int, list[VQASample]]] = []
    for stage_index in expected_stage_indices:
        stage_dir = stage_dirs[stage_index]
        client_files: dict[int, Path] = {}
        for child in stage_dir.iterdir():
            if not child.is_file():
                continue
            match = re.fullmatch('client_(\\d+)\\.jsonl', child.name)
            if match:
                client_index = int(match.group(1))
                if client_index in client_files:
                    raise ValueError(f'Duplicate client index {client_index} in {stage_dir}')
                client_files[client_index] = child
        if sorted(client_files) != list(range(num_clients)):
            raise ValueError(f'Stage {stage_index} should contain clients 0..{num_clients - 1}, found {sorted(client_files)}')
        stages.append({client_index: _load_jsonl(client_files[client_index], stage=stage_index, client=client_index) for client_index in range(num_clients)})
    return stages

class QwenVLCollator:

    def __init__(self, processor: Any, *, min_pixels: int | None=None, max_pixels: int | None=None) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.tokenizer.eos_token_id
        if self.pad_token_id is None:
            raise ValueError('Tokenizer needs a pad or eos token id')
        if self.tokenizer.eos_token is None:
            raise ValueError('Qwen tokenizer must define eos_token')
        self.pixel_kwargs: dict[str, int] = {}
        if min_pixels is not None:
            self.pixel_kwargs['min_pixels'] = int(min_pixels)
        if max_pixels is not None:
            self.pixel_kwargs['max_pixels'] = int(max_pixels)

    def _load_images(self, sample: VQASample) -> list[Image.Image]:
        images: list[Image.Image] = []
        for path in sample.images:
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
        return images

    def _process_one_text(self, text: str, images: list[Image.Image]) -> dict[str, Any]:
        return self.processor(text=[text], images=images, return_tensors='pt', **self.pixel_kwargs)

    def _prepare_one(self, sample: VQASample) -> dict[str, torch.Tensor]:
        images = self._load_images(sample)
        try:
            user_content: list[dict[str, str]] = [{'type': 'image'} for _ in images]
            user_content.append({'type': 'text', 'text': sample.question})
            messages = [{'role': 'user', 'content': user_content}]
            prompt_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompt = self._process_one_text(prompt_text, images)
        finally:
            for image in images:
                image.close()
        prompt_ids = prompt['input_ids'][0]
        target_encoding = self.tokenizer([sample.answer + self.tokenizer.eos_token], add_special_tokens=False, return_tensors='pt')
        target_ids = target_encoding['input_ids'].to(prompt_ids.device)
        if target_ids.ndim != 2 or target_ids.shape[0] != 1 or target_ids.shape[1] == 0:
            raise RuntimeError(f'Could not tokenize the answer for sample {sample.id!r}')
        if int(target_ids[0, -1]) != int(self.tokenizer.eos_token_id):
            raise RuntimeError(f'Answer for sample {sample.id!r} does not end with the configured eos token')
        prompt_len = int(prompt_ids.shape[0])
        full_ids = torch.cat([prompt_ids.unsqueeze(0), target_ids], dim=1)
        prompt_attention = prompt['attention_mask'].to(torch.long)
        attention_mask = torch.cat([prompt_attention, torch.ones_like(target_ids)], dim=1)
        labels = full_ids.clone()
        labels[:, :prompt_len] = -100
        if not bool(labels.ne(-100).any()):
            raise RuntimeError(f'Sample {sample.id!r} has no answer target tokens')
        prepared: dict[str, torch.Tensor] = {'input_ids': full_ids, 'attention_mask': attention_mask, 'labels': labels}
        for key in ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw', 'second_per_grid_ts'):
            value = prompt.get(key)
            if value is not None:
                prepared[key] = value
        if 'pixel_values' not in prepared or 'image_grid_thw' not in prepared:
            raise RuntimeError('Qwen processor did not return image tensors')
        return prepared

    def __call__(self, samples: Sequence[VQASample]) -> dict[str, Any]:
        if not samples:
            raise ValueError('Cannot collate an empty sample list')
        prepared = [self._prepare_one(sample) for sample in samples]
        batch_size = len(prepared)
        max_length = max((int(item['input_ids'].shape[1]) for item in prepared))
        input_ids = torch.full((batch_size, max_length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
        labels = torch.full((batch_size, max_length), -100, dtype=torch.long)
        for row, item in enumerate(prepared):
            length = int(item['input_ids'].shape[1])
            input_ids[row, :length] = item['input_ids'][0]
            attention_mask[row, :length] = item['attention_mask'][0]
            labels[row, :length] = item['labels'][0]
        batch: dict[str, Any] = {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}
        for key in ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw', 'second_per_grid_ts'):
            values = [item[key] for item in prepared if key in item]
            if values:
                if len(values) != batch_size:
                    raise RuntimeError(f'Only some samples contain {key}')
                batch[key] = torch.cat(values, dim=0)
        batch['image_counts'] = torch.tensor([len(sample.images) for sample in samples], dtype=torch.long)
        positions, active_mask = active_answer_positions(labels)
        if positions.numel() == 0:
            raise RuntimeError('Batch has no active answer positions')
        batch['positions'] = positions
        batch['active_mask'] = active_mask
        return batch
