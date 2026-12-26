from __future__ import annotations
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any
import torch
from .aggregation import LayerDiagnostics, aggregate_layerwise
from .backend import QwenVLBackend
from .config import ExperimentConfig
from .data import VQASample
from .distillation import response_kd_loss, token_cross_entropy
from .replay import ReplayEntry, select_blindspot_replay
LOGGER = logging.getLogger('fedstd')

class FederatedTrainer:

    def __init__(self, config: ExperimentConfig, backend: QwenVLBackend, stages: list[dict[int, list[VQASample]]], *, run_dir: str | Path) -> None:
        self.config = config
        self.backend = backend
        self.stages = stages
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.num_clients = config.federated.num_clients
        self.num_stages = config.federated.num_stages
        if self.num_stages != len(stages):
            raise ValueError(f'Config expects {self.num_stages} stages but data has {len(stages)}')
        if any((sorted(stage) != list(range(self.num_clients)) for stage in stages)):
            raise ValueError('Each stage must provide local data for every configured client')
        self.rng = torch.Generator(device='cpu')
        self.rng.manual_seed(int(config.seed) + 10007)
        self.global_state = backend.student_state()
        self.shared_down = backend.down_projection_state()
        self.temporal_state: dict[str, torch.Tensor] | None = None
        self.buffers: list[list[ReplayEntry]] = [[] for _ in range(self.num_clients)]
        self.records: list[dict[str, Any]] = []
        self._metrics_path = self.run_dir / 'metrics.jsonl'
        if self._metrics_path.exists():
            self._metrics_path.unlink()
        (self.run_dir / 'config.json').write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')
        torch.save({'down': self.shared_down, 'mount_info': backend.mount_info, 'config': config.to_dict()}, self.run_dir / 'adapter_initialization.pt')
        LOGGER.info('FedSTD initialized: clients=%d stages=%d adapted_layers=%d trainable_up_params=%d', self.num_clients, self.num_stages, len(backend.adapter_names), sum((parameter.numel() for parameter in backend.trainable_parameters())))

    def _write_record(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        with self._metrics_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _sample_batch(self, samples: list[VQASample], size: int) -> list[VQASample]:
        if not samples:
            raise ValueError('Cannot sample from an empty client dataset')
        if size <= len(samples):
            indices = torch.randperm(len(samples), generator=self.rng)[:size].tolist()
        else:
            indices = torch.randint(0, len(samples), (size,), generator=self.rng).tolist()
        return [samples[index] for index in indices]

    def _local_step(self, batch_new: dict[str, Any], batch_old: dict[str, Any] | None, *, temporal_available: bool) -> tuple[torch.Tensor, dict[str, float]]:
        settings = self.config.distillation
        terms: dict[str, float] = {}
        student_logits_new = self.backend.forward_answer_logits(batch_new, 'student')
        supervised_new = token_cross_entropy(student_logits_new, batch_new['labels'], batch_new['positions'])
        total = supervised_new
        terms['supervised_new'] = float(supervised_new.detach())
        if settings.lambda_spatial > 0:
            with torch.no_grad():
                spatial_teacher_logits = self.backend.forward_answer_logits(batch_new, 'spatial')
            spatial_kd = response_kd_loss(student_logits_new, spatial_teacher_logits, batch_new['active_mask'], temperature=settings.temperature)
            total = total + settings.lambda_spatial * spatial_kd
            terms['kd_spatial'] = float(spatial_kd.detach())
        if batch_old is not None:
            student_logits_old = self.backend.forward_answer_logits(batch_old, 'student')
            supervised_old = token_cross_entropy(student_logits_old, batch_old['labels'], batch_old['positions'])
            total = total + supervised_old
            terms['supervised_old'] = float(supervised_old.detach())
            if temporal_available and settings.lambda_temporal > 0:
                with torch.no_grad():
                    temporal_teacher_logits = self.backend.forward_answer_logits(batch_old, 'temporal')
                temporal_kd = response_kd_loss(student_logits_old, temporal_teacher_logits, batch_old['active_mask'], temperature=settings.temperature)
                total = total + settings.lambda_temporal * temporal_kd
                terms['kd_temporal'] = float(temporal_kd.detach())
        terms['total'] = float(total.detach())
        return (total, terms)

    def _aggregation_summary(self, diagnostics: dict[str, LayerDiagnostics], num_layers: int) -> dict[str, Any]:
        weights = torch.tensor([layer.weights for layer in diagnostics.values()], dtype=torch.float64)
        bandwidths = [layer.bandwidth for layer in diagnostics.values() if layer.bandwidth is not None]
        summary: dict[str, Any] = {'weights_mean_over_layers': weights.mean(dim=0).tolist(), 'weight_min': float(weights.min()), 'weight_max': float(weights.max())}
        if bandwidths:
            summary['bandwidth_mean'] = float(sum(bandwidths) / len(bandwidths))
            summary['bandwidth_min'] = float(min(bandwidths))
            summary['bandwidth_max'] = float(max(bandwidths))
        if weights.shape[0] != num_layers:
            raise RuntimeError(f'Expected diagnostics for {num_layers} layers, got {weights.shape[0]}')
        return summary

    def _buffer_counts_by_stage(self, client: int) -> dict[str, int]:
        counts: dict[int, int] = defaultdict(int)
        for entry in self.buffers[client]:
            counts[int(entry.stage)] += 1
        return {str(stage): count for stage, count in sorted(counts.items())}

    def _save_adapter(self, filename: str, *, stage: int) -> None:
        torch.save({'stage': stage, 'up': self.global_state, 'down': self.backend.down_projection_state(), 'mount_info': self.backend.mount_info, 'config': self.config.to_dict(), 'paper_equations': {'up_only_lora': 2, 'replay': [3, 4, 5], 'distillation': [6, 7], 'aggregation': [8, 9, 10, 11, 12]}}, self.run_dir / filename)

    def train(self) -> dict[str, Any]:
        training = self.config.training
        replay = self.config.replay
        aggregation = self.config.aggregation
        adapted_layer_count = len(self.backend.adapter_names)
        for stage_offset in range(self.num_stages):
            stage_number = stage_offset + 1
            stage_data = self.stages[stage_offset]
            LOGGER.info('=== Stage %d/%d | local samples per client: %s ===', stage_number, self.num_stages, [len(stage_data[client]) for client in range(self.num_clients)])
            for round_offset in range(training.rounds):
                round_number = round_offset + 1
                client_states: list[dict[str, torch.Tensor]] = []
                step_terms: dict[str, list[float]] = defaultdict(list)
                for client in range(self.num_clients):
                    self.backend.load_global_round(self.global_state)
                    self.backend.load_temporal_teacher(self.temporal_state)
                    optimizer = torch.optim.AdamW(self.backend.trainable_parameters(), lr=training.learning_rate, weight_decay=training.weight_decay)
                    replayed = self.buffers[client] if stage_number > 1 and len(self.buffers[client]) > 0 else []
                    for _ in range(training.local_steps):
                        batch_new = self.backend.collate(self._sample_batch(stage_data[client], training.batch_size))
                        batch_old: dict[str, Any] | None = None
                        if replayed:
                            replay_samples = [entry.sample for entry in self._sample_batch(replayed, training.replay_batch_size)]
                            batch_old = self.backend.collate(replay_samples)
                        optimizer.zero_grad(set_to_none=True)
                        total_loss, terms = self._local_step(batch_new, batch_old, temporal_available=self.temporal_state is not None)
                        self.backend.set_active_adapter('student')
                        total_loss.backward()
                        if training.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(self.backend.trainable_parameters(), training.grad_clip)
                        optimizer.step()
                        for name, value in terms.items():
                            step_terms[name].append(value)
                    client_states.append(self.backend.student_state())
                self.global_state, layer_diagnostics = aggregate_layerwise(self.global_state, client_states, method=aggregation.method, eps=aggregation.eps)
                mean_terms = {name: float(sum(values) / len(values)) for name, values in step_terms.items()}
                record: dict[str, Any] = {'event': 'round', 'stage': stage_number, 'round': round_number, 'mean_step_terms': mean_terms, 'aggregation': self._aggregation_summary(layer_diagnostics, adapted_layer_count), 'aggregation_method': aggregation.method}
                self._write_record(record)
                LOGGER.info('stage=%d round=%d loss=%.6f new_sup=%.6f old_sup=%.6f spatial_kd=%.6f temporal_kd=%.6f', stage_number, round_number, mean_terms.get('total', float('nan')), mean_terms.get('supervised_new', float('nan')), mean_terms.get('supervised_old', float('nan')), mean_terms.get('kd_spatial', float('nan')), mean_terms.get('kd_temporal', float('nan')))
            self.temporal_state = {name: value.detach().to('cpu', torch.float32).clone() for name, value in self.global_state.items()}
            self._save_adapter(f'adapter_stage_{stage_number:03d}.pt', stage=stage_number)
            if replay.budget > 0:
                self.backend.load_temporal_teacher(self.temporal_state)
                for client in range(self.num_clients):
                    candidates = self.stages[stage_offset][client]
                    losses, embeddings = self.backend.score_replay_candidates(candidates, batch_size=1)
                    self.buffers[client] = select_blindspot_replay(self.buffers[client], stage=stage_number, candidates=list(candidates), losses=losses, embeddings=embeddings, budget=replay.budget, beta=replay.beta, eps=replay.eps)
                    record = {'event': 'replay_update', 'stage': stage_number, 'client': client, 'buffer_size': len(self.buffers[client]), 'counts_by_stage': self._buffer_counts_by_stage(client)}
                    self._write_record(record)
                    LOGGER.info('stage=%d client=%d replay_buffer=%d counts=%s', stage_number, client, len(self.buffers[client]), record['counts_by_stage'])
        self._save_adapter('final_adapter.pt', stage=self.num_stages)
        summary = {'completed': True, 'stages': self.num_stages, 'rounds_per_stage': training.rounds, 'clients': self.num_clients, 'final_buffer_sizes': [len(buffer) for buffer in self.buffers], 'records': len(self.records), 'final_up_state': self.global_state}
        (self.run_dir / 'summary.json').write_text(json.dumps({key: value for key, value in summary.items() if key != 'final_up_state'}, ensure_ascii=False, indent=2), encoding='utf-8')
        return summary
