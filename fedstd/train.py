from __future__ import annotations
import argparse
import logging
import random
import sys
from pathlib import Path
import numpy as np
import torch
from .backend import build_backend
from .config import ExperimentConfig
from .data import load_federated_stages
from .trainer import FederatedTrainer
PROJECT_ROOT = Path(__file__).resolve().parents[1]

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def resolve_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value

def parse_args(argv: list[str] | None=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='FedSTD training / simulation')
    parser.add_argument('--config', required=True, help='Path to a JSON experiment config')
    parser.add_argument('--device', help='Override model.device (e.g. cuda, cpu)')
    parser.add_argument('--data-root', help='Override data.root')
    parser.add_argument('--output-dir', help='Override output_dir')
    parser.add_argument('--rounds', type=int, help='Override training.rounds')
    parser.add_argument('--local-steps', type=int, help='Override training.local_steps')
    parser.add_argument('--budget', type=int, help='Override replay.budget')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], help='Console logging level')
    return parser.parse_args(argv)

def main(argv: list[str] | None=None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    config = ExperimentConfig.from_json(config_path)
    if args.device:
        config.model.device = args.device
    if args.data_root:
        config.data.root = args.data_root
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.rounds is not None:
        config.training.rounds = args.rounds
    if args.local_steps is not None:
        config.training.local_steps = args.local_steps
    if args.budget is not None:
        config.replay.budget = args.budget
    logging.basicConfig(level=getattr(logging, args.log_level), format='%(asctime)s | %(levelname)s | %(message)s')
    set_seed(config.seed)
    data_root = resolve_path(config.data.root)
    run_dir = resolve_path(config.output_dir)
    stages = load_federated_stages(data_root, num_clients=config.federated.num_clients, num_stages=config.federated.num_stages)
    logging.info('Loaded %d stages, %d clients from %s', len(stages), config.federated.num_clients, data_root)
    backend = build_backend(config)
    logging.info('Backbone ready on %s | dtype=%s | adapted layers=%d', backend.device, config.model.dtype, len(backend.adapter_names))
    trainer = FederatedTrainer(config, backend, stages, run_dir=run_dir)
    summary = trainer.train()
    logging.info('Finished. Adapter and logs written to %s', run_dir)
    print(f"completed={summary['completed']} stages={summary['stages']} clients={summary['clients']} buffers={summary['final_buffer_sizes']} run_dir={run_dir}")
    return 0
if __name__ == '__main__':
    sys.exit(main())
