# FedSTD

Core implementation of FedSTD for federated continual VQA adaptation: frozen Qwen2.5-VL backbone, up-projection-only LoRA, blind-spot replay, spatio-temporal dual distillation, and layer-wise kernel-density aggregation.

## Data

Datasets and prepared federated inputs are kept in the sibling directory `../FedSTD-data`, outside the code directory:

- `../FedSTD-data/DriveLM` — DriveLM-nuScenes v1.1 annotations and images.
- `../FedSTD-data/LingoQA` — action/scenery training data and evaluation data.
- `../FedSTD-data/federated_real_available` — stage/client JSONL inputs used by the training config.

Use another data location with `--data-root`.

## Environment

Python 3.12 with PyTorch, Transformers, Pillow, and NumPy:

```powershell
python -m pip install -r requirements.txt
```

## Training

Edit `configs/qwen25vl_3b.json` for the model path, federation size, and training budget, then run:

```powershell
python train.py --config configs/qwen25vl_3b.json
```

CLI overrides: `--device`, `--data-root`, `--output-dir`, `--rounds`, `--local-steps`, `--budget`, `--log-level`.
