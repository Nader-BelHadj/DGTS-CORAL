# DGTS-CORAL

Diabetic-retinopathy grading pipeline: an EfficientNet-B3 backbone with a
Graph-Transformer block, CORAL ordinal loss, test-time augmentation (TTA), and
5-fold cross-validation. The full pipeline lives in [`code.py`](code.py) as a
single Kaggle-style script.

## Requirements

- Python 3.10+
- The dependencies in [`requirements.txt`](requirements.txt)

The pinned `torch`/`torchvision` builds are CPU-only so the code runs anywhere.
`code.py` automatically uses CUDA at runtime when a GPU is available; on a GPU
box, install the matching CUDA build of torch instead.

## Setup

```bash
pip install -r requirements.txt
```

## Running the pipeline

`code.py` expects the Kaggle datasets mounted under `/kaggle/input`:

- `aptos2019-blindness-detection`
- `diabetic-retinopathy-classification-f1-score-4`

With that data present (e.g. on Kaggle), run:

```bash
python code.py
```

It performs 5-fold cross-validation and writes `final_results.json` plus
per-fold checkpoints (`fold_<k>_best.pt`).

## Validating the environment

The datasets and a GPU are not required to verify that the toolchain and the
model components work. The smoke test loads the model, loss, CORAL utilities,
TTA, and preprocessing from `code.py` and runs them on synthetic data:

```bash
python scripts/smoke_test.py
```
