"""Environment smoke test for the DGTS-CORAL pipeline.

The pipeline in ``code.py`` is written as a single Kaggle "cell": it loads the
APTOS / DR-F1 datasets from ``/kaggle/input`` and immediately runs 5-fold
training at import time. Neither the datasets nor a GPU are available in a
generic dev environment, so this script loads only the *definition* sections of
``code.py`` (model, loss, CORAL utilities, TTA, preprocessing) and exercises
them on synthetic data. It proves the toolchain (torch, timm, OpenCV,
scikit-learn, ...) is installed correctly and the core components run.
"""

import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CODE_PATH = Path(__file__).resolve().parent.parent / "code.py"

# Sections in code.py that perform dataset IO or run training/plotting.
# We skip them and execute only the reusable definitions.
SKIP_SECTIONS = {
    "PATHS",
    "LOAD APTOS",
    "LOAD DR-F1",
    "FUSION",
    "METRICS STORAGE",
    "CROSS VALIDATION",
    "FINAL RESULTS",
    "GLOBAL CONFUSION MATRIX",
    "SAVE RESULTS",
}

DELIM = "# " + "=" * 64


def parse_sections(text):
    """Split code.py into (section_name, code_block) pairs using its banners."""
    lines = text.splitlines()
    sections = []
    name = "PREAMBLE"
    buf = []
    i = 0
    while i < len(lines):
        line = lines[i]
        is_banner = (
            line.strip() == DELIM.strip()
            and i + 2 < len(lines)
            and lines[i + 1].startswith("# ")
            and lines[i + 2].strip() == DELIM.strip()
        )
        if is_banner:
            sections.append((name, "\n".join(buf)))
            name = lines[i + 1][2:].strip()
            buf = []
            i += 3
            continue
        buf.append(line)
        i += 1
    sections.append((name, "\n".join(buf)))
    return sections


def load_definitions():
    text = CODE_PATH.read_text()
    sections = parse_sections(text)
    ns = {"__name__": "dgts_defs"}
    for name, block in sections:
        if name in SKIP_SECTIONS:
            continue
        exec(compile(block, f"code.py:{name}", "exec"), ns)
    return ns


def main():
    print("=" * 60)
    print("DGTS-CORAL environment smoke test")
    print("=" * 60)

    ns = load_definitions()

    import torch

    torch.manual_seed(0)
    np.random.seed(0)

    CFG = ns["CFG"]
    print(f"torch       : {torch.__version__}")
    print(f"cuda        : {torch.cuda.is_available()}")
    print(f"device      : {CFG.DEVICE}")
    print(f"img size    : {CFG.IMG_SIZE}")
    print(f"n classes   : {CFG.N_CLASSES}")

    # --- preprocess (OpenCV CLAHE) on a synthetic fundus-like image ----------
    rng = np.random.default_rng(0)
    fake = Image.fromarray(rng.integers(0, 255, (400, 400, 3), dtype=np.uint8))
    pre = ns["preprocess"](fake)
    assert isinstance(pre, Image.Image), "preprocess must return a PIL image"
    print(f"[ok] preprocess -> {pre.size} {pre.mode}")

    # --- build the real model (small batch, synthetic input) -----------------
    print("Building DGTSModel (downloads pretrained backbone once)...")
    model = ns["DGTSModel"]().to(CFG.DEVICE)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ok] DGTSModel built: {n_params/1e6:.2f}M params")

    batch = 2
    x = torch.randn(batch, 3, CFG.IMG_SIZE, CFG.IMG_SIZE, device=CFG.DEVICE)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (batch, CFG.N_CLASSES - 1), logits.shape
    print(f"[ok] forward pass -> logits {tuple(logits.shape)}")

    # --- CORAL loss + label-level encoding -----------------------------------
    labels = torch.tensor([1, 3])
    levels = ns["levels_from_labelbatch"](labels.numpy(), CFG.N_CLASSES).to(CFG.DEVICE)
    assert levels.shape == (batch, CFG.N_CLASSES - 1), levels.shape
    loss = ns["CORALLoss"]()(logits, levels)
    assert torch.isfinite(loss), "CORAL loss is not finite"
    print(f"[ok] CORAL loss = {loss.item():.4f}, levels {tuple(levels.shape)}")

    preds = ns["logits_to_preds"](logits)
    assert preds.shape == (batch,), preds.shape
    print(f"[ok] logits_to_preds -> {preds.tolist()}")

    # --- test-time augmentation ----------------------------------------------
    with torch.no_grad():
        tta = ns["tta_predict"](model, x)
    assert tta.shape == (batch, CFG.N_CLASSES - 1), tta.shape
    print(f"[ok] tta_predict -> probs {tuple(tta.shape)}")

    # --- scikit-learn metrics used by the pipeline ---------------------------
    from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score

    y_true = [0, 1, 2, 3, 4, 2, 1]
    y_pred = [0, 1, 2, 2, 4, 3, 1]
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"[ok] metrics: QWK={qwk:.4f} ACC={acc:.4f} F1={f1:.4f}")

    print("=" * 60)
    print("ALL CHECKS PASSED")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
