"""
train_image_model.py — Trains the ResNet-18 CIFAKE baseline without data leakage

Member: Divisha Manak Bohra (23ESKCA038)

Every partition comes from datasets/splits/manifest.csv and has one job:

    train (90,000) : gradient updates only
    val   (10,000) : picks the best epoch, the temperature and the threshold
    test  (20,000) : scored once, after everything above is frozen

Training images whose pixels also appear in val or test are dropped first.

Outputs:
    checkpoints/resnet18_cifake_baseline.pth
    config/image_baseline.json                 (temperature and threshold from val)
    results/image/training_evaluation.json     (measured learning curve and test scores)
"""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import torchvision.transforms as T

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT_ROOT / "datasets" / "splits" / "manifest.csv"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "resnet18_cifake_baseline.pth"
CONFIG = PROJECT_ROOT / "config" / "image_baseline.json"
RESULTS = PROJECT_ROOT / "results" / "image" / "training_evaluation.json"

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
RESIZE = T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC, antialias=True)
# Must stay identical to src/image_detector/preprocessing.get_inference_transform
EVAL_TRANSFORM = T.Compose([RESIZE, T.ToTensor(), T.Normalize(MEAN, STD)])
TRAIN_TRANSFORM = T.Compose(
    [
        T.RandomHorizontalFlip(0.5),
        RESIZE,
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ]
)


class PixelDataset(Dataset):
    """CIFAKE images held in memory as a uint8 array of shape (N, 32, 32, 3)."""

    def __init__(self, pixels: np.ndarray, labels: np.ndarray, transform: T.Compose):
        self.pixels, self.labels, self.transform = pixels, labels, transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        img = Image.fromarray(self.pixels[i])
        return self.transform(img), int(self.labels[i])


def load_partition(split: str, limit: int | None) -> Tuple[np.ndarray, np.ndarray]:
    """Read one CIFAKE manifest split. A broken file stops the run."""
    with open(MANIFEST, encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["dataset"] == "cifake" and r["split"] == split
        ]
    if limit:
        rows = random.Random(0).sample(rows, limit)
    pixels = np.empty((len(rows), 32, 32, 3), dtype=np.uint8)
    for i, r in enumerate(rows):
        with Image.open(PROJECT_ROOT / r["path"]) as img:
            pixels[i] = np.asarray(img.convert("RGB"))
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    return pixels, labels


def pixel_hashes(pixels: np.ndarray) -> List[str]:
    return [hashlib.md5(p.tobytes()).hexdigest() for p in pixels]


@torch.inference_mode()
def score(model: nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x.to(device)).float().cpu() for x, _ in loader])


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature that minimises validation cross-entropy (1-D search)."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(5.0), 200))
    losses = [nn.functional.cross_entropy(logits / t, labels).item() for t in grid]
    return round(float(grid[int(np.argmin(losses))]), 4)


def metrics(p_ai: np.ndarray, y: np.ndarray, tau: float) -> Dict[str, float]:
    pred = p_ai >= tau
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {
        "accuracy": round((tp + tn) / len(y), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(tn / max(1, tn + fp), 4),
        "f1_score": round(2 * prec * rec / max(1e-12, prec + rec), 4),
        "auroc": round(float(roc_auc_score(y, p_ai)), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "samples": len(y),
    }


def equal_error_threshold(p_ai: np.ndarray, y: np.ndarray) -> float:
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    gaps = [abs((p_ai[y == 0] >= t).mean() - (p_ai[y == 1] < t).mean()) for t in grid]
    return float(grid[int(np.argmin(gaps))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="Smoke test: N images, saves nothing")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    data = {s: load_partition(s, args.limit) for s in ("train", "val", "test")}
    held_out = set(pixel_hashes(data["val"][0])) | set(pixel_hashes(data["test"][0]))
    keep = np.array([h not in held_out for h in pixel_hashes(data["train"][0])])
    dropped = int((~keep).sum())
    x_train, y_train = data["train"][0][keep], data["train"][1][keep]
    print(f"train={len(y_train):,} (dropped {dropped} duplicates) device={device}")

    opts = dict(num_workers=args.workers, persistent_workers=args.workers > 0)
    train_loader = DataLoader(
        PixelDataset(x_train, y_train, TRAIN_TRANSFORM),
        batch_size=args.batch_size,
        shuffle=True,
        **opts,
    )
    val_loader = DataLoader(
        PixelDataset(*data["val"], EVAL_TRANSFORM), batch_size=256, **opts
    )
    y_val = data["val"][1]

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.fc.in_features, 2))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss()

    history, best = [], {"accuracy": -1.0}
    best_state, best_logits = None, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += int((out.argmax(1) == y).sum())
            seen += len(y)
            if step % 100 == 0:
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss={loss_sum / seen:.4f} ({seen / (time.time() - t0):.0f} img/s)",
                    flush=True,
                )
        logits = score(model, val_loader, device)
        val_loss = criterion(logits, torch.from_numpy(y_val)).item()
        row = {
            "epoch": epoch,
            "train_loss": round(loss_sum / seen, 4),
            "train_accuracy": round(correct / seen, 4),
            "val_loss": round(val_loss, 4),
            "accuracy": round(float((logits.argmax(1).numpy() == y_val).mean()), 4),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        print("epoch", json.dumps(row), flush=True)
        if row["accuracy"] > best["accuracy"]:
            best, best_logits = row, logits
            best_state = copy.deepcopy(
                {k: v.cpu() for k, v in model.state_dict().items()}
            )

    # Everything below is fixed on validation data before the test set is opened.
    temperature = fit_temperature(best_logits, torch.from_numpy(y_val))
    p_val = torch.softmax(best_logits / temperature, 1)[:, 1].numpy()
    tau = equal_error_threshold(p_val, y_val)

    model.load_state_dict(best_state)
    test_loader = DataLoader(
        PixelDataset(*data["test"], EVAL_TRANSFORM), batch_size=256, **opts
    )
    test_logits = score(model, test_loader, device)
    p_test = torch.softmax(test_logits / temperature, 1)[:, 1].numpy()

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "ResNet-18, ImageNet initialisation, 2-class head",
        "dataset": "CIFAKE, splits from datasets/splits/manifest.csv",
        "training": {
            "loss": "CrossEntropyLoss",
            "optimizer": "AdamW(weight_decay=1e-4)",
            "learning_rate": args.lr,
            "schedule": "cosine per step, eta_min=1e-5",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "train_images": len(y_train),
            "train_duplicates_dropped": dropped,
            "device": str(device),
        },
        "epoch_history": [
            {("val_accuracy" if k == "accuracy" else k): v for k, v in r.items()}
            for r in history
        ],
        "selected_epoch": best["epoch"],
        "temperature_from_val": temperature,
        "threshold_from_val": tau,
        "val": metrics(p_val, y_val, tau),
        "test": metrics(p_test, data["test"][1], tau),
    }
    print(json.dumps({k: report[k] for k in ("selected_epoch", "val", "test")}))
    if args.limit:
        print("Smoke test finished; nothing saved.")
        return

    for path in (CHECKPOINT, CONFIG, RESULTS):
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state}, CHECKPOINT)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    report["checkpoint_sha256"] = digest
    config = {
        "temperature": temperature,
        "threshold": tau,
        "fitted_on": "CIFAKE val split (10,000 images)",
        "checkpoint_sha256": digest,
    }
    CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {CHECKPOINT.name}, {CONFIG.name}, {RESULTS.name}")


if __name__ == "__main__":
    main()
