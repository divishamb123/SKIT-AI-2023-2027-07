"""
diagnose_reviews_html.py — Controlled HTML preprocessing diagnostic on unseen reviews.

Evaluates the existing fine-tuned text model on the `unseen_domain` (`reviews`) split
before and after HTML markup normalization without modifying model weights, production
preprocessing, or existing evaluation files.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXT_SERVICE_DIR = PROJECT_ROOT / "services" / "text-service"
if str(TEXT_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(TEXT_SERVICE_DIR))

from app.core.model import DEFAULT_MODEL_PATH, TextDetector

DEFAULT_TEXTS_CSV = PROJECT_ROOT / "datasets" / "raid" / "text_finetune.csv"
BR_TAG_RE = re.compile(r"<br\b[^>]*>", flags=re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
LINE_EDGE_WS_RE = re.compile(r" *\n *")
EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_html_markup(text: str) -> str:
    """Convert <br> tags to newlines, strip remaining HTML tags, and normalize whitespace."""
    normalized = BR_TAG_RE.sub("\n", text)
    normalized = HTML_TAG_RE.sub(" ", normalized)
    normalized = HORIZONTAL_WS_RE.sub(" ", normalized)
    normalized = LINE_EDGE_WS_RE.sub("\n", normalized)
    normalized = EXCESS_NEWLINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def resolve_model_dir(model_dir_arg: Optional[str]) -> Path:
    raw = model_dir_arg or os.getenv("MODEL_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_MODEL_PATH


def check_required_artifacts(
    model_dir: Path, texts_csv: Path, require_decision: bool = True
) -> List[str]:
    """Return a list of missing local artifacts needed for the diagnostic."""
    missing: List[str] = []
    if not model_dir.is_dir():
        missing.append(f"Trained model directory: {model_dir}")
    else:
        if not (model_dir / "config.json").is_file():
            missing.append(f"Model config: {model_dir / 'config.json'}")
        has_weights = any(
            (model_dir / name).is_file()
            for name in ("model.safetensors", "pytorch_model.bin")
        )
        if not has_weights:
            missing.append(
                f"Model weights ({model_dir / 'model.safetensors'} or pytorch_model.bin)"
            )
        if require_decision and not (model_dir / "decision.json").is_file():
            missing.append(f"Trained threshold file: {model_dir / 'decision.json'}")
    if not texts_csv.is_file():
        missing.append(f"Dataset texts CSV: {texts_csv}")
    return missing


def load_unseen_reviews(texts_csv: Path) -> List[Dict[str, str]]:
    with open(texts_csv, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "unseen_domain"]
    if not rows:
        raise ValueError(f"No rows with split='unseen_domain' found in {texts_csv}")
    return rows


def score_reviews(
    detector: TextDetector, rows: List[Dict[str, str]], transform=None
) -> np.ndarray:
    scores: List[float] = []
    for row in rows:
        text = row["text"] if transform is None else transform(row["text"])
        scores.append(float(detector.ai_probability(text)))
    return np.array(scores, dtype=float)


def compute_summary(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> Dict[str, Any]:
    flagged = scores >= threshold
    human_mask = labels == 0
    ai_mask = labels == 1
    human_fp_count = int(flagged[human_mask].sum())
    human_total = int(human_mask.sum())
    ai_tp_count = int(flagged[ai_mask].sum())
    ai_total = int(ai_mask.sum())
    return {
        "total": int(len(labels)),
        "accuracy": round(float((flagged == labels).mean()), 4),
        "auroc": round(float(roc_auc_score(labels, scores)), 4),
        "f1": round(float(f1_score(labels, flagged)), 4),
        "human": {
            "count": human_total,
            "false_positives": human_fp_count,
            "true_negatives": human_total - human_fp_count,
            "false_positive_rate": round(float(human_fp_count / human_total), 4),
            "mean_ai_score": round(float(scores[human_mask].mean()), 4),
            "median_ai_score": round(float(np.median(scores[human_mask])), 4),
        },
        "ai": {
            "count": ai_total,
            "true_positives": ai_tp_count,
            "false_negatives": ai_total - ai_tp_count,
            "recall": round(float(ai_tp_count / ai_total), 4),
            "missed_rate": round(float(1.0 - ai_tp_count / ai_total), 4),
            "mean_ai_score": round(float(scores[ai_mask].mean()), 4),
            "median_ai_score": round(float(np.median(scores[ai_mask])), 4),
        },
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Controlled HTML normalization diagnostic on unseen_domain reviews."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Path to fine-tuned model folder (defaults to MODEL_PATH or services/text-service/outputs/deberta-v3-base-finetuned).",
    )
    parser.add_argument(
        "--texts-csv",
        type=str,
        default=str(DEFAULT_TEXTS_CSV),
        help="Path to datasets/raid/text_finetune.csv.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional explicit threshold override (otherwise reads decision.json from --model-dir).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    model_dir = resolve_model_dir(args.model_dir)
    texts_csv = Path(args.texts_csv)

    missing = check_required_artifacts(
        model_dir, texts_csv, require_decision=(args.threshold is None)
    )
    if missing:
        print(
            "Cannot run diagnostic; missing required local artifacts:", file=sys.stderr
        )
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        return 1

    detector = TextDetector(str(model_dir))
    if not detector.is_ready():
        print(f"Failed to load trained model: {detector.error}", file=sys.stderr)
        return 1

    if args.threshold is not None:
        detector.threshold = float(args.threshold)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    detector.model.to(device)

    rows = load_unseen_reviews(texts_csv)
    labels = np.array([int(r["label"]) for r in rows], dtype=int)
    has_br = np.array([bool(BR_TAG_RE.search(r["text"])) for r in rows], dtype=bool)

    orig_scores = score_reviews(detector, rows)
    norm_scores = score_reviews(detector, rows, transform=normalize_html_markup)

    orig_summary = compute_summary(labels, orig_scores, detector.threshold)
    norm_summary = compute_summary(labels, norm_scores, detector.threshold)

    human_mask = labels == 0
    orig_h_pred = orig_scores[human_mask] >= detector.threshold
    norm_h_pred = norm_scores[human_mask] >= detector.threshold
    br_human_mask = human_mask & has_br
    no_br_human_mask = human_mask & (~has_br)

    report = {
        "model_dir": str(model_dir),
        "threshold": detector.threshold,
        "device": device,
        "original": orig_summary,
        "html_normalized": norm_summary,
        "human_flips": {
            "ai_to_human": int((orig_h_pred & (~norm_h_pred)).sum()),
            "human_to_ai": int(((~orig_h_pred) & norm_h_pred).sum()),
            "with_br_count": int(br_human_mask.sum()),
            "with_br_fpr_before": round(
                float((orig_scores[br_human_mask] >= detector.threshold).mean()), 4
            ),
            "with_br_fpr_after": round(
                float((norm_scores[br_human_mask] >= detector.threshold).mean()), 4
            ),
            "without_br_count": int(no_br_human_mask.sum()),
            "without_br_fpr_before": round(
                float((orig_scores[no_br_human_mask] >= detector.threshold).mean()), 4
            ),
            "without_br_fpr_after": round(
                float((norm_scores[no_br_human_mask] >= detector.threshold).mean()), 4
            ),
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
