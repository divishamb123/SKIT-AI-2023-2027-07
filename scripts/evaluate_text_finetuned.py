"""
evaluate_text_finetuned.py — Threshold and test results of the fine-tuned text model

Sprint 3 (Accuracy Optimisation) — text module, Member: Aryansh Agarwal (23ESKCA021)

Scores the texts written by scripts/build_text_finetune_dataset.py with the text
service's own code. The threshold is the one with the best accuracy on the validation
part. The test parts are only measured:

  test               new documents, same topics and AI models as in training
  unseen_generator   ChatGPT, never in training, against the human texts of "test"
  unseen_domain      reviews, a topic never in training
  test_50_words      "test", every text cut to its first 50 words

    python scripts/evaluate_text_finetuned.py

Outputs:
  results/text/text_finetuned_scores.csv       one score per text
  results/text/text_finetuned_evaluation.json
  <model folder>/decision.json            the threshold used by the service
"""

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "services" / "text-service"))

TEXTS = PROJECT_ROOT / "datasets" / "raid" / "text_finetune.csv"
SCORES = PROJECT_ROOT / "results" / "text" / "text_finetuned_scores.csv"
OUTPUT = PROJECT_ROOT / "results" / "text" / "text_finetuned_evaluation.json"
COLUMNS = [
    "id",
    "split",
    "label",
    "generator",
    "domain",
    "ai_score",
    "ai_score_first_window",
]


def score_texts() -> List[Dict[str, Any]]:
    import torch

    from app.core.model import TextDetector

    detector = TextDetector()
    if not detector.is_ready():
        raise SystemExit(detector.error)
    detector.model.to("mps" if torch.backends.mps.is_available() else "cpu")

    rows = []
    with open(TEXTS, encoding="utf-8") as f:
        texts = [r for r in csv.DictReader(f) if r["split"] != "train"]
    for r in texts:
        cuts = [(r["split"], r["text"])]
        if r["split"] == "test":
            cuts.append(("test_50_words", " ".join(r["text"].split()[:50])))
        for split, text in cuts:
            logits = detector.window_logits(text)
            rows.append(
                {
                    **r,
                    "split": split,
                    "ai_score": round(float(logits.mean().sigmoid()), 6),
                    "ai_score_first_window": round(float(logits[0].sigmoid()), 6),
                }
            )
    return rows


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Middle of the widest range of thresholds that share the best accuracy."""
    values = np.unique(np.concatenate([[0.0], scores, [1.0]]))
    middles = (values[1:] + values[:-1]) / 2
    accuracy = np.array([((scores >= t) == labels).mean() for t in middles])
    best = np.flatnonzero(accuracy == accuracy.max())
    return float(middles[best[np.argmax(np.diff(values)[best])]])


def measure(rows: List[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    labels = np.array([int(r["label"]) for r in rows])
    scores = np.array([float(r["ai_score"]) for r in rows])
    flagged = scores >= threshold
    out: Dict[str, Any] = {
        "ai_texts": int(labels.sum()),
        "human_texts": int((1 - labels).sum()),
    }
    if labels.any():
        out["ai_missed"] = round(float((~flagged)[labels == 1].mean()), 4)
    if not labels.all():
        out["human_flagged"] = round(float(flagged[labels == 0].mean()), 4)
    if labels.any() and not labels.all():
        out["accuracy"] = round(float((flagged == labels).mean()), 4)
        out["f1"] = round(float(f1_score(labels, flagged)), 4)
        out["auroc"] = round(float(roc_auc_score(labels, scores)), 4)
    return out


def by(rows: List[Dict[str, Any]], key: str, threshold: float) -> Dict[str, Any]:
    names = sorted({r[key] for r in rows})
    return {n: measure([r for r in rows if r[key] == n], threshold) for n in names}


def main() -> None:
    if SCORES.is_file():
        print(f"Using stored scores in {SCORES.name}; delete the file to score again.")
        with open(SCORES, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = score_texts()
        with open(SCORES, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    part = {s: [r for r in rows if r["split"] == s] for s in {r["split"] for r in rows}}
    human_test = [r for r in part["test"] if r["label"] == "0" or r["label"] == 0]
    val_labels = np.array([int(r["label"]) for r in part["val"]])
    threshold = round(
        best_threshold(
            val_labels, np.array([float(r["ai_score"]) for r in part["val"]])
        ),
        4,
    )
    sets = {
        "validation": part["val"],
        "test": part["test"],
        "unseen_generator": part["unseen_generator"] + human_test,
        "unseen_domain": part["unseen_domain"],
        "test_50_words": part["test_50_words"],
    }
    first = [{**r, "ai_score": r["ai_score_first_window"]} for r in part["val"]]
    report = {
        "threshold": threshold,
        "threshold_chosen_on": "validation part, best accuracy",
        "results": {name: measure(r, threshold) for name, r in sets.items()},
        "test_at_threshold_0.5": measure(part["test"], 0.5),
        "validation_auroc_first_window_only": measure(first, threshold)["auroc"],
        "test_by_generator": by(part["test"], "generator", threshold),
        "test_by_domain": by(part["test"], "domain", threshold),
        "unseen_domain_by_generator": by(part["unseen_domain"], "generator", threshold),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    model_dir = PROJECT_ROOT / "services/text-service/outputs/deberta-v3-base-finetuned"
    if model_dir.is_dir():
        (model_dir / "decision.json").write_text(json.dumps({"threshold": threshold}))
    print("threshold", threshold)
    for name, m in report["results"].items():
        print(f"{name:<17}", m)


if __name__ == "__main__":
    main()
