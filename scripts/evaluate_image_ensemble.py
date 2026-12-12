"""
evaluate_image_ensemble.py — Held-out results for the tuned image ensemble

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

Reads the scores that src.image_detector.batch wrote for the ``test`` rows of
datasets/splits/image_eval_split.csv and the settings in config/image_ensemble.json.
Nothing is fitted on test images here: the settings must already exist, and they must
come from the tuning scores in results/image/scores_tune.csv.

Outputs in results/image/:
  evaluation.json                 every number used in the reports
  val_scores_for_fusion.csv       item_id, label, p_ai, logit (tuning split)

``leave_one_generator_out`` repeats the whole tuning without one generator and then
tests on that generator, which is the check for generators the ensemble never saw.
"""

import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.tune_image_ensemble import (  # noqa: E402
    SCORES as TUNE_SCORES,
    fused_scores,
    load_scores,
    tune,
)
from src.image_detector.config import load_ensemble_config  # noqa: E402
from src.image_detector.ensemble import (  # noqa: E402
    DIFFUSION_MEMBER,
    GAN_MEMBER,
    MemberLogits,
    fuse,
)
from src.image_detector.generalization import evaluate_generators  # noqa: E402

RESULTS = PROJECT_ROOT / "results" / "image"
TEST_FILES = {
    "genimage_equalised": ("scores_test_equalised.csv", "genimage"),
    "genimage_raw": ("scores_test_raw.csv", "genimage"),
    "cifake_raw": ("scores_test_cifake.csv", "cifake"),
}


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Weighted gap between predicted P(AI) and the observed AI share per bin."""
    index = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(
            (index == b).mean() * abs(p[index == b].mean() - y[index == b].mean())
            for b in np.unique(index)
        )
    )


def operating_point(p: np.ndarray, y: np.ndarray, tau: float) -> Dict[str, float]:
    """Accuracy here is the mean of recall and specificity, so class sizes cancel."""
    recall = float((p[y == 1] >= tau).mean())
    fpr = float((p[y == 0] >= tau).mean())
    return {
        "threshold": tau,
        "recall": round(recall, 4),
        "false_positive_rate": round(fpr, 4),
        "balanced_accuracy": round((recall + 1.0 - fpr) / 2.0, 4),
    }


def evaluate(rows: List[Dict], config: Dict) -> Dict:
    """All test metrics for one scored file."""
    p = fused_scores(rows, config)
    y = np.array([r["label"] for r in rows])
    generators = [r["generator"] for r in rows]
    datasets = [r["dataset"] for r in rows]
    tau = config["profiles"]["balanced"]["threshold"]
    table = evaluate_generators(datasets, generators, p, tau)
    members = {}
    for m in (GAN_MEMBER, DIFFUSION_MEMBER):
        raw = [r[m] for r in rows]
        members[m] = {
            t.generator: t.auroc
            for t in evaluate_generators(datasets, generators, raw, 0.0, 1)
        }
    per_generator = [t.auroc for t in table if t.generator != "all generators"]
    fused = [
        fuse(MemberLogits(r[GAN_MEMBER], r[DIFFUSION_MEMBER]), config) for r in rows
    ]
    disagree = np.array([f.members_disagree for f in fused])
    gen = np.array(generators)
    return {
        "images": len(rows),
        "auroc_all": round(float(roc_auc_score(y, p)), 4),
        "auroc_mean_over_generators": round(float(np.mean(per_generator)), 4),
        "per_generator": [t.model_dump() for t in table],
        "member_auroc": members,
        "profiles": {
            k: operating_point(p, y, v["threshold"])
            for k, v in config["profiles"].items()
        },
        "detection_rate_by_profile": {
            k: {
                g: round(float((p[gen == g] >= v["threshold"]).mean()), 4)
                for g in sorted(set(gen[y == 1]))
            }
            for k, v in config["profiles"].items()
        },
        "members_disagree_rate": {
            g: round(float(disagree[gen == g].mean()), 4) for g in sorted(set(gen))
        },
        "ece_15_bins": round(expected_calibration_error(p, y), 4),
    }


def leave_one_generator_out(tune_rows: List[Dict], test_rows: List[Dict]) -> Dict:
    """Tune without generator g, then test on g against the test real photos."""
    out = {}
    for g in sorted({r["generator"] for r in tune_rows if r["label"] == 1}):
        settings = tune([r for r in tune_rows if r["generator"] != g])
        rows = [r for r in test_rows if r["label"] == 0 or r["generator"] == g]
        p = fused_scores(rows, settings["config"])
        y = np.array([r["label"] for r in rows])
        out[g] = {
            "auroc": round(float(roc_auc_score(y, p)), 4),
            "w_gan": settings["best"]["w_gan"],
            "disagreement_gap": settings["best"]["disagreement_gap"],
        }
    return out


def write_fusion_scores(path: Path, rows: List[Dict], config: Dict) -> None:
    """Score file for the fusion work (Sprint 5): item_id, label, p_ai, logit."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item_id", "label", "p_ai", "logit"])
        for r, p in zip(rows, fused_scores(rows, config)):
            q = min(max(float(p), 1e-6), 1.0 - 1e-6)
            writer.writerow(
                [r["path"], r["label"], f"{p:.6f}", f"{np.log(q / (1.0 - q)):.6f}"]
            )


def main() -> None:
    config = load_ensemble_config()
    digest = hashlib.sha256(TUNE_SCORES.read_bytes()).hexdigest()
    if digest != config["scores_sha256"]:
        raise SystemExit("scores_tune.csv changed since tuning. Tune again first.")
    tune_rows = load_scores(TUNE_SCORES, role="tune")

    report: Dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_version": config["model_version"],
        "split": "test rows of datasets/splits/image_eval_split.csv",
        "settings_fitted_on": config["fitted_on"],
    }
    for name, (filename, dataset) in TEST_FILES.items():
        path = RESULTS / filename
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Score the test split first.")
        rows = load_scores(path, role="test", dataset=dataset)
        report[name] = evaluate(rows, config)
        if name == "genimage_equalised":
            report["leave_one_generator_out"] = leave_one_generator_out(tune_rows, rows)
    write_fusion_scores(RESULTS / "val_scores_for_fusion.csv", tune_rows, config)

    out = RESULTS / "evaluation.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
