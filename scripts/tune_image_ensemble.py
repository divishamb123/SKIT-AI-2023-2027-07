"""
tune_image_ensemble.py — Calibrates and tunes the image ensemble on tuning images only

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

Input : results/image/scores_tune.csv, written by src.image_detector.batch for the
        ``tune`` rows of datasets/splits/image_eval_split.csv
Output: config/image_ensemble.json and results/image/tuning.json

1. Each member's logit is calibrated with two numbers (scale, bias) on real photos and
   the generator family the member was built for.
2. w_gan in {0.3 ... 0.7} and the disagreement gap in {0.3, 0.4, 0.5} are grid-searched
   (blueprint section 10.2) by the mean of the per-generator AUROCs, so that the 1,000
   Stable Diffusion images do not outvote 100 BigGAN images.
3. One threshold per operating profile is picked from the fused scores, again with every
   generator counting equally and as many real as AI images.

This script never reads test scores.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detector.config import (  # noqa: E402
    ENSEMBLE_CONFIG_PATH,
    MODEL_VERSION_ENSEMBLE,
)
from src.image_detector.ensemble import (  # noqa: E402
    DIFFUSION_MEMBER,
    GAN_MEMBER,
    MemberLogits,
    fuse,
)
from src.image_detector.threshold_tuner import ThresholdTuner  # noqa: E402

SCORES = PROJECT_ROOT / "results" / "image" / "scores_tune.csv"
REPORT = PROJECT_ROOT / "results" / "image" / "tuning.json"
FAMILY = {
    GAN_MEMBER: {"biggan"},
    DIFFUSION_MEMBER: {"stable-diffusion", "midjourney"},
}
W_GAN_GRID = [0.3, 0.4, 0.5, 0.55, 0.6, 0.7]
GAP_GRID = [0.3, 0.4, 0.5]

PROFILE_TEXT = {
    "balanced": ("balanced", "Balanced", "False alarms and misses kept equal"),
    "high_precision": (
        "high_precision_ai",
        "High precision",
        "Fewest real photos wrongly flagged",
    ),
    "high_recall": ("high_recall_ai", "High recall", "Fewest AI images missed"),
    "max_f1": ("max_f1", "Maximum F1", "Best balance of precision and recall"),
    "youden_j": ("youden_j", "Youden's J", "Largest recall minus false-alarm rate"),
}


def load_scores(path: Path, role: str, dataset: str = "genimage") -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    wrong = {r["role"] for r in rows} - {role}
    if not rows or wrong:
        raise SystemExit(f"{path} must contain only '{role}' rows; found {wrong}")
    for r in rows:
        r["label"] = int(r["label"])
        r[GAN_MEMBER] = float(r["logit_cnndetection"])
        r[DIFFUSION_MEMBER] = float(r["logit_grag2021_ldm"])
    return rows


def calibrate_member(rows: List[Dict], member: str) -> Dict[str, float]:
    """Logistic fit with real and AI weighted equally, and each generator equally."""
    available = {r["generator"] for r in rows if r["label"] == 1}
    family = (FAMILY[member] & available) or available
    used = [r for r in rows if r["label"] == 0 or r["generator"] in family]
    counts: Dict[str, int] = {}
    for r in used:
        counts[r["generator"]] = counts.get(r["generator"], 0) + 1
    weight = [
        1.0 / counts[r["generator"]] / (1 if r["label"] == 0 else len(family))
        for r in used
    ]
    x = np.array([[r[member]] for r in used])
    y = np.array([r["label"] for r in used])
    fit = LogisticRegression(C=1e6, max_iter=1000)
    fit.fit(x / 10.0, y, sample_weight=np.array(weight) * len(used) / 2.0)
    scale, bias = float(fit.coef_[0, 0]) / 10.0, float(fit.intercept_[0])
    if scale <= 0:
        raise SystemExit(f"{member}: higher logits do not mean 'AI' on this data.")
    return {"scale": round(scale, 6), "bias": round(bias, 6)}


def fused_scores(rows: List[Dict], config: Dict) -> np.ndarray:
    return np.array(
        [
            fuse(MemberLogits(r[GAN_MEMBER], r[DIFFUSION_MEMBER]), config).p_ai
            for r in rows
        ]
    )


def per_generator_auroc(rows: List[Dict], p: np.ndarray) -> Dict[str, float]:
    gen = np.array([r["generator"] for r in rows])
    real = p[gen == "real"]
    out = {}
    for g in sorted(set(gen) - {"real"}):
        fake = p[gen == g]
        y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
        out[g] = float(roc_auc_score(y, np.r_[real, fake]))
    return out


def tune(rows: List[Dict]) -> Dict:
    """Return member calibration, weights, gap and the full grid for these rows."""
    members = {m: calibrate_member(rows, m) for m in (GAN_MEMBER, DIFFUSION_MEMBER)}
    grid = []
    for w in W_GAN_GRID:
        for gap in GAP_GRID:
            config = {
                "members": {
                    GAN_MEMBER: {**members[GAN_MEMBER], "weight": w},
                    DIFFUSION_MEMBER: {
                        **members[DIFFUSION_MEMBER],
                        "weight": round(1.0 - w, 4),
                    },
                },
                "disagreement_gap": gap,
            }
            aurocs = per_generator_auroc(rows, fused_scores(rows, config))
            grid.append(
                {
                    "w_gan": w,
                    "disagreement_gap": gap,
                    "mean_auroc": round(float(np.mean(list(aurocs.values()))), 5),
                    **{f"auroc_{k}": round(v, 5) for k, v in aurocs.items()},
                    "_config": config,
                }
            )
    best = max(grid, key=lambda g: g["mean_auroc"])
    return {"config": best["_config"], "best": best, "grid": grid}


def equal_weight_indices(rows: List[Dict]) -> np.ndarray:
    """Row indices repeated so each generator counts the same and real equals AI."""
    generators = [r["generator"] for r in rows]
    counts = {g: generators.count(g) for g in set(generators)}
    common = math.lcm(*counts.values())
    copies = {g: common // n for g, n in counts.items()}
    copies["real"] *= len(counts) - 1
    return np.repeat(np.arange(len(rows)), [copies[g] for g in generators])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, default=SCORES)
    args = ap.parse_args()
    rows = load_scores(args.scores, role="tune")
    result = tune(rows)
    config = result["config"]
    p = fused_scores(rows, config)
    labels = np.array([r["label"] for r in rows])
    index = equal_weight_indices(rows)

    tuner = ThresholdTuner()
    sweep = tuner.sweep_thresholds(labels[index], p[index])
    tuned = tuner.tune_all_profiles(sweep)
    profiles = {}
    for key, (mode, name, description) in PROFILE_TEXT.items():
        t = tuned[mode]
        profiles[key] = {
            "threshold": t.optimal_threshold,
            "name": name,
            "target": t.target_metric,
            "description": description,
            "tuning_fpr": t.metrics.fpr,
            "tuning_fnr": t.metrics.fnr,
        }

    counts = {
        g: sum(r["generator"] == g for r in rows)
        for g in sorted({r["generator"] for r in rows})
    }
    config = {
        "model_version": MODEL_VERSION_ENSEMBLE,
        "fitted_on": f"GenImage tuning split ({len(rows):,} images, JPEG-equalised)",
        "scores_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        **config,
        "profiles": profiles,
    }
    ENSEMBLE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ENSEMBLE_CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", "utf-8")

    grid = [{k: v for k, v in g.items() if k != "_config"} for g in result["grid"]]
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": config["fitted_on"],
        "images_per_generator": counts,
        "selected": {k: v for k, v in result["best"].items() if k != "_config"},
        "grid": grid,
        "profiles_on_tuning_data": {
            k: t.metrics.model_dump(exclude={"tp", "fp", "tn", "fn"})
            for k, t in tuned.items()
        },
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(json.dumps(config, indent=2))
    print(json.dumps(report["selected"]))


if __name__ == "__main__":
    main()
