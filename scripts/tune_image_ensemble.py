"""
tune_image_ensemble.py — Calibrates and tunes the image ensemble on tuning images only

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

Input : results/image/scores_tune.csv, written by src.image_detector.batch for the
        ``tune`` rows of datasets/splits/image_eval_split.csv
Output: config/image_ensemble.json

1. Each member's logit is calibrated with two numbers (scale, bias) on real photos and
   the generator family the member was built for.
2. The calibrated members are joined by the noisy-OR rule of ensemble.py, and the result
   is calibrated once more, with every generator counting equally.
3. For comparison only, the best weighted average of the same members (blueprint
   section 10.2) is grid-searched by the mean of the per-generator AUROCs.
4. One threshold per operating profile is picked from the fused scores, again with every
   generator counting equally and as many real as AI images.

This script never reads test scores.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Set

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detector.batch import SCORES as LOGIT_COLUMNS  # noqa: E402
from src.image_detector.config import (  # noqa: E402
    ENSEMBLE_CONFIG_PATH,
    MODEL_VERSION_ENSEMBLE,
)
from src.image_detector.ensemble import (  # noqa: E402
    DIFFUSION_MEMBER,
    GAN_MEMBER,
    GENERAL_MEMBER,
    FusedScore,
    MemberLogits,
    fuse,
)
from src.image_detector.threshold_tuner import ThresholdTuner  # noqa: E402

SCORES = PROJECT_ROOT / "results" / "image" / "scores_tune.csv"
MEMBERS = (GAN_MEMBER, DIFFUSION_MEMBER, GENERAL_MEMBER)
FAMILY = {
    GAN_MEMBER: {"biggan"},
    DIFFUSION_MEMBER: {"stable-diffusion", "midjourney"},
    GENERAL_MEMBER: {"biggan", "stable-diffusion", "midjourney"},
}
DISAGREEMENT_GAP = 0.3  # marks unclear results; it does not change P(AI)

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
        r.update({m: float(r[c]) for m, c in zip(MEMBERS, LOGIT_COLUMNS)})
    return rows


def calibrate(rows: List[Dict], value: str, wanted: Set[str]) -> Dict[str, float]:
    """Logistic fit with real and AI weighted equally, and each generator equally."""
    available = {r["generator"] for r in rows if r["label"] == 1}
    family = (wanted & available) or available
    used = [r for r in rows if r["label"] == 0 or r["generator"] in family]
    counts: Dict[str, int] = {}
    for r in used:
        counts[r["generator"]] = counts.get(r["generator"], 0) + 1
    weight = [
        1.0 / counts[r["generator"]] / (1 if r["label"] == 0 else len(family))
        for r in used
    ]
    x = np.array([[r[value]] for r in used])
    y = np.array([r["label"] for r in used])
    fit = LogisticRegression(C=1e6, max_iter=1000)
    fit.fit(x / 10.0, y, sample_weight=np.array(weight) * len(used) / 2.0)
    scale, bias = float(fit.coef_[0, 0]) / 10.0, float(fit.intercept_[0])
    if scale <= 0:
        raise SystemExit(f"{value}: higher logits do not mean 'AI' on this data.")
    return {"scale": round(scale, 6), "bias": round(bias, 6)}


def fused(rows: List[Dict], config: Dict) -> List[FusedScore]:
    return [fuse(MemberLogits(*(r[m] for m in MEMBERS)), config) for r in rows]


def fused_scores(rows: List[Dict], config: Dict) -> np.ndarray:
    return np.array([f.p_ai for f in fused(rows, config)])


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
    """Calibration of every member and of the fused score for these rows."""
    config = {
        "members": {m: calibrate(rows, m, FAMILY[m]) for m in MEMBERS},
        "fusion": {"scale": 1.0, "bias": 0.0},
        "disagreement_gap": DISAGREEMENT_GAP,
    }
    q = np.clip(fused_scores(rows, config), 1e-15, 1.0 - 1e-15)
    with_q = [{**r, "fused": float(v)} for r, v in zip(rows, np.log(q / (1.0 - q)))]
    config["fusion"] = calibrate(with_q, "fused", FAMILY[GENERAL_MEMBER])
    return config


def mean_auroc(rows: List[Dict], p: np.ndarray) -> Dict[str, float]:
    aurocs = per_generator_auroc(rows, p)
    return {
        "mean_auroc": round(float(np.mean(list(aurocs.values()))), 5),
        **{f"auroc_{k}": round(v, 5) for k, v in aurocs.items()},
    }


def best_weighted_average(rows: List[Dict], config: Dict) -> Dict:
    """Best average of the calibrated members, weights in steps of 0.1."""
    scores = fused(rows, config)
    p = np.array([[f.p_gan, f.p_diffusion, f.p_general] for f in scores])
    steps = [w for w in itertools.product(range(11), repeat=3) if sum(w) == 10]
    results = []
    for step in steps:
        w = [s / 10 for s in step]
        results.append(
            {"weights": dict(zip(MEMBERS, w)), **mean_auroc(rows, p @ np.array(w))}
        )
    return max(results, key=lambda r: r["mean_auroc"])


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
    settings = tune(rows)
    p = fused_scores(rows, settings)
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

    config = {
        "model_version": MODEL_VERSION_ENSEMBLE,
        "fitted_on": f"GenImage tuning split ({len(rows):,} images, JPEG-equalised)",
        "scores_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        **settings,
        "profiles": profiles,
    }
    ENSEMBLE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ENSEMBLE_CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", "utf-8")

    print(json.dumps(config, indent=2))
    print("noisy-OR:", mean_auroc(rows, p))
    print("best weighted average:", best_weighted_average(rows, settings))


if __name__ == "__main__":
    main()
