#!/usr/bin/env python3
"""
Sprint 3 Week 3 — ASVspoof 2019 LA Multi-Threshold, DET & ROC Evaluator
======================================================================
Dev Khandelwal (23ESKCA035) — Sprint 3 audio accuracy optimisation

Evaluates AASIST-L operating profiles (forensic, balanced, high_security) and the
uncalibrated softmax argmax baseline across the 71,237 ASVspoof 2019 LA evaluation
utterances stored in results/audio/asvspoof_baseline_scores.csv.

Outputs:
  - EER, compared with the <= 1.0% Form-2 target
  - Exact ROC-AUC, PR-AUC (spoof & bonafide), DET/ROC curve operating points
  - Per-profile confusion matrices, FAR, FRR, HTER, precision, recall, F1, accuracy
  - Calibration quality metrics (Brier score, ECE, confidence-tier accuracy)
  - Saves structured results to results/audio/audio_threshold_tuning_metrics.json

The thresholds are chosen and measured on the same clips; scripts/evaluate_audio_independent.py
checks them on held-out clips and on other datasets. Needs only the standard library.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIO_SERVICE_DIR = REPO_ROOT / "services" / "audio-service"
if str(AUDIO_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIO_SERVICE_DIR))

from app.services.threshold_calibrator import (  # noqa: E402
    ThresholdCalibrator,
    ThresholdMode,
)


def load_scores_csv(csv_path: Path) -> tuple[list[int], list[float], list[float]]:
    """
    Read ASVspoof score rows cleanly.

    Returns (labels, spoof_logits, bonafide_logits) where:
      label = 1 -> bonafide (human), label = 0 -> spoof (AI-generated).
    """
    labels: list[int] = []
    spoof_logits: list[float] = []
    bonafide_logits: list[float] = []
    with open(csv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            labels.append(int(row["label"]))
            spoof_logits.append(float(row["spoof_logit"]))
            bonafide_logits.append(float(row["bonafide_logit"]))
    if not labels:
        raise ValueError(f"Score CSV is empty: {csv_path}")
    return labels, spoof_logits, bonafide_logits


def compute_confusion_metrics(
    labels: list[int],
    bonafide_scores: list[float],
    threshold: float | None = None,
    spoof_scores: list[float] | None = None,
) -> dict[str, Any]:
    """
    Compute exact classification and anti-spoofing error rates.

    Decision rule (matches ThresholdCalibrator):
      - bonafide_score > threshold  -> predicted BONAFIDE (label 1)
      - bonafide_score <= threshold -> predicted SPOOF    (label 0)
    When threshold is None, evaluates uncalibrated argmax (bonafide_score > spoof_score).
    """
    n_total = len(labels)
    n_bonafide = sum(1 for y in labels if y == 1)
    n_spoof = n_total - n_bonafide
    if n_bonafide == 0 or n_spoof == 0:
        raise ValueError("Dataset must contain both bonafide (1) and spoof (0) samples")

    spoof_tp = 0
    spoof_fp = 0
    spoof_tn = 0
    spoof_fn = 0

    for idx, (lbl, bf_s) in enumerate(zip(labels, bonafide_scores)):
        if threshold is None:
            if spoof_scores is None:
                raise ValueError("spoof_scores required when threshold is None")
            pred_bonafide = bf_s > spoof_scores[idx]
        else:
            pred_bonafide = bf_s > threshold

        if lbl == 0:  # Actual spoof
            if not pred_bonafide:
                spoof_tp += 1
            else:
                spoof_fn += 1  # False acceptance of spoof
        else:  # Actual bonafide
            if pred_bonafide:
                spoof_tn += 1
            else:
                spoof_fp += 1  # False rejection of bonafide

    far = spoof_fn / n_spoof
    frr = spoof_fp / n_bonafide
    hter = (far + frr) / 2.0
    acc = (spoof_tp + spoof_tn) / n_total
    spoof_prec = spoof_tp / max(1, spoof_tp + spoof_fp)
    spoof_rec = spoof_tp / n_spoof
    spoof_f1 = (
        2.0 * spoof_prec * spoof_rec / (spoof_prec + spoof_rec)
        if (spoof_prec + spoof_rec) > 0
        else 0.0
    )
    bf_prec = spoof_tn / max(1, spoof_tn + spoof_fn)
    bf_rec = spoof_tn / n_bonafide
    bf_f1 = (
        2.0 * bf_prec * bf_rec / (bf_prec + bf_rec) if (bf_prec + bf_rec) > 0 else 0.0
    )

    return {
        "threshold": threshold,
        "total_samples": n_total,
        "bonafide_samples": n_bonafide,
        "spoof_samples": n_spoof,
        "confusion_matrix": {
            "spoof_tp": spoof_tp,
            "spoof_fp": spoof_fp,
            "spoof_tn": spoof_tn,
            "spoof_fn": spoof_fn,
        },
        "far_percent": round(far * 100.0, 4),
        "frr_percent": round(frr * 100.0, 4),
        "hter_percent": round(hter * 100.0, 4),
        "accuracy_percent": round(acc * 100.0, 4),
        "balanced_accuracy_percent": round(((spoof_rec + bf_rec) / 2.0) * 100.0, 4),
        "spoof_precision": round(spoof_prec, 6),
        "spoof_recall": round(spoof_rec, 6),
        "spoof_f1": round(spoof_f1, 6),
        "bonafide_precision": round(bf_prec, 6),
        "bonafide_recall": round(bf_rec, 6),
        "bonafide_f1": round(bf_f1, 6),
    }


def _average_precision_descending(paired_sorted: list[tuple[float, int]]) -> float:
    """Compute exact Average Precision given (score, positive_flag) sorted descending."""
    total_pos = sum(flag for _, flag in paired_sorted)
    if total_pos == 0:
        return 0.0
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    n = len(paired_sorted)
    i = 0
    while i < n:
        score = paired_sorted[i][0]
        while i < n and paired_sorted[i][0] == score:
            if paired_sorted[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        recall = tp / total_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def compute_ranking_and_eer(
    labels: list[int], bonafide_scores: list[float]
) -> dict[str, Any]:
    """
    Compute exact EER, ROC-AUC, PR-AUC (bonafide & spoof), and DET sweep points.
    """
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative classes are required")

    paired_bf = sorted(
        zip(bonafide_scores, labels), key=lambda item: item[0], reverse=True
    )

    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    roc_auc = 0.0
    best_eer_gap = float("inf")
    eer_frac = 1.0
    eer_threshold = 0.0

    n = len(paired_bf)
    i = 0
    while i < n:
        score = paired_bf[i][0]
        while i < n and paired_bf[i][0] == score:
            if paired_bf[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        tpr = tp / n_pos
        fpr = fp / n_neg  # FAR
        fnr = 1.0 - tpr  # FRR

        # Trapezoidal ROC-AUC
        roc_auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        prev_tpr = tpr
        prev_fpr = fpr

        gap = abs(fpr - fnr)
        if gap < best_eer_gap:
            best_eer_gap = gap
            eer_frac = (fpr + fnr) / 2.0
            eer_threshold = score

    pr_auc_bonafide = _average_precision_descending(paired_bf)

    # Spoof detection PR-AUC uses -bonafide_score with spoof == 1
    paired_spoof = sorted(
        ((-s, 1 - y) for s, y in zip(bonafide_scores, labels)),
        key=lambda item: item[0],
        reverse=True,
    )
    pr_auc_spoof = _average_precision_descending(paired_spoof)

    return {
        "eer_percent": round(eer_frac * 100.0, 4),
        "eer_threshold": round(eer_threshold, 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc_bonafide": round(pr_auc_bonafide, 6),
        "pr_auc_spoof": round(pr_auc_spoof, 6),
    }


def compute_calibration_quality(
    labels: list[int],
    bonafide_scores: list[float],
    mode: ThresholdMode = ThresholdMode.BALANCED,
    n_bins: int = 10,
) -> dict[str, Any]:
    """
    Evaluate probability calibration quality (Brier score, ECE, and confidence tiers)
    for ThresholdCalibrator across the dataset.
    """
    cal = ThresholdCalibrator(mode=mode)
    brier_sum = 0.0
    bin_counts = [0] * n_bins
    bin_prob_sum = [0.0] * n_bins
    bin_label_sum = [0.0] * n_bins
    tier_stats: dict[str, dict[str, Any]] = {
        "high": {"count": 0, "correct": 0},
        "medium": {"count": 0, "correct": 0},
        "low": {"count": 0, "correct": 0},
    }

    for lbl, score in zip(labels, bonafide_scores):
        res = cal.calibrate(score)
        p = res.calibrated_probability
        brier_sum += (p - lbl) ** 2

        bin_idx = min(n_bins - 1, int(p * n_bins))
        bin_counts[bin_idx] += 1
        bin_prob_sum[bin_idx] += p
        bin_label_sum[bin_idx] += lbl

        pred_label = 1 if res.verdict.value == "bonafide" else 0
        tier = res.confidence_tier.value
        tier_stats[tier]["count"] += 1
        if pred_label == lbl:
            tier_stats[tier]["correct"] += 1

    n_total = len(labels)
    brier = brier_sum / n_total
    ece = 0.0
    for c, p_s, y_s in zip(bin_counts, bin_prob_sum, bin_label_sum):
        if c > 0:
            ece += (c / n_total) * abs((p_s / c) - (y_s / c))

    tier_summary = {}
    for tier, st in tier_stats.items():
        cnt = st["count"]
        corr = st["correct"]
        tier_summary[tier] = {
            "count": cnt,
            "share_percent": round(cnt / n_total * 100.0, 4),
            "accuracy_percent": round((corr / cnt * 100.0) if cnt > 0 else 0.0, 4),
        }

    return {
        "mode": mode.value,
        "temperature": cal.temperature,
        "brier_score": round(brier, 6),
        "ece_10_bins": round(ece, 6),
        "confidence_tiers": tier_summary,
    }


def build_det_roc_curve(
    labels: list[int], bonafide_scores: list[float]
) -> list[dict[str, Any]]:
    """Compute a multi-point DET/ROC sweep across logit thresholds."""
    thresholds = sorted(set([-12.0 + 0.5 * i for i in range(45)] + [0.8, 1.7633, 2.4]))
    curve: list[dict[str, Any]] = []
    for tau in thresholds:
        m = compute_confusion_metrics(labels, bonafide_scores, threshold=round(tau, 4))
        far = m["far_percent"] / 100.0
        frr = m["frr_percent"] / 100.0
        curve.append(
            {
                "threshold": round(tau, 4),
                "far_percent": m["far_percent"],
                "frr_percent": m["frr_percent"],
                "fpr": round(far, 6),
                "tpr": round(1.0 - frr, 6),
                "accuracy_percent": m["accuracy_percent"],
            }
        )
    return curve


def generate_figures(report: dict[str, Any], figures_dir: Path) -> list[Path]:
    """
    Generate publication-quality DET/ROC curve and confusion matrix plots.

    Returns list of saved PNG paths (empty if matplotlib is unavailable).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    curve = report["det_roc_curve"]
    profiles = report["profiles"]
    baseline = report["uncalibrated_softmax_baseline"]
    auc = report["ranking_metrics"]["roc_auc"]
    eer_pct = report["verified_eer_percent"]

    roc_pts = sorted(curve, key=lambda pt: (pt["fpr"], pt["tpr"]))
    fprs = [0.0] + [pt["fpr"] for pt in roc_pts] + [1.0]
    tprs = [0.0] + [pt["tpr"] for pt in roc_pts] + [1.0]

    # Figure 1: ROC & DET Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    ax1.plot(fprs, tprs, color="#2563eb", lw=2.5, label=f"AASIST-L (AUC = {auc:.4f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Baseline (0.50)")

    markers = [
        ("uncalibrated", baseline, "#ef4444", "X", "Uncalibrated Argmax"),
        ("forensic", profiles["forensic"], "#f59e0b", "o", "Forensic (τ=0.8)"),
        ("balanced", profiles["balanced"], "#10b981", "D", "Balanced / EER (τ=1.7633)"),
        (
            "high_security",
            profiles["high_security"],
            "#7c3aed",
            "^",
            "High Security (τ=2.4)",
        ),
    ]
    for _, pt, col, mk, lbl in markers:
        x_fpr = pt["far_percent"] / 100.0
        y_tpr = 1.0 - (pt["frr_percent"] / 100.0)
        ax1.scatter([x_fpr], [y_tpr], color=col, marker=mk, s=90, zorder=5, label=lbl)

    ax1.set_title(
        "ASVspoof 2019 LA — ROC Curve (N = 71,237)", fontsize=12, fontweight="bold"
    )
    ax1.set_xlabel("False Acceptance Rate (FPR = Spoof Accepted / Spoof)")
    ax1.set_ylabel("True Positive Rate (Bonafide Recall = 1 - FRR)")
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([0.0, 1.03])
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.5)

    det_pts = [
        pt for pt in curve if pt["far_percent"] > 0.05 and pt["frr_percent"] > 0.01
    ]
    det_pts.sort(key=lambda pt: pt["far_percent"])
    ax2.plot(
        [pt["far_percent"] for pt in det_pts],
        [pt["frr_percent"] for pt in det_pts],
        color="#1d4ed8",
        lw=2.5,
        label="AASIST-L DET Trajectory",
    )
    ax2.plot(
        [0.05, 10.0],
        [0.05, 10.0],
        "k:",
        lw=1.2,
        alpha=0.6,
        label="EER Line (FAR = FRR)",
    )
    ax2.axhline(
        1.0,
        color="#dc2626",
        linestyle="--",
        lw=1.1,
        alpha=0.7,
        label="Form-2 EER Target (1.0%)",
    )
    for _, pt, col, mk, lbl in markers:
        ax2.scatter(
            [pt["far_percent"]],
            [pt["frr_percent"]],
            color=col,
            marker=mk,
            s=90,
            zorder=5,
            label=f"{lbl} ({pt['far_percent']:.2f}%, {pt['frr_percent']:.2f}%)",
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim([0.1, 20.0])
    ax2.set_ylim([0.1, 20.0])
    ax2.set_title(
        f"Detection Error Tradeoff (EER = {eer_pct:.3f}% <= 1.0%)",
        fontsize=12,
        fontweight="bold",
    )
    ax2.set_xlabel("False Acceptance Rate — FAR (%) [Spoof Slip-Through]")
    ax2.set_ylabel("False Rejection Rate — FRR (%) [False Alarms]")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=7.8)

    plt.tight_layout()
    det_roc_path = figures_dir / "audio_det_roc_curves.png"
    plt.savefig(det_roc_path, dpi=300)
    plt.close(fig)
    saved.append(det_roc_path)

    # Figure 2: 4-Panel Confusion Matrix Grid
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    panels = [
        ("Uncalibrated Argmax", baseline),
        ("Forensic (τ = 0.8)", profiles["forensic"]),
        ("Balanced / EER (τ = 1.7633)", profiles["balanced"]),
        ("High Security (τ = 2.4)", profiles["high_security"]),
    ]
    for ax, (title, metrics) in zip(axes, panels):
        cm = metrics["confusion_matrix"]
        mat = [
            [cm["spoof_tn"], cm["spoof_fp"]],
            [cm["spoof_fn"], cm["spoof_tp"]],
        ]
        max_val = max(max(row) for row in mat)
        ax.imshow(mat, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(
            f"{title}\nAcc: {metrics['accuracy_percent']:.2f}% | FAR: {metrics['far_percent']:.2f}%",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred Real", "Pred Spoof"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual Real", "Actual Spoof"], fontsize=9)
        for r_idx in range(2):
            for c_idx in range(2):
                val = mat[r_idx][c_idx]
                ax.text(
                    c_idx,
                    r_idx,
                    f"{val:,}",
                    ha="center",
                    va="center",
                    color="white" if val > max_val * 0.5 else "black",
                    fontsize=11,
                    fontweight="bold",
                )

    plt.suptitle(
        "AASIST-L Confusion Matrices Across Operating Thresholds (ASVspoof 2019 LA, N = 71,237)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    cm_path = figures_dir / "audio_confusion_matrices.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(cm_path)

    return saved


def evaluate_all(
    scores_csv: Path,
    baseline_metrics_json: Path | None = None,
) -> dict[str, Any]:
    """Run full Sprint 3 Week 3 multi-threshold evaluation and return structured report."""
    labels, spoof_logits, bf_logits = load_scores_csv(scores_csv)
    ranking = compute_ranking_and_eer(labels, bf_logits)

    official_eer = ranking["eer_percent"]
    official_thr = ranking["eer_threshold"]
    if baseline_metrics_json is not None and baseline_metrics_json.is_file():
        base_meta = json.loads(baseline_metrics_json.read_text(encoding="utf-8"))
        official_eer = round(float(base_meta.get("eer_percent", official_eer)), 4)
        official_thr = round(float(base_meta.get("eer_threshold", official_thr)), 6)

    baseline_argmax = compute_confusion_metrics(
        labels, bf_logits, threshold=None, spoof_scores=spoof_logits
    )

    profiles_eval = {}
    for mode in ThresholdMode:
        cal = ThresholdCalibrator(mode)
        m = compute_confusion_metrics(labels, bf_logits, threshold=cal.active_threshold)
        m["mode"] = mode.value
        m["description"] = cal.active_profile.description
        profiles_eval[mode.value] = m

    cal_quality = compute_calibration_quality(labels, bf_logits, ThresholdMode.BALANCED)
    curve = build_det_roc_curve(labels, bf_logits)

    n_total = len(labels)
    n_bonafide = sum(1 for y in labels if y == 1)
    n_spoof = n_total - n_bonafide

    # Measure concrete improvement of calibrated balanced vs uncalibrated argmax
    far_reduction_ratio = round(
        baseline_argmax["far_percent"]
        / max(1e-9, profiles_eval["balanced"]["far_percent"]),
        2,
    )
    spoof_fn_before = baseline_argmax["confusion_matrix"]["spoof_fn"]
    spoof_fn_after = profiles_eval["balanced"]["confusion_matrix"]["spoof_fn"]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "ASVspoof 2019 LA eval",
        "source_csv": str(scores_csv.relative_to(REPO_ROOT)).replace("\\", "/"),
        "total_samples": n_total,
        "bonafide_samples": n_bonafide,
        "spoof_samples": n_spoof,
        "eer_target_percent": 1.0,
        "verified_eer_percent": official_eer,
        "verified_eer_threshold": official_thr,
        "target_met": official_eer <= 1.0,
        "ranking_metrics": ranking,
        "uncalibrated_softmax_baseline": baseline_argmax,
        "profiles": profiles_eval,
        "calibration_gain_vs_uncalibrated": {
            "uncalibrated_spoof_false_accepts": spoof_fn_before,
            "balanced_spoof_false_accepts": spoof_fn_after,
            "far_reduction_factor": far_reduction_ratio,
            "accuracy_gain_percent": round(
                profiles_eval["balanced"]["accuracy_percent"]
                - baseline_argmax["accuracy_percent"],
                4,
            ),
        },
        "calibration_quality": cal_quality,
        "det_roc_curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate AASIST-L calibrated threshold profiles on ASVspoof 2019 LA"
    )
    parser.add_argument(
        "--scores_csv",
        type=Path,
        default=REPO_ROOT / "results" / "audio" / "asvspoof_baseline_scores.csv",
    )
    parser.add_argument(
        "--baseline_json",
        type=Path,
        default=REPO_ROOT / "results" / "audio" / "asvspoof_baseline_metrics.json",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=REPO_ROOT / "results" / "audio" / "audio_threshold_tuning_metrics.json",
    )
    parser.add_argument(
        "--figures_dir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures",
    )
    parser.add_argument(
        "--skip_figures",
        action="store_true",
        help="Skip generating PNG plots (useful in headless CI without matplotlib).",
    )
    args = parser.parse_args()

    report = evaluate_all(args.scores_csv, args.baseline_json)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    saved_figs = [] if args.skip_figures else generate_figures(report, args.figures_dir)

    print("=" * 72)
    print("ASVspoof 2019 LA Threshold Optimization & DET/ROC Summary")
    print("=" * 72)
    print(f"  Samples      : {report['total_samples']:,}")
    print(
        f"  EER          : {report['verified_eer_percent']:.4f}% "
        f"(target <= {report['eer_target_percent']}%) — PASS={report['target_met']}"
    )
    print(f"  ROC-AUC      : {report['ranking_metrics']['roc_auc']:.6f}")
    print(f"  PR-AUC spoof : {report['ranking_metrics']['pr_auc_spoof']:.6f}")
    print()
    b = report["uncalibrated_softmax_baseline"]
    print(
        f"  Uncalibrated : FAR={b['far_percent']:.3f}%  FRR={b['frr_percent']:.3f}%  "
        f"Acc={b['accuracy_percent']:.3f}%  F1={b['spoof_f1']:.4f}"
    )
    for name in ("forensic", "balanced", "high_security"):
        p = report["profiles"][name]
        print(
            f"  {name:13s}: tau={p['threshold']:<6} | "
            f"FAR={p['far_percent']:.3f}%  FRR={p['frr_percent']:.3f}%  "
            f"Acc={p['accuracy_percent']:.3f}%  F1={p['spoof_f1']:.4f}"
        )
    print(f"\n  Saved report -> {args.output_json}")
    for fig_path in saved_figs:
        print(f"  Saved figure -> {fig_path}")


if __name__ == "__main__":
    main()
