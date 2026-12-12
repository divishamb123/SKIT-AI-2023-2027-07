"""
threshold_tuner.py — Decision threshold selection for the image detector

Sprint 3 (Accuracy Optimisation) — Week 3 Deliverable
Member: Divisha Manak Bohra (23ESKCA038)

Works only on scores that were measured elsewhere: it sweeps thresholds and picks one per
operating profile.
``scripts/tune_image_ensemble.py`` supplies the real scores.
"""

from enum import Enum
from typing import Dict, List, Sequence

import numpy as np
from pydantic import BaseModel, Field, field_validator

from src.image_detector.schemas import round4


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class ThresholdMode(str, Enum):
    """Operating profile for image forensic decision threshold."""

    BALANCED = "balanced"  # Equal Error Rate (FPR ≈ FNR)
    HIGH_PRECISION_AI = "high_precision_ai"  # Low FPR, avoids accusing authentic images
    HIGH_RECALL_AI = "high_recall_ai"  # High detection rate for forensic sweeps
    MAX_F1 = "max_f1"  # Optimal F1 score trade-off
    YOUDEN_J = "youden_j"  # Maximizes Sensitivity + Specificity - 1


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class ThresholdSweepPoint(BaseModel):
    """Metrics at a single decision boundary threshold tau."""

    threshold: float = Field(..., ge=0.0, le=1.0, description="Decision boundary tau")
    tp: int = Field(..., ge=0, description="True Positives (AI detected as AI)")
    fp: int = Field(..., ge=0, description="False Positives (Real misclassified as AI)")
    tn: int = Field(..., ge=0, description="True Negatives (Real detected as Real)")
    fn: int = Field(..., ge=0, description="False Negatives (AI misclassified as Real)")
    accuracy: float = Field(..., ge=0.0, le=1.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    specificity: float = Field(..., ge=0.0, le=1.0)
    f1_score: float = Field(..., ge=0.0, le=1.0)
    fpr: float = Field(
        ..., ge=0.0, le=1.0, description="False Positive Rate FP / (FP + TN)"
    )
    fnr: float = Field(
        ..., ge=0.0, le=1.0, description="False Negative Rate FN / (FN + TP)"
    )
    youden_j: float = Field(
        ..., ge=-1.0, le=1.0, description="Recall + Specificity - 1"
    )

    _rounded = field_validator(
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "fpr",
        "fnr",
        "youden_j",
    )(round4)


class TunedProfile(BaseModel):
    """Specification and evaluated metrics for a tuned threshold operating profile."""

    mode: ThresholdMode = Field(..., description="Operating profile name")
    optimal_threshold: float = Field(
        ..., ge=0.0, le=1.0, description="Tuned decision threshold tau*"
    )
    description: str = Field(
        ..., description="Clinical/forensic description of the profile"
    )
    target_metric: str = Field(
        ..., description="Target objective optimized for this profile"
    )
    metrics: ThresholdSweepPoint = Field(
        ..., description="Performance metrics achieved at tau*"
    )


# ---------------------------------------------------------------------------
# ThresholdTuner Engine
# ---------------------------------------------------------------------------
class ThresholdTuner:
    """
    Chooses one threshold per operating profile from labelled scores.
    """

    TARGET_FPR = 0.01
    TARGET_RECALL = 0.95

    # Default profile definitions
    PROFILE_DESCRIPTIONS = {
        ThresholdMode.BALANCED: {
            "desc": "Equal Error Rate (EER) operating point. Balances false positives and false negatives.",
            "target": "min |FPR - FNR| (EER)",
        },
        ThresholdMode.HIGH_PRECISION_AI: {
            "desc": "Conservative profile. Prevents authentic human images from being falsely accused.",
            "target": "max Recall subject to FPR <= 0.01",
        },
        ThresholdMode.HIGH_RECALL_AI: {
            "desc": "Forensic sweep profile. Maximizes detection of synthetic images.",
            "target": "Recall >= 0.95 with lowest FPR",
        },
        ThresholdMode.MAX_F1: {
            "desc": "Optimal balance profile. Maximizes harmonic mean of precision and recall.",
            "target": "max F1-score",
        },
        ThresholdMode.YOUDEN_J: {
            "desc": "Diagnostic index profile. Maximizes informedness (Sensitivity + Specificity - 1).",
            "target": "max Youden's J-statistic",
        },
    }

    # -----------------------------------------------------------------------
    # Threshold Sweep Core
    # -----------------------------------------------------------------------
    @staticmethod
    def sweep_thresholds(
        y_true: Sequence[int],
        scores_ai: Sequence[float],
        min_tau: float = 0.01,
        max_tau: float = 0.99,
        step: float = 0.01,
    ) -> List[ThresholdSweepPoint]:
        """
        Evaluates binary classification metrics across a grid of threshold values.

        Args:
            y_true: Ground truth binary labels (0 = Real, 1 = AI).
            scores_ai: Predicted continuous probabilities for AI class P(AI) in [0.0, 1.0].
            min_tau: Minimum threshold in sweep.
            max_tau: Maximum threshold in sweep.
            step: Step size between threshold points.

        Returns:
            List of ThresholdSweepPoint objects ordered by threshold ascending.
        """
        y_arr = np.asarray(y_true, dtype=int)
        s_arr = np.asarray(scores_ai, dtype=float)

        if len(y_arr) != len(s_arr):
            raise ValueError(
                f"Length mismatch: y_true ({len(y_arr)}) vs scores ({len(s_arr)})"
            )
        if len(y_arr) == 0:
            return []

        # Generate threshold values
        num_steps = int(round((max_tau - min_tau) / step)) + 1
        thresholds = np.linspace(min_tau, max_tau, num_steps)

        sweep_points: List[ThresholdSweepPoint] = []
        n_pos = int(np.sum(y_arr == 1))
        n_neg = int(np.sum(y_arr == 0))
        total = len(y_arr)

        for tau in thresholds:
            tau_val = round(float(tau), 4)
            y_pred = (s_arr >= tau_val).astype(int)

            tp = int(np.sum((y_pred == 1) & (y_arr == 1)))
            fp = int(np.sum((y_pred == 1) & (y_arr == 0)))
            tn = int(np.sum((y_pred == 0) & (y_arr == 0)))
            fn = int(np.sum((y_pred == 0) & (y_arr == 1)))

            acc = (tp + tn) / total if total > 0 else 0.0
            prec = (
                tp / (tp + fp)
                if (tp + fp) > 0
                else (1.0 if tp == 0 and fp == 0 else 0.0)
            )
            rec = tp / n_pos if n_pos > 0 else 0.0
            spec = tn / n_neg if n_neg > 0 else 0.0
            f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            fpr = fp / n_neg if n_neg > 0 else 0.0
            fnr = fn / n_pos if n_pos > 0 else 0.0
            youden = rec + spec - 1.0

            sweep_points.append(
                ThresholdSweepPoint(
                    threshold=tau_val,
                    tp=tp,
                    fp=fp,
                    tn=tn,
                    fn=fn,
                    accuracy=acc,
                    precision=prec,
                    recall=rec,
                    specificity=spec,
                    f1_score=f1,
                    fpr=fpr,
                    fnr=fnr,
                    youden_j=youden,
                )
            )

        return sweep_points

    # -----------------------------------------------------------------------
    # Profile Optimization
    # -----------------------------------------------------------------------
    @classmethod
    def find_optimal_threshold(
        cls,
        sweep_points: Sequence[ThresholdSweepPoint],
        objective: ThresholdMode,
        target_fpr: float = TARGET_FPR,
        target_recall: float = TARGET_RECALL,
    ) -> TunedProfile:
        """
        Finds the optimal threshold point from sweep points according to an objective.
        """
        if not sweep_points:
            raise ValueError("sweep_points list cannot be empty.")

        best_point: ThresholdSweepPoint
        profile_meta = cls.PROFILE_DESCRIPTIONS[objective]

        if objective == ThresholdMode.BALANCED:
            # EER point: min |FPR - FNR|
            best_point = min(sweep_points, key=lambda p: abs(p.fpr - p.fnr))

        elif objective == ThresholdMode.MAX_F1:
            # Max F1 score
            best_point = max(
                sweep_points, key=lambda p: (p.f1_score, -abs(p.threshold - 0.5))
            )

        elif objective == ThresholdMode.YOUDEN_J:
            # Max Youden's J
            best_point = max(sweep_points, key=lambda p: (p.youden_j, p.accuracy))

        elif objective == ThresholdMode.HIGH_PRECISION_AI:
            # FPR <= target_fpr with the highest recall
            candidates = [p for p in sweep_points if p.fpr <= target_fpr]
            if candidates:
                best_point = max(candidates, key=lambda p: (p.recall, p.precision))
            else:
                # Fallback to lowest FPR
                best_point = min(sweep_points, key=lambda p: (p.fpr, -p.precision))

        else:  # ThresholdMode.HIGH_RECALL_AI
            # Recall >= target_recall with lowest FPR, then highest precision
            candidates = [p for p in sweep_points if p.recall >= target_recall]
            if candidates:
                best_point = min(
                    candidates, key=lambda p: (p.fpr, -p.precision, p.threshold)
                )
            else:
                # Fallback to highest recall
                best_point = max(sweep_points, key=lambda p: (p.recall, p.f1_score))

        return TunedProfile(
            mode=objective,
            optimal_threshold=best_point.threshold,
            description=profile_meta["desc"],
            target_metric=profile_meta["target"],
            metrics=best_point,
        )

    def tune_all_profiles(
        self,
        sweep_points: Sequence[ThresholdSweepPoint],
    ) -> Dict[str, TunedProfile]:
        """Tunes all standard operating profiles simultaneously."""
        return {
            mode.value: self.find_optimal_threshold(sweep_points, objective=mode)
            for mode in ThresholdMode
        }
