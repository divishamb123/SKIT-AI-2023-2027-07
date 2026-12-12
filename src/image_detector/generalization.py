"""
generalization.py — Detection quality per image generator

Sprint 3 (Accuracy Optimisation) — Week 2 Deliverable
Member: Divisha Manak Bohra (23ESKCA038)

Each generator is compared with the real photos of the same dataset, so every row
answers one question: how well are this generator's images separated from real ones?
AUROC 0.5 is guessing and 1.0 is perfect separation.
"""

from typing import Dict, List, Sequence

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score

REAL_GENERATORS = {"real", "cifar10"}


class GeneratorResult(BaseModel):
    """One row of the per-generator table."""

    dataset: str
    generator: str
    ai_images: int
    real_images: int
    auroc: float
    auroc_ci95: List[float] = Field(..., description="Bootstrap 95% interval")
    detection_rate: float = Field(..., description="Share of AI images flagged")
    false_positive_rate: float = Field(..., description="Share of real images flagged")


def bootstrap_auroc(
    real: np.ndarray, fake: np.ndarray, rounds: int = 1000, seed: int = 0
) -> List[float]:
    """95% interval from resampling real and AI images separately."""
    rng = np.random.default_rng(seed)
    labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    values = [
        roc_auc_score(
            labels, np.r_[rng.choice(real, len(real)), rng.choice(fake, len(fake))]
        )
        for _ in range(rounds)
    ]
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def evaluate_generators(
    datasets: Sequence[str],
    generators: Sequence[str],
    scores: Sequence[float],
    threshold: float,
    bootstrap_rounds: int = 1000,
) -> List[GeneratorResult]:
    """Per-generator AUROC against the same dataset's real photos."""
    ds, gen = np.asarray(datasets), np.asarray(generators)
    p = np.asarray(scores, dtype=float)
    groups: Dict[str, List[str]] = {}
    for d in sorted(set(ds)):
        groups[d] = sorted(set(gen[ds == d]) - REAL_GENERATORS)

    results = []
    for d, names in groups.items():
        real = p[(ds == d) & np.isin(gen, list(REAL_GENERATORS))]
        if not len(real):
            raise ValueError(f"Dataset '{d}' has no real images to compare against.")
        for name in names + (["all generators"] if len(names) > 1 else []):
            mask = (
                ~np.isin(gen, list(REAL_GENERATORS))
                if name == "all generators"
                else gen == name
            )
            fake = p[(ds == d) & mask]
            labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
            auroc = roc_auc_score(labels, np.r_[real, fake])
            results.append(
                GeneratorResult(
                    dataset=d,
                    generator=name,
                    ai_images=len(fake),
                    real_images=len(real),
                    auroc=round(float(auroc), 4),
                    auroc_ci95=bootstrap_auroc(real, fake, bootstrap_rounds),
                    detection_rate=round(float((fake >= threshold).mean()), 4),
                    false_positive_rate=round(float((real >= threshold).mean()), 4),
                )
            )
    return results
