"""
plot_image_results.py — Figures for the image module, drawn from stored test scores

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

Every point comes from results/image/scores_test_equalised.csv and
config/image_ensemble.json. Run scripts/evaluate_image_ensemble.py first; its
evaluation.json holds the same numbers as tables.

Outputs in docs/figures/:
  image_roc_by_generator.png          ROC curve of the ensemble for each generator
  image_detection_by_threshold.png    detection and false alarms at every threshold
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.tune_image_ensemble import fused_scores, load_scores  # noqa: E402
from src.image_detector.config import load_ensemble_config  # noqa: E402

SCORES = PROJECT_ROOT / "results" / "image" / "scores_test_equalised.csv"
FIGURES = PROJECT_ROOT / "docs" / "figures"
SERIES = {
    "stable-diffusion": ("Stable Diffusion", "#257de0", "-"),
    "midjourney": ("Midjourney", "#f47230", "--"),
    "biggan": ("BigGAN", "#00b894", "-."),
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def new_axes(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=200)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.set_ylim(0, 1.02)
    return fig, ax


def save(fig, ax, name: str, loc: str) -> None:
    ax.legend(loc=loc, frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"Saved docs/figures/{name}")


def plot_roc(p: np.ndarray, y: np.ndarray, gen: np.ndarray) -> None:
    fig, ax = new_axes(
        f"Ensemble ROC by generator, GenImage test split ({len(p):,} images)",
        "Share of real photos flagged as AI",
        "Share of AI images detected",
    )
    for g, (name, color, style) in SERIES.items():
        rows = (gen == g) | (y == 0)
        fpr, tpr, _ = roc_curve(y[rows], p[rows])
        auc = roc_auc_score(y[rows], p[rows])
        label = f"{name} (AUROC {auc:.3f}, {int((gen == g).sum()):,} images)"
        ax.plot(fpr, tpr, color=color, linestyle=style, linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="Chance")
    ax.set_xlim(-0.01, 1)
    save(fig, ax, "image_roc_by_generator.png", "lower right")


def plot_thresholds(p: np.ndarray, y: np.ndarray, gen: np.ndarray, tau: float) -> None:
    fig, ax = new_axes(
        "Detection and false alarms at each decision threshold, GenImage test split",
        "Decision threshold on P(AI)",
        "Share of images flagged as AI",
    )
    grid = np.round(np.arange(0.0, 1.001, 0.01), 2)
    for g, (name, color, style) in SERIES.items():
        rate = [(p[gen == g] >= t).mean() for t in grid]
        ax.plot(grid, rate, color=color, linestyle=style, linewidth=2, label=name)
    real = [(p[y == 0] >= t).mean() for t in grid]
    ax.plot(grid, real, color=INK, linewidth=2, label="Real photos (false alarms)")
    ax.axvline(tau, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate(
        f"balanced {tau:.2f}",
        (tau, 0.13),
        xytext=(5, 0),
        textcoords="offset points",
        color=MUTED,
        fontsize=9,
    )
    ax.set_xlim(0, 1)
    save(fig, ax, "image_detection_by_threshold.png", "upper right")


def main() -> None:
    config = load_ensemble_config()
    rows = load_scores(SCORES, role="test", dataset="genimage")
    p = fused_scores(rows, config)
    y = np.array([r["label"] for r in rows])
    gen = np.array([r["generator"] for r in rows])
    plot_roc(p, y, gen)
    plot_thresholds(p, y, gen, config["profiles"]["balanced"]["threshold"])


if __name__ == "__main__":
    main()
