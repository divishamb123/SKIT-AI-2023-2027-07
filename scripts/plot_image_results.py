"""
plot_image_results.py — ROC figure of the image module, drawn from stored test scores

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

Output: docs/figures/image_roc_by_generator.png

results/image/evaluation.json holds the same numbers as tables.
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

RESULTS = PROJECT_ROOT / "results" / "image"
FIGURES = PROJECT_ROOT / "docs" / "figures"
SERIES = {
    "stable-diffusion": ("Stable Diffusion", "#257de0", "-"),
    "midjourney": ("Midjourney", "#f47230", "--"),
    "biggan": ("BigGAN", "#00b894", "-."),
}
NEW_IMAGES = ("OpenFakeTiny, all newer images", "#7b5bd6", (0, (1, 1)))
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    config = load_ensemble_config()
    curves = []
    rows = load_scores(RESULTS / "scores_test_equalised.csv", "test", "genimage")
    for generator, style in SERIES.items():
        chosen = [r for r in rows if r["label"] == 0 or r["generator"] == generator]
        curves.append((style, chosen))
    curves.append(
        (
            NEW_IMAGES,
            load_scores(RESULTS / "scores_test_openfake.csv", "test", "openfake"),
        )
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=200)
    for (name, color, line), chosen in curves:
        p, y = fused_scores(chosen, config), np.array([r["label"] for r in chosen])
        fpr, tpr, _ = roc_curve(y, p)
        label = f"{name} (AUROC {roc_auc_score(y, p):.3f}, {int(y.sum()):,} AI images)"
        ax.plot(fpr, tpr, color=color, linestyle=line, linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="Guessing")
    ax.set_title("Image ensemble on test images", loc="left", color=INK, pad=12)
    ax.set_xlabel("Share of real photos flagged as AI", color=MUTED)
    ax.set_ylabel("Share of AI images detected", color=MUTED)
    ax.set(xlim=(-0.01, 1), ylim=(0, 1.02))
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", labelcolor=INK, edgecolor="none", framealpha=1)
    fig.tight_layout()
    fig.savefig(FIGURES / "image_roc_by_generator.png")
    print("Saved docs/figures/image_roc_by_generator.png")


if __name__ == "__main__":
    main()
