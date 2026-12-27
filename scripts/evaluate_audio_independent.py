"""
evaluate_audio_independent.py — Audio detector on independent datasets

Sprint 3 (Accuracy Optimisation) — audio module, Member: Dev Khandelwal (23ESKCA035)

The first audio study used one dataset, ASVspoof 2019 LA, for both choosing the threshold
and measuring it. This script fills both gaps:

1. Held-out check: the balanced threshold is chosen on one random half of the stored
   ASVspoof 2019 scores and measured on the other half.
2. Independent datasets: random blocks of In-the-Wild and ASVspoof 5 clips are scored with
   the service's own preprocessing, model and threshold. Nothing is tuned on them.

    python scripts/evaluate_audio_independent.py

Needs the audio-service requirements, pyarrow, huggingface_hub and the AASIST-L weights
(docs/dev-khandelwal/MODEL_SETUP.md). Downloads about 400 MB.

Outputs:
  results/audio/audio_independent_scores.csv
  results/audio/audio_independent_evaluation.json
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT_ROOT), str(PROJECT_ROOT / "services" / "audio-service")]
MODEL_DIR = PROJECT_ROOT / "models" / "aasist_l_v1.0"
os.environ.setdefault("AASIST_WEIGHTS_PATH", str(MODEL_DIR / "AASIST-L.pth"))
os.environ.setdefault("AASIST_CONFIG_PATH", str(MODEL_DIR / "AASIST-L.conf"))

from app.services.threshold_calibrator import ThresholdCalibrator  # noqa: E402

from scripts.evaluate_audio_thresholds import (  # noqa: E402
    compute_confusion_metrics,
    compute_ranking_and_eer,
)

RESULTS = PROJECT_ROOT / "results" / "audio"
SCORES = RESULTS / "audio_independent_scores.csv"
OUTPUT = RESULTS / "audio_independent_evaluation.json"
SEED = 42
# Name, and number of 100-clip blocks to read
DATASETS = {
    "In-the-Wild": ("SpeechAntiSpoofingBenchmarks/InTheWild", 20),
    "ASVspoof 5": ("SpeechAntiSpoofingBenchmarks/ASVspoof5", 20),
}


def score_dataset(name: str, repo: str, blocks: int) -> List[Dict[str, Any]]:
    """Score random 100-clip blocks. Labels in these datasets: 0 = real, 1 = spoof."""
    from concurrent.futures import ThreadPoolExecutor

    from app.services.audio_detector import AASISTDetector
    from app.services.audio_preprocessor import AudioPreprocessor
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    import torch

    torch.set_num_threads(1)  # the clips themselves are scored in parallel

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{repo}/data/test-*.parquet"))
    # Every file holds about the same number of blocks, so draw file and block at random.
    counts = pq.ParquetFile(fs.open(files[0])).metadata.num_row_groups
    chosen = random.Random(SEED).sample(
        [(f, g) for f in files for g in range(counts - 1)], blocks
    )
    detector = AASISTDetector()
    detector.load()
    if not detector.is_ready():
        raise SystemExit(detector.health()["error"])

    def score_block(item: Tuple[str, int]) -> List[Dict[str, Any]]:
        path, group = item
        rows = pq.ParquetFile(fs.open(path)).read_row_group(group).to_pylist()
        out = []
        for row in rows:
            waveform = AudioPreprocessor.process_bytes(row["audio"]["bytes"])
            result = detector.predict_sync(waveform)
            out.append(
                {
                    "dataset": name,
                    "clip": row["path"],
                    "label": 1 - row["label"],  # 1 = real, as in the first study
                    "bonafide_logit": result["raw_score"],
                }
            )
        print(f"  {name}: {path.rsplit('/', 1)[-1]} block {group} scored", flush=True)
        return out

    with ThreadPoolExecutor(4) as pool:
        return [r for part in pool.map(score_block, chosen) for r in part]


def eer_range(labels: List[int], scores: List[float]) -> List[float]:
    """95% bootstrap range of the equal error rate."""
    rng = random.Random(SEED)
    n = len(labels)
    values = []
    for _ in range(200):
        pick = [rng.randrange(n) for _ in range(n)]
        ranking = compute_ranking_and_eer(
            [labels[i] for i in pick], [scores[i] for i in pick]
        )
        values.append(ranking["eer_percent"])
    values.sort()
    return [round(values[4], 2), round(values[194], 2)]


def held_out_check() -> Dict[str, Any]:
    """Choose the balanced threshold on half of ASVspoof 2019, measure on the rest."""
    halves: Dict[int, Tuple[List[int], List[float]]] = {0: ([], []), 1: ([], [])}
    with open(RESULTS / "asvspoof_baseline_scores.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            half = int(hashlib.sha256(row["utt_id"].encode()).hexdigest(), 16) % 2
            halves[half][0].append(int(row["label"]))
            halves[half][1].append(float(row["bonafide_logit"]))
    tuned = compute_ranking_and_eer(*halves[0])["eer_threshold"]
    return {
        "tuning_half_clips": len(halves[0][0]),
        "threshold_from_tuning_half": tuned,
        "other_half_at_that_threshold": compute_confusion_metrics(
            *halves[1], threshold=tuned
        ),
        "other_half_at_service_threshold": compute_confusion_metrics(
            *halves[1], threshold=ThresholdCalibrator().active_threshold
        ),
    }


def main() -> None:
    if SCORES.is_file():
        print(f"Using stored scores in {SCORES.name}; delete the file to score again.")
        with open(SCORES, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = []
        for name, (repo, blocks) in DATASETS.items():
            rows += score_dataset(name, repo, blocks)
        with open(SCORES, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    profiles = ThresholdCalibrator.list_profiles()
    report: Dict[str, Any] = {
        "model": "AASIST-L (official weights, not retrained)",
        "asvspoof_2019_held_out_check": held_out_check(),
        "independent_datasets": {},
    }
    for name in DATASETS:
        labels = [int(r["label"]) for r in rows if r["dataset"] == name]
        scores = [float(r["bonafide_logit"]) for r in rows if r["dataset"] == name]
        entry = {
            "clips": len(labels),
            "real": sum(labels),
            "spoof": len(labels) - sum(labels),
            "ranking": compute_ranking_and_eer(labels, scores),
            "eer_percent_95_range": eer_range(labels, scores),
            "at_service_thresholds": {
                mode: compute_confusion_metrics(
                    labels, scores, threshold=p["threshold"]
                )
                for mode, p in profiles.items()
            },
        }
        report["independent_datasets"][name] = entry
        at = entry["at_service_thresholds"]["balanced"]
        print(
            f"{name}: {len(labels)} clips, EER {entry['ranking']['eer_percent']:.1f}% "
            f"{entry['eer_percent_95_range']}, AUROC {entry['ranking']['roc_auc']:.3f}; "
            f"balanced threshold: fakes missed {at['far_percent']:.1f}%, "
            f"real wrongly flagged {at['frr_percent']:.1f}%"
        )
    held = report["asvspoof_2019_held_out_check"]
    print(
        "ASVspoof 2019 held-out half: threshold",
        held["threshold_from_tuning_half"],
        "error on the other half",
        held["other_half_at_that_threshold"]["hter_percent"],
    )
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {OUTPUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
