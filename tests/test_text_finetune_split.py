"""
test_text_finetune_split.py — Checks on the fine-tuning split and the threshold choice

Member: Aryansh Agarwal (23ESKCA021)
"""

from collections import defaultdict
import csv
from pathlib import Path
import random

import numpy as np

from scripts import build_text_finetune_dataset as build
from scripts.evaluate_text_finetuned import best_threshold, measure

with open(Path(build.SPLIT), encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))
BY_SPLIT = defaultdict(list)
for row in ROWS:
    BY_SPLIT[row["split"]].append(row)


def test_no_source_document_is_shared_with_training():
    train = {r["source_id"] for r in BY_SPLIT["train"]}
    val = {r["source_id"] for r in BY_SPLIT["val"]}
    for split, rows in BY_SPLIT.items():
        sources = {r["source_id"] for r in rows}
        assert split == "train" or not sources & train
        assert split == "val" or not sources & val
    assert len({r["id"] for r in ROWS}) == len(ROWS)


def test_held_out_groups_are_never_used_for_training_or_tuning():
    for split in ("train", "val"):
        assert build.HELD_OUT_GENERATOR not in {r["generator"] for r in BY_SPLIT[split]}
        assert build.HELD_OUT_DOMAIN not in {r["domain"] for r in BY_SPLIT[split]}
    assert {r["generator"] for r in BY_SPLIT["unseen_generator"]} == {"chatgpt"}
    assert {r["domain"] for r in BY_SPLIT["unseen_domain"]} == {"reviews"}


def test_classes_are_balanced_in_every_topic():
    for split in ("train", "val", "test", "unseen_domain"):
        counts = defaultdict(lambda: [0, 0])
        for r in BY_SPLIT[split]:
            counts[r["domain"]][int(r["label"])] += 1
        assert all(human == ai > 0 for human, ai in counts.values()), (split, counts)


def test_assign_drops_duplicates_and_short_texts():
    def row(i, source, model, text):
        return {
            "id": f"{i:03}",
            "source_id": source,
            "model": model,
            "domain": "news",
            "generation": text,
        }

    long = " ".join(f"word{i}" for i in range(30))
    source = next(s for s in map(str, range(99)) if build.split_of(s) == "train")
    rows = [
        row(1, source, "human", long),
        row(2, source, "gpt2", long.upper() + "!"),  # same words as the first text
        row(3, source, "gpt2", "Too short."),
        row(4, source, "gpt2", long + " and more"),
    ]
    kept = build.assign(rows, random.Random(0))
    assert sorted(r["id"] for r in kept) == ["001", "004"]
    assert {r["split"] for r in kept} == {"train"}


def test_threshold_and_error_rates():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.8, 0.9, 0.95])
    assert best_threshold(labels, scores) == np.mean([0.4, 0.8])
    rows = [{"label": y, "ai_score": s} for y, s in zip(labels, scores)]
    result = measure(rows, threshold=0.85)
    assert result["ai_missed"] == round(1 / 3, 4)
    assert result["human_flagged"] == 0
    assert result["auroc"] == 1
