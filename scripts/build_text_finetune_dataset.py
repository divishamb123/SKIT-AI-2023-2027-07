"""
build_text_finetune_dataset.py — Multi-topic text data for fine-tuning (RAID)

Sprint 3 (Accuracy Optimisation) — text module, Member: Aryansh Agarwal (23ESKCA021)

The Sprint 1 manifest has two faults, both described in docs/text_dataset_audit.md: it
covers paper abstracts only, and about 30% of its test texts nearly repeat a training
text. This script builds a new set from the same benchmark:

* all eight RAID topics, unmodified texts only (attack = none);
* human and AI texts written for the same source document always share a split, so no
  source appears in both training and test;
* ChatGPT (generator) and reviews (topic) are kept out of training and validation.

RAID's train.csv is 12 GB and ordered by topic, attack and generator. The script finds
the blocks of unmodified texts of each topic and reads small byte ranges from them.

    python scripts/build_text_finetune_dataset.py

Outputs:
  datasets/raid/text_finetune.csv            texts (not in git)
  datasets/splits/text_finetune_split.csv    ids, split and labels without texts (in git)
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
from pathlib import Path
import random
import re
import threading
import time
from typing import Dict, List

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXTS = PROJECT_ROOT / "datasets" / "raid" / "text_finetune.csv"
SPLIT = PROJECT_ROOT / "datasets" / "splits" / "text_finetune_split.csv"
URL = "https://huggingface.co/datasets/liamdugan/raid/resolve/main/train.csv"
COLUMNS = (
    "id,adv_source_id,source_id,model,decoding,repetition_penalty,attack,domain,"
    "title,prompt,generation"
).split(",")
DOMAINS = [
    "abstracts",
    "books",
    "news",
    "poetry",
    "recipes",
    "reddit",
    "reviews",
    "wiki",
]
HELD_OUT_GENERATOR = "chatgpt"
HELD_OUT_DOMAIN = "reviews"
FIELDS = ["split", "label", "generator", "domain", "source_id", "id"]
SEED = 42
MIN_WORDS = 20
GRID = 60  # probes per topic
HUMAN_MB = 14  # human texts sit at the start of a topic

UUID = rb"[0-9a-f]{8}-[0-9a-f-]{27},"
ROW_START = re.compile(rb"\n(?=" + UUID * 3 + rb")")


_local = threading.local()


def fetch(start: int, size: int) -> List[Dict[str, str]]:
    """Whole CSV rows inside one byte range. The first and last part rows are dropped."""
    if not hasattr(_local, "session"):  # one open connection per thread
        _local.session = requests.Session()
    for attempt in range(5):
        try:
            r = _local.session.get(
                URL,
                headers={"Range": f"bytes={start}-{start + size - 1}"},
                timeout=60,
            )
            if r.status_code == 206:
                break
        except requests.RequestException:
            pass
        time.sleep(2**attempt)
    else:
        raise SystemExit(f"Could not read RAID at byte {start}")
    cuts = [m.end() for m in ROW_START.finditer(r.content)]
    if len(cuts) < 2:
        return []
    text = r.content[cuts[0] : cuts[-1]].decode("utf-8")
    return [
        dict(zip(COLUMNS, row))
        for row in csv.reader(io.StringIO(text))
        if len(row) == len(COLUMNS)
    ]


def topic_start(total: int, index: int) -> int:
    """Byte within 200 KB before the first row of a topic."""
    if index == 0 or index == len(DOMAINS):
        return 0 if index == 0 else total
    low, high = 0, total
    while high - low > 200_000:
        middle = (low + high) // 2
        rows = fetch(middle, 100_000) or fetch(middle, 1_000_000)
        if not rows or DOMAINS.index(rows[0]["domain"]) >= index:
            high = middle
        else:
            low = middle
    return low


def read_blocks(total: int, ai_slices: int, rng: random.Random):
    """All human rows and evenly spread AI rows of each topic, unmodified texts only."""
    with ThreadPoolExecutor(16) as pool:
        starts = list(
            pool.map(lambda i: topic_start(total, i), range(len(DOMAINS) + 1))
        )
        # A topic holds its unmodified texts in more than one block, so look for them on
        # a grid and then read only the grid cells next to a hit.
        probes = [
            int(a + (b - a) * i / GRID)
            for a, b in zip(starts, starts[1:])
            for i in range(GRID)
        ]
        found = list(pool.map(lambda o: fetch(o, 40_000), probes))
        jobs = []
        for d, (start, end) in enumerate(zip(starts, starts[1:])):
            jobs += [(start + i * 1_000_000, 1_020_000) for i in range(HUMAN_MB)]
            hit = [
                any(r["attack"] == "none" for r in rows)
                for rows in found[d * GRID : (d + 1) * GRID]
            ]
            cells = [i for i in range(GRID) if hit[i] or (i + 1 < GRID and hit[i + 1])]
            step = (end - start) / GRID
            for k in range(ai_slices):
                cell = cells[k % len(cells)]
                jobs.append((int(start + (cell + rng.random()) * step), 60_000))
        rows: Dict[str, Dict[str, str]] = {}
        for part in pool.map(lambda job: fetch(*job), jobs):
            for r in part:
                if r["attack"] == "none":
                    rows[r["id"]] = r
    print("human texts read:", sum(r["model"] == "human" for r in rows.values()))
    print("AI texts read:", sum(r["model"] != "human" for r in rows.values()))
    return list(rows.values())


def split_of(source_id: str) -> str:
    """80/10/10 by source document, independent of row order."""
    bucket = int(hashlib.sha256(source_id.encode()).hexdigest(), 16) % 10
    return {8: "val", 9: "test"}.get(bucket, "train")


def normalise(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def assign(rows: List[Dict[str, str]], rng: random.Random) -> List[Dict[str, str]]:
    """Labels, splits, held-out groups, duplicates removed, classes balanced per topic."""
    seen, groups = set(), defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        text = r["generation"].strip()
        key = normalise(text)
        if len(text.split()) < MIN_WORDS or key in seen:
            continue
        seen.add(key)
        ai = r["model"] != "human"
        split = split_of(r["source_id"])
        if r["domain"] == HELD_OUT_DOMAIN:
            split = "unseen_domain"
        elif r["model"] == HELD_OUT_GENERATOR:
            if split != "test":
                continue
            split = "unseen_generator"
        groups[(split, r["domain"], ai)].append(
            {
                "split": split,
                "label": int(ai),
                "generator": r["model"],
                "domain": r["domain"],
                "source_id": r["source_id"],
                "id": r["id"],
                "text": text,
            }
        )

    out = []
    for split, domain in sorted({(s, d) for s, d, _ in groups}):
        ai = groups[(split, domain, True)]
        human = groups[(split, domain, False)]
        if split == "unseen_generator":  # compared with the human texts of "test"
            out += ai
            continue
        by_generator = defaultdict(list)
        for r in ai:
            by_generator[r["generator"]].append(r)
        for items in by_generator.values():
            rng.shuffle(items)
        # Take one text per generator in turn, so every generator counts the same.
        order = []
        while any(by_generator.values()):
            order += [items.pop() for items in by_generator.values() if items]
        rng.shuffle(human)
        n = min(len(human), len(order))
        out += human[:n] + order[:n]
    rng.shuffle(out)
    return out


def write(path: Path, rows: List[Dict[str, str]], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--ai-slices", type=int, default=260, help="Reads per topic")
    args = ap.parse_args()
    csv.field_size_limit(10**9)
    rng = random.Random(SEED)
    head = requests.get(URL, headers={"Range": "bytes=0-9"}, timeout=60)
    total = int(head.headers["Content-Range"].split("/")[1])
    print(f"RAID train.csv: {total / 1e9:.1f} GB")
    rows = assign(read_blocks(total, args.ai_slices, rng), rng)
    write(TEXTS, rows, FIELDS + ["text"])
    write(SPLIT, rows, FIELDS)
    for key in ("split", "domain", "generator"):
        print(key, dict(sorted(Counter(r[key] for r in rows).items())))
    print("split/label", dict(Counter((r["split"], r["label"]) for r in rows)))


if __name__ == "__main__":
    main()
