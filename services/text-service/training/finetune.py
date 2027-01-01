"""
finetune.py — Sprint 3 Part 1 & Part 2: Fine-Tuning Pipeline for Text Model (DeBERTa-v3)

A reproducible, device-agnostic CLI pipeline to fine-tune `microsoft/deberta-v3-base`
(or compatible transformers sequence classifiers) for binary AI-vs-Human text detection.

Key Invariants:
- Loads partitioned splits from datasets/splits/text_manifest.csv (or specified path).
- --test-file scores one more CSV file after training.
- Explicit label mappings: id2label={0: 'human', 1: 'ai'}, label2id={'human': 0, 'ai': 1}.
- Evaluation metrics: accuracy and macro F1 computed via compute_metrics.
- Device agnostic: supports CUDA, MPS, and CPU. Forces fp16=False when CUDA is absent.
- Best model selection: loads best checkpoint at end based on macro F1.
- Output serialization: saves fine-tuned model weights, tokenizer, and metrics.json.
- Quick smoke testing: supports --max-samples for CPU verification without full training.
"""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ID2LABEL = {0: "human", 1: "ai"}
LABEL2ID = {"human": 0, "ai": 1}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune DeBERTa-v3 for AI vs. Human text detection."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="microsoft/deberta-v3-base",
        help="Pretrained Hugging Face model identifier or local checkpoint path.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="services/text-service/outputs/deberta-v3-base-finetuned",
        help="Directory to save fine-tuned model, tokenizer, and metrics.json.",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default="datasets/splits/text_manifest.csv",
        help="Path to the unified text manifest CSV file.",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default=None,
        help="Optional explicit path to training CSV file (overrides --manifest-path split='train').",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default=None,
        help="Optional explicit path to validation CSV file (overrides --manifest-path split='val').",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default=None,
        help="Optional explicit path to test CSV file for final evaluation.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Per-device batch size for training and evaluation.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Initial learning rate for AdamW optimizer.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum token sequence length.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay for regularization.",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.0,
        help="Share of training steps used to raise the learning rate from zero.",
    )
    parser.add_argument(
        "--crop-prob",
        type=float,
        default=0.0,
        help="Share of training texts shortened to their first 30-150 words, so the "
        "model also sees short texts. Both classes are shortened alike.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional upper bound on dataset samples for quick smoke testing.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze transformer backbone (train classifier head only, ideal for fast CPU smoke tests).",
    )
    parser.add_argument(
        "--freeze-layers",
        type=int,
        default=0,
        help="Freeze the word embeddings and this many lower layers, which lowers "
        "memory use enough to train on a 16 GB computer.",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=1,
        help="Maximum number of checkpoints to keep during training.",
    )
    return parser.parse_args(argv)


class EpochTimerCallback(TrainerCallback):
    """Logs and records wall-clock duration for each training epoch."""

    def __init__(self) -> None:
        self._epoch_start: Optional[float] = None
        self.epoch_times: List[Dict[str, Any]] = []

    def on_epoch_begin(self, args, state, control, **kwargs) -> None:
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, args, state, control, **kwargs) -> None:
        if self._epoch_start is None:
            return
        elapsed = time.perf_counter() - self._epoch_start
        self._epoch_start = None
        epoch_num = (
            int(round(state.epoch))
            if state.epoch is not None
            else len(self.epoch_times) + 1
        )
        self.epoch_times.append(
            {"epoch": epoch_num, "duration_seconds": round(elapsed, 2)}
        )
        logger.info(
            "Epoch %d completed in %.2fs (%.2f min)",
            epoch_num,
            elapsed,
            elapsed / 60.0,
        )


def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
    """Computes accuracy and macro F1 score for evaluation predictions."""
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    if isinstance(logits, tuple):
        logits = logits[0]

    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
    }


def resolve_manifest_path(manifest_arg: str) -> Path:
    """Resolves manifest path relative to script, CWD, or repo root."""
    candidate = Path(manifest_arg)
    if candidate.is_file():
        return candidate.resolve()

    # Try resolving relative to repository root
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    root_candidate = repo_root / manifest_arg
    if root_candidate.is_file():
        return root_candidate.resolve()

    raise FileNotFoundError(
        f"Could not locate text manifest at '{manifest_arg}' or '{root_candidate}'."
    )


def load_and_preprocess_splits(
    manifest_path: Optional[Path] = None,
    train_file: Optional[Path] = None,
    val_file: Optional[Path] = None,
    max_samples: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Loads manifest CSV or discrete train/val files, validates schema, and optionally caps sample count."""
    if train_file and val_file:
        logger.info(
            "Loading training split from: %s, validation split from: %s",
            train_file,
            val_file,
        )
        train_df = pd.read_csv(train_file)
        val_df = pd.read_csv(val_file)
    elif manifest_path:
        logger.info("Loading text manifest from: %s", manifest_path)
        df = pd.read_csv(manifest_path)
        required_cols = {"split", "label", "text"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"Manifest missing required columns: {missing}. Available: {list(df.columns)}"
            )

        df = df.dropna(subset=["text", "label"]).copy()
        df["label"] = df["label"].astype(int)

        train_df = df[df["split"] == "train"].copy()
        val_df = df[df["split"] == "val"].copy()
    else:
        raise ValueError(
            "Either manifest_path or both train_file and val_file must be specified."
        )

    # Clean missing values
    train_df = train_df.dropna(subset=["text", "label"]).copy()
    val_df = val_df.dropna(subset=["text", "label"]).copy()
    train_df["label"] = train_df["label"].astype(int)
    val_df["label"] = val_df["label"].astype(int)

    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Dataset must contain non-empty 'train' and 'val' splits. "
            f"Found {len(train_df)} train rows and {len(val_df)} val rows."
        )

    if max_samples is not None and max_samples > 0:
        train_count = min(len(train_df), max_samples)
        val_count = min(len(val_df), max(16, max_samples // 2))
        logger.info(
            "Quick smoke testing enabled (--max-samples %d): capping train to %d, val to %d",
            max_samples,
            train_count,
            val_count,
        )
        train_df = train_df.iloc[:train_count].copy()
        val_df = val_df.iloc[:val_count].copy()

    logger.info("Split counts: train=%d, val=%d", len(train_df), len(val_df))
    return train_df, val_df


def crop_texts(df: pd.DataFrame, probability: float, seed: int) -> pd.DataFrame:
    """Shorten a random share of texts to their first 30-150 words."""
    rng = np.random.default_rng(seed)

    def crop(text: str) -> str:
        words = [m.end() for m in re.finditer(r"\S+", text)]
        keep = int(rng.integers(30, 151))
        return text[: words[keep - 1]] if len(words) > keep else text

    chosen = rng.random(len(df)) < probability
    return df.assign(
        text=[crop(t) if c else t for t, c in zip(df["text"], chosen, strict=True)]
    )


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_file = resolve_manifest_path(args.train_file) if args.train_file else None
    val_file = resolve_manifest_path(args.val_file) if args.val_file else None
    manifest_file = (
        resolve_manifest_path(args.manifest_path)
        if not (train_file and val_file)
        else None
    )

    train_df, val_df = load_and_preprocess_splits(
        manifest_path=manifest_file,
        train_file=train_file,
        val_file=val_file,
        max_samples=args.max_samples,
    )

    if args.crop_prob > 0:
        train_df = crop_texts(train_df, args.crop_prob, args.seed)

    # Device detection and precision policy
    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    device = "cuda" if has_cuda else ("mps" if has_mps else "cpu")
    use_fp16 = has_cuda  # Force fp16=False on CPU / MPS

    logger.info("Device selected: %s (fp16=%s)", device, use_fp16)
    logger.info("Initializing tokenizer: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)

    logger.info("Tokenizing datasets (max_length=%d)...", args.max_length)

    def tokenize_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )

    train_ds = Dataset.from_pandas(train_df[["text", "label"]])
    val_ds = Dataset.from_pandas(val_df[["text", "label"]])

    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    logger.info(
        "Loading model: %s with id2label=%s, label2id=%s",
        args.model_name,
        ID2LABEL,
        LABEL2ID,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # For CPU smoke tests or when explicitly requested, freeze the transformer backbone
    if args.freeze_backbone or (args.max_samples is not None and not has_cuda):
        logger.info("Freezing transformer backbone for fast CPU smoke testing...")
        base_encoder = getattr(model, "deberta", None) or getattr(
            model, "base_model", None
        )
        if base_encoder is not None:
            for param in base_encoder.parameters():
                param.requires_grad = False

    if args.freeze_layers > 0:
        encoder = model.base_model
        frozen = [encoder.embeddings, *encoder.encoder.layer[: args.freeze_layers]]
        for module in frozen:
            for param in module.parameters():
                param.requires_grad = False

    training_kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "save_total_limit": args.save_total_limit,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "fp16": use_fp16,
        "dataloader_pin_memory": False if not has_cuda else True,
        "logging_steps": 10 if args.max_samples is None else 1,
        "seed": args.seed,
        "report_to": "none",
    }

    try:
        training_args = TrainingArguments(eval_strategy="epoch", **training_kwargs)
    except TypeError:
        training_args = TrainingArguments(
            evaluation_strategy="epoch", **training_kwargs
        )

    epoch_timer = EpochTimerCallback()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[epoch_timer],
    )

    logger.info("Starting training loop (epochs=%d)...", args.epochs)
    train_result = trainer.train()

    epoch_eval_metrics = [
        {
            "epoch": int(round(entry["epoch"])),
            "eval_loss": float(entry["eval_loss"]),
            "eval_accuracy": float(entry["eval_accuracy"]),
            "eval_macro_f1": float(entry["eval_macro_f1"]),
        }
        for entry in trainer.state.log_history
        if "eval_macro_f1" in entry and "epoch" in entry
    ]

    logger.info("Running final evaluation on validation set...")
    eval_metrics = trainer.evaluate()

    # Optional test file
    holdout_metrics: Dict[str, Any] = {}
    target_holdout_arg = args.test_file
    if target_holdout_arg:
        holdout_path = resolve_manifest_path(target_holdout_arg)
        logger.info("Scoring the test file: %s", holdout_path)
        holdout_df = pd.read_csv(holdout_path).dropna(subset=["text", "label"])
        holdout_df["label"] = holdout_df["label"].astype(int)
        if args.max_samples is not None and args.max_samples > 0:
            holdout_df = holdout_df.iloc[: min(len(holdout_df), args.max_samples)]

        holdout_ds = Dataset.from_pandas(holdout_df[["text", "label"]])
        holdout_ds = holdout_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
        raw_holdout = trainer.evaluate(
            eval_dataset=holdout_ds, metric_key_prefix="holdout"
        )
        holdout_metrics = {
            "holdout_loss": float(raw_holdout.get("holdout_loss", 0.0)),
            "holdout_accuracy": float(raw_holdout.get("holdout_accuracy", 0.0)),
            "holdout_macro_f1": float(raw_holdout.get("holdout_macro_f1", 0.0)),
        }

    logger.info("Saving best model and tokenizer to: %s", output_dir)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    training_loss = (
        float(train_result.training_loss)
        if train_result.training_loss is not None
        else float(train_result.metrics.get("train_loss", 0.0))
    )

    metrics_payload = {
        "train_loss": training_loss,
        "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
        "eval_accuracy": float(eval_metrics.get("eval_accuracy", 0.0)),
        "eval_macro_f1": float(eval_metrics.get("eval_macro_f1", 0.0)),
        **holdout_metrics,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "crop_prob": args.crop_prob,
        "freeze_layers": args.freeze_layers,
        "save_total_limit": args.save_total_limit,
        "seed": args.seed,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "max_samples": args.max_samples,
        "max_length": args.max_length,
        "device": device,
        "epoch_times": epoch_timer.epoch_times,
        "epoch_eval_metrics": epoch_eval_metrics,
    }

    metrics_file = output_dir / "metrics.json"
    logger.info("Writing metrics to: %s", metrics_file)
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    logger.info("Fine-tuning pipeline execution finished successfully.")
    print("\n--- Training & Evaluation Summary ---")
    print(f"Training Loss:     {training_loss:.4f}")
    print(f"Eval Loss:         {metrics_payload['eval_loss']:.4f}")
    print(f"Eval Accuracy:     {metrics_payload['eval_accuracy']:.4f}")
    print(f"Eval Macro F1:     {metrics_payload['eval_macro_f1']:.4f}")
    for entry in epoch_timer.epoch_times:
        seconds = entry["duration_seconds"]
        print(
            f"Epoch {entry['epoch']} Time:      "
            f"{seconds:.2f}s ({seconds / 60.0:.2f} min)"
        )
    if holdout_metrics:
        print(f"Holdout Loss:      {holdout_metrics['holdout_loss']:.4f}")
        print(f"Holdout Accuracy:  {holdout_metrics['holdout_accuracy']:.4f}")
        print(f"Holdout Macro F1:  {holdout_metrics['holdout_macro_f1']:.4f}")
    print(f"Saved To:          {output_dir}")
    print(f"Metrics File:      {metrics_file}\n")


if __name__ == "__main__":
    main()
