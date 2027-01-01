"""
test_finetune.py — Unit tests for text fine-tuning CLI arguments and epoch timing.
"""

import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

TEXT_SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(TEXT_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(TEXT_SERVICE_DIR))

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from training.finetune import EpochTimerCallback, parse_args


def test_parse_args_save_total_limit_default():
    args = parse_args([])
    assert args.save_total_limit == 1


def test_parse_args_save_total_limit_override():
    args = parse_args(["--epochs", "3", "--save-total-limit", "3"])
    assert args.epochs == 3
    assert args.save_total_limit == 3


def test_epoch_timer_callback_records_and_logs_epoch_times(caplog):
    callback = EpochTimerCallback()
    dummy_args = SimpleNamespace()
    dummy_control = SimpleNamespace()

    with caplog.at_level(logging.INFO, logger="training.finetune"):
        callback.on_epoch_begin(dummy_args, SimpleNamespace(epoch=0.0), dummy_control)
        callback.on_epoch_end(dummy_args, SimpleNamespace(epoch=1.0), dummy_control)
        callback.on_epoch_begin(dummy_args, SimpleNamespace(epoch=1.0), dummy_control)
        callback.on_epoch_end(dummy_args, SimpleNamespace(epoch=2.0), dummy_control)

    assert len(callback.epoch_times) == 2
    assert [entry["epoch"] for entry in callback.epoch_times] == [1, 2]
    assert all(entry["duration_seconds"] >= 0.0 for entry in callback.epoch_times)
    assert "Epoch 1 completed in" in caplog.text
    assert "Epoch 2 completed in" in caplog.text
