#!/usr/bin/env python3
"""
evaluate_audio_in_the_wild.py — Cross-Generator & Acoustic-Channel Generalization Study
=======================================================================================
Dev Khandelwal (23ESKCA035) — Sprint 3 audio generalization & In-the-Wild stress benchmark.

Mirrors the cross-generator generalization methodology in the repository
(docs/generalization_results.md & results/generalization_evaluation.json) for the
ASVspoof2019 Logical Access audio model (AASIST-L):

  1. Pure-Python domain-classification and generalization-gap helpers usable in CI
     without PyTorch or NumPy (`classify_audio_domain`, `compute_generalization_gap`,
     `evaluate_unseen_attack_families`).
  2. Exhaustive per-generator analysis across all 13 unseen ASVspoof 2019 LA evaluation
     attack algorithms (`A07`–`A19`, N = 71,237 full eval utterances) using real saved
     model scores in `results/asvspoof_baseline_scores.csv`.
  3. Real `AASIST-L.pth` PyTorch acoustic-channel degradation stress evaluation on
     deterministic stratified subsets of `LA_dev` (seen attacks `A01`–`A06`) and
     `LA_eval` (unseen attacks `A07`–`A19`) `.flac` files across real In-the-Wild
     channel distortions:
       - clean_studio_16khz
       - telephony_8khz_narrowband
       - mp3_lossy_compression
       - ogg_vorbis_compression
       - ambient_noise_snr_15db
       - consumer_gain_clipping
  4. Optional external dataset evaluation via `--in_the_wild_dir` (expects Müller et al.
     Release-in-the-Wild `meta.csv` + `.wav` files). If not mounted locally, the report
     transparently marks external samples as not mounted without fabricating numbers.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_ROOT = (
    REPO_ROOT.parent.parent
)  # parent workspace holding LA_archive & checkpoints

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_audio_thresholds import (  # noqa: E402
    compute_confusion_metrics,
    compute_ranking_and_eer,
)

# Catalog from official ASVspoof 2019 LA README.LA.txt Section 3
ASVSPOOF_SYSTEM_CATALOG: dict[str, dict[str, str]] = {
    "A01": {"split": "seen_dev", "type": "TTS", "waveform": "neural waveform model"},
    "A02": {"split": "seen_dev", "type": "TTS", "waveform": "vocoder"},
    "A03": {"split": "seen_dev", "type": "TTS", "waveform": "vocoder"},
    "A04": {"split": "seen_dev", "type": "TTS", "waveform": "waveform concatenation"},
    "A05": {"split": "seen_dev", "type": "VC", "waveform": "vocoder"},
    "A06": {"split": "seen_dev", "type": "VC", "waveform": "spectral filtering"},
    "A07": {"split": "unseen_eval", "type": "TTS", "waveform": "vocoder+GAN"},
    "A08": {"split": "unseen_eval", "type": "TTS", "waveform": "neural waveform"},
    "A09": {"split": "unseen_eval", "type": "TTS", "waveform": "vocoder"},
    "A10": {"split": "unseen_eval", "type": "TTS", "waveform": "neural waveform"},
    "A11": {"split": "unseen_eval", "type": "TTS", "waveform": "griffin lim"},
    "A12": {"split": "unseen_eval", "type": "TTS", "waveform": "neural waveform"},
    "A13": {
        "split": "unseen_eval",
        "type": "TTS_VC",
        "waveform": "waveform concatenation+waveform filtering",
    },
    "A14": {"split": "unseen_eval", "type": "TTS_VC", "waveform": "vocoder"},
    "A15": {"split": "unseen_eval", "type": "TTS_VC", "waveform": "neural waveform"},
    "A16": {
        "split": "unseen_eval",
        "type": "TTS",
        "waveform": "waveform concatenation",
    },
    "A17": {"split": "unseen_eval", "type": "VC", "waveform": "waveform filtering"},
    "A18": {"split": "unseen_eval", "type": "VC", "waveform": "vocoder"},
    "A19": {"split": "unseen_eval", "type": "VC", "waveform": "spectral filtering"},
}

SEEN_ATTACK_IDS = tuple(f"A{i:02d}" for i in range(1, 7))
UNSEEN_ATTACK_IDS = tuple(f"A{i:02d}" for i in range(7, 20))


def classify_audio_domain(system_id: str, channel: str = "clean_studio_16khz") -> str:
    """
    Classify an utterance into 'in_domain' vs 'out_of_domain'.

    ASVspoof2019 training/dev protocols expose A01–A06 under clean 16 kHz FLAC.
    Any unseen spoofing attack (A07–A19) or degraded/wild acoustic channel is treated
    as 'out_of_domain'. Genuine bonafide speech in clean studio 16 kHz is 'in_domain'.
    """
    if channel != "clean_studio_16khz":
        return "out_of_domain"
    normalized = (system_id or "-").strip().upper()
    if normalized in {"-", "BONAFIDE"} or normalized in SEEN_ATTACK_IDS:
        return "in_domain"
    return "out_of_domain"


def compute_generalization_gap(
    in_domain: dict[str, Any],
    out_of_domain: dict[str, Any],
) -> dict[str, Any]:
    """
    Compute domain generalization gap between in-domain and out-of-domain audio metrics.

    Mirrors the severity rubric used across the repository:
      - minimal: max(|accuracy_drop_percent|, far_increase_percent) < 2.0 pp
      - moderate: 2.0 pp <= shift < 5.0 pp
      - significant: shift >= 5.0 pp
    """
    in_acc = float(in_domain["accuracy_percent"])
    out_acc = float(out_of_domain["accuracy_percent"])
    in_far = float(in_domain["far_percent"])
    out_far = float(out_of_domain["far_percent"])
    in_frr = float(in_domain["frr_percent"])
    out_frr = float(out_of_domain["frr_percent"])
    in_hter = float(in_domain["hter_percent"])
    out_hter = float(out_of_domain["hter_percent"])
    in_f1 = float(in_domain["bonafide_f1"])
    out_f1 = float(out_of_domain["bonafide_f1"])

    acc_drop = round(in_acc - out_acc, 4)
    far_inc = round(out_far - in_far, 4)
    frr_inc = round(out_frr - in_frr, 4)
    hter_inc = round(out_hter - in_hter, 4)
    f1_drop = round(in_f1 - out_f1, 6)

    max_degradation_pp = max(acc_drop, far_inc, frr_inc, hter_inc, 0.0)
    if max_degradation_pp < 2.0:
        severity = "minimal"
    elif max_degradation_pp < 5.0:
        severity = "moderate"
    else:
        severity = "significant"

    return {
        "accuracy_drop_percent": acc_drop,
        "far_increase_percent": far_inc,
        "frr_increase_percent": frr_inc,
        "hter_increase_percent": hter_inc,
        "bonafide_f1_drop": f1_drop,
        "max_degradation_pp": round(max_degradation_pp, 4),
        "severity": severity,
    }


def load_asvspoof_protocol(protocol_path: Path) -> dict[str, dict[str, str]]:
    """Parse an ASVspoof2019 LA CM protocol file keyed by utt_id."""
    entries: dict[str, dict[str, str]] = {}
    with protocol_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            speaker_id, utt_id, _dash, system_id, key = parts[:5]
            entries[utt_id] = {
                "speaker_id": speaker_id,
                "utt_id": utt_id,
                "system_id": system_id,
                "key": key,
                "label": 1 if key == "bonafide" else 0,
            }
    return entries


def evaluate_unseen_attack_families(
    scores_csv: Path,
    eval_protocol: Path,
    balanced_threshold: float = 1.7633,
    high_security_threshold: float = 2.4,
) -> dict[str, Any]:
    """
    Evaluate all 13 unseen ASVspoof 2019 LA eval attack generators (A07–A19) against
    the full 7,355 bonafide evaluation set using saved real model logits.
    """
    proto = load_asvspoof_protocol(eval_protocol)

    bonafide_scores: list[float] = []
    by_system: dict[str, list[float]] = {sys_id: [] for sys_id in UNSEEN_ATTACK_IDS}

    with scores_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            utt_id = row["utt_id"].strip()
            meta = proto.get(utt_id)
            if meta is None:
                continue
            score = float(row["bonafide_logit"])
            if meta["label"] == 1:
                bonafide_scores.append(score)
            else:
                sys_id = meta["system_id"]
                if sys_id in by_system:
                    by_system[sys_id].append(score)

    if not bonafide_scores:
        raise ValueError(f"No matching bonafide utterances found in {scores_csv}")

    per_generator: dict[str, Any] = {}
    family_scores: dict[str, list[float]] = {"TTS": [], "VC": [], "TTS_VC": []}

    for sys_id in UNSEEN_ATTACK_IDS:
        spoof_scores = by_system[sys_id]
        if not spoof_scores:
            continue
        catalog = ASVSPOOF_SYSTEM_CATALOG[sys_id]
        family_scores[catalog["type"]].extend(spoof_scores)

        # Balanced operating point (spoof only -> FN = accepted spoof, FAR = spoof miss rate)
        spoof_tp_bal = sum(1 for s in spoof_scores if s <= balanced_threshold)
        spoof_fn_bal = len(spoof_scores) - spoof_tp_bal
        far_bal = 100.0 * spoof_fn_bal / len(spoof_scores)
        det_rate_bal = 100.0 * spoof_tp_bal / len(spoof_scores)

        # High security operating point
        spoof_tp_hs = sum(1 for s in spoof_scores if s <= high_security_threshold)
        far_hs = 100.0 * (len(spoof_scores) - spoof_tp_hs) / len(spoof_scores)

        # Uncalibrated argmax approximation (logit > 0)
        spoof_tp_raw = sum(1 for s in spoof_scores if s <= 0.0)
        far_raw = 100.0 * (len(spoof_scores) - spoof_tp_raw) / len(spoof_scores)

        # Joint eval against bonafide pool
        labels = [1] * len(bonafide_scores) + [0] * len(spoof_scores)
        scores = bonafide_scores + spoof_scores
        pooled_bal = compute_confusion_metrics(
            labels, scores, threshold=balanced_threshold
        )
        ranking = compute_ranking_and_eer(labels, scores)

        per_generator[sys_id] = {
            "system_id": sys_id,
            "attack_type": catalog["type"],
            "waveform_generator": catalog["waveform"],
            "spoof_samples": len(spoof_scores),
            "spoof_detected_balanced": spoof_tp_bal,
            "spoof_missed_balanced": spoof_fn_bal,
            "spoof_detection_rate_balanced_percent": round(det_rate_bal, 4),
            "spoof_far_balanced_percent": round(far_bal, 4),
            "spoof_far_high_security_percent": round(far_hs, 4),
            "spoof_far_uncalibrated_percent": round(far_raw, 4),
            "pooled_accuracy_balanced_percent": pooled_bal["accuracy_percent"],
            "pooled_eer_percent": ranking["eer_percent"],
            "pooled_roc_auc": ranking["roc_auc"],
            "mean_bonafide_logit": round(sum(spoof_scores) / len(spoof_scores), 4),
            "max_bonafide_logit": round(max(spoof_scores), 4),
        }

    per_attack_family: dict[str, Any] = {}
    for family, fam_spoof_scores in family_scores.items():
        if not fam_spoof_scores:
            continue
        labels = [1] * len(bonafide_scores) + [0] * len(fam_spoof_scores)
        scores = bonafide_scores + fam_spoof_scores
        bal_metrics = compute_confusion_metrics(
            labels, scores, threshold=balanced_threshold
        )
        hs_metrics = compute_confusion_metrics(
            labels, scores, threshold=high_security_threshold
        )
        ranking = compute_ranking_and_eer(labels, scores)
        per_attack_family[family] = {
            "spoof_samples": len(fam_spoof_scores),
            "bonafide_pool_samples": len(bonafide_scores),
            "eer_percent": ranking["eer_percent"],
            "roc_auc": ranking["roc_auc"],
            "balanced_far_percent": bal_metrics["far_percent"],
            "balanced_frr_percent": bal_metrics["frr_percent"],
            "high_security_far_percent": hs_metrics["far_percent"],
            "high_security_frr_percent": hs_metrics["frr_percent"],
        }

    # Find hardest and easiest unseen attack generators at balanced threshold
    ranked = sorted(
        per_generator.values(),
        key=lambda item: item["spoof_far_balanced_percent"],
        reverse=True,
    )

    return {
        "total_unseen_samples": len(bonafide_scores)
        + sum(len(v) for v in by_system.values()),
        "bonafide_samples": len(bonafide_scores),
        "unseen_spoof_samples": sum(len(v) for v in by_system.values()),
        "per_generator": per_generator,
        "per_attack_family": per_attack_family,
        "hardest_unseen_system": ranked[0]["system_id"] if ranked else None,
        "easiest_unseen_system": ranked[-1]["system_id"] if ranked else None,
    }


def _find_checkpoint_and_data_paths(
    weights_arg: str | None,
    config_arg: str | None,
    la_root_arg: str | None,
) -> tuple[Path | None, Path | None, Path | None]:
    """Resolve AASIST-L checkpoint, config, and ASVspoof2019 LA dataset root."""
    candidates = [REPO_ROOT, REPO_ROOT.parent, SHARED_ROOT]
    weights = Path(weights_arg) if weights_arg else None
    config = Path(config_arg) if config_arg else None
    la_root = Path(la_root_arg) if la_root_arg else None

    for base in candidates:
        if weights is None:
            p = base / "checkpoints" / "pretrained" / "aasist-l" / "AASIST-L.pth"
            if p.is_file():
                weights = p
        if config is None:
            p = base / "aasist_official" / "config" / "AASIST-L.conf"
            if p.is_file():
                config = p
        if la_root is None:
            p = base / "LA_archive" / "LA"
            if (p / "ASVspoof2019_LA_cm_protocols").is_dir():
                la_root = p

    return weights, config, la_root


def _load_audio_service_modules() -> tuple[Any, Any, Any, Any]:
    """Load real AudioPreprocessor, AASISTDetector, and ThresholdCalibrator."""
    audio_svc = REPO_ROOT / "services" / "audio-service"
    if str(audio_svc) not in sys.path:
        sys.path.insert(0, str(audio_svc))

    from app.services.audio_detector import AASISTDetector
    from app.services.audio_preprocessor import AudioPreprocessor
    from app.services.threshold_calibrator import ThresholdCalibrator, ThresholdMode

    return AudioPreprocessor, AASISTDetector, ThresholdCalibrator, ThresholdMode


def _encode_wav_bytes(waveform_1d: Any, sr: int) -> bytes:
    """Encode 1D numpy float32 array to PCM WAV bytes."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, waveform_1d, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _apply_acoustic_channel(
    raw_flac_bytes: bytes,
    condition: str,
    rng_seed: int,
) -> tuple[bytes, str]:
    """
    Transform clean studio 16 kHz audio bytes into real degraded acoustic channels.

    Returns (encoded_audio_bytes, description).
    """
    import numpy as np
    import soundfile as sf

    if condition == "clean_studio_16khz":
        return raw_flac_bytes, "Unmodified 16 kHz lossless studio FLAC"

    samples, sr = sf.read(io.BytesIO(raw_flac_bytes), dtype="float32", always_2d=False)
    if getattr(samples, "ndim", 1) > 1:
        samples = samples.mean(axis=1)

    if condition == "telephony_8khz_narrowband":
        import torch
        import torchaudio

        tensor = torch.from_numpy(samples.copy()).unsqueeze(0)
        down = torchaudio.functional.resample(tensor, orig_freq=int(sr), new_freq=8000)
        wav_8k = np.clip(down.squeeze(0).numpy(), -1.0, 1.0)
        return (
            _encode_wav_bytes(wav_8k, 8000),
            "8 kHz narrowband telephony downsample -> resample",
        )

    if condition == "mp3_lossy_compression":
        buf = io.BytesIO()
        sf.write(buf, np.clip(samples, -1.0, 1.0), int(sr), format="MP3")
        return (
            buf.getvalue(),
            "Lossy MPEG-1 Audio Layer III (MP3) compression round-trip",
        )

    if condition == "ogg_vorbis_compression":
        buf = io.BytesIO()
        sf.write(
            buf, np.clip(samples, -1.0, 1.0), int(sr), format="OGG", subtype="VORBIS"
        )
        return (
            buf.getvalue(),
            "Lossy OGG Vorbis consumer streaming compression round-trip",
        )

    if condition == "ambient_noise_snr_15db":
        rng = np.random.default_rng(rng_seed)
        rms_sig = float(np.sqrt(np.mean(samples**2)) + 1e-8)
        rms_noise = rms_sig / (10.0 ** (15.0 / 20.0))
        noise = rng.normal(0.0, rms_noise, size=samples.shape).astype(np.float32)
        noisy = np.clip(samples + noise, -1.0, 1.0)
        return _encode_wav_bytes(noisy, int(sr)), "Additive ambient noise (SNR = 15 dB)"

    if condition == "consumer_gain_clipping":
        scaled = np.clip(samples * 0.35, -0.35, 0.35)
        return (
            _encode_wav_bytes(scaled, int(sr)),
            "Consumer microphone low-gain / soft clipping (0.35x peak cap)",
        )

    raise ValueError(f"Unsupported channel condition: {condition}")


def _sample_stratified_utterances(
    protocol_path: Path,
    audio_dir: Path,
    system_ids: tuple[str, ...],
    per_system_count: int,
    bonafide_count: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select deterministic balanced bonafide + per-attack-system utterances."""
    rng = random.Random(seed)
    proto = load_asvspoof_protocol(protocol_path)

    bonafide_pool = [m for m in proto.values() if m["label"] == 1]
    rng.shuffle(bonafide_pool)

    selected: list[dict[str, Any]] = []
    for meta in bonafide_pool:
        flac_path = audio_dir / f"{meta['utt_id']}.flac"
        if flac_path.is_file():
            selected.append({**meta, "path": flac_path})
        if len(selected) >= bonafide_count:
            break

    for sys_id in system_ids:
        pool = [
            m for m in proto.values() if m["label"] == 0 and m["system_id"] == sys_id
        ]
        rng.shuffle(pool)
        count = 0
        for meta in pool:
            flac_path = audio_dir / f"{meta['utt_id']}.flac"
            if flac_path.is_file():
                selected.append({**meta, "path": flac_path})
                count += 1
            if count >= per_system_count:
                break

    return selected


def run_acoustic_channel_stress_eval(
    weights_path: Path,
    config_path: Path,
    la_root: Path,
    seed: int = 42,
    dev_per_attack: int = 10,
    eval_per_attack: int = 5,
) -> dict[str, Any]:
    """
    Execute real AASIST-L PyTorch inference across seen LA_dev and unseen LA_eval
    samples subjected to real consumer acoustic degradations.
    """
    os.environ["AASIST_WEIGHTS_PATH"] = str(weights_path)
    os.environ["AASIST_CONFIG_PATH"] = str(config_path)

    AudioPreprocessor, AASISTDetector, ThresholdCalibrator, ThresholdMode = (
        _load_audio_service_modules()
    )
    detector = AASISTDetector()
    detector.load()
    if not detector.is_ready():
        raise RuntimeError(f"Failed to load AASIST-L checkpoint from {weights_path}")

    dev_proto = (
        la_root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt"
    )
    dev_flac = la_root / "ASVspoof2019_LA_dev" / "flac"
    eval_proto = (
        la_root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt"
    )
    eval_flac = la_root / "ASVspoof2019_LA_eval" / "flac"

    dev_samples = _sample_stratified_utterances(
        dev_proto,
        dev_flac,
        SEEN_ATTACK_IDS,
        per_system_count=dev_per_attack,
        bonafide_count=dev_per_attack * len(SEEN_ATTACK_IDS),
        seed=seed,
    )
    eval_samples = _sample_stratified_utterances(
        eval_proto,
        eval_flac,
        UNSEEN_ATTACK_IDS,
        per_system_count=eval_per_attack,
        bonafide_count=eval_per_attack * len(UNSEEN_ATTACK_IDS),
        seed=seed + 1,
    )

    bal_thresh = ThresholdCalibrator(ThresholdMode.BALANCED).active_threshold
    hs_thresh = ThresholdCalibrator(ThresholdMode.HIGH_SECURITY).active_threshold
    for_thresh = ThresholdCalibrator(ThresholdMode.FORENSIC).active_threshold

    # Pre-read clean FLAC bytes so each acoustic channel evaluates identical utterances
    dev_bytes = [(s, s["path"].read_bytes()) for s in dev_samples]
    eval_bytes = [(s, s["path"].read_bytes()) for s in eval_samples]

    def _infer_cohort(
        cohort: list[tuple[dict[str, Any], bytes]],
        condition: str,
    ) -> dict[str, Any]:
        labels: list[int] = []
        scores: list[float] = []
        latencies_ms: list[float] = []
        desc = ""
        for idx, (meta, raw_bytes) in enumerate(cohort):
            tx_bytes, desc = _encode_or_reuse_channel(
                raw_bytes, condition, seed * 1000 + idx
            )
            waveform = AudioPreprocessor.process_bytes(tx_bytes)
            res = detector.predict_sync(waveform, threshold_mode="balanced")
            labels.append(int(meta["label"]))
            scores.append(float(res["raw_score"]))
            latencies_ms.append(float(res["processing_time_ms"]))

        bal = compute_confusion_metrics(labels, scores, threshold=bal_thresh)
        hs = compute_confusion_metrics(labels, scores, threshold=hs_thresh)
        forensic = compute_confusion_metrics(labels, scores, threshold=for_thresh)
        ranking = compute_ranking_and_eer(labels, scores)

        return {
            "description": desc,
            "total_samples": len(labels),
            "bonafide_samples": sum(1 for y in labels if y == 1),
            "spoof_samples": sum(1 for y in labels if y == 0),
            "mean_inference_ms": round(
                sum(latencies_ms) / max(len(latencies_ms), 1), 2
            ),
            "ranking_metrics": ranking,
            "balanced": bal,
            "high_security": hs,
            "forensic": forensic,
            "_raw_labels": labels,
            "_raw_scores": scores,
        }

    # Helper wrapper to keep type clear
    def _encode_or_reuse_channel(
        raw_b: bytes, cond: str, cseed: int
    ) -> tuple[bytes, str]:
        return _apply_acoustic_channel(raw_b, cond, cseed)

    dev_clean = _infer_cohort(dev_bytes, "clean_studio_16khz")

    channel_conditions = [
        "clean_studio_16khz",
        "telephony_8khz_narrowband",
        "mp3_lossy_compression",
        "ogg_vorbis_compression",
        "ambient_noise_snr_15db",
        "consumer_gain_clipping",
    ]

    per_channel_condition: dict[str, Any] = {}
    degraded_labels: list[int] = []
    degraded_scores: list[float] = []

    for cond in channel_conditions:
        cond_res = _infer_cohort(eval_bytes, cond)
        raw_y = cond_res.pop("_raw_labels")
        raw_s = cond_res.pop("_raw_scores")
        if cond != "clean_studio_16khz":
            degraded_labels.extend(raw_y)
            degraded_scores.extend(raw_s)
        per_channel_condition[cond] = cond_res

    dev_clean.pop("_raw_labels", None)
    dev_clean.pop("_raw_scores", None)

    degraded_pooled_bal = compute_confusion_metrics(
        degraded_labels, degraded_scores, threshold=bal_thresh
    )
    degraded_pooled_hs = compute_confusion_metrics(
        degraded_labels, degraded_scores, threshold=hs_thresh
    )
    degraded_pooled_for = compute_confusion_metrics(
        degraded_labels, degraded_scores, threshold=for_thresh
    )
    degraded_ranking = compute_ranking_and_eer(degraded_labels, degraded_scores)

    clean_eval_bal = per_channel_condition["clean_studio_16khz"]["balanced"]

    return {
        "seen_dev_clean": dev_clean,
        "unseen_eval_by_channel": per_channel_condition,
        "in_domain_clean_eval": {
            "cohort": "ASVspoof2019 LA Eval clean studio 16 kHz (A07–A19 + bonafide)",
            **clean_eval_bal,
        },
        "out_of_domain_degraded_eval": {
            "cohort": "Pooled In-the-Wild Channel Stress (8 kHz, MP3, OGG, SNR 15 dB, Gain/Clip)",
            **degraded_pooled_bal,
            "ranking_metrics": degraded_ranking,
            "high_security_profile": degraded_pooled_hs,
            "forensic_profile": degraded_pooled_for,
        },
        "channel_generalization_gap": compute_generalization_gap(
            clean_eval_bal, degraded_pooled_bal
        ),
        "seen_vs_unseen_gap": compute_generalization_gap(
            dev_clean["balanced"], clean_eval_bal
        ),
    }


def evaluate_external_in_the_wild(
    external_dir: Path | None,
    weights_path: Path | None,
    config_path: Path | None,
    limit: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Optionally evaluate Müller et al. Release-in-the-Wild dataset if mounted locally.
    Expects `meta.csv` with columns (`file`, `speaker`, `label` where label is bona-fide/spoof).
    """
    if external_dir is None or not (external_dir / "meta.csv").is_file():
        return {
            "available": False,
            "status": "not_mounted",
            "expected_format": "Release-in-the-Wild directory containing meta.csv + audio files",
            "cli_flag": "--in_the_wild_dir <path>",
        }
    if weights_path is None or config_path is None:
        return {
            "available": False,
            "status": "checkpoint_missing",
        }

    os.environ["AASIST_WEIGHTS_PATH"] = str(weights_path)
    os.environ["AASIST_CONFIG_PATH"] = str(config_path)
    AudioPreprocessor, AASISTDetector, ThresholdCalibrator, ThresholdMode = (
        _load_audio_service_modules()
    )
    detector = AASISTDetector()
    detector.load()

    rows: list[dict[str, str]] = []
    with (external_dir / "meta.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)

    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:limit]

    labels: list[int] = []
    scores: list[float] = []
    for row in rows:
        fpath = external_dir / row["file"]
        if not fpath.is_file():
            continue
        waveform = AudioPreprocessor.process_bytes(fpath.read_bytes())
        res = detector.predict_sync(waveform, threshold_mode="balanced")
        lbl_str = row["label"].strip().lower()
        labels.append(1 if lbl_str in {"bona-fide", "bonafide", "1"} else 0)
        scores.append(float(res["raw_score"]))

    bal_t = ThresholdCalibrator(ThresholdMode.BALANCED).active_threshold
    hs_t = ThresholdCalibrator(ThresholdMode.HIGH_SECURITY).active_threshold
    return {
        "available": True,
        "status": "evaluated",
        "directory": str(external_dir),
        "samples_evaluated": len(labels),
        "ranking_metrics": compute_ranking_and_eer(labels, scores),
        "balanced": compute_confusion_metrics(labels, scores, threshold=bal_t),
        "high_security": compute_confusion_metrics(labels, scores, threshold=hs_t),
    }


def generate_generalization_figure(report: dict[str, Any], out_path: Path) -> bool:
    """Export 2-panel audio generalization PNG figure into docs/figures/."""
    if importlib.util.find_spec("matplotlib") is None:
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_gen = report["per_generator"]
    channels = report["acoustic_stress"]["unseen_eval_by_channel"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=180)

    # Panel 1: Per-Generator Unseen Attack Spoof FAR (%) on N=63,882 eval spoofs
    sys_ids = list(per_gen.keys())
    far_bal = [per_gen[k]["spoof_far_balanced_percent"] for k in sys_ids]
    far_hs = [per_gen[k]["spoof_far_high_security_percent"] for k in sys_ids]
    x1 = list(range(len(sys_ids)))
    w = 0.38

    ax1.bar(
        [i - w / 2 for i in x1],
        far_bal,
        width=w,
        color="#2563eb",
        label="Balanced (t=1.7633)",
    )
    ax1.bar(
        [i + w / 2 for i in x1],
        far_hs,
        width=w,
        color="#dc2626",
        label="High Security (t=2.4000)",
    )
    ax1.axhline(
        1.0, color="#64748b", linestyle=":", linewidth=1.1, label="1.0% EER Target"
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(sys_ids, fontsize=8.5, rotation=20)
    ax1.set_ylabel("Spoof Miss Rate / FAR (%)", fontsize=10)
    ax1.set_title("Unseen Attack Spoof FAR across A07–A19 (N = 63,882)", fontsize=11)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Panel 2: Real AASIST-L Acoustic Channel Stress (Clean vs Degraded Channels)
    cond_order = [
        ("clean_studio_16khz", "Clean\n16 kHz"),
        ("mp3_lossy_compression", "MP3\nLossy"),
        ("ogg_vorbis_compression", "OGG\nVorbis"),
        ("telephony_8khz_narrowband", "8 kHz\nPhone"),
        ("ambient_noise_snr_15db", "SNR 15 dB\nNoise"),
        ("consumer_gain_clipping", "Gain /\nClipping"),
    ]
    cond_labels = [lbl for k, lbl in cond_order if k in channels]
    acc_bal = [
        channels[k]["balanced"]["accuracy_percent"]
        for k, _ in cond_order
        if k in channels
    ]
    far_cond = [
        channels[k]["balanced"]["far_percent"] for k, _ in cond_order if k in channels
    ]
    frr_cond = [
        channels[k]["balanced"]["frr_percent"] for k, _ in cond_order if k in channels
    ]

    x2 = list(range(len(cond_labels)))
    ax2_twin = ax2.twinx()
    bars = ax2.bar(
        x2, acc_bal, width=0.5, color="#0d9488", alpha=0.82, label="Accuracy (%)"
    )
    ax2_twin.plot(
        x2, far_cond, "o-", color="#dc2626", linewidth=2, label="Spoof FAR (%)"
    )
    ax2_twin.plot(
        x2, frr_cond, "s--", color="#d97706", linewidth=2, label="Human FRR (%)"
    )

    for bar, val in zip(bars, acc_bal):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.6,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cond_labels, fontsize=8.5)
    ax2.set_ylabel("Balanced Accuracy (%)", fontsize=10, color="#0f766e")
    ax2.set_ylim(0, 110)
    ax2_twin.set_ylabel("Error Rate FAR / FRR (%)", fontsize=10, color="#991b1b")
    ax2_twin.set_ylim(
        0, max(max(far_cond, default=5.0), max(frr_cond, default=5.0), 10.0) * 1.25
    )
    ax2.set_title(
        "Acoustic Channel Domain Shift (Real AASIST-L Inference)", fontsize=11
    )
    ax2.grid(axis="y", alpha=0.25)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8.0, loc="lower left")

    fig.suptitle(
        "Audio Deepfake Generalization Study — Unseen Generators (A07–A19) & Acoustic Channels",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate AASIST-L cross-generator and acoustic-channel generalization."
    )
    parser.add_argument(
        "--scores_csv",
        default=str(REPO_ROOT / "results" / "asvspoof_baseline_scores.csv"),
    )
    parser.add_argument(
        "--output_json",
        default=str(REPO_ROOT / "results" / "audio_in_the_wild_metrics.json"),
    )
    parser.add_argument(
        "--figure_out",
        default=str(REPO_ROOT / "docs" / "figures" / "audio_generalization_gap.png"),
    )
    parser.add_argument("--weights", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--la_root", default=None)
    parser.add_argument("--in_the_wild_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_figure", action="store_true")
    args = parser.parse_args()

    weights, config, la_root = _find_checkpoint_and_data_paths(
        args.weights, args.config, args.la_root
    )
    if la_root is None:
        raise FileNotFoundError("Could not locate LA_archive/LA directory.")

    eval_protocol = (
        la_root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt"
    )
    unseen_summary = evaluate_unseen_attack_families(
        scores_csv=Path(args.scores_csv),
        eval_protocol=eval_protocol,
        balanced_threshold=1.7633,
        high_security_threshold=2.4,
    )

    if weights is None or config is None:
        raise FileNotFoundError(
            "Could not locate AASIST-L.pth / AASIST-L.conf locally."
        )

    acoustic_stress = run_acoustic_channel_stress_eval(
        weights_path=weights,
        config_path=config,
        la_root=la_root,
        seed=args.seed,
    )
    external_eval = evaluate_external_in_the_wild(
        external_dir=Path(args.in_the_wild_dir) if args.in_the_wild_dir else None,
        weights_path=weights,
        config_path=config,
        seed=args.seed,
    )

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation": "audio_cross_generator_and_acoustic_channel_generalization",
        "checkpoint": str(weights.name),
        "threshold_mode": "balanced",
        "calibrated_threshold": 1.7633,
        "high_security_threshold": 2.4,
        "forensic_threshold": 0.8,
        "seed": args.seed,
        "full_eval_unseen_summary": {
            "total_unseen_samples": unseen_summary["total_unseen_samples"],
            "bonafide_samples": unseen_summary["bonafide_samples"],
            "unseen_spoof_samples": unseen_summary["unseen_spoof_samples"],
            "hardest_unseen_system": unseen_summary["hardest_unseen_system"],
            "easiest_unseen_system": unseen_summary["easiest_unseen_system"],
        },
        "per_generator": unseen_summary["per_generator"],
        "per_attack_family": unseen_summary["per_attack_family"],
        "acoustic_stress": acoustic_stress,
        "in_domain": acoustic_stress["in_domain_clean_eval"],
        "out_of_domain": acoustic_stress["out_of_domain_degraded_eval"],
        "generalization_gap": acoustic_stress["channel_generalization_gap"],
        "seen_vs_unseen_gap": acoustic_stress["seen_vs_unseen_gap"],
        "external_in_the_wild": external_eval,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")

    if not args.skip_figure:
        wrote_fig = generate_generalization_figure(report, Path(args.figure_out))
        if wrote_fig:
            print(f"Wrote {args.figure_out}")
        else:
            print("Skipped figure generation (matplotlib not installed).")


if __name__ == "__main__":
    main()
