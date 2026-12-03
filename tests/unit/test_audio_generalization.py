"""
Unit & artifact-invariant tests for the Audio Generalization & In-the-Wild Study.

Dev Khandelwal (23ESKCA035) — Mirrors tests/test_generalization_unseen.py for the
audio modality. Pure Python so it runs directly inside CI without PyTorch/NumPy.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_audio_in_the_wild import (  # noqa: E402
    ASVSPOOF_SYSTEM_CATALOG,
    SEEN_ATTACK_IDS,
    UNSEEN_ATTACK_IDS,
    classify_audio_domain,
    compute_generalization_gap,
    evaluate_unseen_attack_families,
)


def test_classify_audio_domain_seen_vs_unseen_and_channels():
    for sid in SEEN_ATTACK_IDS:
        assert classify_audio_domain(sid, "clean_studio_16khz") == "in_domain"
    assert classify_audio_domain("-", "clean_studio_16khz") == "in_domain"

    for sid in UNSEEN_ATTACK_IDS:
        assert classify_audio_domain(sid, "clean_studio_16khz") == "out_of_domain"

    # Consumer channel shifts always place audio out-of-domain even for seen attacks or bonafide
    assert classify_audio_domain("A01", "mp3_lossy_compression") == "out_of_domain"
    assert classify_audio_domain("-", "telephony_8khz_narrowband") == "out_of_domain"
    assert classify_audio_domain("-", "ambient_noise_snr_15db") == "out_of_domain"


def test_compute_generalization_gap_severity_buckets():
    in_dom = {
        "accuracy_percent": 99.0,
        "far_percent": 1.0,
        "frr_percent": 1.0,
        "hter_percent": 1.0,
        "bonafide_f1": 0.95,
    }

    minimal = compute_generalization_gap(
        in_dom,
        {
            "accuracy_percent": 98.2,
            "far_percent": 1.8,
            "frr_percent": 1.5,
            "hter_percent": 1.65,
            "bonafide_f1": 0.94,
        },
    )
    assert minimal["severity"] == "minimal"
    assert abs(minimal["accuracy_drop_percent"] - 0.8) < 1e-6

    moderate = compute_generalization_gap(
        in_dom,
        {
            "accuracy_percent": 96.5,
            "far_percent": 3.2,
            "frr_percent": 2.0,
            "hter_percent": 2.6,
            "bonafide_f1": 0.91,
        },
    )
    assert moderate["severity"] == "moderate"

    significant = compute_generalization_gap(
        in_dom,
        {
            "accuracy_percent": 85.0,
            "far_percent": 12.5,
            "frr_percent": 10.0,
            "hter_percent": 11.25,
            "bonafide_f1": 0.82,
        },
    )
    assert significant["severity"] == "significant"
    assert abs(significant["far_increase_percent"] - 11.5) < 1e-6


def test_asvspoof_system_catalog_completeness():
    assert len(SEEN_ATTACK_IDS) == 6
    assert len(UNSEEN_ATTACK_IDS) == 13
    for sid in SEEN_ATTACK_IDS + UNSEEN_ATTACK_IDS:
        assert sid in ASVSPOOF_SYSTEM_CATALOG
        assert ASVSPOOF_SYSTEM_CATALOG[sid]["type"] in {"TTS", "VC", "TTS_VC"}


def test_evaluate_unseen_attack_families_synthetic(tmp_path: Path):
    proto = tmp_path / "eval.trl.txt"
    csv_path = tmp_path / "scores.csv"

    proto.write_text(
        "\n".join(
            [
                "LA_0001 UTT_B1 - - bonafide",
                "LA_0001 UTT_B2 - - bonafide",
                "LA_0002 UTT_A07 - A07 spoof",
                "LA_0003 UTT_A17_1 - A17 spoof",
                "LA_0003 UTT_A17_2 - A17 spoof",
                "LA_0004 UTT_A13 - A13 spoof",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    csv_path.write_text(
        "\n".join(
            [
                "utt_id,label,spoof_logit,bonafide_logit",
                "UTT_B1,1,-5.0,5.0",
                "UTT_B2,1,-3.0,3.0",
                "UTT_A07,0,6.0,-6.0",
                "UTT_A17_1,0,4.0,-4.0",
                "UTT_A17_2,0,-3.0,2.1",  # accepted as bonafide at 1.7633, caught as spoof at 2.4
                "UTT_A13,0,5.0,-5.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out = evaluate_unseen_attack_families(
        scores_csv=csv_path,
        eval_protocol=proto,
        balanced_threshold=1.7633,
        high_security_threshold=2.4,
    )
    assert out["total_unseen_samples"] == 6
    assert out["bonafide_samples"] == 2
    assert out["unseen_spoof_samples"] == 4
    assert out["per_generator"]["A17"]["spoof_samples"] == 2
    assert abs(out["per_generator"]["A17"]["spoof_far_balanced_percent"] - 50.0) < 1e-6
    assert (
        abs(out["per_generator"]["A17"]["spoof_far_high_security_percent"] - 0.0) < 1e-6
    )
    assert out["hardest_unseen_system"] == "A17"
    assert set(out["per_attack_family"].keys()) == {"TTS", "VC", "TTS_VC"}


def test_committed_audio_in_the_wild_metrics_invariants():
    metrics_path = REPO_ROOT / "results" / "audio_in_the_wild_metrics.json"
    fig_path = REPO_ROOT / "docs" / "figures" / "audio_generalization_gap.png"

    assert metrics_path.is_file(), f"Missing generalization metrics: {metrics_path}"
    assert (
        fig_path.is_file() and fig_path.stat().st_size > 10_000
    ), f"Missing figure: {fig_path}"

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    summary = data["full_eval_unseen_summary"]
    assert summary["total_unseen_samples"] == 71237
    assert summary["bonafide_samples"] == 7355
    assert summary["unseen_spoof_samples"] == 63882

    per_gen = data["per_generator"]
    assert set(per_gen.keys()) == set(UNSEEN_ATTACK_IDS)
    assert sum(v["spoof_samples"] for v in per_gen.values()) == 63882

    families = data["per_attack_family"]
    assert set(families.keys()) == {"TTS", "VC", "TTS_VC"}
    assert sum(v["spoof_samples"] for v in families.values()) == 63882

    channels = data["acoustic_stress"]["unseen_eval_by_channel"]
    expected_channels = {
        "clean_studio_16khz",
        "telephony_8khz_narrowband",
        "mp3_lossy_compression",
        "ogg_vorbis_compression",
        "ambient_noise_snr_15db",
        "consumer_gain_clipping",
    }
    assert expected_channels.issubset(set(channels.keys()))
    for cond_name, cond_data in channels.items():
        cm = cond_data["balanced"]["confusion_matrix"]
        total_cm = cm["spoof_tp"] + cm["spoof_fp"] + cm["spoof_tn"] + cm["spoof_fn"]
        assert total_cm == cond_data["total_samples"], cond_name
        assert 0.0 <= cond_data["balanced"]["accuracy_percent"] <= 100.0

    gap = data["generalization_gap"]
    assert gap["severity"] in {"minimal", "moderate", "significant"}
    assert isinstance(data["external_in_the_wild"]["available"], bool)
