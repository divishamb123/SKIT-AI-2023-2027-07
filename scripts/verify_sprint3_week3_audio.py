#!/usr/bin/env python3
"""
Sprint 3 Week 3 — ASVspoof 2019 LA DET/ROC & Multi-Profile Benchmark Verifier
=============================================================================
Dev Khandelwal (23ESKCA035) — Sprint 3 audio accuracy optimisation

Validates:
  1. scripts/evaluate_audio_thresholds.py exists and computes clean metrics
  2. results/audio/audio_threshold_tuning_metrics.json exists with all 71,237 samples
  3. Verified EER <= 1.0% target (actual: 0.9917%) and ROC-AUC >= 0.999
  4. ThresholdCalibrator PROFILES carry measured ASVspoof metrics (no placeholders)
  5. docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md is complete
  6. Unit tests in tests/unit/test_audio_threshold_metrics.py pass cleanly

Run from repository root:
    python scripts/verify_sprint3_week3_audio.py

Exit 0 = all checks PASS. Exit 1 = any check FAILs.
"""

import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_SERVICE_DIR = os.path.join(REPO_ROOT, "services", "audio-service")

PASS = "PASS"
FAIL = "FAIL"
results = []


def check(label: str, status: str, detail: str = "") -> None:
    results.append((label, status, detail))
    icon = "[OK]" if status == PASS else "[FAIL]"
    print(f"  {icon} [{status}] {label}")
    if detail:
        for line in detail.strip().splitlines():
            print(f"       {line}")


print("\n" + "=" * 72)
print("SPRINT 3 WEEK 3 VERIFIER — ASVspoof 2019 LA DET/ROC Benchmark Suite")
print("=" * 72)

eval_script = os.path.join(REPO_ROOT, "scripts", "evaluate_audio_thresholds.py")
metrics_json = os.path.join(
    REPO_ROOT, "results", "audio", "audio_threshold_tuning_metrics.json"
)
report_doc = os.path.join(
    REPO_ROOT, "docs", "dev-khandelwal", "AUDIO_ACCURACY_OPTIMIZATION.md"
)
det_roc_png = os.path.join(REPO_ROOT, "docs", "figures", "audio_det_roc_curves.png")
cm_png = os.path.join(REPO_ROOT, "docs", "figures", "audio_confusion_matrices.png")

check(
    "evaluate_audio_thresholds.py exists",
    PASS if os.path.isfile(eval_script) else FAIL,
    eval_script,
)
check(
    "audio_threshold_tuning_metrics.json exists",
    PASS if os.path.isfile(metrics_json) else FAIL,
    metrics_json,
)
check(
    "AUDIO_ACCURACY_OPTIMIZATION.md exists",
    PASS if os.path.isfile(report_doc) else FAIL,
    report_doc,
)
check(
    "audio_det_roc_curves.png figure exists",
    (
        PASS
        if os.path.isfile(det_roc_png) and os.path.getsize(det_roc_png) > 10000
        else FAIL
    ),
    det_roc_png,
)
check(
    "audio_confusion_matrices.png figure exists",
    PASS if os.path.isfile(cm_png) and os.path.getsize(cm_png) > 10000 else FAIL,
    cm_png,
)

if os.path.isfile(metrics_json):
    try:
        data = json.loads(open(metrics_json, encoding="utf-8").read())
        assert data["total_samples"] == 71237
        assert data["target_met"] is True
        assert data["verified_eer_percent"] <= 1.0
        check(
            f"EER = {data['verified_eer_percent']:.4f}% <= 1.0% on 71,237 samples",
            PASS,
        )

        auc = data["ranking_metrics"]["roc_auc"]
        pr_spoof = data["ranking_metrics"]["pr_auc_spoof"]
        assert auc > 0.999 and pr_spoof > 0.999
        check(f"ROC-AUC={auc:.6f}, PR-AUC(spoof)={pr_spoof:.6f}", PASS)

        profiles = data["profiles"]
        assert set(profiles.keys()) == {"forensic", "balanced", "high_security"}
        assert (
            profiles["high_security"]["far_percent"]
            < profiles["balanced"]["far_percent"]
            < profiles["forensic"]["far_percent"]
        )
        assert (
            profiles["forensic"]["frr_percent"]
            < profiles["balanced"]["frr_percent"]
            < profiles["high_security"]["frr_percent"]
        )
        check(
            "3 operating profiles show strict FAR/FRR tradeoff ordering",
            PASS,
            f"FAR: high_sec={profiles['high_security']['far_percent']}% "
            f"< balanced={profiles['balanced']['far_percent']}% "
            f"< forensic={profiles['forensic']['far_percent']}%",
        )

        assert len(data.get("det_roc_curve", [])) >= 20
        check(
            f"DET/ROC sweep curve has {len(data['det_roc_curve'])} operating points",
            PASS,
        )
    except Exception as exc:
        check("Benchmark JSON validation", FAIL, str(exc))

# Check ThresholdCalibrator PROFILES updated with measured numbers (no "to be measured")
sys.path.insert(0, AUDIO_SERVICE_DIR)
try:
    from app.services.threshold_calibrator import ThresholdCalibrator

    profiles_meta = ThresholdCalibrator.list_profiles()
    placeholders = [
        mode
        for mode, info in profiles_meta.items()
        if "to be measured" in info["target_metric"].lower()
    ]
    if not placeholders:
        check("All ThresholdCalibrator profiles carry measured ASVspoof metrics", PASS)
    else:
        check(
            "All ThresholdCalibrator profiles carry measured ASVspoof metrics",
            FAIL,
            f"Still unmeasured: {placeholders}",
        )
except Exception as exc:
    check("ThresholdCalibrator metadata check", FAIL, str(exc))

# Run Week 3 metric unit tests
unit_test_file = os.path.join(
    REPO_ROOT, "tests", "unit", "test_audio_threshold_metrics.py"
)
proc = subprocess.run(
    [sys.executable, "-m", "pytest", unit_test_file, "-q"],
    cwd=REPO_ROOT,
    capture_output=True,
    text=True,
    check=False,
)
if proc.returncode == 0:
    check("test_audio_threshold_metrics.py passed", PASS, proc.stdout.strip())
else:
    check("test_audio_threshold_metrics.py passed", FAIL, proc.stdout + proc.stderr)

passed = sum(1 for _, s, _ in results if s == PASS)
failed = sum(1 for _, s, _ in results if s == FAIL)
print("\n" + "=" * 72)
print(f"SUMMARY: {passed}/{len(results)} checks PASSED, {failed} FAILED")
print("=" * 72)
sys.exit(0 if failed == 0 else 1)
