#!/usr/bin/env python3
"""
verify_sprint3_final_audio.py — Master Sprint 3 Sign-Off Verifier
==================================================================
Dev Khandelwal (23ESKCA035) — Complete Form-2 Sprint 3 Audio Audit

Audits all 4 Form-2 Sprint 3 Deliverables plus CI/Docker deployment parity:
  1. Tuned audio decision threshold (ThresholdCalibrator + Gateway/Worker integration)
  2. Measured EER on ASVspoof 2019 LA against <= 1.0% target + DET/ROC & confusion plots
  3. Cross-generator (A07–A19) & In-the-Wild acoustic-channel generalisation study
  4. Hardened retry, timeout & DLX worker, Docker packaging, E2E pipeline & CI wiring

Run from repository root:
    python scripts/verify_sprint3_final_audio.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PASS = "PASS"
FAIL = "FAIL"
results: list[tuple[str, str, str]] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    status = PASS if ok else FAIL
    results.append((label, status, detail))
    tag = "[OK]" if ok else "[FAIL]"
    print(f"  {tag} [{status}] {label}")
    if detail:
        for line in detail.strip().splitlines():
            print(f"       {line}")


def _run_subprocess(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    tail = "\n".join(out.splitlines()[-6:]) if out else ""
    return proc.returncode, tail


print("\n" + "=" * 74)
print("SPRINT 3 FINAL SIGN-OFF VERIFIER — Dev Khandelwal (23ESKCA035)")
print("=" * 74)

# ---------------------------------------------------------------------------
# Stage 1: Tuned Decision Thresholds & Full-Stack Integration
# ---------------------------------------------------------------------------
print("\n[Stage 1/4] Form-2 Deliverable 1 — Tuned Audio Decision Threshold")
audio_svc = REPO_ROOT / "services" / "audio-service"
if str(audio_svc) not in sys.path:
    sys.path.insert(0, str(audio_svc))

from app.services.threshold_calibrator import ThresholdCalibrator  # noqa: E402

profiles = ThresholdCalibrator.list_profiles()
check(
    "ThresholdCalibrator exposes balanced(1.7633), high_security(2.4), forensic(0.8)",
    set(profiles.keys()) == {"balanced", "high_security", "forensic"}
    and abs(profiles["balanced"]["threshold"] - 1.7633) < 1e-4
    and abs(profiles["high_security"]["threshold"] - 2.4) < 1e-4
    and abs(profiles["forensic"]["threshold"] - 0.8) < 1e-4,
)

detect_src = (
    REPO_ROOT / "services" / "api-gateway" / "app" / "api" / "detect.py"
).read_text(encoding="utf-8")
check(
    "API Gateway supports threshold_mode, /audio/thresholds & M4A voice recordings",
    all(
        tok in detect_src
        for tok in (
            "/audio/thresholds",
            "threshold_mode",
            "audio/mp4",
            "audio/x-m4a",
            'ext == ".m4a"',
        )
    ),
)

# ---------------------------------------------------------------------------
# Stage 2: ASVspoof 2019 LA EER <= 1.0% & Visualizations
# ---------------------------------------------------------------------------
print("\n[Stage 2/4] Form-2 Deliverable 2 — ASVspoof 2019 LA EER <= 1.0% & Plots")
tuning_path = REPO_ROOT / "results" / "audio_threshold_tuning_metrics.json"
tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
check(
    "Verified EER = 0.9917% <= 1.0% across N=71,237 with ROC-AUC >= 0.999",
    tuning["total_samples"] == 71237
    and tuning["target_met"] is True
    and tuning["verified_eer_percent"] <= 1.0
    and tuning["ranking_metrics"]["roc_auc"] >= 0.999,
    f"EER={tuning['verified_eer_percent']}%, ROC-AUC={tuning['ranking_metrics']['roc_auc']}",
)

det_png = REPO_ROOT / "docs" / "figures" / "audio_det_roc_curves.png"
cm_png = REPO_ROOT / "docs" / "figures" / "audio_confusion_matrices.png"
opt_doc = (
    REPO_ROOT / "docs" / "dev-khandelwal" / "AUDIO_ACCURACY_OPTIMIZATION.md"
).read_text(encoding="utf-8")
check(
    "DET/ROC & Confusion Matrix figures exported and embedded",
    det_png.is_file()
    and det_png.stat().st_size > 10_000
    and cm_png.is_file()
    and cm_png.stat().st_size > 10_000
    and "audio_det_roc_curves.png" in opt_doc
    and "audio_confusion_matrices.png" in opt_doc,
)

# ---------------------------------------------------------------------------
# Stage 3: In-the-Wild & Unseen Generator Generalisation
# ---------------------------------------------------------------------------
print(
    "\n[Stage 3/4] Form-2 Deliverable 3 — In-the-Wild & Cross-Generator Generalisation"
)
gen_json_path = REPO_ROOT / "results" / "audio_in_the_wild_metrics.json"
gen_fig_path = REPO_ROOT / "docs" / "figures" / "audio_generalization_gap.png"
gen_doc_path = REPO_ROOT / "docs" / "dev-khandelwal" / "AUDIO_GENERALIZATION_STUDY.md"
gen_data = json.loads(gen_json_path.read_text(encoding="utf-8"))

check(
    "Unseen generators A07–A19 (71,237 eval samples) & 6 real acoustic channels measured",
    len(gen_data["per_generator"]) == 13
    and gen_data["full_eval_unseen_summary"]["total_unseen_samples"] == 71237
    and len(gen_data["acoustic_stress"]["unseen_eval_by_channel"]) >= 6
    and gen_fig_path.is_file()
    and gen_doc_path.is_file(),
    f"Hardest unseen={gen_data['full_eval_unseen_summary']['hardest_unseen_system']}, "
    f"channel gap={gen_data['generalization_gap']['accuracy_drop_percent']} pp ({gen_data['generalization_gap']['severity']})",
)

# ---------------------------------------------------------------------------
# Stage 4: Retry / Timeout / DLX, Docker Parity, E2E & Automated Suites
# ---------------------------------------------------------------------------
print("\n[Stage 4/4] Form-2 Deliverable 4 — Resilience, Packaging, E2E & CI Tests")
req_txt = (audio_svc / "requirements.txt").read_text(encoding="utf-8")
preproc_src = (audio_svc / "app" / "services" / "audio_preprocessor.py").read_text(
    encoding="utf-8"
)
qc_src = (audio_svc / "app" / "services" / "queue_consumer.py").read_text(
    encoding="utf-8"
)
ci_src = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

check(
    "audio-service requirements.txt & Dockerfile match imports (incl. boto3, multipart & ffmpeg)",
    all(
        pkg in req_txt
        for pkg in (
            "boto3",
            "python-multipart",
            "aio_pika",
            "librosa",
            "torch",
            "torchaudio",
        )
    )
    and "detection_result" not in qc_src
    and "shared.db.models.report" in qc_src
    and "ffmpeg" in (audio_svc / "Dockerfile").read_text(encoding="utf-8"),
)
jobs_src = (
    REPO_ROOT / "services" / "api-gateway" / "app" / "api" / "jobs.py"
).read_text(encoding="utf-8")
audio_ui = REPO_ROOT / "frontend" / "src" / "app" / "audio-detection" / "page.tsx"
check(
    "Gateway /audio/direct, /jobs/{id} result/artifact & /audio-detection UI wired honestly",
    "/audio/direct" in detect_src
    and "/{job_id}/artifact" in jobs_src
    and audio_ui.is_file()
    and "detectAudioDirect(" in audio_ui.read_text(encoding="utf-8"),
)
check(
    "Worker & preprocessor harden DLX NACK, timeout, and empty/container audio fallbacks",
    all(
        tok in qc_src
        for tok in ("DLX_EXCHANGE_NAME", "_dead_letter", "nack(requeue=False)")
    )
    and "NamedTemporaryFile" in preproc_src
    and "Invalid audio sample rate" in preproc_src
    and "zero samples" in preproc_src,
)
check(
    ".github/workflows/ci.yml enforces audio unit suite, E2E verifier & Sprint verifiers",
    all(
        tok in ci_src
        for tok in (
            "test_api_gateway_audio.py",
            "test_audio_threshold_metrics.py",
            "test_audio_worker_retry.py",
            "test_audio_generalization.py",
            "verify_audio_pipeline.py",
            "verify_sprint3_week3_audio.py",
        )
    ),
)

rc_pytest, out_pytest = _run_subprocess(
    [
        sys.executable,
        "-m",
        "pytest",
        "tests/unit/test_sprint3_audio_final_audit.py",
        "tests/unit/test_api_gateway_audio.py",
        "tests/unit/test_threshold_calibration.py",
        "tests/unit/test_audio_threshold_metrics.py",
        "tests/unit/test_audio_generalization.py",
        "tests/unit/test_audio_worker_retry.py",
        "tests/unit/test_audio_pipeline_e2e.py",
        "-q",
    ]
)
check(
    "All Sprint 3 Audio unit + E2E + audit test suites pass", rc_pytest == 0, out_pytest
)

rc_e2e, out_e2e = _run_subprocess(
    [sys.executable, "tests/e2e/verify_audio_pipeline.py", "--in-process"]
)
check(
    "In-process 2s WAV Gateway -> RabbitMQ -> Worker E2E passes", rc_e2e == 0, out_e2e
)

passed = sum(1 for _, s, _ in results if s == PASS)
failed = sum(1 for _, s, _ in results if s == FAIL)
print("\n" + "=" * 74)
print(f"FINAL AUDIT SUMMARY: {passed}/{len(results)} checks PASSED, {failed} FAILED")
print("=" * 74)
sys.exit(0 if failed == 0 else 1)
