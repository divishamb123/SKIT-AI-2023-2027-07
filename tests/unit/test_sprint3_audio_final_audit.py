"""
Comprehensive Sprint 3 Final Sign-Off Audit Tests for Audio Forensics & Infrastructure.

Dev Khandelwal (23ESKCA035) — Audits all 4 Form-2 Sprint 3 Deliverables plus Docker/CI parity.
Pure Python so it executes directly inside GitHub Actions CI without heavy ML packages.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_SVC_DIR = REPO_ROOT / "services" / "audio-service"
API_GW_DIR = REPO_ROOT / "services" / "api-gateway"

if str(AUDIO_SVC_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIO_SVC_DIR))

from app.services.threshold_calibrator import (
    ThresholdCalibrator,
    ThresholdMode,
)  # noqa: E402


def test_sprint3_form2_deliverable1_threshold_tuning_and_profiles():
    """Verify 3 calibrated audio threshold profiles and temperature calibration."""
    profiles = ThresholdCalibrator.list_profiles()
    assert set(profiles.keys()) == {"balanced", "high_security", "forensic"}
    assert abs(profiles["balanced"]["threshold"] - 1.7633) < 1e-4
    assert abs(profiles["high_security"]["threshold"] - 2.4) < 1e-4
    assert abs(profiles["forensic"]["threshold"] - 0.8) < 1e-4

    cal = ThresholdCalibrator(ThresholdMode.BALANCED)
    boundary = cal.calibrate(cal.active_threshold)
    assert abs(boundary.calibrated_probability - 0.5) < 1e-6


def test_sprint3_form2_deliverable2_asvspoof_eer_under_one_percent():
    """Verify ASVspoof 2019 LA benchmark meets EER <= 1.0% with visualizations."""
    metrics_path = REPO_ROOT / "results" / "audio_threshold_tuning_metrics.json"
    det_fig = REPO_ROOT / "docs" / "figures" / "audio_det_roc_curves.png"
    cm_fig = REPO_ROOT / "docs" / "figures" / "audio_confusion_matrices.png"
    opt_doc = REPO_ROOT / "docs" / "dev-khandelwal" / "AUDIO_ACCURACY_OPTIMIZATION.md"

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["total_samples"] == 71237
    assert data["verified_eer_percent"] <= 1.0
    assert data["target_met"] is True
    assert data["ranking_metrics"]["roc_auc"] >= 0.999
    assert det_fig.is_file() and det_fig.stat().st_size > 10_000
    assert cm_fig.is_file() and cm_fig.stat().st_size > 10_000
    assert opt_doc.is_file()


def test_sprint3_form2_deliverable3_in_the_wild_generalisation_artifacts():
    """Verify unseen A07–A19 + 6 real acoustic-channel generalisation study artifacts."""
    gen_json = REPO_ROOT / "results" / "audio_in_the_wild_metrics.json"
    gen_fig = REPO_ROOT / "docs" / "figures" / "audio_generalization_gap.png"
    gen_doc = REPO_ROOT / "docs" / "dev-khandelwal" / "AUDIO_GENERALIZATION_STUDY.md"
    gen_script = REPO_ROOT / "scripts" / "evaluate_audio_in_the_wild.py"

    assert gen_script.is_file()
    assert gen_fig.is_file() and gen_fig.stat().st_size > 10_000
    assert gen_doc.is_file()

    payload = json.loads(gen_json.read_text(encoding="utf-8"))
    assert payload["full_eval_unseen_summary"]["total_unseen_samples"] == 71237
    assert len(payload["per_generator"]) == 13
    assert len(payload["acoustic_stress"]["unseen_eval_by_channel"]) >= 6


def test_sprint3_form2_deliverable4_retry_timeout_dlx_and_preprocessor_guards():
    """Verify hardened worker DLX routing, timeouts, and M4A/malformed audio guards."""
    qc_src = (AUDIO_SVC_DIR / "app" / "services" / "queue_consumer.py").read_text(
        encoding="utf-8"
    )
    pp_src = (AUDIO_SVC_DIR / "app" / "services" / "audio_preprocessor.py").read_text(
        encoding="utf-8"
    )
    for token in (
        "MAX_RETRIES",
        "INFERENCE_TIMEOUT_S",
        "DOWNLOAD_TIMEOUT_S",
        "DLX_EXCHANGE_NAME",
        "DLX_QUEUE_NAME",
        "asyncio.wait_for",
        "nack(requeue=False)",
        "NonRetryableAudioError",
    ):
        assert (
            token in qc_src
        ), f"Missing resilience token {token!r} in queue_consumer.py"

    for token in ("zero samples", "received 0 bytes", "NamedTemporaryFile", "ffmpeg"):
        assert token in pp_src, f"Missing preprocessor guard {token!r}"


def test_sprint3_docker_requirements_compose_and_ci_parity():
    """Verify container dependencies, Dockerfile tools, Compose env vars, and CI enforcement."""
    audio_reqs = (AUDIO_SVC_DIR / "requirements.txt").read_text(encoding="utf-8")
    for dep in (
        "boto3",
        "python-multipart",
        "aio_pika",
        "librosa",
        "torch",
        "torchaudio",
        "soundfile",
        "matplotlib",
    ):
        assert dep in audio_reqs, f"audio-service/requirements.txt missing {dep!r}"

    qc_src = (AUDIO_SVC_DIR / "app" / "services" / "queue_consumer.py").read_text(
        encoding="utf-8"
    )
    assert "shared.db.models.detection_result" not in qc_src
    assert "shared.db.models.explanation" not in qc_src
    assert "shared.db.models.job" in qc_src
    assert "shared.db.models.report" in qc_src

    gw_reqs = (API_GW_DIR / "requirements.txt").read_text(encoding="utf-8")
    assert "slowapi" in gw_reqs
    assert "PyJWT" in gw_reqs

    gw_docker = (API_GW_DIR / "Dockerfile").read_text(encoding="utf-8")
    audio_docker = (AUDIO_SVC_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "libmagic1" in gw_docker
    assert "ffmpeg" in audio_docker
    assert "EXPOSE 8003" in audio_docker

    compose_src = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for env_var in (
        "AUDIO_THRESHOLD_MODE",
        "AUDIO_DEFAULT_THRESHOLD_MODE",
        "AUDIO_WORKER_MAX_RETRIES",
        "AUDIO_WORKER_INFERENCE_TIMEOUT_S",
        "AUDIO_WORKER_DOWNLOAD_TIMEOUT_S",
    ):
        assert env_var in compose_src, f"docker-compose.yml missing {env_var!r}"

    ci_src = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    for required_step_token in (
        "test_api_gateway_audio.py",
        "test_audio_threshold_metrics.py",
        "test_audio_worker_retry.py",
        "test_audio_generalization.py",
        "test_audio_pipeline_e2e.py",
        "verify_sprint3_week2_audio.py",
        "verify_sprint3_week3_audio.py",
        "verify_audio_pipeline.py --in-process",
    ):
        assert required_step_token in ci_src, f"CI missing {required_step_token!r}"


def test_audio_frontend_uses_real_gateway_with_no_simulated_results():
    """Audio detection page must call backend routes directly and hold no mock scores."""
    audio_page = (
        REPO_ROOT / "frontend" / "src" / "app" / "audio-detection" / "page.tsx"
    ).read_text(encoding="utf-8")
    assert "detectAudioDirect(" in audio_page
    assert "describeAudioError(" in audio_page
    for forbidden in ("simulat", "Math.random", "useState<number>(0."):
        assert forbidden not in audio_page


def test_audio_service_imports_from_container_layout(tmp_path: Path):
    """Verify Dockerfile COPY layout and live container import when full runtime deps exist."""
    import importlib.util
    import os
    import shutil
    import subprocess

    dockerfile = AUDIO_SVC_DIR / "Dockerfile"
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[:1] == ["COPY"] and not parts[1].startswith("--from"):
            src_dir = REPO_ROOT / parts[1]
            if src_dir.is_dir():
                shutil.copytree(src_dir, tmp_path / parts[2], dirs_exist_ok=True)

    assert (tmp_path / "app" / "main.py").is_file()
    assert (tmp_path / "app" / "services" / "queue_consumer.py").is_file()
    assert (tmp_path / "shared" / "db" / "models" / "report.py").is_file()

    if any(
        importlib.util.find_spec(pkg) is None
        for pkg in ("torch", "boto3", "sqlalchemy")
    ) or (
        importlib.util.find_spec("python_multipart") is None
        and importlib.util.find_spec("multipart") is None
    ):
        return  # Partial local/CI venv without full container runtime deps

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env.setdefault("POSTGRES_PASSWORD", "test")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.main as m; assert m.app.title == 'Audio Detection Service'",
        ],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
