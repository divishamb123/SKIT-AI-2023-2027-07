"""
verify_sprint3_week5.py — Sprint 3 Week 5 Full-Stack & Gateway Integration Verifier

Sprint 3 (Accuracy Optimisation) — Week 5 Verification
Member: Divisha Manak Bohra (23ESKCA038)
Role: Member 1 — Image Detection Modality & Image Interface
Milestone: Full-Stack Workbench UI, API Gateway Proxy, Consumer Telemetry & Container Integration

Validates 7 Critical Verification Stages:
1. Batch Inference Per-Item Ensemble & Calibration Telemetry (src/image_detector/service.py)
2. API Gateway Proxy Routing & Threshold/Profile Forwarding (services/api-gateway)
3. Async RabbitMQ Consumer Calibration Telemetry & Docker Checkpoint Volume
4. Frontend TypeScript Contracts & API Client Exports
5. Next.js Production Build & TypeScript Compilation (npm run build)
6. Frontend Unit Test Suite Execution (npm test / Vitest)
7. Full Pytest Regression & Week 5 Full-Stack Test Suite
"""

import io
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detector.config import MODEL_VERSION_ENSEMBLE
from src.image_detector.service import ImageDetectionService


def print_stage(num: int, title: str):
    print(f"\n[Stage {num}/7] {title}")
    print("-" * 75)


def run_verification():
    print("=" * 75)
    print("SPRINT 3 — WEEK 5: FULL-STACK WORKBENCH & GATEWAY VERIFIER")
    print("Candidate: Divisha Manak Bohra (23ESKCA038)")
    print("Role: Member 1 — Image Detection Modality & Image Interface")
    print("Milestone: Sprint 3 (Accuracy Optimisation) — Week 5")
    print("=" * 75)

    # --------------------------------------------------------------------------
    # Stage 1: Batch Per-Item Ensemble Telemetry
    # --------------------------------------------------------------------------
    print_stage(1, "Batch Inference Per-Item Ensemble & Calibration Telemetry")
    service = ImageDetectionService(enable_ensemble=True)
    buf = io.BytesIO()
    Image.fromarray(np.full((96, 96, 3), 140, dtype=np.uint8)).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    batch_res = service.predict_batch(
        [("w5_a.png", img_bytes), ("w5_b.png", img_bytes)],
        profile="high_precision",
        chunk_size=2,
    )
    assert batch_res.model_version == MODEL_VERSION_ENSEMBLE
    assert len(batch_res.results) == 2
    assert batch_res.results[0].ensemble_metadata is not None
    assert len(batch_res.results[0].ensemble_metadata.submodels) == 2
    assert batch_res.results[0].calibration.operating_threshold == 0.8500
    print(
        f"  --> Batch Items: {len(batch_res.results)} | Model: {batch_res.model_version}"
    )
    print(
        f"  --> Sample Consensus: {batch_res.results[0].ensemble_metadata.consensus_score:.4f} "
        f"| Threshold: {batch_res.results[0].calibration.operating_threshold:.4f}"
    )

    # --------------------------------------------------------------------------
    # Stage 2: API Gateway Route Presence & Signature Verification
    # --------------------------------------------------------------------------
    print_stage(2, "API Gateway Image Proxy Routes & Query Parameter Forwarding")
    gw_detect = (
        PROJECT_ROOT / "services" / "api-gateway" / "app" / "api" / "detect.py"
    ).read_text(encoding="utf-8")
    assert '@router.get("/image/profiles")' in gw_detect
    assert '@router.post("/image/direct")' in gw_detect
    assert '@router.post("/image/direct-batch")' in gw_detect
    assert '@router.post("/image/direct-base64")' in gw_detect
    assert "_build_image_query_params" in gw_detect
    print(
        "  --> Verified /image/profiles, /image/direct, /direct-batch, /direct-base64"
    )

    # --------------------------------------------------------------------------
    # Stage 3: Consumer Telemetry & Docker Checkpoint Mount
    # --------------------------------------------------------------------------
    print_stage(3, "Async Consumer Telemetry & Docker Compose Checkpoint Volume")
    consumer_src = (PROJECT_ROOT / "services" / "stub-consumer" / "main.py").read_text(
        encoding="utf-8"
    )
    compose_src = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert 'summary_payload["calibration"]' in consumer_src
    assert 'summary_payload["ensemble_metadata"]' in consumer_src
    assert "- ./checkpoints:/app/checkpoints:ro" in compose_src
    print(
        "  --> Verified stub-consumer calibration persistence and docker-compose mount"
    )

    # --------------------------------------------------------------------------
    # Stage 4: Frontend TypeScript Contracts & Workbench Component Presence
    # --------------------------------------------------------------------------
    print_stage(4, "Frontend Sprint 3 TypeScript Schemas & UI Component Integrity")
    fe_dir = PROJECT_ROOT / "frontend"
    assert (
        fe_dir
        / "src"
        / "components"
        / "image-detection"
        / "EnsembleCalibrationCard.tsx"
    ).is_file()
    types_src = (fe_dir / "src" / "types" / "image-detection.ts").read_text(
        encoding="utf-8"
    )
    assert "EnsembleMetadata" in types_src
    assert "CalibrationMetadata" in types_src
    assert "ThresholdProfilesResponse" in types_src
    print("  --> Verified TypeScript schemas and EnsembleCalibrationCard.tsx")

    # --------------------------------------------------------------------------
    # Stage 5: Next.js Production Build & TypeScript Check
    # --------------------------------------------------------------------------
    print_stage(5, "Next.js TypeScript Verification & Production Build (npm run build)")
    build_res = subprocess.run(
        ["npm", "run", "build", "--prefix", str(fe_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if build_res.returncode != 0:
        print(build_res.stdout)
        print(build_res.stderr)
        raise AssertionError("Next.js production build failed!")
    print("  --> Next.js TypeScript + Production Bundle Build: PASS")

    # --------------------------------------------------------------------------
    # Stage 6: Frontend Vitest Unit Suite
    # --------------------------------------------------------------------------
    print_stage(6, "Frontend Vitest Test Suite Execution")
    vitest_res = subprocess.run(
        ["npm", "test", "--prefix", str(fe_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if vitest_res.returncode != 0:
        print(vitest_res.stdout)
        print(vitest_res.stderr)
        raise AssertionError("Frontend Vitest suite failed!")
    print("  --> Frontend Vitest Tests: PASS")

    # --------------------------------------------------------------------------
    # Stage 7: Pytest Week 5 Full-Stack & Regression Suite
    # --------------------------------------------------------------------------
    print_stage(7, "Automated Pytest Full-Stack & Regression Execution")
    pytest_bin = Path(sys.executable).parent / "pytest"
    pytest_cmd = str(pytest_bin) if pytest_bin.is_file() else "pytest"
    py_res = subprocess.run(
        [
            pytest_cmd,
            "tests/test_sprint3_week5_fullstack.py",
            "tests/test_sprint3_week4_integration.py",
            "tests/test_image_interaction_components.py",
            "tests/test_image_interaction_week6.py",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    print(py_res.stdout.strip().splitlines()[-1])
    if py_res.returncode != 0:
        print(py_res.stdout)
        print(py_res.stderr)
        raise AssertionError("Pytest verification failed!")

    print("\n" + "=" * 75)
    print("ALL 7/7 SPRINT 3 WEEK 5 VERIFICATION STAGES PASSED SUCCESSFULLY!")
    print("=" * 75)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_verification()
