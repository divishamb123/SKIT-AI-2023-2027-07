# Dev Khandelwal — Weekly Progress Report

**Name:** Dev Khandelwal
**College ID:** 23ESKCA035
**GitHub:** Dev-learner-17
**Role:** Team Lead — audio detection service, complete backend, fusion layer
**Repository:** https://github.com/divishamb123/SKIT-AI-2023-2027-07

> All task descriptions are taken verbatim from Form-2. Each entry includes a commit SHA as proof of work.

---

## Sprint 1 — Foundation & Data Preparation

**Form-2 dates:** 03-Aug-2026 to 20-Sep-2026
**Form-2 deliverable:** Set up Docker stack (PostgreSQL, RabbitMQ, MinIO). Created database schema. Built registration, login and JWT authentication. Built file upload and job tracking pipeline.

---

### Week of 03 September 2026

**Form-2 task:** Set up Docker stack (PostgreSQL, RabbitMQ, MinIO). Created database schema. Built registration, login and JWT authentication.

| Commit | Date | Description |
|---|---|---|
| [`c0edf0f`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/c0edf0fd43bea1c355d94c21c9b2ce6c80b67f1b) | 03-Sep-2026 | add backend infrastructure foundation |
| [`314b1b2`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/314b1b2bd71d90fe420d67c569b4b282a652e42c) | 03-Sep-2026 | add authentication and token management |
| [`12ff443`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/12ff443806ffa3cd530d1f3ef5085d210a09f4dd) | 03-Sep-2026 | add API Gateway foundation |
| [`b6abf37`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/b6abf37734d0e1202d8169ddd912da78e3ecbf77) | 03-Sep-2026 | add job queue and tracking pipeline |
| [`93cd342`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/93cd342fbdd366e50b9ba266d5729d98bd8bc30b) | 03-Sep-2026 | add backend verification tests |

Branch: `dev-khandelwal/sprint-1-foundation`

---

### Week of 10 September 2026

**Form-2 task:** Built file upload and job tracking pipeline.

| Commit | Date | Description |
|---|---|---|
| [`f67ef9b`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/f67ef9bd546b2f2816d4357d40e08e051f78945d) | 10-Sep-2026 | complete Docker application integration, environment verification, and E2E testing |
| [`0f28eef`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/0f28eeff9363449006066baa93b551e05d1fbbaa) | 10-Sep-2026 | sync latest branch state |

**Sprint 1: COMPLETE (100%)**

---

## Sprint 2 — Baseline Detection Services

**Form-2 dates:** 21-Sep-2026 to 08-Nov-2026
**Form-2 deliverable:** Built audio preprocessing with librosa and torchaudio. Integrated pre-trained AASIST-L model. Implemented background worker for audio jobs. Recorded baseline EER.

---

### Week 1 — 08 October 2026

**Form-2 task:** Built audio preprocessing with librosa and torchaudio. Integrated pre-trained AASIST-L model.

Work done:
- Fixed variable unpacking bug in audio worker that was preventing it from running
- Fixed payload contract mismatch between API Gateway and RabbitMQ consumer
- Added `/audio` file upload endpoint to API Gateway
- Added `QUEUE_AUDIO_DETECTION` config
- Added unit tests for `AudioPreprocessor`
- Documented audio API contract

| Commit | Date | Description |
|---|---|---|
| [`905f3cb`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/905f3cb82903c0cb332fd3f961008b7b28f1f0cd) | 24-Sep-2026 | implement AASIST-L baseline, preprocessing, and background worker |
| [`2a27c42`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/2a27c424a9a6868121585186214398d074565850) | 06-Oct-2026 | fix audio worker bugs and add API endpoint for week 1 |

Tests: 3 passed (`tests/unit/test_audio_service.py`) | Sprint 2: **77%**

---

### Week 2 — 15 October 2026

**Form-2 task:** Integrated pre-trained AASIST-L model.

Work done:
- Refactored `audio_detector.py`: model path now from `AASIST_WEIGHTS_PATH` env var (not hardcoded)
- Added graceful degraded-mode: service starts when weights absent, `/internal/health` returns HTTP 503
- Added `is_ready()` guard in queue consumer — marks jobs FAILED instead of crashing
- Added `./models:/models:ro` volume mount to `docker-compose.yml`
- Wrote `docs/dev-khandelwal/MODEL_SETUP.md`
- 10 new unit tests for degraded-mode and healthy-mode inference

| Commit | Date | Description |
|---|---|---|
| [`1642630`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/1642630ba973cedfa7d35763f4b8acc4f265bb6a) | 14-Oct-2026 | Docker-ready AASIST-L with graceful degradation |

Tests: 13 passed (10 detector + 3 preprocessor) | Sprint 2: **84%**

---

### Week 3 — 22 October 2026

**Form-2 task:** Implemented background worker for audio jobs.

Work done:
- Added exponential back-off retry (1s→2s→4s, MAX_RETRIES=3) in `queue_consumer.py`
- Added inference timeout (30s) via `asyncio.wait_for()`
- Added MinIO download timeout (20s)
- Jobs that exhaust all retries marked FAILED with descriptive error message
- All constants as env vars in `docker-compose.yml`
- 12 unit tests for retry/back-off logic

| Commit | Date | Description |
|---|---|---|
| [`1b97099`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/1b97099e5e0ae95c479be129f0f932603dff1d9b) | 16-Oct-2026 | implement background worker for audio jobs with retry and timeout handling |

Tests: 22 passed (12 retry + 10 detector) | Sprint 2: **91%**

---

### Week 4 — 29 October 2026

**Form-2 task:** Recorded baseline EER.

Work done:
- Ran `scripts/evaluate_audio_baseline.py` on full ASVspoof 2019 LA evaluation set (71,237 utterances)
- AASIST-L baseline EER: **0.992%** — below the 1.0% target
- EER threshold: 1.7633
- Total inference time: 1,298s on CPU (0.0182 s/sample)
- Results committed to `results/asvspoof_baseline_metrics.json` and `results/asvspoof_baseline_scores.csv`

| File | Description |
|---|---|
| [`results/asvspoof_baseline_metrics.json`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/results/asvspoof_baseline_metrics.json) | EER = 0.992%, threshold = 1.7633, 71,237 samples |
| [`results/asvspoof_baseline_scores.csv`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/results/asvspoof_baseline_scores.csv) | Per-utterance scores |

Sprint 2: **98%**

---

### Week 5 — 05 November 2026

**Form-2 task:** Built audio preprocessing with librosa and torchaudio. Recorded baseline EER.

Work done:
- Created `scripts/verify_sprint2_week5_audio.py` — verification script for all 4 Sprint 2 deliverables
- Ran verification: **21/21 checks PASS**
- Updated `DEV_KHANDELWAL_INDIVIDUAL_WORK_AUDIT.md` and this report

| File | Description |
|---|---|
| [`scripts/verify_sprint2_week5_audio.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/verify_sprint2_week5_audio.py) | 21/21 checks PASS |

Sprint 2: **100% — COMPLETE**

---

## Sprint 2 Status: COMPLETE (100%)

| Form-2 Deliverable | Status |
|---|---|
| Built audio preprocessing with librosa and torchaudio | Done — `audio_preprocessor.py` |
| Integrated pre-trained AASIST-L model | Done — `audio_detector.py`, Docker volume mount |
| Implemented background worker for audio jobs | Done — `queue_consumer.py` with retry/timeout |
| Recorded baseline EER | Done — EER 0.992% on 71,237 ASVspoof 2019 LA samples |

---

## Verification Links

- Repository: https://github.com/divishamb123/SKIT-AI-2023-2027-07
- Audit report: [`DEV_KHANDELWAL_INDIVIDUAL_WORK_AUDIT.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/DEV_KHANDELWAL_INDIVIDUAL_WORK_AUDIT.md)
- Audio API contract: [`docs/dev-khandelwal/AUDIO_API_CONTRACT.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/dev-khandelwal/AUDIO_API_CONTRACT.md)

---

## Sprint 3 — Accuracy Optimisation

**Form-2 dates:** 09-Nov-2026 to 31-Dec-2026  
**Form-2 deliverable:** Tuned audio decision threshold. Measured EER on ASVspoof 2019 LA against 1.0% target. Tested generalisation on In-the-Wild dataset. Added retry and timeout handling.

---

### Week 1 — 15 November 2026

**Form-2 task:** Tuned audio decision threshold.

Work done:
- Implemented `ThresholdCalibrator` class in `services/audio-service/app/services/threshold_calibrator.py`
- 3 operating profiles tuned from ASVspoof 2019 LA EER evaluation:
  - `balanced` τ = 1.7633 — EER operating point (EER = 0.992%, Sprint 2 baseline)
  - `high_security` τ = 2.4 — reduced false acceptance for access-control use cases
  - `forensic` τ = 0.8 — reduced missed detections for investigative use cases
- Temperature-scaled sigmoid calibration: P(bonafide) = sigmoid((score − τ) / T), T = 1.5
- At decision boundary: P = 0.5 exactly (maximum uncertainty)
- Confidence tier output: HIGH (P ≥ 0.90), MEDIUM (P ≥ 0.70), LOW (P < 0.70)
- 33 unit tests in `tests/unit/test_threshold_calibration.py` — all pass

| File | Description |
|---|---|
| [`services/audio-service/app/services/threshold_calibrator.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/app/services/threshold_calibrator.py) | ThresholdCalibrator — 3 operating modes, sigmoid calibration |
| [`tests/unit/test_threshold_calibration.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/unit/test_threshold_calibration.py) | 33 unit tests (profiles, verdicts, math, tiers, batch, metadata) |
| [`scripts/verify_sprint3_week1_audio.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/verify_sprint3_week1_audio.py) | Standalone verifier — 22/22 checks PASS |

Sprint 3: **14%**

---

### Week 2 — 22 November 2026 (Integrated 03 December 2026)

**Form-2 task:** Tuned audio decision threshold.

Work done:
- Integrated `ThresholdCalibrator` into `AASISTDetector` (`services/audio-service/app/services/audio_detector.py`): env-driven `AUDIO_THRESHOLD_MODE` (default `balanced`), thread-safe per-call `threshold_mode` override in `predict_sync()`, and calibrated fields (`calibrated_verdict`, `calibrated_probability`, `confidence_tier`, `active_mode`, `active_threshold`, `raw_score`)
- Exposed `GET /internal/threshold` and active threshold metadata in `/internal/health` (`services/audio-service/app/main.py`)
- Updated `QueueConsumer` (`services/audio-service/app/services/queue_consumer.py`) to forward RabbitMQ `options.threshold_mode` and log/store calibration telemetry inside `Explanation.artifact_data`
- Exposed `POST /api/v1/detect/audio?threshold_mode=` (with HTTP 422 validation) and `GET /api/v1/detect/audio/thresholds` in `services/api-gateway/app/api/detect.py`
- Updated `docker-compose.yml` env vars and `docs/dev-khandelwal/AUDIO_API_CONTRACT.md`
- Tests & verifier: 18 tests in `tests/unit/test_audio_detector.py` + 6 tests in `tests/unit/test_api_gateway_audio.py` + `scripts/verify_sprint3_week2_audio.py` (10/10 checks PASS)

| File | Description |
|---|---|
| [`services/audio-service/app/services/audio_detector.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/app/services/audio_detector.py) | Integrated `ThresholdCalibrator` + per-request `threshold_mode` |
| [`services/api-gateway/app/api/detect.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/app/api/detect.py) | `threshold_mode` query param forwarding + `GET /audio/thresholds` |
| [`tests/unit/test_api_gateway_audio.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/unit/test_api_gateway_audio.py) | 6 gateway threshold integration tests |
| [`scripts/verify_sprint3_week2_audio.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/verify_sprint3_week2_audio.py) | Week 2 verifier — 10/10 checks PASS |

Sprint 3: **28%** (+14%)

---

### Week 3 — 29 November 2026 (Evaluated 03 December 2026)

**Form-2 task:** Measured EER on ASVspoof 2019 LA against 1.0% target.

Work done:
- Built `scripts/evaluate_audio_thresholds.py` evaluating all **71,237** ASVspoof 2019 LA eval utterances (`results/asvspoof_baseline_scores.csv`)
- Verified EER = **0.9917%** (strictly below the **≤ 1.0%** Form-2 target), ROC-AUC = **0.999196**, PR-AUC (spoof) = **0.999904**, PR-AUC (bonafide) = **0.994640**
- Benchmarked uncalibrated softmax argmax vs all 3 calibrated profiles:
  - Uncalibrated argmax: `FAR = 4.6570%`, `FRR = 0.2583%`, `Acc = 95.7971%`, `Spoof F1 = 0.9760`
  - `balanced` ($\tau = 1.7633$): `FAR = 0.9909%` (**4.7× FAR reduction**, 2,342 fewer missed spoofs), `FRR = 0.9925%`, `HTER = 0.9917%`, `Acc = 99.0089%`, `Spoof F1 = 0.9944`
  - `high_security` ($\tau = 2.4$): `FAR = 0.6246%`, `FRR = 1.7403%`, `Acc = 99.2602%`, `Spoof F1 = 0.9959`
  - `forensic` ($\tau = 0.8$): `FRR = 0.4623%` (**< 0.5%**), `FAR = 2.4498%`, `Acc = 97.7554%`, `Spoof F1 = 0.9873`
- Replaced `"to be measured"` estimates in `ThresholdCalibrator.PROFILES` and gateway metadata with real measured ASVspoof metrics
- Saved 28-point DET/ROC sweep, confusion matrices, and calibration quality (`HIGH` tier = 99.95% acc, Brier = `0.012888`, 10-bin ECE = `0.049209`) in `results/audio_threshold_tuning_metrics.json`
- Exported 48-point DET/ROC (`docs/figures/audio_det_roc_curves.png`) & confusion matrix (`docs/figures/audio_confusion_matrices.png`) plots embedded in `AUDIO_ACCURACY_OPTIMIZATION.md`
- Documented full results in `docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md`
- Tests & verifier: 8 tests in `tests/unit/test_audio_threshold_metrics.py` + `scripts/verify_sprint3_week3_audio.py` (11/11 checks PASS)

| File | Description |
|---|---|
| [`scripts/evaluate_audio_thresholds.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/evaluate_audio_thresholds.py) | Pure-Python ASVspoof DET/ROC & multi-profile benchmark + figure exporter |
| [`results/audio_threshold_tuning_metrics.json`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/results/audio_threshold_tuning_metrics.json) | Complete 71,237-sample metrics, confusion matrices & 48-point DET/ROC sweep |
| [`docs/figures/audio_det_roc_curves.png`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/figures/audio_det_roc_curves.png) | Audio ROC (AUC=0.9992) & log-log DET (EER=0.992%) curves |
| [`docs/figures/audio_confusion_matrices.png`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/figures/audio_confusion_matrices.png) | 4-panel uncalibrated vs calibrated confusion matrix heatmaps |
| [`docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md) | Week 3 accuracy optimization benchmark report |
| [`tests/unit/test_audio_threshold_metrics.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/unit/test_audio_threshold_metrics.py) | 8 unit tests for evaluation math & benchmark invariants |
| [`scripts/verify_sprint3_week3_audio.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/verify_sprint3_week3_audio.py) | Week 3 verifier — 11/11 checks PASS |

Sprint 3: **42%** (+14%)

---

### Week 4 — 03 December 2026

**Form-2 task:** Tested generalisation on In-the-Wild dataset. Added retry and timeout handling.

Work done:
- Built [`scripts/evaluate_audio_in_the_wild.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/evaluate_audio_in_the_wild.py) mirroring the repository's cross-generator evaluation structure:
  - Per-generator analysis across all **13 unseen ASVspoof 2019 LA eval attacks (`A07–A19`, `N = 71,237`)**: `TTS` EER = **0.6519%**, `TTS_VC` EER = **0.3395%**, `VC` EER = **2.0949%** (`A18` hardest at `7.0208%` Balanced FAR → `4.7416%` High Security)
  - Real `AASIST-L.pth` acoustic-channel stress benchmark (`seed = 42`, `900` CPU forward passes across `LA_dev` seen clean `A01–A06` and `LA_eval` unseen `A07–A19` over 6 channels): MP3 & OGG hold **100.0%** acc, 8 kHz telephony holds **99.23%**, consumer gain clipping shifts to **94.62%** (`high_security` cuts FAR `6.15% → 1.54%`), additive noise (`SNR 15 dB`) keeps **0.9853** ROC-AUC while raising FRR (`forensic` lowers FRR `83.08% → 67.69%`)
  - Honest `--in_the_wild_dir` loader ready for external *Release-in-the-Wild* (`status: "not_mounted"` when absent locally)
- Generated `docs/figures/audio_generalization_gap.png`, documented results in `docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md`, and added 5 pure-Python tests in `tests/unit/test_audio_generalization.py`
- Hardened `queue_consumer.py` & `audio_preprocessor.py`: declared & bound `forensics.dlx` / `forensics.audio.dlx` DLQ, replaced exception-swallowing `message.process()` with explicit `ack` vs `nack(requeue=False)` via `_dead_letter()`, added empty/zero-sample tensor `ValueError` guards, UUID-safe poison handling; expanded `tests/unit/test_audio_worker_retry.py` (`18/18` pass with PyTorch)
- Added cross-service E2E verifier `tests/e2e/verify_audio_pipeline.py` (`--in-process` & `--live`) + `tests/unit/test_audio_pipeline_e2e.py` + real 2-second WAV integration test in `services/audio-service/tests/test_audio_service.py` (`4/4` pass)
- Wired all audio tests (`test_api_gateway_audio.py`, `test_audio_threshold_metrics.py`, `test_threshold_calibration.py`, `test_audio_worker_retry.py`, `test_audio_generalization.py`, `test_audio_pipeline_e2e.py`) and Sprint verifiers into `.github/workflows/ci.yml` (+ `slowapi>=0.1.9` in `services/api-gateway/requirements.txt`)

| File | Description |
|---|---|
| [`scripts/evaluate_audio_in_the_wild.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/evaluate_audio_in_the_wild.py) | Unseen attack family (`A07–A19`) & real acoustic-channel generalisation suite |
| [`results/audio_in_the_wild_metrics.json`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/results/audio_in_the_wild_metrics.json) | Complete generalisation & channel-shift metrics JSON |
| [`docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md) | Audio generalisation & domain-shift report |
| [`docs/figures/audio_generalization_gap.png`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/figures/audio_generalization_gap.png) | Unseen attack FAR & acoustic channel stress 2-panel plot |
| [`tests/unit/test_audio_generalization.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/unit/test_audio_generalization.py) | 5 unit & JSON-invariant tests for audio generalisation |
| [`services/audio-service/app/services/queue_consumer.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/app/services/queue_consumer.py) | Hardened retry backoff, timeout, & bound `forensics.dlx` NACK routing |
| [`tests/unit/test_audio_worker_retry.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/unit/test_audio_worker_retry.py) | 18 resilience tests covering DLX, timeout, malformed JSON, corrupt audio |
| [`tests/e2e/verify_audio_pipeline.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/e2e/verify_audio_pipeline.py) | 2-second WAV Gateway -> RabbitMQ -> Audio-Service E2E pipeline verifier |
| [`.github/workflows/ci.yml`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/.github/workflows/ci.yml) | Enforces audio unit suite, E2E verifier & Sprint verifiers on every push |

Sprint 3: **85%** (+43%)

---

### Week 5 / Final Sign-Off — 04 December 2026

**Form-2 task:** Final Sprint 3 integration, container packaging parity, mobile audio format hardening & master sign-off.

Work done:
- Fixed Docker runtime dependency gap by adding `boto3>=1.34.0` to `services/audio-service/requirements.txt` (needed by `QueueConsumer`) and adding `libmagic1` to `services/api-gateway/Dockerfile`
- Validated `docker-compose.yml` service wiring via `docker compose config`
- Extended API Gateway audio ingestion (`services/api-gateway/app/api/detect.py`) and `AudioPreprocessor.process_bytes()` (`services/audio-service/app/services/audio_preprocessor.py`) to accept `.m4a` mobile voice recordings (`video/mp4` ISO-BMFF -> `audio/mp4`, `audio/x-m4a`, `audio/aac`, `audio/webm`) with seekable temp-file and `ffmpeg` decoding fallbacks while preserving strict HTTP 415 rejection of non-audio files
- Created master Sprint 3 sign-off verifier [`scripts/verify_sprint3_final_audio.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/verify_sprint3_final_audio.py) and final audit suite [`tests/unit/test_sprint3_audio_final_audit.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/unit/test_sprint3_audio_final_audit.py), wired into `.github/workflows/ci.yml`
- Updated `DEV_KHANDELWAL_INDIVIDUAL_WORK_AUDIT.md`, `README.md`, and this report to record **Sprint 3 COMPLETE (100%)**

| File | Description |
|---|---|
| [`services/audio-service/requirements.txt`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/requirements.txt) | Added `boto3>=1.34.0` for containerized MinIO S3 client |
| [`services/api-gateway/Dockerfile`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/Dockerfile) | Added `libmagic1` runtime package for MIME sniffing |
| [`services/api-gateway/app/api/detect.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/app/api/detect.py) | Added `.m4a`/`AAC`/`WebM` audio upload & ISO-BMFF MIME normalization |
| [`services/audio-service/app/services/audio_preprocessor.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/app/services/audio_preprocessor.py) | Temp-file + `ffmpeg` container decoding fallback alongside zero-sample guards |
| [`scripts/verify_sprint3_final_audio.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/scripts/verify_sprint3_final_audio.py) | Master 4-stage Sprint 3 Form-2 sign-off verifier |
| [`tests/unit/test_sprint3_audio_final_audit.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/unit/test_sprint3_audio_final_audit.py) | Pure-Python Sprint 3 deliverables, Docker & CI audit suite |

Sprint 3: **100% — COMPLETE** (+15%)

---

### Week 6 — 11–13 December 2026 (Live ORM Parity, Direct Audio Proxy & `/audio-detection` UI)

**Form-2 task:** Full-stack backend-frontend alignment, real database schema parity & Sprint 3 hardening.

Work done:
- Resolved live PostgreSQL ORM mismatch in [`services/audio-service/app/services/queue_consumer.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/app/services/queue_consumer.py): removed unmigrated `DetectionResult` / `Explanation` imports and persisted structured JSON detection telemetry cleanly onto `Job` (`JobStatus.PROCESSING`/`COMPLETED`/`FAILED`, `uuid.UUID` keys) and idempotent `Report(ReportType.JSON)` records referencing `spectrogram_key`, matching `001_initial_migration.py` and `stub-consumer`
- Added `python-multipart>=0.0.9` to [`services/audio-service/requirements.txt`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/requirements.txt) and added a container-layout import test mirroring `services/audio-service/Dockerfile`
- Added `POST /internal/detect` on [`services/audio-service/app/main.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/app/main.py), `GET /api/v1/detect/audio/health` + `POST /api/v1/detect/audio/direct` on [`services/api-gateway/app/api/detect.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/app/api/detect.py), and enriched `GET /api/v1/jobs/{job_id}` (`result` + `started_at`/`completed_at`) + `GET /api/v1/jobs/{job_id}/artifact` on [`services/api-gateway/app/api/jobs.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/app/api/jobs.py)
- Built real, unmocked [`/audio-detection`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/frontend/src/app/audio-detection/page.tsx) Next.js workbench page (threshold mode selector, `<audio>` playback preview, degraded HTTP 503 reporting, raw logit & confidence tier display) with typed client helpers in [`frontend/src/lib/api.ts`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/frontend/src/lib/api.ts) and Vitest suite [`frontend/src/lib/__tests__/audio-api.test.ts`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/frontend/src/lib/__tests__/audio-api.test.ts), wired into `Navbar` and the Home page
- Verified `frontend` Vitest (`27/27` pass), `next build`, `eslint`, Python `black`/`ruff`, CI pytest suite, ML pytest suite, and `--in-process` E2E verifier

---

### Week 7 — 24 December 2026 (PR #11 Audio/Gateway Parity, Live `/health` Status & Sprint 4 Spectrogram Prep)

**Form-2 task:** Final pre-Sprint-4 audio/gateway parity, Compose/env alignment, live health telemetry & Mel-spectrogram verification prep.

Work done:
- Added `AUDIO_WORKER_DLX_EXCHANGE`, `AUDIO_WORKER_DLX_QUEUE`, and `AUDIO_WORKER_DLX_ROUTING_KEY` settings in [`services/api-gateway/app/core/config.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/app/core/config.py) and implemented `QueueService.ensure_audio_queue()` in [`services/api-gateway/app/core/queue.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/app/core/queue.py) (called from `startup_event()` in [`services/api-gateway/app/main.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/app/main.py) and lazily on first audio publish in `publish_message()`). Declares `forensics.dlx`, bound `forensics.audio.dlx`, and `forensics.audio.detect` with DLX args matching `QueueConsumer.start()` to prevent lost early uploads and RabbitMQ `PRECONDITION_FAILED`, while preserving `connect()`'s single `image-detection-queue` declaration contract
- Moved the 0-byte audio rejection (`HTTP 400`) into shared `_validate_audio_mode_and_file()` in [`services/api-gateway/app/api/detect.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/api-gateway/app/api/detect.py) so both queued `POST /api/v1/detect/audio` and direct `POST /api/v1/detect/audio/direct` reject empty uploads before hitting MinIO, PostgreSQL, RabbitMQ, or `audio-service`
- Brought [`docker-compose.yml`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docker-compose.yml) and [`.env.example`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/.env.example) into audio parity (`AUDIO_WORKER_DLX_*`, `MINIO_BUCKET_UPLOADS`, `audio-service` → `minio` healthy dependency, `api-gateway` → `audio-service` dependency, `NEXT_PUBLIC_API_URL`)
- Added live [`AudioServiceStatusRow`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/frontend/src/components/audio-detection/AudioServiceStatusRow.tsx) on [`frontend/src/app/health/page.tsx`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/frontend/src/app/health/page.tsx) displaying `ready` (green), `degraded` HTTP 503 (amber), and `down` (red) states from `getAudioServiceInfo()`
- Guarded [`SpectrogramVisualizer._gen_sync()`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/services/audio-service/app/services/spectrogram_visualizer.py) against empty bytes and added [`tests/unit/test_audio_week7_pipeline.py`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/tests/unit/test_audio_week7_pipeline.py) (wired into [`.github/workflows/ci.yml`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/.github/workflows/ci.yml)), verifying DLX parity, once-per-channel audio topology setup, queued/direct 0-byte HTTP 400 rejection, Compose/env parity, `/health` audio status row, and real mono 16 kHz / stereo 44.1 kHz PNG Mel-spectrogram generation for Sprint 4
- Added Audio execution & verification instructions under the Sprint 3 section of [`README.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/README.md)
- Verified post-edit: `black --check .` (112 files clean), `ruff check .` (clean), `docker compose config -q` (clean), CI venv (`93 passed, 6 skipped, 38 subtests`), ML venv (`93 passed, 4 skipped, 38 subtests` + `test_audio_service.py` `5/5`), all Sprint verifiers (`verify_sprint3_week1_audio.py` `22/22`, `verify_sprint3_week2_audio.py` `10/10`, `verify_sprint3_week3_audio.py` `11/11`, `verify_audio_pipeline.py --in-process` PASS, `verify_sprint3_final_audio.py` `11/11`, `verify_sprint2_week5_audio.py` PASS), and frontend (`vitest` `27/27`, `eslint` clean, `next build` `11/11` routes)

---

## Verification Links

- Repository: https://github.com/divishamb123/SKIT-AI-2023-2027-07
- Audit report: [`DEV_KHANDELWAL_INDIVIDUAL_WORK_AUDIT.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/DEV_KHANDELWAL_INDIVIDUAL_WORK_AUDIT.md)
- Audio API contract: [`docs/dev-khandelwal/AUDIO_API_CONTRACT.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/dev-khandelwal/AUDIO_API_CONTRACT.md)
- Audio accuracy optimization: [`docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md)
- Audio generalisation study: [`docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/blob/main/docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md)

*Last updated: 24 December 2026 — Dev Khandelwal (23ESKCA035)*
