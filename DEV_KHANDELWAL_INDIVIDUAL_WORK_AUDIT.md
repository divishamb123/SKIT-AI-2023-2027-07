# Dev Khandelwal (23ESKCA035) — Project Contribution & Sprint Status

**Name:** Dev Khandelwal
**College ID:** 23ESKCA035
**GitHub:** Dev-learner-17 (`devkhandelwal61@gmail.com`)
**Role:** Team Lead — backend engineering, audio detection service, fusion layer
**Repository:** https://github.com/divishamb123/SKIT-AI-2023-2027-07
**Last updated:** 24 December 2026

---

## My Role

As Team Lead I am responsible for:
- Complete backend infrastructure (API gateway, auth, database, object storage, job queue)
- Audio detection service (AASIST-L model, preprocessing, background worker)
- Fusion layer (Sprint 5)

---

## Form-2 Responsibilities

| Sprint | Dates | Deliverable |
|---|---|---|
| Sprint 1 | 03-Aug-2026 to 20-Sep-2026 | Set up Docker stack. Created database schema. Built registration, login and JWT authentication. Built file upload and job tracking pipeline. |
| Sprint 2 | 21-Sep-2026 to 08-Nov-2026 | Built audio preprocessing with librosa and torchaudio. Integrated pre-trained AASIST-L model. Implemented background worker for audio jobs. Recorded baseline EER. |
| Sprint 3 | 09-Nov-2026 to 31-Dec-2026 | Tuned audio decision threshold. Measured EER on ASVspoof 2019 LA against 1.0% target. Tested generalisation on In-the-Wild dataset. Added retry and timeout handling. |
| Sprint 4 | 01-Jan-2027 to 24-Jan-2027 | Generated Mel-spectrogram images for each audio verdict. Stored them in MinIO and returned references through the API. |
| Sprint 5 | 25-Jan-2027 to 14-Feb-2027 | Implemented weighted fusion of text, image and audio scores. Calibrated weights on validation data. |
| Sprint 6 | 15-Feb-2027 to 15-Mar-2027 | Security review. Clean rebuild verification. Installation and API documentation. Final project report. |

---

## Git Identity

All my commits are under:
- **Name:** `Dev-learner-17`
- **Email:** `devkhandelwal61@gmail.com`

---

## Sprint 1 — COMPLETE (100%)

**What I built:**

| Component | File(s) | Commit |
|---|---|---|
| DB models (users, jobs, reports) | `shared/db/models/` | `c0edf0f` |
| Alembic migration | `shared/db/alembic/versions/001_initial_migration.py` | `c0edf0f` |
| Auth service (register, login, JWT, bcrypt, Redis) | `services/auth-service/` | `314b1b2` |
| API Gateway (upload, MinIO, RabbitMQ, rate limiting) | `services/api-gateway/` | `12ff443` |
| Job queue and tracking | `services/api-gateway/app/api/jobs.py` | `b6abf37` |
| Docker Compose stack | `docker-compose.yml` | `f67ef9b` |
| CI pipeline | `.github/workflows/ci.yml` | `93cd342` |
| E2E verification scripts | `tests/e2e/` | `93cd342` |

**Tests:** Auth unit tests (`tests/unit/test_auth.py`, `test_security.py`) pass.

---

## Sprint 2 — COMPLETE (100%)

**What I built:**

| Form-2 Deliverable | File(s) | Commit | Status |
|---|---|---|---|
| Audio preprocessing (librosa + torchaudio) | `services/audio-service/app/services/audio_preprocessor.py` | `905f3cb` | Done |
| AASIST-L model integration | `services/audio-service/app/services/audio_detector.py`, `app/models/aasist.py` | `1642630` | Done |
| Background worker (retry + timeout) | `services/audio-service/app/services/queue_consumer.py` | `1b97099` | Done |
| Baseline EER measurement | `results/asvspoof_baseline_metrics.json`, `results/asvspoof_baseline_scores.csv` | `905f3cb` / `e72cafa` | Done |

**Key results:**
- AASIST-L EER = **0.992%** on 71,237 ASVspoof 2019 LA eval utterances (target: ≤ 1.0%)
- Worker: MAX_RETRIES=3, exponential back-off 1s→2s→4s, inference timeout 30s, download timeout 20s
- Degraded mode: service starts without model weights, returns HTTP 503, marks jobs FAILED cleanly

**Tests:** 22 unit tests pass (12 retry + 10 detector).

---

## Sprint 3 — COMPLETE (100%)

**Form-2 deliverable:** Tuned audio decision threshold. Measured EER on ASVspoof 2019 LA against 1.0% target. Tested generalisation on In-the-Wild dataset. Added retry and timeout handling.

| Week | Deliverable | File(s) | Status |
|---|---|---|---|
| Week 1 | Audio decision threshold calibration engine — 3 operating modes (balanced τ=1.7633, high_security τ=2.4, forensic τ=0.8), temperature-scaled sigmoid probability calibration, confidence tier output | `services/audio-service/app/services/threshold_calibrator.py` | Done (`757379f`) |
| Week 1 | 33 unit tests for calibrator (profiles, verdicts, math, tiers, batch, metadata) | `tests/unit/test_threshold_calibration.py` | Done — 33/33 pass |
| Week 1 | Standalone verifier script | `scripts/verify_sprint3_week1_audio.py` | Done — 22/22 checks PASS |
| Week 2 | Wired `ThresholdCalibrator` into `AASISTDetector`, `QueueConsumer`, `/internal/threshold`, API Gateway (`POST /api/v1/detect/audio?threshold_mode=`, `GET /api/v1/detect/audio/thresholds`), Docker env vars & contract docs | `services/audio-service/app/services/audio_detector.py`, `queue_consumer.py`, `main.py`, `services/api-gateway/app/api/detect.py`, `docker-compose.yml` | Done (`c8d26e6`) |
| Week 2 | Detector + API Gateway threshold integration tests & verifier | `tests/unit/test_audio_detector.py`, `tests/unit/test_api_gateway_audio.py`, `scripts/verify_sprint3_week2_audio.py` | Done — 18 + 6 pass; 10/10 verifier PASS |
| Week 3 | Evaluated ASVspoof 2019 LA (71,237 utterances) across uncalibrated argmax vs 3 calibrated profiles; verified EER=0.9917% (≤1.0% target), ROC-AUC=0.999196, PR-AUC(spoof)=0.999904, 48-point DET/ROC sweep, exported `audio_det_roc_curves.png` & `audio_confusion_matrices.png` | `scripts/evaluate_audio_thresholds.py`, `results/audio_threshold_tuning_metrics.json`, `docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md`, `docs/figures/audio_*.png` | Done (`fb0b257` + plots) |
| Week 3 | Threshold evaluation metric tests & verifier (including figure checks) | `tests/unit/test_audio_threshold_metrics.py`, `scripts/verify_sprint3_week3_audio.py` | Done — 8/8 pass; 11/11 verifier PASS |
| Week 4 | Cross-generator & In-the-Wild acoustic-channel generalisation study across unseen attacks `A07–A19` (`N=71,237`) and real `AASIST-L.pth` channel stress (`Clean`, `8 kHz Telephony`, `MP3`, `OGG`, `SNR 15 dB`, `Gain/Clipping`) + visualization | `scripts/evaluate_audio_in_the_wild.py`, `results/audio_in_the_wild_metrics.json`, `docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md`, `docs/figures/audio_generalization_gap.png` | Done (`49480a8`) |
| Week 4 | Audio domain-shift & In-the-Wild unit + invariant tests | `tests/unit/test_audio_generalization.py` | Done — 5/5 pass |
| Week 5 | Hardened RabbitMQ retry, backoff, timeout (`asyncio.wait_for`), explicit DLX (`forensics.dlx` / `forensics.audio.dlx`) `nack(requeue=False)`, malformed/empty audio `ValueError` guards, true 2s WAV E2E pipeline verifier, and full CI wiring | `services/audio-service/app/services/queue_consumer.py`, `audio_preprocessor.py`, `tests/unit/test_audio_worker_retry.py`, `tests/e2e/verify_audio_pipeline.py`, `tests/unit/test_audio_pipeline_e2e.py`, `services/audio-service/tests/test_audio_service.py`, `.github/workflows/ci.yml` | Done (`49480a8`) |
| Week 6 | Docker/packaging audit (`boto3` in `audio-service/requirements.txt`, `libmagic1` in `api-gateway/Dockerfile`, `docker compose config` validated), `.m4a`/AAC/WebM container normalization + `ffmpeg` fallback in `AudioPreprocessor`, master Sprint 3 sign-off audit suite & verifier | `services/audio-service/requirements.txt`, `services/api-gateway/Dockerfile`, `services/api-gateway/app/api/detect.py`, `audio_preprocessor.py`, `scripts/verify_sprint3_final_audio.py`, `tests/unit/test_sprint3_audio_final_audit.py` | Done (`cade78e`) |
| Week 7 | Fixed live PostgreSQL ORM schema alignment in `queue_consumer.py` (replaced phantom `DetectionResult`/`Explanation` imports with real `shared.db.models.job.Job` + `Report` JSON telemetry & `uuid.UUID` lookup), added `python-multipart` to `audio-service/requirements.txt` & verified container-layout import, added synchronous `POST /internal/detect` + Gateway `/audio/direct`, `/audio/health`, enriched `GET /jobs/{id}` `result` + `/artifact` routes, and launched `/audio-detection` Next.js workbench UI + Vitest tests (`5/5` pass, `next build` & `eslint` clean) | `services/audio-service/app/services/queue_consumer.py`, `services/audio-service/app/main.py`, `services/api-gateway/app/api/jobs.py`, `detect.py`, `frontend/src/app/audio-detection/page.tsx`, `frontend/src/lib/api.ts`, `frontend/src/lib/__tests__/audio-api.test.ts` | Done (`5627a00`) |
| Week 8 | Sprint 3 Week 7 wrap-up (24 Dec 2026): PR #11 audio/gateway parity (`QueueService.ensure_audio_queue()` declaring `forensics.dlx`, `forensics.audio.dlx`, and `forensics.audio.detect` with DLX args matching `QueueConsumer.start()`, invoked on startup and lazily before audio publish while preserving `connect()`'s single `image-detection-queue` declaration; shared 0-byte HTTP 400 rejection on queued `/audio` and direct `/audio/direct`; `docker-compose.yml` + `.env.example` audio DLX/bucket/dependency parity), live `<AudioServiceStatusRow />` on `/health` (ready/degraded/down), empty-bytes guard + real PNG unit tests for `SpectrogramVisualizer` (Sprint 4 prep), and `README.md` audio setup/verification docs | `services/api-gateway/app/core/config.py`, `queue.py`, `services/api-gateway/app/main.py`, `detect.py`, `docker-compose.yml`, `.env.example`, `frontend/src/components/audio-detection/AudioServiceStatusRow.tsx`, `frontend/src/app/health/page.tsx`, `services/audio-service/app/services/spectrogram_visualizer.py`, `tests/unit/test_audio_week7_pipeline.py`, `.github/workflows/ci.yml`, `README.md` | Done |

**Key results & design decisions:**
- EER threshold τ = 1.7633 sourced directly from `results/asvspoof_baseline_metrics.json` (71,237 utterances); verified EER = **0.9917%** (≤ 1.0% Form-2 target)
- Threshold calibration vs uncalibrated softmax argmax cuts spoof false acceptance rate **4.7×** (`4.657% → 0.991%`, eliminating 2,342 missed spoofs) and lifts accuracy from `95.80%` to **`99.01%`**
- `high_security` (`τ=2.4`): FAR = `0.625%`, FRR = `1.740%`, Spoof F1 = `0.9959`; `forensic` (`τ=0.8`): FRR = `0.462%` (< 0.5%), FAR = `2.450%`
- Confidence tiering (`balanced`, `T=1.5`): `HIGH` tier covers 83.85% of utterances at **99.95% accuracy**; Brier = `0.012888`, 10-bin ECE = `0.049209`
- **Generalisation (`A07–A19` & Channel Stress):** `AASIST-L` achieves `0.65%` EER on unseen `TTS` and `0.34%` EER on `TTS_VC`, while unseen `VC` (`A17–A19`, `2.09%` EER; `A18` `7.02%` Balanced FAR → `4.74%` High Security) benefits directly from `high_security` calibration. Under real consumer channels, MP3 & OGG hold `100.0%` accuracy and 8 kHz telephony holds `99.23%`, while ambient noise (`SNR 15 dB`) preserves `0.9853` ROC-AUC but shifts FRR upward unless softened with `forensic` mode (`83.08% → 67.69%`). External *Release-in-the-Wild* is supported via `--in_the_wild_dir` (marked `not_mounted` when absent).
- **Queue resilience & CI:** Replaced exception-swallowing `message.process()` context manager with explicit `ack`/`nack(requeue=False)` routed to bound `forensics.dlx` dead-letter queue; wired audio unit tests, in-process E2E pipeline verifier, and sprint verifiers into `.github/workflows/ci.yml`.

---

## Sprint 4 — NOT STARTED

Begins 01-Jan-2027.

---

## Sprint 5 — NOT STARTED

Begins 25-Jan-2027.

---

## Sprint 6 — NOT STARTED

Begins 15-Feb-2027.

---

## Known Limitations / Honest Notes

- The image consumer (`services/stub-consumer/`) was a placeholder (asyncio.sleep stub) during Sprint 1–2. It has been replaced with a real implementation that calls the image-service for detection.
- The text detection model (`microsoft/deberta-v3-base`) is currently loaded with a **randomly initialized classifier head** — it has not been fine-tuned yet. Fine-tuning is Sprint 3 work for Aryansh.
- Full multi-container Docker Compose live E2E runs require an active Docker daemon and mounted `./models/aasist_l_v1.0/AASIST-L.pth`; GitHub Actions CI continuously verifies the cross-service boundary via `python tests/e2e/verify_audio_pipeline.py --in-process`, and `docker compose config` passes syntax/schema validation offline.
- AASIST-L weights are not in the repository (85 MB, gitignored). The service starts in degraded mode without them.

---

## Verification

- Sprint 2 verification script: `python scripts/verify_sprint2_week5_audio.py` — **21/21 checks PASS**
- Sprint 3 Final Sign-Off audit: `python scripts/verify_sprint3_final_audio.py` — **all Form-2 deliverables, CI unit tests, E2E pipeline & packaging checks PASS**
