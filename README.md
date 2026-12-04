# Multi-Model AI System for Detecting AI-Generated Content (Text, Image & Audio)

**Project ID:** `SKIT/AI/2023-2027/07`  
**Department:** Computer Science & Engineering (Artificial Intelligence)  
**Institution:** Swami Keshvanand Institute of Technology, Management & Gramothan (SKIT), Jaipur  
**Academic Year:** 2026–27 (Phase-II, 7th Semester)  

### 👥 Team Members & Roles (Form – 2)
- **Team Lead:** Dev Khandelwal (`23ESKCA035`) — Backend Infrastructure & Audio Detection Module
- **Member 1:** Divisha Manak Bohra (`23ESKCA038`) — Image Detection Modality & Image Interface
- **Member 2:** Aryansh Agarwal (`23ESKCA021`) — Frontend Architecture & Text Detection Module

---

# Member 1: Divisha Manak Bohra (`23ESKCA038`)

## 📌 Form – 2 Sprint Progress & Milestone Tracker

### Sprint 1 — Data Preparation & Interface (03-Aug-2026 to 20-Sep-2026)
*User Story: Preparing image data and authentication interface*

| S.No. | Form-2 Sprint 1 Task | Implementation | Status |
|---|---|---|---|
| 1 | **Collecting and organising image datasets for real/AI-generated classification** | Curated 132,000 real and synthetic images across CIFAKE and GenImage datasets. | Completed & Verified (Week 1) |
| 2 | **Creating balanced train, validation and test splits** | Generated 90k train, 10k val, 20k test, and 12k holdout splits with exact 50/50 class balance (`seed=42`). | Completed & Verified (Week 2) |
| 3 | **Designing login and registration interface components** | Reusable UI primitives (`Input`, `Button`, `AuthCard`, `PasswordRequirements`, `FormAlert`). | Completed & Verified (Week 3) |
| 4 | **Building responsive authentication screens and handling representative form states** | Responsive `/login` and `/register` pages with form validation, dynamic password strength meter, and session handling. | Completed & Verified (Week 4) |

---

### Sprint 2 — Baseline Detection Service (21-Sep-2026 to 08-Nov-2026)
*User Story: Building the image detection module*

| S.No. | Form-2 Sprint 2 Task | Implementation | Status |
|---|---|---|---|
| 1 | **Developing an image inference service with a defined input/output interface** | **Week 1:** Production-ready `ImageDetectionService` (ResNet-18, MPS/CUDA/CPU).<br/>**Week 2:** I/O API Specification, `/api/detect/image` endpoint with 6 security guardrails & `services/image-service` microservice. | **✅ Completed & Verified (100%)** |
| 2 | **Designing batch-processing logic for multiple image inputs** | **Week 3:** Batched tensor collation `(B, 3, 224, 224)`, dynamic chunking ($B \le 32$), vectorized acceleration (~2.3x speedup), fault-isolated partial failure handling, and `/api/detect/image/batch` endpoints. | **✅ Completed & Verified (100%)** |
| 3 | **Testing image inference using grouped input samples** | **Week 4:** Grouped evaluation engine (`GroupedImageEvaluator`), multi-dimensional stratification across in-domain (`cifake` test) and out-of-domain (`genimage` holdout), generator breakdowns (`cifar10`, `stable-diffusion`, `midjourney`, `biggan`), and batch throughput scaling (176–364 FPS). | **✅ Completed & Verified (100%)** |
| 4 | **Designing image upload and result interaction components** | **Week 5:** Interactive multi-file drag-and-drop uploader (`ImageUploadDropzone`), radial SVG verdict gauges (`VerdictGauge`), forensic metadata cards (`ImageMetadataCard`), high-throughput batch results gallery (`BatchResultsGallery`), and dedicated Next.js `/image-detection` workbench.<br/>**Week 6:** Interactive decision boundary & threshold simulator (`DecisionBoundaryController`), multi-channel forensic evidence visualizer (RGB, Luminance Y, Spatial High-Pass in `ForensicEvidenceViewer`), and chain-of-custody audit certificate modal (`ForensicReportModal`).<br/>**Week 7 (Final Milestone):** Master verification suite (`verify_sprint2_final.py`), end-to-end audit test suite (`test_sprint2_final_audit.py`), individual work audit report ([`DIVISHA_MANAK_BOHRA_INDIVIDUAL_WORK_AUDIT.md`](DIVISHA_MANAK_BOHRA_INDIVIDUAL_WORK_AUDIT.md)), official weekly log ([`docs/divisha-bohra/WEEKLY_PROGRESS_REPORT.md`](docs/divisha-bohra/WEEKLY_PROGRESS_REPORT.md)), and full API Gateway image proxy integration. | **✅ Completed & Verified (100%)** |

---

### Sprint 3 — Accuracy Optimisation (09-Nov-2026 to 31-Dec-2026)
*User Story: Refining the image detection module*

| S.No. | Form-2 Sprint 3 Task | Implementation | Status |
|---|---|---|---|
| 1 | **Building and tuning a model ensemble for improved reliability** | **Week 1:** Multi-Model Ensemble Detector (`ImageEnsembleDetector`) combining ResNet-18 (Deep Spatial Residual CNN) with MobileNetV3-Small (Inverted Residuals with Squeeze-and-Excitation channel attention). Implemented weighted soft-voting probability fusion, automated weight normalization ($\sum w = 1.0$), sub-model consensus agreement and disagreement variance metrics, fault-isolated vectorized batch collation, and dynamic chunking ($B \le 32$). Verified with 11 automated pytest unit tests in [`tests/test_image_ensemble.py`](tests/test_image_ensemble.py) and standalone master verifier [`scripts/verify_sprint3_week1.py`](scripts/verify_sprint3_week1.py). | **✅ Completed & Verified (Week 1)** |
| 2 | **Testing generalisation on unseen image generators** | Cross-generator benchmarking across the 12,000 out-of-domain GenImage holdout pool (Midjourney, BigGAN, Stable Diffusion) to quantify unseen generator transfer. | ⏳ Scheduled (Week 4) |
| 3 | **Tuning classification thresholds using sample test sets** | Optimizing decision boundary thresholds ($\tau^*$) via Youden's J-statistic and equal error rate (EER) on validation test sets; generating ROC and DET curves. | ⏳ Scheduled (Week 5) |

---

## 📖 Plain-English Guide: What We Have Done in Sprint 1

In Sprint 1, we focused on two major goals: getting the image data ready and building the frontend authentication interface.

### Step 1: Image Dataset Collection (Task 1)
- We gathered a total of **132,000 images** to train and test our detector.
- The dataset combines two primary sources:
  1. **CIFAKE:** Real images from CIFAR-10 versus synthetic images generated by Stable Diffusion v1.4.
  2. **GenImage:** Real images and AI images created by multiple state-of-the-art generators (Stable Diffusion, Midjourney, BigGAN) used as our holdout benchmark.
- All paths, labels (`0` for real, `1` for AI-generated), and generator metadata are stored cleanly in [`datasets/splits/manifest.csv`](datasets/splits/manifest.csv).

### Step 2: Balanced Dataset Splits with Zero Leakage (Task 2)
- To ensure fair evaluation without bias, we divided the 132,000 images into four partitions:
  - **Train split:** 90,000 images (45,000 real, 45,000 AI) — exactly 50% / 50%
  - **Validation split:** 10,000 images (5,000 real, 5,000 AI) — exactly 50% / 50%
  - **In-domain Test split:** 20,000 images (10,000 real, 10,000 AI) — exactly 50% / 50%
  - **Out-of-domain Holdout split:** 12,000 images (6,000 real, 6,000 AI) — exactly 50% / 50%
- **Zero Data Leakage:** We strictly verified that no image appears in more than one partition. The split generation was done with a fixed random seed (`42`) so it can be repeated with 100% identical results.
- **Verification:** Run `python3 scripts/verify_sprint1_splits.py` or `pytest tests/test_dataset_splits.py`.

### Step 3: Reusable Authentication Components (Task 3)
- We created modular React/TypeScript UI primitives located in `frontend/src/components/`:
  - [`Input.tsx`](frontend/src/components/ui/Input.tsx): Clean text/password input with validation feedback.
  - [`Button.tsx`](frontend/src/components/ui/Button.tsx): Interactive buttons with loading spinners.
  - [`AuthCard.tsx`](frontend/src/components/auth/AuthCard.tsx): Styled card container for auth screens.
  - [`PasswordRequirements.tsx`](frontend/src/components/auth/PasswordRequirements.tsx): Real-time password strength checker that dynamically grades password security (Length, Uppercase, Numbers, Special characters).
  - [`FormAlert.tsx`](frontend/src/components/ui/FormAlert.tsx): Displays clear error and success messages to the user.

### Step 4: Responsive Login & Registration Pages (Task 4)
- Built complete, modern pages in Next.js:
  - [`/login`](frontend/src/app/(auth)/login/page.tsx): Secure sign-in form with live field validation.
  - [`/register`](frontend/src/app/(auth)/register/page.tsx): Sign-up form with password confirmation and strength indicators.
  - [`AuthContext.tsx`](frontend/src/context/AuthContext.tsx): Manages user login state and session tokens across the app.
- **Verification:** Run `node scripts/verify_auth_components.mjs` (25 automated checks pass 100%).

---

## 📖 Plain-English Guide: What We Have Done in Sprint 2

In Sprint 2, we built the actual image detection machine learning engine, wrapped it into an API, and added high-performance batch processing.

### Week 1: Core Image Detection Inference Engine (Task 1)
- **Model Choice:** We implemented a forensic classifier based on **ResNet-18** (`BaselineImageClassifier` in [`src/image_detector/model.py`](src/image_detector/model.py)).
- **Hardware Acceleration:** The code automatically detects your system's hardware. On an Apple Silicon Mac, it automatically runs on the Mac GPU using PyTorch `mps` (Metal Performance Shaders). On an NVIDIA machine, it runs on `cuda`. If no GPU is found, it safely falls back to CPU.
- **Image Preprocessing:** In [`src/image_detector/preprocessing.py`](src/image_detector/preprocessing.py), incoming images can be uploaded as raw file bytes, Base64 strings, or file paths. It converts images to standard 3-channel RGB, resizes them to 224x224 pixels, and normalizes them for the neural network.
- **Standardized Output Contract:** Every prediction returns a clean, typed response format:
  - `verdict`: `"REAL"` or `"AI_GENERATED"`
  - `confidence`: Confidence score from 0.0 to 1.0 (e.g., `0.9985`)
  - `probabilities`: Individual probabilities for `real` and `ai_generated`
  - `image_metadata`: Width, height, channels, and format
  - `latency_ms`: Processing time in milliseconds
  - `device`: Hardware device used (`mps`, `cuda`, or `cpu`)
- **Verification:** Run `python3 scripts/verify_sprint2_week1.py` or `pytest tests/test_image_inference_service.py`.

### Week 2: REST API & 6 Security Guardrails (Task 1)
- **FastAPI Endpoints:** Created in [`src/image_detector/api.py`](src/image_detector/api.py) and hosted as a standalone service in [`services/image-service/app/main.py`](services/image-service/app/main.py) on port `8004`:
  - `POST /api/detect/image`: Direct multipart file upload.
  - `POST /api/detect/image/base64`: Ingests Base64 image payloads.
  - `GET /internal/health`: Live health and hardware diagnosis endpoint.
  - `/docs`: Interactive Swagger UI in the browser.
- **6 Security Guardrails:** The API strictly validates every request and returns clear HTTP status codes:
  1. *Valid Upload:* Returns `200 OK` with the prediction.
  2. *Empty File:* Returns `400 Bad Request` if file has 0 bytes.
  3. *File Too Large:* Returns `413 Payload Too Large` if file exceeds 15 MB.
  4. *Unsupported Extension:* Returns `415 Unsupported Media Type` if not `.png`, `.jpg`, `.jpeg`, or `.webp`.
  5. *Spoofed Extension:* Returns `415 Unsupported Media Type` by checking actual magic byte file signatures (e.g., preventing an `.exe` file renamed to `.png`).
  6. *Corrupted File / Out-of-bounds Dimensions:* Returns `422 Unprocessable Entity` if the image cannot be decoded or is smaller than 16x16 or larger than 8192x8192.
- **Verification:** Run `python3 scripts/verify_sprint2_week2.py` or `pytest tests/test_image_detection_api.py`.

### Week 3: High-Throughput Batch Processing (Task 2)
- **The Problem:** In production, users or automated pipelines upload dozens of images at once. Calling inference on one image at a time in a loop is slow and wastes GPU resources.
- **Our Batch Solution (`predict_batch()` in [`src/image_detector/service.py`](src/image_detector/service.py)):**
  1. **Tensor Collation:** We stack individual image tensors together into a single 4D batch tensor `(B, 3, 224, 224)`.
  2. **Single GPU Forward Pass:** The model evaluates all images in the batch together with parallel matrix multiplication on the GPU. This gives an immediate **~2.3x throughput speedup** compared to sequential processing.
  3. **Dynamic Chunking ($B \le 32$):** If someone submits many images, we dynamically chunk them into groups of $\le 32$ so the GPU never runs out of memory (zero OOM risk).
  4. **Fault-Isolated Partial Failure:** If a user submits 5 images and image #3 is corrupted or empty, the entire request does **not** fail. Images #1, #2, #4, and #5 are processed successfully, and image #3 is safely captured in the `errors` list with an exact explanation.
- **Batch API Endpoints:**
  - `POST /api/detect/image/batch` (Upload multiple image files at once)
  - `POST /api/detect/image/batch/base64` (Submit a JSON array of Base64 images)
- **Verification:** Run `python3 scripts/verify_sprint2_week3.py` or `pytest tests/test_batch_processing.py`.

### Week 4: Grouped Input Sample Testing & Baseline Evaluation (Task 3)
- **The Problem:** Image detection models should not be evaluated as a monolithic black box. Forensic performance varies drastically depending on the generative architecture (e.g. Diffusion models vs GANs) and the domain distribution (in-domain vs unseen holdouts). We need structured grouped evaluation across partitions, generators, and batch sizes.
- **Our Grouped Evaluation Solution (`GroupedImageEvaluator` in [`src/image_detector/evaluator.py`](src/image_detector/evaluator.py)):**
  1. **Multi-Dimensional Group Partitioning:** Automatically stratifies samples by:
     - *Ground Truth Class:* Real (`0`) vs AI-Generated (`1`).
     - *Dataset Split:* In-domain test (`cifake`) vs out-of-domain holdout (`genimage`).
     - *Generator Architecture:* CIFAR-10 real, ImageNet real, Stable Diffusion v1.4, Stable Diffusion (GenImage), Midjourney, and BigGAN.
     - *Batch Size Scaling:* Throughput and latency profiling across group sizes $1, 4, 8, 16, 32$.
  2. **Comprehensive Forensic Metric Computation:** For every group, calculates Accuracy, Precision, Recall, Specificity, F1-Score, Mean Confidence, Confusion Matrix ($TP, FP, TN, FN$), Total Latency, and Throughput (FPS).
  3. **High-Throughput Vectorized Execution:** Leverages our Week 3 `predict_batch()` engine with hardware acceleration (`mps` on Apple Silicon), processing samples at **176 to 364 FPS**.
  4. **Documented Baseline Reference:** Establishes the formal pre-fine-tuning baseline benchmark on 400 real dataset samples, saved in [`docs/image_baseline_results.md`](docs/image_baseline_results.md) and [`results/image_baseline_evaluation.json`](results/image_baseline_evaluation.json), ready for Sprint 3 fine-tuning and ensemble tuning.
- **Verification:** Run `python3 scripts/verify_sprint2_week4.py`, `python3 scripts/evaluate_image_baseline.py`, or `pytest tests/test_grouped_image_evaluation.py`.

### Week 5: Image Upload and Result Interaction Components (Task 4)
- **The Problem:** Up to Week 4, image inference and batch processing were accessible strictly via REST API endpoints (`/api/detect/image` and `/api/detect/image/batch`) or Python test scripts. Forensic investigators need an intuitive, high-impact web workbench to drag-and-drop evidence, inspect live visual authenticity gauges, examine technical image metadata, and review multi-file batches with sorting, filtering, and audit exports.
- **Our Frontend Solution (`/image-detection` in [`frontend/src/app/image-detection/page.tsx`](frontend/src/app/image-detection/page.tsx)):**
  1. **Multi-File Drag-and-Drop Uploader ([`ImageUploadDropzone.tsx`](frontend/src/components/image-detection/ImageUploadDropzone.tsx)):**
     - Supports dragging or browsing single images or batches up to 32 images.
     - Strict client-side validation for allowed formats (`.png`, `.jpg`, `.jpeg`, `.webp`), 15 MB payload ceiling, and resolution verification ($16 \le W,H \le 8192$).
     - Live thumbnail preview queue with file size, dimensions, and remove buttons.
     - One-click sample loaders (`📷 Load Real Photo Sample` and `⚡ Load AI Diffusion Sample`) for instant testing without requiring local test files.
  2. **Animated Radial Verdict Gauge ([`VerdictGauge.tsx`](frontend/src/components/image-detection/VerdictGauge.tsx)):**
     - 270-degree SVG circular dial with dynamic `stroke-dashoffset` animated arc.
     - Color-coded forensic feedback: Emerald Green (`#10b981`) for Authentic Real vs Rose/Ruby (`#f43f5e`) for AI-Generated.
     - High-precision confidence percentage and dual-probability distribution bar (`P(Real)` vs `P(AI)`).
  3. **Forensic Technical Metadata Card ([`ImageMetadataCard.tsx`](frontend/src/components/image-detection/ImageMetadataCard.tsx)):**
     - Inspects image resolution ($W \times H$), color channels (RGB), format, inference latency ($ms$), and hardware target (`mps`/`cuda`/`cpu`).
     - Includes an interactive raw JSON audit viewer with one-click clipboard copying.
  4. **High-Throughput Batch Results Gallery ([`BatchResultsGallery.tsx`](frontend/src/components/image-detection/BatchResultsGallery.tsx)):**
     - Overview KPI cards for total images, AI flagged, Real verified, average latency, and throughput in FPS.
     - Interactive filter tabs (`All`, `AI-Generated`, `Authentic Real`, `Errors`).
     - Responsive thumbnail card grid with expandable item inspection modal.
     - `Export Batch Audit (JSON)` button for generating compliance reports.
  5. **API Client & Platform Navigation Integration:**
     - Strongly typed contracts in [`frontend/src/types/image-detection.ts`](frontend/src/types/image-detection.ts).
     - Standardized async client functions (`detectImage`, `detectImageBase64`, `detectImageBatch`) in [`frontend/src/lib/api.ts`](frontend/src/lib/api.ts).
     - Added `/image-detection` link to primary [`Navbar.tsx`](frontend/src/components/layout/Navbar.tsx), home page card, and dashboard image tab.
- **Verification:** Run `python3 scripts/verify_sprint2_week5.py`, `pytest tests/test_image_interaction_components.py -v`, or `cd frontend && npm run build`.

### Week 6: Advanced Forensic Evidence Inspection, Threshold Calibration, and Audit Certification (Task 4)
- **The Problem:** In legal, journalistic, and institutional forensic investigations, a binary label ("AI" vs "Real") with fixed default $\tau = 0.5$ is insufficient. Analysts must dynamically calibrate detection sensitivity, isolate individual color channels and frequency textures to pinpoint latent diffusion grid irregularities, inspect cryptographic evidence fingerprints, and generate printable chain-of-custody compliance certificates.
- **Our Forensic Interaction Suite:**
  1. **Interactive Decision Boundary & Threshold Controller ([`DecisionBoundaryController.tsx`](frontend/src/components/image-detection/DecisionBoundaryController.tsx)):**
     - Dynamic threshold slider $\tau \in [0.10, 0.90]$ with step $0.01$ and operational presets (`High Sensitivity 0.35`, `Balanced Baseline 0.50`, `High Specificity 0.75`).
     - Real-time margin calculation ($\Delta = |P(AI) - \tau|$) and calibrated confidence tiering:
       - *High-Confidence Synthetic Generation* ($P \ge 0.85$)
       - *Synthetic Diffusion Traces Detected* ($P \ge \tau \land \Delta \ge 0.05$)
       - *Borderline Ambiguous Evidence Zone* ($\Delta < 0.05$)
       - *Plausible Natural Photographic Capture* ($P < \tau \land \Delta \ge 0.05$)
       - *High-Confidence Natural Optical Sensor* ($P \le 0.15$)
  2. **Multi-Channel Forensic Evidence Visualizer ([`ForensicEvidenceViewer.tsx`](frontend/src/components/image-detection/ForensicEvidenceViewer.tsx)):**
     - In-browser HTML5 Canvas decomposition of evidence into 6 forensic view domains:
       - *Full RGB Color Domain* with zoom levels (100%, 150%, 200%).
       - *Luminance (Y)* channel ($Y = 0.299R + 0.587G + 0.114B$) exposing lighting inconsistencies.
       - *Spatial High-Pass Filter* revealing latent grid diffusion artifacts and compression blocks.
       - *Red, Green, Blue Chromatic Channels* isolating Bayer sensor pattern anomalies.
     - Real-time pixel coordinate HUD ($X, Y$) and RGB intensity probe under the cursor.
  3. **Printable Chain-of-Custody Audit Certificate ([`ForensicReportModal.tsx`](frontend/src/components/image-detection/ForensicReportModal.tsx)):**
     - Generates in-browser cryptographic **SHA-256 evidence fingerprint** using Web Crypto API (`crypto.subtle.digest`).
     - Formats formal investigation certificate with SKIT Department of CSE accreditation, investigator credentials (`Divisha Manak Bohra - 23ESKCA038`), hardware telemetry, and calibrated verdict.
     - One-click print/save as PDF (`window.print()`) and JSON audit log export.
  4. **Enhanced Batch Result Analytics ([`BatchResultsGallery.tsx`](frontend/src/components/image-detection/BatchResultsGallery.tsx)):**
     - Real-time filename search and dynamic batch threshold slider that re-classifies multi-image batches live.
     - Multi-criterion sorting (confidence high/low, latency, input order) and batch CSV/JSON manifest exports.
### Week 7: Final Sprint 2 Completion, API Gateway Routing & Master Verification (100% Milestone)
- **The Problem:** By Week 6, all model inference, batch collation, grouped evaluation, and forensic frontend components were built. However, the final sprint deliverable requires unified ecosystem integration (API Gateway synchronous proxy routing), automated end-to-end regression testing across all Form-2 tasks, formal individual work auditing with exact commit SHAs, and full test suite verification.
- **Our Final Sprint 2 Deliverables:**
  1. **API Gateway Synchronous Proxy Integration:**
     - Configured `IMAGE_SERVICE_URL` in [`services/api-gateway/app/core/config.py`](services/api-gateway/app/core/config.py) and linked container dependencies in [`docker-compose.yml`](docker-compose.yml).
     - Added direct proxy routes in [`services/api-gateway/app/api/detect.py`](services/api-gateway/app/api/detect.py):
       - `POST /api/v1/detect/image/direct`: Proxies multipart image upload to `image-service:8004`.
       - `POST /api/v1/detect/image/direct-batch`: Proxies batch multipart files with streaming aggregation.
       - `POST /api/v1/detect/image/direct-base64`: Proxies Base64 JSON payloads.
  2. **Frontend API Client Test Suite ([`frontend/src/lib/__tests__/image-api.test.ts`](frontend/src/lib/__tests__/image-api.test.ts)):**
     - 3 automated Vitest unit tests verifying multipart FormData encoding, Base64 JSON requests, batch item aggregation, and response schema contracts.
  3. **Master Sprint 2 Verification Suite ([`scripts/verify_sprint2_final.py`](scripts/verify_sprint2_final.py)):**
     - Comprehensive 8-stage verification pipeline validating the entire Sprint 2 milestone in a single command.
  4. **Master End-to-End Audit Suite ([`tests/test_sprint2_final_audit.py`](tests/test_sprint2_final_audit.py)):**
     - 12 comprehensive automated unit tests covering ResNet-18 model loading, preprocessing, Pydantic I/O contracts, batch collation, fault isolation, grouped evaluation metrics, threshold math, Canvas formulas, and Docker configurations.
  5. **Formal Individual Work Audit & Weekly Log:**
     - [`DIVISHA_MANAK_BOHRA_INDIVIDUAL_WORK_AUDIT.md`](DIVISHA_MANAK_BOHRA_INDIVIDUAL_WORK_AUDIT.md): Comprehensive forensic audit report of Divisha Manak Bohra's (23ESKCA038) individual contributions across Sprint 1 and Sprint 2.
     - [`docs/divisha-bohra/WEEKLY_PROGRESS_REPORT.md`](docs/divisha-bohra/WEEKLY_PROGRESS_REPORT.md): Official weekly log from Sprint 1 Week 1 through Sprint 2 Week 7 with exact Form-2 task mapping and commit SHAs.
- **Verification:** Run `python3 scripts/verify_sprint2_final.py`, `pytest tests/test_sprint2_final_audit.py -v`, or `cd frontend && npm test`.

---

## 📁 Source Code Files Created for Image Detection

| File Path | Description |
|---|---|
| [`src/image_detector/schemas.py`](src/image_detector/schemas.py) | Pydantic data models for single, batch, and grouped evaluation requests, metrics, and reports. |
| [`src/image_detector/preprocessing.py`](src/image_detector/preprocessing.py) | Decodes bytes/base64/PIL, normalizes to 3-channel RGB, 224x224 resize, ImageNet normalization. |
| [`src/image_detector/model.py`](src/image_detector/model.py) | ResNet-18 classifier architecture with hardware device detection (`mps`, `cuda`, `cpu`). |
| [`src/image_detector/service.py`](src/image_detector/service.py) | High-performance inference orchestrator with `predict()` and `predict_batch()`. |
| [`src/image_detector/evaluator.py`](src/image_detector/evaluator.py) | Grouped evaluation engine with multi-dimensional stratification, metric math, and reports. |
| [`src/image_detector/api.py`](src/image_detector/api.py) | FastAPI endpoints with 6-tier validation and batch support. |
| [`src/image_detector/__init__.py`](src/image_detector/__init__.py) | Clean exports for all image detection classes, evaluator, and exceptions. |
| [`services/image-service/app/main.py`](services/image-service/app/main.py) | Standalone microservice entrypoint running on port 8004. |
| [`services/image-service/Dockerfile`](services/image-service/Dockerfile) | Production Docker container configuration. |
| [`datasets/splits/manifest.csv`](datasets/splits/manifest.csv) | 132,000 image dataset manifest with 50/50 balanced splits. |
| [`scripts/evaluate_image_baseline.py`](scripts/evaluate_image_baseline.py) | Standalone script evaluating grouped manifest samples across generators and splits. |
| [`scripts/verify_sprint2_week1.py`](scripts/verify_sprint2_week1.py) | Standalone 6-check verification suite for Week 1 inference engine. |
| [`scripts/verify_sprint2_week2.py`](scripts/verify_sprint2_week2.py) | Standalone 8-check verification suite for Week 2 REST API & validation. |
| [`scripts/verify_sprint2_week3.py`](scripts/verify_sprint2_week3.py) | Standalone 8-check verification suite for Week 3 batch collation & throughput. |
| [`scripts/verify_sprint2_week4.py`](scripts/verify_sprint2_week4.py) | Standalone 8-check verification suite for Week 4 grouped evaluation. |
| [`docs/image_baseline_results.md`](docs/image_baseline_results.md) | Documented baseline metrics, confusion matrices, and generator breakdowns. |
| [`results/image_baseline_evaluation.json`](results/image_baseline_evaluation.json) | Exported machine-readable grouped evaluation metrics report. |
| [`tests/test_dataset_splits.py`](tests/test_dataset_splits.py) | 6 unit tests for dataset integrity and zero data leakage. |
| [`tests/test_image_inference_service.py`](tests/test_image_inference_service.py) | 9 unit tests for ResNet-18 inference, determinism, and formats. |
| [`tests/test_image_detection_api.py`](tests/test_image_detection_api.py) | 15 integration tests verifying all API responses and HTTP error codes. |
| [`tests/test_batch_processing.py`](tests/test_batch_processing.py) | 11 tests verifying batch collation, chunking, speedup, and fault isolation. |
| [`tests/test_grouped_image_evaluation.py`](tests/test_grouped_image_evaluation.py) | 11 tests verifying grouped evaluation, generator stratification, and scaling. |
| [`frontend/src/types/image-detection.ts`](frontend/src/types/image-detection.ts) | TypeScript interfaces for image detection responses, batch items, and upload states. |
| [`frontend/src/lib/api.ts`](frontend/src/lib/api.ts) | Frontend API client with `detectImage`, `detectImageBase64`, and `detectImageBatch`. |
| [`frontend/src/lib/__tests__/image-api.test.ts`](frontend/src/lib/__tests__/image-api.test.ts) | Vitest automated unit tests for image API client functions. |
| [`frontend/src/components/image-detection/ImageUploadDropzone.tsx`](frontend/src/components/image-detection/ImageUploadDropzone.tsx) | Multi-file drag-and-drop uploader with validation, preview queue, and sample loaders. |
| [`frontend/src/components/image-detection/VerdictGauge.tsx`](frontend/src/components/image-detection/VerdictGauge.tsx) | Radial SVG dial gauge displaying animated confidence and dual-probability distribution. |
| [`frontend/src/components/image-detection/ImageMetadataCard.tsx`](frontend/src/components/image-detection/ImageMetadataCard.tsx) | Technical forensic attributes display with resolution, channels, latency, and raw JSON export. |
| [`frontend/src/components/image-detection/BatchResultsGallery.tsx`](frontend/src/components/image-detection/BatchResultsGallery.tsx) | Batch results gallery with KPI cards, filter tabs, item inspection modal, and JSON audit export. |
| [`frontend/src/app/image-detection/page.tsx`](frontend/src/app/image-detection/page.tsx) | Full Next.js interactive image detection workbench with single and batch processing modes. |
| [`scripts/verify_sprint2_week5.py`](scripts/verify_sprint2_week5.py) | Standalone 8-check automated verification suite for Week 5 deliverables. |
| [`tests/test_image_interaction_components.py`](tests/test_image_interaction_components.py) | 8 automated unit tests verifying Week 5 schemas, components, and wiring. |
| [`frontend/src/components/image-detection/DecisionBoundaryController.tsx`](frontend/src/components/image-detection/DecisionBoundaryController.tsx) | Interactive threshold calibration slider with margin math, risk levels, and presets. |
| [`frontend/src/components/image-detection/ForensicEvidenceViewer.tsx`](frontend/src/components/image-detection/ForensicEvidenceViewer.tsx) | Multi-channel decomposition (RGB, Y, Red, Green, Blue, High-Pass) with zoom and probe HUD. |
| [`frontend/src/components/image-detection/ForensicReportModal.tsx`](frontend/src/components/image-detection/ForensicReportModal.tsx) | Cryptographic SHA-256 chain-of-custody audit certificate modal with printable styling. |
| [`scripts/verify_sprint2_week6.py`](scripts/verify_sprint2_week6.py) | Standalone 8-check automated verification suite for Week 6 deliverables. |
| [`tests/test_image_interaction_week6.py`](tests/test_image_interaction_week6.py) | 8 automated unit tests verifying Week 6 interactive modules, math, and certificates. |
| [`scripts/verify_sprint2_final.py`](scripts/verify_sprint2_final.py) | Master 8-check verification suite for final Sprint 2 completion (100%). |
| [`tests/test_sprint2_final_audit.py`](tests/test_sprint2_final_audit.py) | Master 12-test comprehensive audit suite validating all 4 Form-2 tasks. |
| [`DIVISHA_MANAK_BOHRA_INDIVIDUAL_WORK_AUDIT.md`](DIVISHA_MANAK_BOHRA_INDIVIDUAL_WORK_AUDIT.md) | Official comprehensive individual work audit and Form-2 evidence tracking. |
| [`docs/divisha-bohra/WEEKLY_PROGRESS_REPORT.md`](docs/divisha-bohra/WEEKLY_PROGRESS_REPORT.md) | Official individual weekly progress report from Sprint 1 Week 1 to Sprint 3 Week 1. |
| [`src/image_detector/ensemble.py`](src/image_detector/ensemble.py) | Sprint 3 Week 1 multi-model ensemble detector combining ResNet-18 and MobileNetV3 with weighted soft-voting fusion. |
| [`scripts/verify_sprint3_week1.py`](scripts/verify_sprint3_week1.py) | Standalone 8-stage automated verification suite for Sprint 3 Week 1 deliverables. |
| [`tests/test_image_ensemble.py`](tests/test_image_ensemble.py) | 11 automated unit tests verifying multi-model ensemble initialization, soft-voting math, consensus metrics, and batch chunking. |



---

# Member 2: Aryansh Agarwal (`23ESKCA021`)

## Sprint 1 — Frontend Architecture & Text Dataset Preparation
*User Story: Preparing text data and frontend architecture*

### 📌 Milestone Overview
- **Form-2 Task 1:** *Implementing core frontend architecture and preparing the Robust AI Detection (RAID) text benchmark.*

### 📁 Deliverables & Architecture

| Component | Path | Description |
|---|---|---|
| **Frontend Foundation** | [`frontend/`](frontend/) | Next.js 16 (App Router), TypeScript, Tailwind CSS, Axios API client. |
| **UI & Layout** | [`frontend/src/components/`](frontend/src/components/) | Reusable `Navbar`, `Footer`, `UploadDropzone`, `JobStatusCard`, `Button`, `Modal`, `LoadingSpinner`. |
| **Application Pages** | [`frontend/src/app/`](frontend/src/app/) | Initial routes: `/`, `/login`, `/register`, `/dashboard`, `/health`. |
| **Text Data Pipeline** | [`scripts/prepare_text_dataset.py`](scripts/prepare_text_dataset.py) | Streams HF `liamdugan/raid`, balances classes, generates text manifest. |
| **Text Manifest** | [`datasets/splits/text_manifest.csv`](datasets/splits/text_manifest.csv) | Final 20,000-record text split (80/10/10). |

### 🗂️ Dataset Sources & Organisation
- 10,000 human-written samples, 10,000 AI-generated samples across 11 generators (ChatGPT, Cohere, LLaMA, Mistral, GPT-4, etc.).
- 80/10/10 split: Train (16,000), Validation (2,000), Test (2,000).

---

## Sprint 2 — Part 2: Text-Service Integration
*User Story: Integrating text detection microservice, API Gateway proxy routing, and test coverage*

### 📌 Milestone Overview
- **Form-2 Task 2:** *Integrating the standalone text detection service into the platform architecture, establishing gateway proxy routing, containerization orchestration, and automated unit testing.*

### 📁 Deliverables & Architecture

| Component | Path | Description |
|---|---|---|
| **API Gateway Proxy Route** | [`services/api-gateway/app/api/detect.py`](services/api-gateway/app/api/detect.py) | Proxies incoming `POST /api/v1/detect/text` requests directly to `services/text-service` with rate limiting, error propagation, and HTTP status code handling. |
| **Gateway Settings** | [`services/api-gateway/app/core/config.py`](services/api-gateway/app/core/config.py) | Configurable `TEXT_SERVICE_URL` environment setting for microservice discovery. |
| **Text Detection Microservice** | [`services/text-service/`](services/text-service/) | Standalone FastAPI microservice wrapping pretrained `microsoft/deberta-v3-base` model on port 8007 with `/detect` and `/health` endpoints. |
| **I/O Schema Specification** | [`services/text-service/app/schemas.py`](services/text-service/app/schemas.py) | Strictly typed `TextDetectionRequest` and `TextDetectionResponse` (`label: Literal["ai", "human"]`, `confidence: float`, `model_version: str`). |
| **Automated Unit Tests** | [`services/text-service/tests/test_predict.py`](services/text-service/tests/test_predict.py) | Pytest test suite validating `/detect` interface contract compliance for human and AI text samples. |
| **Gateway Unit Tests** | [`tests/unit/test_api_gateway_text.py`](tests/unit/test_api_gateway_text.py) | Unit tests verifying proxy routing, empty input validation (400), and service unavailability handling (503). |
| **Container Orchestration** | [`docker-compose.yml`](docker-compose.yml) | Integrated `text-service` (port `8007:8007`) in `forensics_net` bridge network with `api-gateway` dependency linkage. |

---

## Sprint 2 — Part 3: Text Detection UI Wiring
*User Story: Connecting frontend text detection interface to real API Gateway endpoint*

### 📌 Milestone Overview
- **Form-2 Task 3:** *Connecting the previously scaffolded Next.js text detection UI to the live backend API Gateway endpoint, replacing mock simulation with real asynchronous inference requests, client-side adapter normalization, and comprehensive error handling.*

### 📁 Deliverables & Architecture

| Component | Path | Description |
|---|---|---|
| **API Client Integration** | [`frontend/src/lib/api.ts`](frontend/src/lib/api.ts) | Added `detectText(text: string)` function with client-side adapter transforming backend response into `DetectionVerdict`. |
| **Page Component Wiring** | [`frontend/src/app/text-detection/page.tsx`](frontend/src/app/text-detection/page.tsx) | Replaced mock with real `detectText` invocation inside `try/catch/finally` lifecycle. |
| **Error Handling & Feedback** | [`frontend/src/app/text-detection/page.tsx`](frontend/src/app/text-detection/page.tsx) | Integrated `FormAlert` displaying categorized error states (HTTP 400 validation, HTTP 503 service unavailable, general failures). |
| **Canonical Endpoint** | `POST /api/v1/detect/text` | Connected frontend requests to API Gateway's canonical route. |

### Sprint 2 - Part 3 hardening (rate-limit handling, model version display, adapter tests)
*User Story: Hardening text detection frontend with rate-limit feedback, model transparency, and adapter test suite*

#### 📌 Hardening Overview
- **HTTP 429 Rate-Limit UX:** Added user-facing rate-limit handling in `TextDetectionPage` ([`frontend/src/app/text-detection/page.tsx`](frontend/src/app/text-detection/page.tsx)) mapping HTTP 429 Too Many Requests (30 requests/minute API Gateway limit) to an explicit `FormAlert` warning.
- **Model Version Transparency:** Extended `DetectionVerdict` schema and `detectText()` adapter to forward `model_version`, rendering a subtle monospace model identifier in `VerdictDisplay` ([`frontend/src/components/text-detection/VerdictDisplay.tsx`](frontend/src/components/text-detection/VerdictDisplay.tsx)).
- **Adapter Unit Tests (Vitest):** Added comprehensive test suite ([`frontend/src/lib/__tests__/api.test.ts`](frontend/src/lib/__tests__/api.test.ts)) with mocked Axios testing AI/Human classification mappings, confidence & model version pass-through, and Axios HTTP 429 error propagation.
- **Automated Test Script:** Added `npm test` script in [`frontend/package.json`](frontend/package.json) with non-zero exit on failure.

---

## Sprint 3 — Part 1: Fine-tuning pipeline (text)
*User Story: Building and smoke-testing a reproducible fine-tuning pipeline for the text detection model (DeBERTa-v3)*

### 📌 Milestone Overview
- **Form-2 Sprint 3 Task 1:** *Developing a reproducible, device-agnostic fine-tuning pipeline for sequence classification (`microsoft/deberta-v3-base`), preparing training scripts with metrics evaluation (Accuracy and Macro F1), setting up a GPU Colab notebook for cloud execution, configuring serving hooks with default fallback, and validating execution invariants via smoke tests.*

### 📁 Deliverables & Architecture

| Component | Path | Description |
|---|---|---|
| **Fine-Tuning Script** | [`services/text-service/training/finetune.py`](services/text-service/training/finetune.py) | CLI training pipeline using HuggingFace `Trainer`, explicit label mapping (`0: human`, `1: ai`), device-agnostic runtime (CUDA/MPS/CPU), metric computation, and `metrics.json` export. |
| **Training Dependencies** | [`services/text-service/training/requirements-train.txt`](services/text-service/training/requirements-train.txt) | Pinned training requirements for `transformers`, `datasets`, `evaluate`, `scikit-learn`, `accelerate`, and `torch`. |
| **Google Colab Notebook** | [`notebooks/text_finetune_colab.ipynb`](notebooks/text_finetune_colab.ipynb) | Clean GPU-accelerated training notebook cloning the repo, installing dependencies, running fine-tuning on GPU, and exporting compressed model weights. |
| **Model Serving Hook** | [`services/text-service/app/core/model.py`](services/text-service/app/core/model.py) | Dynamic `MODEL_PATH` environment hook loading fine-tuned weights or safely falling back to pretrained `microsoft/deberta-v3-base`. |
| **Environment Configuration** | [`services/text-service/.env.example`](services/text-service/.env.example) | Documented `MODEL_PATH` variable for local inference deployment. |
| **Fallback Test Suite** | [`services/text-service/tests/test_predict.py`](services/text-service/tests/test_predict.py) | Unit test validating default model fallback and inference integrity when `MODEL_PATH` is unset. |
| **Pipeline Documentation** | [`docs/text_finetuning.md`](docs/text_finetuning.md) | Comprehensive technical guide covering dataset partitions, hyperparameters, execution modes, and serving hand-off. |

---

## Sprint 3 — Part 2: Dataset audit and unseen split
*User Story: Auditing the text dataset for label balance, sequence length, and data leakage, and constructing an honest out-of-domain unseen holdout split*

> [!NOTE]
> **Training Status:** Plainly stated, **NO training has been run**. The audit and holdout partitioning establish rigorous data hygiene, quantify baseline data leakage, and prepare an honest "unseen" test benchmark before any future fine-tuning occurs.

### 📌 Milestone Overview
- **Form-2 Sprint 3 Task 2:** *Auditing the RAID text manifest (`text_manifest.csv`) for class balance, token sequence lengths, cross-split duplicate leakage, and generator distribution; implementing the `--holdout-generator` and `--holdout-domain` partitioning pipeline in `scripts/prepare_text_dataset.py`; generating the separate unseen test manifest (`text_holdout_test.csv`); updating `finetune.py` with holdout evaluation hooks; and validating data partition invariants via automated unit tests.*

### 📁 Deliverables & Architecture

| Component | Path | Description |
|---|---|---|
| **Dataset Audit Script** | [`scripts/audit_text_dataset.py`](scripts/audit_text_dataset.py) | Standalone script computing counts per split/label, word length statistics (mean, median, 5th/95th percentiles), exact duplicates, normalized duplicates, and 3-gram Jaccard near-duplicates. |
| **Comprehensive Audit Report** | [`docs/text_dataset_audit.md`](docs/text_dataset_audit.md) | Structured markdown report detailing sequence length distributions, generator stratification flaws from Sprint 1, and cross-split leakage metrics. |
| **Holdout Partitioning Pipeline** | [`scripts/prepare_text_dataset.py`](scripts/prepare_text_dataset.py) | Enhanced data preparation script adding `--holdout-generator`, `--holdout-domain`, and `--input-manifest` to cleanly isolate unseen generative models into a dedicated test set while preserving default streaming behavior. |
| **Unseen Holdout Test Manifest** | [`datasets/splits/text_holdout_test.csv`](datasets/splits/text_holdout_test.csv) | Dedicated holdout test split containing 1,820 balanced samples (910 held-out `chatgpt` AI samples and 910 non-leaking human controls) with zero representation in `train` or `val`. |
| **Holdout Evaluation Hook** | [`services/text-service/training/finetune.py`](services/text-service/training/finetune.py) | Extended training script with `--holdout-manifest-path`, `--train-file`, and `--val-file` options to evaluate fine-tuned checkpoints on unseen holdout datasets and record `holdout_accuracy` and `holdout_macro_f1` in `metrics.json`. |
| **Audit & Holdout Test Suites** | [`tests/test_text_dataset_audit.py`](tests/test_text_dataset_audit.py), [`tests/test_text_holdout_split.py`](tests/test_text_holdout_split.py) | Automated unit tests verifying duplicate detection, length statistics calculation, holdout generator isolation, 50/50 balance, single-domain validation, and CLI argument parsing. |

### 📊 Dataset Audit Findings & Leakage Summary
- **Total Records:** 20,000 rows (`train`: 16,000, `val`: 2,000, `test`: 2,000) with exact 50% Human (`label=0`) and 50% AI (`label=1`) balance across all splits.
- **Word Length Statistics:** Overall Mean = 178.33 words, Median = 161.0, 5th percentile = 84.0, 95th percentile = 364.0 (Human: Mean = 175.05, Median = 171.0; AI: Mean = 181.62, Median = 137.0).
- **Exact Cross-Split Leakage:** 99 exact text duplicates between `train` and `val`; 79 between `train` and `test` (174 unique train texts leak into validation or test). 100% of exact leakage occurs in the Human class due to repeated source abstracts in the RAID corpus.
- **Near-Duplicate Leakage (3-gram Jaccard >= 0.85):** 618 validation samples (30.9%) and 607 test samples (30.4%) have >= 85% token overlap with training texts, highlighting why an isolated unseen holdout test set is essential for honest evaluation.
- **Generator Allocation Flaw Identified:** Sprint 1 AI records were split sequentially without shuffling, concentrating generators across splits (`train`: 9 generators, `val`: `mistral-chat` and `mpt`, `test`: `mpt` and `mpt-chat`). Holdout partitioning resolves this by stratifying remaining generators across train, val, and test.

---

# Team Lead: Dev Khandelwal (`23ESKCA035`)

## Sprint 1 — Foundation & Infrastructure
*User Story: Setting up backend infrastructure*

Detailed Sprint 1 documentation and architecture available in [`docs/dev-khandelwal/SPRINT_1_STATUS.md`](docs/dev-khandelwal/SPRINT_1_STATUS.md).

### 📁 Backend Microservices & Infrastructure
- **API Gateway:** [`services/api-gateway/`](services/api-gateway/) (FastAPI, reverse proxy, upload pipeline, MinIO, RabbitMQ dispatch, `/api/v1/detect/audio`).
- **Auth Service:** [`services/auth-service/`](services/auth-service/) (FastAPI, JWT authentication, Argon2 hashing, Redis rate limiter).
- **Stub Consumer:** [`services/stub-consumer/`](services/stub-consumer/) (Asynchronous RabbitMQ message processing worker).
- **Database & Migrations:** [`shared/db/`](shared/db/) (PostgreSQL models, Alembic migrations for Users, Jobs, Reports).
- **Orchestration:** [`docker-compose.yml`](docker-compose.yml) (PostgreSQL, RabbitMQ, Redis, MinIO, microservices).

## Sprint 2 — AASIST-L Audio Detection & Worker (`COMPLETE — 100%`)
- **Audio Preprocessing:** [`services/audio-service/app/services/audio_preprocessor.py`](services/audio-service/app/services/audio_preprocessor.py) (16 kHz mono standardization, 64,600-sample tiling/cropping, container decode fallback).
- **Model Integration:** [`services/audio-service/app/services/audio_detector.py`](services/audio-service/app/services/audio_detector.py) (Pretrained `AASIST-L` with env-var paths and graceful degraded HTTP 503 mode).
- **Baseline ASVspoof 2019 LA Benchmark:** Verified **EER = 0.992%** across 71,237 evaluation utterances ([`results/asvspoof_baseline_metrics.json`](results/asvspoof_baseline_metrics.json)).

## Sprint 3 — Threshold Calibration, Generalisation & Resilience (`COMPLETE — 100%`)
- **Decision Threshold Calibrator:** [`services/audio-service/app/services/threshold_calibrator.py`](services/audio-service/app/services/threshold_calibrator.py) — 3 operating profiles (`balanced` τ=1.7633, `high_security` τ=2.4, `forensic` τ=0.8) + temperature-scaled probabilities (`T = 1.5`), wired across `audio-service` (`/internal/threshold`) and API Gateway (`POST /api/v1/detect/audio?threshold_mode=`, `GET /api/v1/detect/audio/thresholds`).
- **ASVspoof 2019 LA Optimization & Plots:** Verified **EER = 0.9917%** (≤ 1.0% target) & `ROC-AUC = 0.999196` on 71,237 samples, cutting spoof FAR **4.7×** over uncalibrated argmax ([`docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md`](docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md), [`docs/figures/audio_det_roc_curves.png`](docs/figures/audio_det_roc_curves.png)).
- **Generalisation & In-the-Wild Stress Study:** Evaluated all 13 unseen `A07–A19` systems + 6 real `AASIST-L.pth` acoustic channels (`Clean`, `8 kHz Telephony`, `MP3`, `OGG`, `SNR 15 dB Noise`, `Consumer Gain/Clipping`) in [`docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md`](docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md) and [`results/audio_in_the_wild_metrics.json`](results/audio_in_the_wild_metrics.json).
- **Resilience & E2E Verification:** Hardened retry exponential back-off, `asyncio.wait_for` timeouts, and explicit bound `forensics.dlx` / `forensics.audio.dlx` dead-letter routing in [`services/audio-service/app/services/queue_consumer.py`](services/audio-service/app/services/queue_consumer.py), with full verification via [`scripts/verify_sprint3_final_audio.py`](scripts/verify_sprint3_final_audio.py) and [`tests/e2e/verify_audio_pipeline.py`](tests/e2e/verify_audio_pipeline.py).

---

## 🚀 Execution & Verification Instructions

### 1. Install Dependencies
```bash
# Core & Deep Learning dependencies
pip install -r requirements.txt

# Node dependencies (Frontend & Auth UI)
cd frontend && npm install && cd ..
```

### 2. Run Sprint 2 Verification Suites (Weeks 1, 2, 3 & 4)
```bash
# Week 1: Standalone inference engine verification
python3 scripts/verify_sprint2_week1.py
pytest tests/test_image_inference_service.py -v

# Week 2: Standalone API & strict validation verification
python3 scripts/verify_sprint2_week2.py
pytest tests/test_image_detection_api.py -v

# Week 3: Standalone batch-processing logic & throughput verification
python3 scripts/verify_sprint2_week3.py
pytest tests/test_batch_processing.py -v

# Week 4: Grouped input sample testing & baseline evaluation
python3 scripts/verify_sprint2_week4.py
python3 scripts/evaluate_image_baseline.py
pytest tests/test_grouped_image_evaluation.py -v

# Week 5: Image upload and result interaction components
python3 scripts/verify_sprint2_week5.py
pytest tests/test_image_interaction_components.py -v

# Week 6: Advanced evidence inspection, threshold calibration & certificates
python3 scripts/verify_sprint2_week6.py
pytest tests/test_image_interaction_week6.py -v

# Week 7 (Final Milestone): Master Sprint 2 Verification & Full Audit
python3 scripts/verify_sprint2_final.py
pytest tests/test_sprint2_final_audit.py -v
cd frontend && npm test && npm run build && cd ..

# Run all 94 unit & integration tests across Sprint 1 & Sprint 2
pytest tests/ -v
```


### 3. Run Sprint 1 Verification Suites
```bash
# Image dataset splits and partition invariants
python3 scripts/verify_sprint1_splits.py
pytest tests/test_dataset_splits.py -v

# Frontend auth verification
node scripts/verify_auth_components.mjs
```

### 4. Run the Standalone Image Detection Server
```bash
python3 services/image-service/app/main.py
```
Open **[http://127.0.0.1:8004/docs](http://127.0.0.1:8004/docs)** in your browser for the interactive Swagger UI.

### 5. Code Quality & Formatting
```bash
ruff check src/ scripts/ tests/ services/image-service/
```
