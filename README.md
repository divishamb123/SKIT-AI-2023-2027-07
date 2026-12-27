# Multi-Model AI System for Detecting AI-Generated Content (Text, Image & Audio)

**Project ID:** `SKIT/AI/2023-2027/07`  
**Department:** Computer Science & Engineering (Artificial Intelligence)  
**Institution:** Swami Keshvanand Institute of Technology, Management & Gramothan (SKIT), Jaipur  
**Academic Year:** 2026–27 (Phase-II, 7th Semester)  

| Team member | Work |
|---|---|
| Dev Khandelwal (`23ESKCA035`), Team Lead | [Backend and audio detection](#team-lead-dev-khandelwal-23eskca035) |
| Divisha Manak Bohra (`23ESKCA038`) | [Image detection, image page and login screens](#member-1-divisha-manak-bohra-23eskca038) |
| Aryansh Agarwal (`23ESKCA021`) | [Website and text detection](#member-2-aryansh-agarwal-23eskca021) |

The website takes a text, an image or a sound file and shows how likely it is to be AI-generated. A result is a hint, never proof. How the parts work together: [`docs/architecture.md`](docs/architecture.md).

## Where Everything Is Stored

| Folder | Contents |
|---|---|
| [`frontend/`](frontend/) | Website: pages in `src/app/`, shared parts in `src/components/`, API client in `src/lib/` |
| [`services/`](services/) | One folder per service: `api-gateway`, `auth-service`, `text-service`, `image-service`, `audio-service`, and `stub-consumer` (image job worker) |
| [`src/image_detector/`](src/image_detector/) | Image detection code used by `image-service` |
| [`shared/`](shared/) | Database tables and data formats used by several services |
| [`config/`](config/) | Tuned settings of the image detectors |
| [`scripts/`](scripts/) | Scripts that prepare data, train, tune, test and check. The name says which: text, image or audio |
| [`datasets/splits/`](datasets/splits/) | Lists of the training, tuning and test items. The images and texts themselves are not in Git |
| [`results/`](results/) | Measured scores in `text/`, `image/` and `audio/` |
| [`docs/`](docs/) | Results and guides, figures in `figures/`, one work report per member in `work-reports/` |
| [`tests/`](tests/) | Image, data and text tests; gateway, audio and database tests in `unit/`; checks of the running system in `e2e/` |
| [`weekly_reports/`](weekly_reports/) | Form-3 reports, written automatically every week by `generate_report.py` |
| `checkpoints/`, `models/` | Model weights, not in Git |

## Run the Project

**1. Install**
```bash
pip install -r requirements.txt
pip install -r services/image-service/requirements.txt
cd frontend && npm install && cd ..
```

**2. Get the models.** Without its model a detector answers `503` and gives no result.

| Detector | How to get it |
|---|---|
| Image | `python3 scripts/download_image_weights.py` (about 620 MB, checked by SHA-256) |
| Audio | commands in [`MODEL_SETUP.md`](docs/dev-khandelwal/MODEL_SETUP.md) (0.4 MB) |
| Text | trained with the commands in [`text_finetuning.md`](docs/text_finetuning.md) |

**3. Start the image service and the website,** each in its own terminal:
```bash
python3 services/image-service/app/main.py
```
```bash
cd frontend && npm run dev
```
Open [localhost:3000/image-detection](http://localhost:3000/image-detection) and upload a PNG, JPEG or WEBP image of at least 64×64 pixels and at most 15 MB. The API can be tried at [127.0.0.1:8004/docs](http://127.0.0.1:8004/docs). The full system starts with `docker compose up`, after `.env.example` is copied to `.env` and the passwords are set. The containers have not been built and started together yet.

**4. Test**
```bash
python3 -m pytest
python3 scripts/verify_image_module.py
cd frontend && npm test && npm run build && cd ..
ruff check .
```

---

# Member 1: Divisha Manak Bohra (`23ESKCA038`)

Official role and timeline: [work report](docs/work-reports/divisha_manak_bohra.md).

## Sprint 1 — Data Preparation & Interface (03-Aug-2026 to 20-Sep-2026)

| Form-2 task | What was built | Status |
|---|---|---|
| Collecting and organising image datasets for real/AI-generated classification | 132,000 images from CIFAKE and GenImage, listed in [`manifest.csv`](datasets/splits/manifest.csv) | Completed |
| Creating balanced train, validation and test splits | 90,000 training, 10,000 validation, 20,000 test and 12,000 holdout images, each half real and half AI | Completed |
| Designing login and registration interface components | Input fields, buttons, cards, password rules and messages in [`components/ui`](frontend/src/components/ui) and [`components/auth`](frontend/src/components/auth) | Completed |
| Building responsive authentication screens and handling representative form states | [`/login`](frontend/src/app/(auth)/login/page.tsx) and [`/register`](frontend/src/app/(auth)/register/page.tsx). The session is kept in cookies that page scripts cannot read | Completed |

No file is in two parts. CIFAKE itself repeats some pictures: 513 training images match a validation or test image, so they are dropped before training.

## Sprint 2 — Baseline Detection Service (21-Sep-2026 to 08-Nov-2026)

| Form-2 task | What was built | Status |
|---|---|---|
| Developing an image inference service with a defined input/output interface | A ResNet-18 baseline ([`model.py`](src/image_detector/model.py)), the service ([`service.py`](src/image_detector/service.py)) and its API ([`api.py`](src/image_detector/api.py)) on port 8004 | Completed |
| Designing batch-processing logic for multiple image inputs | Up to 32 images per request. A broken image is reported and the others are still scored | Completed |
| Testing image inference using grouped input samples | Results by class, split and generator: [`image_baseline_results.md`](docs/image_baseline_results.md) | Completed |
| Designing image upload and result interaction components | [`/image-detection`](frontend/src/app/image-detection/page.tsx): upload, result, threshold slider, channel viewer, batch gallery and printable report | Completed |

The baseline is right on 98.4% of 20,000 CIFAKE test images, but it flags 92% of 500 real GenImage photos as AI. Sprint 3 therefore uses other detectors.

## Sprint 3 — Accuracy Optimisation (09-Nov-2026 to 31-Dec-2026)

| Form-2 task | What was built | Status |
|---|---|---|
| Building and tuning a model ensemble for improved reliability | Three published detectors joined into one score ([`ensemble.py`](src/image_detector/ensemble.py)) and tuned on 2,400 images ([`tune_image_ensemble.py`](scripts/tune_image_ensemble.py)) | Completed |
| Testing generalisation on unseen image generators | 9,600 GenImage images and 2,498 newer images from another source ([results](docs/image_results.md)) | Completed |
| Tuning classification thresholds using sample test sets | Five threshold profiles in [`image_ensemble.json`](config/image_ensemble.json) | Completed |

**Results at the default threshold**

| Test images | Mean AUROC | Real photos flagged as AI | AI images found |
|---|---|---|---|
| GenImage: Stable Diffusion, Midjourney, BigGAN | 0.986 | 5.4% | 100.0%, 97.5%, 80.0% |
| OpenFakeTiny: newer generators and Reddit | 0.809 | **22.6%** | 63.4% overall; only 8.5% for FLUX.2 |

A third detector was added on 27 December 2026. Before it, these images gave 0.971 with 6.9% flagged and 0.679 with 26.1% flagged.

**Known limits:** the detector is much weaker on new generators and on photos from Reddit, and it cannot judge very small images. Many correct answers are shown with low certainty because the three detectors disagree. All limits are in the [results](docs/image_results.md).

**The queued route** (upload, wait in the queue, get scored, read the result) was run with real PostgreSQL, Redis, RabbitMQ and MinIO, without Docker, on 26 December 2026 with the earlier two detectors.

**Correction (December 2026):** earlier versions of this repository reported 98.8% accuracy from a ResNet-18 and MobileNetV3 ensemble. That figure was measured on training images and has been withdrawn.

---

# Member 2: Aryansh Agarwal (`23ESKCA021`)

## Sprint 1 — Website Structure and Text Data

| Part | Where | Description |
|---|---|---|
| **Website** | [`frontend/`](frontend/) | Next.js 16, TypeScript, Tailwind CSS and an Axios API client. |
| **Layout and shared parts** | [`frontend/src/components/`](frontend/src/components/) | Navigation bar, footer, buttons and cards. |
| **First pages** | [`frontend/src/app/`](frontend/src/app/) | `/`, `/login`, `/register`, `/dashboard`, `/health`. |
| **Text data** | [`scripts/prepare_text_dataset.py`](scripts/prepare_text_dataset.py) | Loads the public RAID benchmark and writes [`text_manifest.csv`](datasets/splits/text_manifest.csv). |

The Sprint 1 manifest has 10,000 human texts and 10,000 AI texts from 11 models, all scientific abstracts (16,000 training, 2,000 validation, 2,000 test). It is **not** used for the trained model, because its test texts leak into training; see Sprint 3, Part 2.

---

## Sprint 2 — Text Service and Text Page

| Part | Where | Description |
|---|---|---|
| **Text service** | [`services/text-service/`](services/text-service/) | FastAPI service on port 8007 with `/detect` and `/health`. |
| **Gateway route** | [`detect.py`](services/api-gateway/app/api/detect.py) | `POST /api/v1/detect/text`, at most 30 requests per minute. `400` for empty text, `503` when the service or its model is not available. |
| **Text page** | [`text-detection/page.tsx`](frontend/src/app/text-detection/page.tsx) | Sends the text to the gateway and shows the score, the model version and a message for each kind of error. |
| **Tests** | [`test_predict.py`](services/text-service/tests/test_predict.py), [`test_api_gateway_text.py`](tests/unit/test_api_gateway_text.py), [`api.test.ts`](frontend/src/lib/__tests__/api.test.ts) | Service, gateway and website client. They use a stand-in for the neural network. |

In Sprint 2 the model was untrained, so its answers were guesses. It was trained in Sprint 3, Part 3.

---

## Sprint 3 — Part 1: Training Script

| Part | Where | Description |
|---|---|---|
| **Training** | [`finetune.py`](services/text-service/training/finetune.py) | Trains DeBERTa-v3-base on a GPU or CPU and writes accuracy and macro F1 to `metrics.json`. |
| **Loading the model** | [`model.py`](services/text-service/app/core/model.py) | Loads the trained weights and their threshold. Without them the service answers `503`. |

---

## Sprint 3 — Part 2: Check of the Sprint 1 Data

[`scripts/audit_text_dataset.py`](scripts/audit_text_dataset.py) checked the Sprint 1 manifest and found three faults ([full audit](docs/text_dataset_audit.md)):

- **Shared texts:** 174 training texts also appear in the validation or test part.
- **Near copies:** 30.9% of the validation texts and 30.4% of the test texts nearly repeat a training text.
- **Uneven AI models:** training has 9 of the 11 models; the test part has only `mpt` and `mpt-chat`.

**Correction (26 December 2026):** the "unseen" holdout file made in this part was not unseen. All 1,820 of its rows were copies from the manifest, 1,659 of them from the training part. It has been removed, and Part 3 uses a new split.

---

## Sprint 3 — Part 3: Trained model and tests on unseen texts
*User Story: Fine-tuning the text model, tuning its threshold and testing it on unseen texts*

The model was trained on 11,708 RAID texts on an Apple M4 laptop. The threshold (0.8977) was chosen on the validation part only.

| Texts | Accuracy | AUROC | Human texts marked as AI | AI texts missed |
|---|---|---|---|---|
| New documents, topics known from training | 94.4% | 0.990 | 4.5% | 6.7% |
| Unseen AI model (ChatGPT) | 96.6% | 0.997 | 4.5% | 0.4% |
| Test texts cut to 50 words | 87.7% | 0.945 | 14.5% | 10.0% |
| Unseen topic (reviews) | **64.1%** | 0.926 | **70.2%** | 1.6% |

**Known limits:** the model often marks human texts as AI when the topic is new to it, and short texts are harder. The `/text-detection` page says so.

| Component | Path |
|---|---|
| **Results, limits and commands** | [`docs/text_finetuning.md`](docs/text_finetuning.md) |
| **Data set and split** | [`scripts/build_text_finetune_dataset.py`](scripts/build_text_finetune_dataset.py), [`datasets/splits/text_finetune_split.csv`](datasets/splits/text_finetune_split.csv) |
| **Threshold and tests** | [`scripts/evaluate_text_finetuned.py`](scripts/evaluate_text_finetuned.py), [`results/text/text_finetuned_evaluation.json`](results/text/text_finetuned_evaluation.json) |

The weights (738 MB) are not in Git. After a fresh clone the text page shows "no trained model" until the training commands in the guide have been run.

---

# Team Lead: Dev Khandelwal (`23ESKCA035`)

Tasks, commits and corrections: [work report](docs/work-reports/dev_khandelwal.md).

## Sprint 1 — Backend

| Part | Where | Description |
|---|---|---|
| **API gateway** | [`services/api-gateway/`](services/api-gateway/) | Uploads, jobs, and the routes to the detectors. |
| **Login service** | [`services/auth-service/`](services/auth-service/) | bcrypt passwords, JWT in cookies, refresh tokens in Redis, request limits. |
| **Image job worker** | [`services/stub-consumer/`](services/stub-consumer/) | Takes image jobs from the queue and sends them to the image service. |
| **Database** | [`shared/db/`](shared/db/) | Users, jobs and reports ([tables](docs/database.md)). |
| **Containers** | [`docker-compose.yml`](docker-compose.yml) | PostgreSQL, RabbitMQ, Redis, MinIO and all services. Not built and started together yet. |

## Sprint 2 — Audio Detection

| Part | Where | Description |
|---|---|---|
| **Preprocessing** | [`audio_preprocessor.py`](services/audio-service/app/services/audio_preprocessor.py) | Converts to 16 kHz mono and to 64,600 samples (about 4 seconds). Only the first 4 seconds of a longer clip are scored. |
| **Model** | [`audio_detector.py`](services/audio-service/app/services/audio_detector.py) | AASIST-L with the published weights. It was not trained in this project. |
| **Worker** | [`queue_consumer.py`](services/audio-service/app/services/queue_consumer.py) | Takes audio jobs from the queue, with timeouts and up to three retries. |
| **Baseline** | [`asvspoof_baseline_metrics.json`](results/audio/asvspoof_baseline_metrics.json) | Equal error rate 0.992% on 71,237 ASVspoof 2019 LA clips. |

## Sprint 3 — Thresholds and Tests on Other Recordings

- **Three thresholds:** `balanced` (1.7633), `high_security` (2.4) and `forensic` (0.8), chosen on ASVspoof 2019. The balanced one misses 1.0% of the fakes there and marks 1.0% of real voices as fake ([error rates](docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md)).
- **Failed jobs** go to a separate queue instead of being lost.
- **API:** [`AUDIO_API_CONTRACT.md`](docs/dev-khandelwal/AUDIO_API_CONTRACT.md).

**The detector works only on recordings like ASVspoof 2019** ([full study](docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md)):

| Recordings | Equal error rate | Real voices marked as fake |
|---|---|---|
| ASVspoof 2019 LA | 0.99% | 1.0% |
| In-the-Wild (2,000 clips) | 44.8% | **86.7%** |
| ASVspoof 5 (2,000 clips) | 36.3% | **97.1%** |

Noise is also a problem: with 15 dB of added noise, 83% of 65 real ASVspoof 2019 clips were marked as fake. The `/audio-detection` page warns about this.

### Run and Check the Audio Part
1. Download the weights with the commands in [`MODEL_SETUP.md`](docs/dev-khandelwal/MODEL_SETUP.md). Without them the service answers `503`.
2. Copy [`.env.example`](.env.example) to `.env`, set the passwords, and start the services:
   ```bash
   docker compose up -d postgres rabbitmq redis minio init-db audio-service api-gateway
   ```
3. Start the website (`cd frontend && npm run dev`) and open [`/audio-detection`](http://localhost:3000/audio-detection). [`/health`](http://localhost:3000/health) shows which services are ready.
4. Run the checks:
   ```bash
   pytest tests/unit
   python scripts/verify_sprint3_final_audio.py
   python tests/e2e/verify_audio_pipeline.py --in-process
   ```
