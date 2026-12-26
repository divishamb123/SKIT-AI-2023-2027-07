# Divisha Manak Bohra (23ESKCA038) — Individual Work Report, Sprint 1 to Sprint 3

**Project ID:** `SKIT/AI/2023-2027/07`  
**Student Name:** Divisha Manak Bohra  
**College Roll No / ID:** `23ESKCA038`  
**Department:** Computer Science & Engineering (Artificial Intelligence)  
**Institution:** Swami Keshvanand Institute of Technology, Management & Gramothan (SKIT), Jaipur  
**Academic Year:** 2026–27 (Phase-II, 7th Semester)  
**Covers:** Sprint 1, Sprint 2 and Sprint 3  
**Last updated:** 26 December 2026  

---

## 1. Where to Find the Work

This report gives the official role, responsibilities and timeline. The work itself is described once, in these documents:

| Question | Document |
|---|---|
| What was built in each sprint, and how to run and test it | [`README.md`](README.md) |
| Baseline training settings and results | [`results/image_training_evaluation.json`](results/image_training_evaluation.json) |
| Measured speed | [`results/image/speed.json`](results/image/speed.json) |
| Sprint 2 baseline results | [`docs/image_baseline_results.md`](docs/image_baseline_results.md) |
| Sprint 3 ensemble results and limits | [`docs/generalization_results.md`](docs/generalization_results.md) |

---

## 2. Official Role

**Member 1 (Image Detection Modality & Image Interface)**  
Responsible for end-to-end image dataset curation, computer vision neural classification, batched inference pipelines, and the complete web-based forensic image analysis user interface.

---

## 3. Official Form-1 Responsibilities

According to approved Form-1:
- **Image Dataset Collection and Preprocessing Pipeline** (132,000 images, half real and half AI across CIFAKE and GenImage).
- **Image Baseline Detection Service** (ResNet-18 architecture, inference engine, REST microservice).
- **Authentication Screens & Image Forensic Web Interface** (Modular React/TypeScript components, interactive workbench, explainability overlays).

---

## 4. Official Form-2 Responsibilities & Timeline

According to Form-2 (*Roles & Responsibility of Team Members*):

| Phase | Sprint | User Story | Dates | Form-2 Tasks to be Completed | Status |
|---|---|---|---|---|---|
| **Phase-II (7th Sem)** | **Sprint 1 — Data Preparation & Interface** | Preparing image data and authentication interface | 03-Aug-2026 to 20-Sep-2026 | ● Collecting and organising image datasets for real/AI-generated classification<br/>● Creating balanced train, validation and test splits<br/>● Designing login and registration interface components<br/>● Building responsive authentication screens and handling representative form states | Completed |
| **Phase-II (7th Sem)** | **Sprint 2 — Baseline Detection Service** | Building the image detection module | 21-Sep-2026 to 08-Nov-2026 | ● Developing an image inference service with a defined input/output interface<br/>● Designing batch-processing logic for multiple image inputs<br/>● Testing image inference using grouped input samples<br/>● Designing image upload and result interaction components | Completed |
| **Phase-II (7th Sem)** | **Sprint 3 — Accuracy Optimisation** | Refining the image detection module | 09-Nov-2026 to 31-Dec-2026 | ● Building and tuning a model ensemble for improved reliability<br/>● Testing generalisation on unseen image generators<br/>● Tuning classification thresholds using sample test sets | Completed; see the [results](docs/generalization_results.md) and what is [not tested yet](README.md#week-7-final-checks-26-december-2026) |
| **Phase-III (8th Sem)**| **Sprint 4 — Explainability Integration** | Adding image explainability | 01-Jan-2027 to 24-Jan-2027 | ● Integrating heat-map generation to highlight influential image regions<br/>● Building an overlay viewer with opacity control and toggle view | ⏳ Scheduled |
| **Phase-III (8th Sem)**| **Sprint 5 — Image Result & Evidence Interface** | Building image result and evidence presentation components | 25-Jan-2027 to 14-Feb-2027 | ● Designing reusable image-result data structures<br/>● Building image verdict and confidence presentation components<br/>● Designing image evidence presentation workflows<br/>● Testing image-interface behaviour using representative sample data | ⏳ Scheduled |
| **Phase-III (8th Sem)**| **Sprint 6 — Image Evaluation & Analysis** | Evaluating image detection performance | 15-Feb-2027 to 15-Mar-2027 | ● Preparing a cross-dataset evaluation for the image module<br/>● Generating ROC, DET and confusion matrix visualisations<br/>● Analysing image model behaviour across sources and generalisation limitations<br/>● Documenting image-model findings for project reporting | ⏳ Scheduled |

---

## 5. Git Identity

The commits were made under:
- **Author Name:** `Divisha Manak Bohra`
- **GitHub Account:** `divishamb123`
- **Repository:** `https://github.com/divishamb123/SKIT-AI-2023-2027-07`
- **Commits:** see the [commit history](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commits/main)

---
*Divisha Manak Bohra (23ESKCA038), 26 December 2026*
