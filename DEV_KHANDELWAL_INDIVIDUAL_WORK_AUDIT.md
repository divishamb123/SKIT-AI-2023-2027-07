# Dev Khandelwal (23ESKCA035) — Individual Work Report, Sprint 1 to Sprint 3

**Project ID:** `SKIT/AI/2023-2027/07`  
**Role:** Team Lead — backend, audio detection service, fusion layer (Sprint 5)  
**GitHub:** `Dev-learner-17`  
**Repository:** https://github.com/divishamb123/SKIT-AI-2023-2027-07  
**Last updated:** 26 December 2026  

---

## 1. Where to Find the Work

| Question | Document |
|---|---|
| What was built, and how to run and test it | [`README.md`](README.md#team-lead-dev-khandelwal-23eskca035) |
| Audio error rates and thresholds | [`AUDIO_ACCURACY_OPTIMIZATION.md`](docs/dev-khandelwal/AUDIO_ACCURACY_OPTIMIZATION.md) |
| Audio results per attack, on altered recordings and on other datasets | [`AUDIO_GENERALIZATION_STUDY.md`](docs/dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md) |
| Audio API | [`AUDIO_API_CONTRACT.md`](docs/dev-khandelwal/AUDIO_API_CONTRACT.md) |
| Getting the audio model | [`MODEL_SETUP.md`](docs/dev-khandelwal/MODEL_SETUP.md) |
| Database tables | [`sprint1_db_schema.md`](docs/sprint1_db_schema.md) |

---

## 2. Form-2 Tasks

| Sprint | Dates | Tasks | Status |
|---|---|---|---|
| Sprint 1 | 03-Aug-2026 to 20-Sep-2026 | Docker stack (PostgreSQL, RabbitMQ, MinIO); database schema; registration, login and JWT; file upload and job tracking | Code completed. The Docker containers have not been built and started together yet |
| Sprint 2 | 21-Sep-2026 to 08-Nov-2026 | Audio preprocessing with librosa and torchaudio; pre-trained AASIST-L; background worker; baseline equal error rate | Completed |
| Sprint 3 | 09-Nov-2026 to 31-Dec-2026 | Tune the audio threshold; reach an equal error rate of at most 1.0% on ASVspoof 2019 LA; test on the In-the-Wild dataset; retries and timeouts | Completed. The target is met on ASVspoof 2019 (0.992%); the detector fails on In-the-Wild (44.8%) |
| Sprint 4 | 01-Jan-2027 to 24-Jan-2027 | Mel-spectrogram images for audio results, stored in MinIO and returned through the API | Not started as a sprint. The worker already saves a basic spectrogram |
| Sprint 5 | 25-Jan-2027 to 14-Feb-2027 | Weighted fusion of the text, image and audio scores | Not started |
| Sprint 6 | 15-Feb-2027 to 15-Mar-2027 | Security review, clean rebuild, installation and API documents, final report | Not started |

---

## 3. Main Commits

### Sprint 1

| Commit | Date | Work |
|---|---|---|
| [`c0edf0f`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/c0edf0fd43bea1c355d94c21c9b2ce6c80b67f1b) | 03 Sep 2026 | Database models and migration |
| [`314b1b2`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/314b1b2bd71d90fe420d67c569b4b282a652e42c) | 03 Sep 2026 | Registration, login and tokens |
| [`12ff443`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/12ff443806ffa3cd530d1f3ef5085d210a09f4dd) | 03 Sep 2026 | API gateway |
| [`b6abf37`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/b6abf37734d0e1202d8169ddd912da78e3ecbf77) | 03 Sep 2026 | Job queue and job status |
| [`93cd342`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/93cd342fbdd366e50b9ba266d5729d98bd8bc30b) | 03 Sep 2026 | Backend tests and CI |
| [`f67ef9b`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/f67ef9bd546b2f2816d4357d40e08e051f78945d) | 10 Sep 2026 | Docker Compose setup and live checks |
| [`0f28eef`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/0f28eeff9363449006066baa93b551e05d1fbbaa) | 10 Sep 2026 | Branch sync |

### Sprint 2

| Commit | Date | Work |
|---|---|---|
| [`905f3cb`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/905f3cb82903c0cb332fd3f961008b7b28f1f0cd) | 24 Sep 2026 | AASIST-L, preprocessing and first worker |
| [`2a27c42`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/2a27c424a9a6868121585186214398d074565850) | 06 Oct 2026 | Worker fixes and audio upload route |
| [`1642630`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/1642630ba973cedfa7d35763f4b8acc4f265bb6a) | 14 Oct 2026 | Weights path from settings; `503` without weights |
| [`1b97099`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/1b97099e5e0ae95c479be129f0f932603dff1d9b) | 16 Oct 2026 | Retries and timeouts |
| [`e72cafa`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/e72cafa90db2d55e8a7e3ebb4f4457546c8b432a) | 28 Oct 2026 | Baseline equal error rate |
| [`a223236`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/a223236c68dd848188fa3488b2460713bfd6d244) | 01 Nov 2026 | Sprint 2 check script and documents |

### Sprint 3

| Commit | Date | Work |
|---|---|---|
| [`757379f`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/757379fb17db6c1bfbfdd3ef91e8994d0a189c10) | 11 Nov 2026 | Threshold profiles |
| [`c8d26e6`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/c8d26e637675da8f2249c93da21d57888948e264) | 03 Dec 2026 | Profiles in the audio service and gateway |
| [`fb0b257`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/fb0b2570deecfb794696ba1001887f53aaaccd18) | 03 Dec 2026 | Error rates of each profile |
| [`49480a8`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/49480a845703122c336cf3980e3a3407fe293705) | 03 Dec 2026 | Tests per attack and on altered recordings; failed-job queue |
| [`cade78e`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/cade78e805a83950d0fbe43b4370a8bf9b123b31) | 04 Dec 2026 | M4A, AAC and WebM input; Docker packages |
| [`5627a00`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/5627a00193963c716566f4c3db2f45a7400aacf2) | 13 Dec 2026 | Results saved through the job tables; `/audio-detection` page |
| [`fa8825f`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/fa8825fb3476c39977e4c1add4489951ae6215ed) | 24 Dec 2026 | Queue settings, empty-file check, live audio status |

---

## 4. Corrections and Known Limits

- **Audio results hold for ASVspoof 2019 only.** On two other datasets, 86.7% and 97.1% of real voices were marked as fake.
- **In-the-Wild was first tested on 26 December 2026.** The study of 3 December used that name for ASVspoof 2019 clips with simulated noise and compression.
- **The evaluation attacks are not all new.** Eleven of the 13 are. A16 and A19 use the algorithms of two training attacks. On the 11 new ones alone, the equal error rate is 1.03%.
- **Queued audio jobs failed on a real PostgreSQL database** until 26 December 2026. They now finish, in a live run without Docker.
- **`services/stub-consumer/`** began as a placeholder in Sprint 1. It now sends image jobs to the image service; only the name is old.
