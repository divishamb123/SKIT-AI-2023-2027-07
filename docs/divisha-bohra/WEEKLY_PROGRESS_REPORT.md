# Divisha Manak Bohra — Progress Report, Sprint 1 to Sprint 3 Week 5

**College ID:** `23ESKCA038`  
**Role:** Member 1, Image Detection and Image Interface  
**Project:** Multi-Model AI System for Detecting AI-Generated Content (`SKIT/AI/2023-2027/07`)  
**Repository:** https://github.com/divishamb123/SKIT-AI-2023-2027-07  
**Last updated:** 12 December 2026

The results in sections 4 and 5 come from files in `results/` that scripts in `scripts/` write. Section 6 gives the commands. The figures about the old model in section 2 were measured once, before it was replaced.

The Form-2 tasks and where each one is implemented are in the [README](../../README.md). Heat maps (Grad-CAM) belong to Sprint 4 and have not been started.

## 1. Work by Week

Dates are the commit dates in the repository.

| Sprint, week | Date | Commits | Work |
|---|---|---|---|
| 1, week 1 | 02 Sep 2026 | [`77a5f21`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/77a5f21), [`85990d6`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/85990d6) | Collected and organised the image datasets |
| 1, week 2 | 06 Sep 2026 | [`1b7fcf1`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/1b7fcf1), [`a894c3c`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/a894c3c) | Balanced train, validation, test and holdout splits |
| 1, weeks 3–4 | 14 Sep 2026 | [`c840a26`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/c840a26), [`5fb6a76`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/5fb6a76), [`20d7f9e`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/20d7f9e) | Login and registration components and pages |
| 2, week 1 | 18 Sep 2026 | [`11713a8`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/11713a8), [`8b3c4d6`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/8b3c4d6) | First image inference service |
| 2, week 2 | 26 Sep 2026 | [`bd4626d`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/bd4626d) | API with input checks |
| 2, week 3 | 02 Oct 2026 | [`64483d2`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/64483d2) | Batch processing |
| 2, week 4 | 11 Oct 2026 | [`6f1e5b5`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/6f1e5b5), [`d772df6`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/d772df6) | Grouped evaluation |
| 2, week 5 | 16 Oct 2026 | [`f1fff28`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/f1fff28) | Upload and result components |
| 2, week 6 | 24 Oct 2026 | [`c772b88`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/c772b88) | Threshold slider, channel viewer and report |
| 2, week 7 | 01 Nov 2026 | [`34036b5`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/34036b5) | API gateway routes and end-to-end tests |
| 3, week 1 | 07 Nov 2026 | [`225e56b`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/225e56b) | First ensemble (ResNet-18 and MobileNetV3), since replaced |
| 3, week 2 | 16 Nov 2026 | [`1fb40cb`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/1fb40cb) | First generalisation test on 60 images, since replaced |
| 3, week 3 | 21 Nov 2026 | [`256b973`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/256b973) | First training and threshold tuning, since replaced |
| 3, week 4 | 30 Nov 2026 | [`ea58d40`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/ea58d40) | Connected the ensemble and threshold profiles to the API |
| 3, week 5 | 05 Dec 2026 | [`7abcd5c`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/7abcd5c) | Results on the website, gateway routes and queue consumer |
| 3, review | 12 Dec 2026 | [`10fc78d`](https://github.com/divishamb123/SKIT-AI-2023-2027-07/commit/10fc78d) | Replaced the ensemble, retrained the baseline, repeated the tuning and tests on separate images, removed simulated results, corrected the reports |

## 2. Corrections to Earlier Reports

The version of this report dated 05 December 2026, and the weekly Form-3 PDFs based on it, contained results that do not hold. They are replaced by the numbers below.

| Earlier claim | Problem |
|---|---|
| ResNet-18 and MobileNetV3 ensemble with 98.80% accuracy | Both models were trained only on 32×32 CIFAKE images. The validation images behind the 98.80% were all in the training data. |
| Works on unseen generators with 95–99% recall | The ensemble called almost every image AI: it flagged 99.7% of real GenImage photos. Its AUROC on GenImage was 0.489, no better than guessing. |
| Temperature 0.550 and ECE 0.78% | Fitted on the same leaked images. |
| Five calibrated thresholds | `image_threshold_tuning.json` was produced from generated numbers, not from model scores. |
| Training log and training settings | They did not match the code in `scripts/train_image_model.py`. |
| Working results page | When the service was offline, the page showed simulated results as if they were real. The dashboard showed invented records. |
| Docker integration complete | The image container could not find the model files at start. |

The individual work report of 01 November 2026 also contained statements that were not true:

| Earlier statement | What was actually the case |
|---|---|
| Baseline results on 400 images | The classifier had an untrained final layer at that time, so those numbers said nothing about detection. The baseline has since been trained and tested again. |
| Zero data leakage | No file is in two splits, but 513 CIFAKE training images have the same pixels as a validation or test image. They are now dropped before training. |
| About 2.3x faster in batches | The gain depends on the model and machine. The new measurement is under Speed below. |
| Sample loaders for a "real photo" and an "AI diffusion" image | The samples were drawn by the browser and were neither photos nor generator output. They have been removed. |
| Chain-of-custody certificate with SKIT accreditation | The page produces a plain analysis report. It has no legal standing and SKIT has not accredited it. |
| Working login with sessions | The login is a demo that runs only in the browser and does not check passwords with a server. |

## 3. Data

| Use | Images | Source |
|---|---|---|
| Train the baseline | 89,487 | CIFAKE train split, after dropping 513 images whose pixels also appear in validation or test |
| Choose the baseline's epoch, temperature and threshold | 10,000 | CIFAKE validation split |
| Tune the ensemble | 2,400 (1,200 real, 1,000 Stable Diffusion, 100 Midjourney, 100 BigGAN) | GenImage holdout |
| Test the ensemble | 9,600 (4,800 real, 4,000 Stable Diffusion, 400 Midjourney, 400 BigGAN) | GenImage holdout |

- The tuning and test images do not overlap. A check for exact and near duplicates between them found none.
- GenImage stores real photos as JPEG and AI images as PNG. A detector could use that difference instead of the picture, so the main test re-saves every image as JPEG first. Results on the original files are reported as well.

## 4. Sprint 2 Baseline

A ResNet-18 that starts from ImageNet weights and is trained on CIFAKE for 3 epochs (AdamW, learning rate 3e-4, batch size 128, cross-entropy loss). Training took about 52 minutes on an Apple M4.

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---|---|---|---|---|
| 1 | 0.126 | 95.2% | 0.080 | 97.0% |
| 2 | 0.064 | 97.6% | 0.063 | 97.6% |
| 3 | 0.029 | 99.0% | 0.043 | 98.5% |

| Test | Images | Result |
|---|---|---|
| CIFAKE test split, scored once | 20,000 | 98.4% accuracy, AUROC 0.999 |
| Real GenImage photos | 500 | 92% wrongly flagged as AI |

The baseline does well only on images like its training data. On larger images it calls almost everything AI, so the high share of AI images it "finds" there (85% to 99%) means nothing. Tables: [`docs/image_baseline_results.md`](../image_baseline_results.md).

### Speed

Time per image, measured with 32 GenImage images (`results/image/speed.json`).

| Model and device | One by one | In a batch of 32 |
|---|---|---|
| ResNet-18 baseline, Apple M4 GPU | 7.7 ms | 6.0 ms |
| Ensemble, Apple M4 GPU | 133 ms | 121 ms |
| Ensemble, Apple M4 CPU only | 392 ms | 543 ms |

The queue consumer allows 30 seconds per image, so the time on this CPU is well within the limit. A slower server will take longer.

## 5. Sprint 3 Ensemble

### 5.1 How it works

| Part | Detail |
|---|---|
| GAN detector | CNNDetection (Wang et al., CVPR 2020), published weights |
| Diffusion detector | Grag2021-LDM (Corvi et al., ICASSP 2023), published weights |
| Calibration | Each detector's score becomes a probability with a logistic curve fitted on the tuning images |
| Combination | 0.4 × GAN detector + 0.6 × diffusion detector |
| Disagreement rule | If the two probabilities differ by more than 0.3, the result is moved halfway to 0.5, confidence is limited to 0.35 and the result is marked `members_disagree` |

Neither detector was trained by us. The weights, the calibration, the gap and the thresholds were chosen on the tuning images.

### 5.2 Results and limits

All results, thresholds, limits and the commands to repeat them are in [`docs/generalization_results.md`](../generalization_results.md). The project target, an AUROC of at least 0.90, is reached on all three generators, also when a generator is left out of tuning.

Not tested yet: the Docker image was checked by starting the service from the same folder layout, but it has not been built, because Docker is not installed on the development machine. The gateway, queue and database have not been run together with the new detectors.

### 5.3 Differences from the blueprint

- The blueprint feeds whole images to the diffusion detector. We use the central 256×256 pixels so that memory use and time stay fixed.
- Images with a short side under 256 pixels are enlarged for the GAN detector.
- The upload limit is 15 MB; the blueprint says 10 MB.

## 6. How to Reproduce

The image datasets must be in `datasets/`. The commands for the ensemble are in [`docs/generalization_results.md`](../generalization_results.md#6-reproduce). These are the remaining ones:

```bash
python3 scripts/train_image_model.py --epochs 3
python3 scripts/evaluate_image_baseline.py
python3 scripts/measure_image_speed.py
python3 scripts/verify_image_module.py
```

## 7. Next

- Sprint 4: heat maps that show which image regions influenced the result.
- `results/image/val_scores_for_fusion.csv` holds the image scores for the Sprint 5 fusion work.
