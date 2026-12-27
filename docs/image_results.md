# Image Detector: Test Results

**Member:** Divisha Manak Bohra (`23ESKCA038`), Sprint 3  
**Model:** `ensemble-cnndetection-grag2021-commfor-v3.0`  
**Source of all numbers:** [`results/image/evaluation.json`](../results/image/evaluation.json), 27 December 2026

## Summary

| Test images | AUROC, mean over generators | Real photos flagged as AI | Version 2 (two detectors) |
|---|---|---|---|
| GenImage, 9,600 images | **0.986** | 5.4% | 0.971, 6.9% flagged |
| OpenFakeTiny, 2,498 newer images | **0.809** | 22.6% | 0.679, 26.1% flagged |

- The detector works well on the older generators in GenImage. It is much weaker on new generators and on pictures from Reddit.
- It is not usable on very small images, so the service refuses images under 64×64 pixels.
- A result is a hint, never proof.

AUROC is the chance that a random AI image gets a higher score than a random real photo. 0.5 is guessing and 1.0 is perfect.

## 1. How It Works

Three published detectors score each image. None of them was trained in this project.

| Detector | Trained by its authors on |
|---|---|
| CNNDetection | GAN images (ProGAN) |
| Grag2021-LDM | latent-diffusion images |
| Community Forensics | images from 4,803 generators, and real photos including ImageNet |

Each score is calibrated. The three are then joined so that one sure detector is enough to raise the result, because each one knows other generators. A last calibration makes the score readable as a probability. If the detectors differ by more than 0.3, the result is marked as unclear and its certainty is capped at 35%.

The blueprint planned a weighted average. On the tuning images the best average reached a mean AUROC of 0.982 and the rule used here 0.986.

All settings come from 2,400 tuning images and were fixed before the test images were scored. The switch to version 3 was decided by a rule written down before OpenFakeTiny was scored: both the mean AUROC and the balanced accuracy had to improve there. Because this decision used OpenFakeTiny, its results may be slightly too good.

## 2. GenImage

4,800 real photos and 4,800 AI images. Real photos are stored as JPEG and AI images as PNG, so every image is first saved again as JPEG. Otherwise the file type could give the answer away.

| Generator | Images | AUROC (95% interval) | Found | AUROC when left out of tuning |
|---|---|---|---|---|
| Stable Diffusion | 4,000 | 1.000 (1.000–1.000) | 100.0% | 1.000 |
| Midjourney | 400 | 0.994 (0.992–0.996) | 97.5% | 0.987 |
| BigGAN | 400 | 0.963 (0.956–0.970) | 80.0% | 0.935 |

Overall accuracy is 96.4% (version 2: 95.5%).

![ROC curves](figures/image_roc_by_generator.png)

## 3. Newer Images (OpenFakeTiny)

1,629 AI images and 869 real photos from a source on which no calibration or threshold was fitted. They are saved again as JPEG in the same way.

| AI images | Images | AUROC | Found |
|---|---|---|---|
| Illustrious | 100 | 0.976 | 97.0% |
| GPT-Image 1.5 | 65 | 0.926 | 92.3% |
| Other generators (under 40 images each) | 95 | 0.883 | 86.3% |
| Z-Image Turbo | 187 | 0.849 | 72.7% |
| Midjourney 7 | 44 | 0.843 | 77.3% |
| Reddit pictures, mostly from videos | 1,020 | 0.771 | 60.1% |
| FLUX.2 Klein | 118 | 0.412 | **8.5%** |

| Real photos | Photos | Flagged as AI |
|---|---|---|
| ImageNet | 443 | 8.4% |
| DOCCI | 197 | 27.9% |
| Reddit | 229 | **45.4%** |

Balanced accuracy, with every row of the first table counting equally, is 74.0% (version 2: 67.0%).

## 4. Thresholds

| Profile | Threshold | GenImage: real flagged | GenImage: AI found | Newer images: real flagged | Newer images: AI found |
|---|---|---|---|---|---|
| Balanced (default) | 0.44 | 5.4% | 98.1% | 22.6% | 63.4% |
| High recall | 0.39 | 6.6% | 98.4% | 24.5% | 65.9% |
| Maximum F1, Youden's J | 0.41 | 6.1% | 98.2% | 23.4% | 64.9% |
| High precision | 0.92 | 0.6% | 93.5% | 4.4% | 31.7% |

Use *High precision* when a false accusation would do more harm than a missed AI image. On GenImage it still finds every Stable Diffusion image, but only 39.0% of the BigGAN images.

## 5. Limits

- **New generators can be missed almost completely.** FLUX.2 Klein images score lower than real photos.
- **Photos shared on social media are often flagged.** Nearly half of the real Reddit photos were.
- **On the newer images the combination is not the best choice.** Community Forensics alone has a mean AUROC of 0.834 there, against 0.809 for all three together. On GenImage the combination is better (0.986 against 0.940). It was kept, because picking a model on test images would make the result look better than it is.
- **GenImage is not a fully new test.** Its real photos come from ImageNet, and Community Forensics was trained on ImageNet photos and on BigGAN images. Grag2021-LDM was trained on the family Stable Diffusion belongs to.
- **BigGAN images are only 128×128,** smaller than the real photos, so part of that result may come from size.
- **Very small images:** on CIFAKE (32×32) the AUROC is 0.437, no better than guessing.
- **Detectors often disagree:** on 93% of Stable Diffusion, 86% of Midjourney, 91% of BigGAN and 34% of real GenImage images. Many correct answers are therefore shown with low certainty.
- **The score is a fair probability only on images like GenImage** (average error 0.03). On the newer images the average error is 0.21.
- **Speed:** 0.22 seconds per image on an Apple M4 GPU and 0.46 seconds on its CPU ([measurements](../results/image/speed.json)).

## 6. Reproduce

Put the two OpenFakeTiny test files (1.5 GB) in one folder first; [`build_image_eval_splits.py`](../scripts/build_image_eval_splits.py) names them.

```bash
python3 scripts/download_image_weights.py
python3 scripts/build_image_eval_splits.py --openfake-dir <folder>

score() { python3 -m src.image_detector.batch --manifest datasets/splits/image_eval_split.csv --logits-only "$@"; }
score --role tune --dataset genimage --equalise-format --output results/image/scores_tune.csv
python3 scripts/tune_image_ensemble.py
score --role test --dataset genimage --equalise-format --output results/image/scores_test_equalised.csv
score --role test --dataset genimage --output results/image/scores_test_raw.csv
score --role test --dataset cifake --output results/image/scores_test_cifake.csv
score --role test --dataset openfake --equalise-format --output results/image/scores_test_openfake.csv

python3 scripts/evaluate_image_ensemble.py
python3 scripts/plot_image_results.py
```

## Sources

- CNNDetection: Wang et al., CVPR 2020. Licence CC BY-NC-SA 4.0, for non-commercial use only.
- Grag2021-LDM: weights from `grip-unina/DMimageDetection` (Corvi et al., ICASSP 2023), Apache-2.0.
- Community Forensics: Park and Owens, CVPR 2025, `OwensLab/commfor-model-384`, MIT.
- GenImage: Zhu et al., 2023. CIFAKE: Bird and Lotfi, 2023.
- OpenFakeTiny: `ComplexDataLab/OpenFakeTiny` on Hugging Face. It states no licence; the full OpenFake set is for non-commercial use.
