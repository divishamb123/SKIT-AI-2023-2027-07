# Image Ensemble: Results on Held-Out Images

**Sprint:** 3 (Accuracy Optimisation), Form-2 tasks on the ensemble, unseen generators and thresholds  
**Member:** Divisha Manak Bohra (`23ESKCA038`)  
**Model:** `ensemble-cnndetection-grag2021-v2.0`  
**Source of all numbers:** `results/image/evaluation.json` and `results/image/size_check.json`, December 2026

This replaces the report of 16 November 2026, which tested another model on 60 images.

## Summary

- The ensemble reaches an AUROC of at least 0.94 on each of the three GenImage generators. The project target is 0.90.
- At the balanced threshold it flags 6.9% of real photos by mistake and misses 22% of BigGAN images.
- It does not work on very small images: on 32×32 CIFAKE images it is no better than guessing. The service therefore rejects images under 64×64.

AUROC is the chance that a random AI image gets a higher score than a random real photo. 0.5 is guessing and 1.0 is perfect.

## 1. Test set

9,600 GenImage images: 4,800 real photos, 4,000 Stable Diffusion, 400 Midjourney and 400 BigGAN. Calibration, weights and thresholds come from 2,400 other images and were fixed before any test result was looked at.

GenImage stores real photos as JPEG and AI images as PNG. To stop the file type from giving the answer away, the main test re-saves every image as JPEG (quality 75 to 95) first.

## 2. AUROC per generator

| Generator | AI images | Ensemble AUROC (95% interval) | CNNDetection alone | Grag2021-LDM alone |
|---|---|---|---|---|
| Stable Diffusion | 4,000 | 0.989 (0.987–0.992) | 0.591 | 1.000 |
| Midjourney | 400 | 0.981 (0.976–0.986) | 0.649 | 0.993 |
| BigGAN | 400 | 0.942 (0.934–0.951) | 0.960 | 0.761 |
| Mean of the three | 4,800 | **0.971** | 0.733 | 0.918 |

Each detector is strong on its own kind of generator and weak on the other. The ensemble is slightly below the better detector in every row, but it is the only one that is above 0.90 on all three.

On the original files the ensemble scores 0.993, 0.990 and 0.951 in the same order.

![ROC curve for each generator](figures/image_roc_by_generator.png)

## 3. Generators left out of tuning

The detectors were released before this project and were not trained on Midjourney or BigGAN images. Our own tuning did use all three generators, so we repeated the tuning without one generator and tested on that one.

| Generator left out | AUROC |
|---|---|
| Stable Diffusion | 0.978 |
| Midjourney | 0.950 |
| BigGAN | 0.911 |

## 4. Thresholds

Thresholds were chosen on the tuning images with every generator counting equally. These are the results on the test images.

| Profile | Threshold | Real photos flagged | Stable Diffusion found | Midjourney found | BigGAN found |
|---|---|---|---|---|---|
| Balanced (default) | 0.42 | 6.9% | 100.0% | 96.0% | 78.3% |
| High recall | 0.38 | 12.0% | 100.0% | 97.5% | 89.5% |
| Maximum F1, Youden's J | 0.40 | 9.6% | 100.0% | 96.3% | 84.8% |
| High precision | 0.58 | 1.1% | 38.7% | 39.8% | 19.3% |

100.0% is rounded: one Stable Diffusion image in 4,000 was missed.

![Detection at each threshold](figures/image_detection_by_threshold.png)

The sharp drop just above 0.55 comes from the disagreement rule. When one detector is sure and the other is not, the score is pulled towards 0.5, so many AI images end at about 0.55.

## 5. Limits

- **The detectors often disagree.** The disagreement rule applied to 92% of Stable Diffusion, 78% of Midjourney, 80% of BigGAN and 20% of real images. This is expected, because each detector knows only one family of generators, but it means most correct AI verdicts are shown with low certainty.
- **P(AI) is not a true probability.** The average gap between the score and the actual share of AI images (ECE) is 0.20. Use the score with its threshold.
- **Image size.** BigGAN images are 128×128 and the real photos are larger. When 400 real photos were shrunk to 128×128, BigGAN AUROC went from 0.943 to 0.926, so size explains a small part of the result.
- **Very small images.** AUROC on CIFAKE (32×32) is 0.454.
- **Stable Diffusion is not fully unseen.** Grag2021-LDM was trained on latent-diffusion images, the family Stable Diffusion belongs to. Midjourney and BigGAN are the better tests of unseen generators.
- **Coverage.** Only three generators were tested, with 400 images each for Midjourney and BigGAN. Newer generators, screenshots, edited photos and strongly compressed images were not tested.

## 6. Reproduce

```bash
python3 scripts/download_image_weights.py
python3 scripts/build_image_eval_splits.py
python3 -m src.image_detector.batch --manifest datasets/splits/image_eval_split.csv --role tune --dataset genimage --equalise-format --logits-only --output results/image/scores_tune.csv
python3 scripts/tune_image_ensemble.py
python3 -m src.image_detector.batch --manifest datasets/splits/image_eval_split.csv --role test --dataset genimage --equalise-format --logits-only --output results/image/scores_test_equalised.csv
python3 -m src.image_detector.batch --manifest datasets/splits/image_eval_split.csv --role test --dataset genimage --logits-only --output results/image/scores_test_raw.csv
python3 -m src.image_detector.batch --manifest datasets/splits/image_eval_split.csv --role test --dataset cifake --logits-only --output results/image/scores_test_cifake.csv
python3 scripts/evaluate_image_ensemble.py
python3 scripts/plot_image_results.py
python3 scripts/check_image_size_effect.py
```

## Sources

- CNNDetection: Wang et al., CVPR 2020. Licence CC BY-NC-SA 4.0, for non-commercial use only.
- Grag2021-LDM: weights from `grip-unina/DMimageDetection` (Corvi et al., ICASSP 2023), Apache-2.0.
- GenImage: Zhu et al., 2023. CIFAKE: Bird and Lotfi, 2023.
