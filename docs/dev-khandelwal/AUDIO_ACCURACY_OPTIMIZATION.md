# Audio Thresholds and Error Rates on ASVspoof 2019 LA

**Author:** Dev Khandelwal (23ESKCA035)  
**Model:** AASIST-L with the published weights; it was not trained in this project  
**Data:** ASVspoof 2019 LA evaluation set, 71,237 clips (7,355 real, 63,882 fake)  
**Numbers:** [`results/audio/audio_threshold_tuning_metrics.json`](../../results/audio/audio_threshold_tuning_metrics.json)

> **These numbers hold for ASVspoof 2019 only.** On two independent datasets the equal error rate is 44.8% and 36.3% ([study, section 4](AUDIO_GENERALIZATION_STUDY.md#4-independent-datasets)).
>
> The thresholds were chosen and measured on the same clips. Chosen on one half and measured on the other, the average of both error rates is 0.94%.

**Terms:** FAR is the share of fake clips accepted as real. FRR is the share of real clips marked as fake. The equal error rate (EER) is where both are equal.

---

## 1. Form-2 Target

The target is an EER of at most 1.0% on this dataset. The measured EER is **0.992%**, at a threshold of 1.7633 on the model output for "real voice".

Without choosing a threshold: ROC-AUC 0.9992, PR-AUC 0.9999 for fake clips and 0.9946 for real clips.

---

## 2. Threshold Profiles

"No tuning" takes the larger of the two model outputs.

| Profile | Threshold | FAR | FRR | HTER | Accuracy | Spoof Precision | Spoof Recall | Spoof F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **No tuning** | – | **4.6570%** | 0.2583% | 2.4577% | 95.7971% | 0.9997 | 0.9534 | 0.9760 |
| **`forensic`** (Low FRR) | `0.8000` | 2.4498% | **0.4623%** | 1.4560% | 97.7554% | 0.9995 | 0.9755 | 0.9873 |
| **`balanced`** (EER) | **`1.7633`** | **0.9909%** | **0.9925%** | **0.9917%** | **99.0089%** | 0.9988 | 0.9901 | 0.9944 |
| **`high_security`** (Low FAR) | `2.4000` | **0.6246%** | 1.7403% | 1.1825% | **99.2602%** | 0.9980 | **0.9938** | **0.9959** |

- `balanced` misses 633 fake clips instead of 2,975 without tuning. In return, 73 real clips are marked as fake instead of 19.
- `high_security` misses the fewest fake clips and marks the most real ones as fake.
- `forensic` marks the fewest real clips as fake of the three profiles and misses the most fake ones.
- Accuracy mostly reflects the fake clips, because they are 90% of the data.

---

## 3. Counts per Profile

| Profile | Fake, found | Fake, missed | Real, accepted | Real, marked as fake |
|---|---:|---:|---:|---:|
| **No tuning** | 60,907 | 2,975 | 7,336 | 19 |
| **`forensic`** | 62,317 | 1,565 | 7,321 | 34 |
| **`balanced`** | 63,249 | 633 | 7,282 | 73 |
| **`high_security`** | 63,483 | 399 | 7,227 | 128 |

---

## 4. Confidence Tiers (`balanced`)

The score between 0 and 1 is a sigmoid of the distance to the threshold, divided by 1.5. That factor was set by hand. Brier score 0.0129, calibration error (10 bins) 0.0492.

| Tier | Score of the chosen class | Clips | Share | Accuracy |
|---|---|---:|---:|---:|
| **HIGH** | $\ge 0.90$ | 59,731 | 83.85% | **99.95%** |
| **MEDIUM** | $[0.70, 0.90)$ | 9,429 | 13.24% | **97.62%** |
| **LOW** | $< 0.70$ | 2,077 | 2.92% | **78.09%** |

---

## 5. Figures

![ASVspoof 2019 LA ROC and DET Curves](../figures/audio_det_roc_curves.png)

![ASVspoof 2019 LA Confusion Matrices Across Threshold Profiles](../figures/audio_confusion_matrices.png)

---

## 6. Error Rates at Other Thresholds

| Threshold | FAR (%) | FRR (%) | Real clips accepted | Accuracy (%) |
|---:|---:|---:|---:|---:|
| `-2.0` | 21.2235% | 0.0544% | 0.999456 | 80.96% |
| `-1.0` | 11.5369% | 0.0952% | 0.999048 | 89.64% |
| `0.0` | 5.1705% | 0.2311% | 0.997689 | 95.34% |
| `0.8` (`forensic`) | 2.4498% | 0.4623% | 0.995377 | 97.76% |
| `1.7633` (`balanced` EER) | 0.9909% | 0.9925% | 0.990075 | 99.01% |
| `2.4` (`high_security`) | 0.6246% | 1.7403% | 0.982597 | 99.26% |
| `3.0` | 0.3491% | 3.0727% | 0.969273 | 99.37% |

---

## 7. Repeat the Calculation

```bash
python scripts/evaluate_audio_thresholds.py
python scripts/verify_sprint3_week3_audio.py
```
