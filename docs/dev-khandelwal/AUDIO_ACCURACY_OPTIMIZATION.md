# Audio Accuracy Optimization & ASVspoof 2019 LA Threshold Evaluation

**Author:** Dev Khandelwal (`23ESKCA035` / `Dev-learner-17`)  
**Sprint:** Sprint 3 — Accuracy Optimisation (Week 3 Benchmark Report)  
**Model:** Pretrained AASIST-L (426 KB weights)  
**Dataset:** ASVspoof 2019 Logical Access (LA) Evaluation Split (**71,237** utterances: 7,355 bonafide / 63,882 spoof)  
**Source Metrics:** [`results/audio_threshold_tuning_metrics.json`](../../results/audio_threshold_tuning_metrics.json)

---

## 1. Form-2 Target Verification

* **Project Target (Form-2 Sprint 3):** Audio EER $\le 1.0\%$
* **Verified Baseline EER:** **`0.9917%`** (`0.992%`) — **TARGET MET** ✅
* **EER Decision Boundary Threshold:** $\tau^* = 1.7633$ (bonafide logit channel `logits[:, 1]`)
* **Ranking Performance (Threshold-Independent):**
  * **ROC-AUC:** `0.999196`
  * **PR-AUC (Spoof detection):** `0.999904`
  * **PR-AUC (Bonafide detection):** `0.994640`

---

## 2. Uncalibrated Softmax vs. Calibrated Threshold Profiles

In Sprint 2, raw softmax predictions decided bonafide vs. spoof at the symmetric logit boundary (`bonafide_logit > spoof_logit`, i.e., softmax $P = 0.5$). Evaluating all 71,237 utterances demonstrates why calibrating the scalar logit threshold in `ThresholdCalibrator` dramatically cuts false spoof acceptances:

| Operating Mode | Threshold ($\tau$) | FAR (Spoof $\to$ Real) | FRR (Real $\to$ Spoof) | HTER | Accuracy | Spoof Precision | Spoof Recall | Spoof F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Uncalibrated Softmax Argmax** | `logits[1] > logits[0]` | **4.6570%** | 0.2583% | 2.4577% | 95.7971% | 0.9997 | 0.9534 | 0.9760 |
| **`forensic`** (Low FRR) | `0.8000` | 2.4498% | **0.4623%** | 1.4560% | 97.7554% | 0.9995 | 0.9755 | 0.9873 |
| **`balanced`** (EER Optimal) | **`1.7633`** | **0.9909%** | **0.9925%** | **0.9917%** | **99.0089%** | 0.9988 | 0.9901 | 0.9944 |
| **`high_security`** (Low FAR) | `2.4000` | **0.6246%** | 1.7403% | 1.1825% | **99.2602%** | 0.9980 | **0.9938** | **0.9959** |

### Key Takeaways
1. **4.7x Reduction in False Spoof Acceptances:** Switching from uncalibrated softmax argmax (`FAR = 4.6570%`, `2,975` missed spoofs) to `balanced` ($\tau = 1.7633$, `FAR = 0.9909%`, `633` missed spoofs) eliminates **2,342 spoof escapes** and raises overall accuracy by **+3.21 percentage points** (`95.80% → 99.01%`).
2. **Access-Control Hardening (`high_security`, $\tau = 2.4$):** Cuts FAR further to **0.6246%** (`399` false accepts out of `63,882` spoofs) while reaching **99.26% accuracy** and **0.9959 Spoof F1**.
3. **Human-Speech Preservation (`forensic`, $\tau = 0.8$):** Keeps False Rejection Rate below `0.5%` (**`0.4623%`**, only `34` false alarms across `7,355` genuine recordings; `99.54%` bonafide recall).

---

## 3. Confusion Matrices Across Modes ($N = 71,237$)

* Positive Class (Detection Goal): **Spoof** (`TP` = spoof caught, `FN` = spoof missed / false accept)
* Negative Class: **Bonafide** (`TN` = real accepted, `FP` = real falsely flagged as spoof)

| Mode | Spoof TP | Spoof FN (Missed Spoofs) | Bonafide TN | Bonafide FP (False Alarms) |
|---|---:|---:|---:|---:|
| **Uncalibrated Argmax** | 60,907 | 2,975 | 7,336 | 19 |
| **`forensic` ($\tau = 0.8$)** | 62,317 | 1,565 | 7,321 | 34 |
| **`balanced` ($\tau = 1.7633$)** | 63,249 | 633 | 7,282 | 73 |
| **`high_security` ($\tau = 2.4$)** | 63,483 | 399 | 7,227 | 128 |

---

## 4. Calibrated Confidence Tier Breakdown (`balanced`, $T = 1.5$)

Across all 71,237 utterances using `ThresholdCalibrator(ThresholdMode.BALANCED)`:

* **Brier Score:** `0.012888`
* **Expected Calibration Error (10-bin ECE):** `0.049209`

| Confidence Tier | Rule ($P_{\text{predicted}}$) | Utterance Count | Share | Measured Accuracy |
|---|---|---:|---:|---:|
| **HIGH** | $\ge 0.90$ | 59,731 | 83.85% | **99.95%** |
| **MEDIUM** | $[0.70, 0.90)$ | 9,429 | 13.24% | **97.62%** |
| **LOW** | $< 0.70$ | 2,077 | 2.92% | **78.09%** |

Borderline utterances (`LOW` confidence tier, 2.92% of traffic) isolate nearly all uncertain predictions for secondary review, while the **HIGH** tier achieves **99.95% accuracy**.

---

## 5. Evaluation Visualizations (ROC, DET & Confusion Matrices)

![ASVspoof 2019 LA ROC and DET Curves](../figures/audio_det_roc_curves.png)

![ASVspoof 2019 LA Confusion Matrices Across Threshold Profiles](../figures/audio_confusion_matrices.png)

---

## 6. Selected DET / ROC Operating Points

| Logit Threshold ($\tau$) | FAR (%) | FRR (%) | TPR (Bonafide) | Accuracy (%) |
|---:|---:|---:|---:|---:|
| `-2.0` | 21.2235% | 0.0544% | 0.999456 | 80.96% |
| `-1.0` | 11.5369% | 0.0952% | 0.999048 | 89.64% |
| `0.0` | 5.1705% | 0.2311% | 0.997689 | 95.34% |
| `0.8` (`forensic`) | 2.4498% | 0.4623% | 0.995377 | 97.76% |
| `1.7633` (`balanced` EER) | 0.9909% | 0.9925% | 0.990075 | 99.01% |
| `2.4` (`high_security`) | 0.6246% | 1.7403% | 0.982597 | 99.26% |
| `3.0` | 0.3491% | 3.0727% | 0.969273 | 99.37% |

---

## 7. Reproducibility

```bash
python scripts/evaluate_audio_thresholds.py
python scripts/verify_sprint3_week3_audio.py
```
