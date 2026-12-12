# Image Detection Baseline Evaluation Report — Grouped Input Samples

**Sprint:** Sprint 2 (Baseline Detection Service) — Week 4 Deliverable  
**Member:** Divisha Manak Bohra (`23ESKCA038`) — Image Detection Modality & Image Interface  
**Project ID:** `SKIT/AI/2023-2027/07`  
**Model Version:** `baseline-resnet18-cifake-v2.0`  
**Device Utilized:** `mps`  
**Timestamp:** `2026-12-12T15:41:07.411484+00:00`  

---

## 1. Executive Summary & Overall Baseline Performance

Scores of the model named above on grouped samples from `manifest.csv`. A group that holds only real or only AI images has no meaningful precision, F1 or AUROC: read its accuracy as the share classified correctly.

| Metric | Value |
|---|---|
| Total Samples Evaluated | **4,000** |
| Failed / Inaccessible | **0** |
| Overall Accuracy | **85.35%** |
| Precision (AI) | **83.23%** |
| Recall (AI) | **95.88%** |
| Specificity (Real) | **67.80%** |
| F1-Score | **0.8911** |
| Mean Confidence | **0.9558** |
| Total Latency | **21072.6 ms** |
| Avg Latency / Image | **5.27 ms** |
| Throughput | **189.8 FPS** |

### Confusion Matrix (Overall)
```text
                 Predicted Real    Predicted AI
Actual Real          1017             483       
Actual AI            103              2397      
```

---

## 2. Grouped Breakdown Analysis

### Grouped By Class

| Group Name | Samples | Accuracy | Precision | Recall | F1 | Mean Conf | Latency (ms) | Throughput (FPS) |
|---|---|---|---|---|---|---|---|---|
| **Real (Class 0)** | 1500 | 67.8% | 0.0% | 0.0% | 0.000 | 0.956 | 4783.7 | 313.6 |
| **AI-Generated (Class 1)** | 2500 | 95.9% | 100.0% | 95.9% | 0.979 | 0.956 | 15466.9 | 161.6 |

### Grouped By Split

| Group Name | Samples | Accuracy | Precision | Recall | F1 | Mean Conf | Latency (ms) | Throughput (FPS) |
|---|---|---|---|---|---|---|---|---|
| **split:holdout** | 2000 | 72.3% | 75.3% | 93.9% | 0.836 | 0.942 | 14836.5 | 134.8 |
| **split:test** | 2000 | 98.4% | 97.9% | 98.9% | 0.984 | 0.970 | 5248.0 | 381.1 |

### Grouped By Generator

| Group Name | Samples | Accuracy | Precision | Recall | F1 | Mean Conf | Latency (ms) | Throughput (FPS) |
|---|---|---|---|---|---|---|---|---|
| **generator:biggan** | 500 | 84.8% | 100.0% | 84.8% | 0.918 | 0.880 | 1491.1 | 335.3 |
| **generator:cifar10** | 1000 | 97.9% | 0.0% | 0.0% | 0.000 | 0.970 | 2626.2 | 380.8 |
| **generator:midjourney** | 500 | 97.4% | 100.0% | 97.4% | 0.987 | 0.967 | 8127.2 | 61.5 |
| **generator:real** | 500 | 7.6% | 0.0% | 0.0% | 0.000 | 0.929 | 2091.8 | 239.0 |
| **generator:stable-diffusion** | 500 | 99.4% | 100.0% | 99.4% | 0.997 | 0.990 | 3369.4 | 148.4 |
| **generator:stable-diffusion-1.4** | 1000 | 98.9% | 100.0% | 98.9% | 0.995 | 0.971 | 2774.4 | 360.4 |

### Batch Size Scaling

| Group Name | Samples | Accuracy | Precision | Recall | F1 | Mean Conf | Latency (ms) | Throughput (FPS) |
|---|---|---|---|---|---|---|---|---|
| **Group Size 1** | 64 | 98.4% | 0.0% | 0.0% | 0.000 | 0.979 | 306.0 | 209.2 |
| **Group Size 4** | 64 | 98.4% | 0.0% | 0.0% | 0.000 | 0.979 | 199.8 | 320.2 |
| **Group Size 8** | 64 | 98.4% | 0.0% | 0.0% | 0.000 | 0.979 | 196.2 | 326.2 |
| **Group Size 16** | 64 | 98.4% | 0.0% | 0.0% | 0.000 | 0.979 | 179.8 | 356.0 |
| **Group Size 32** | 64 | 98.4% | 0.0% | 0.0% | 0.000 | 0.979 | 182.3 | 351.0 |

---

## 3. Engineering Notes & Analysis

ResNet-18 trained on the CIFAKE train split (scripts/train_image_model.py), scored on samples of the CIFAKE test split and of GenImage. The GenImage rows show how the baseline behaves on generators and image sizes it was not trained on.
