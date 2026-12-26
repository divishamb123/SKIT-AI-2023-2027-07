# Text Detection Baseline Results

**Model:** `microsoft/deberta-v3-base` (PRETRAINED ONLY)

This document records the baseline accuracy and metrics for the completely untrained (pretrained only) DeBERTa-v3-base model on the `test` split of our RAID-based text dataset. It scores the first 100 human and 100 AI texts of that split. The final layer starts at random values, so the result is guessing (~50% accuracy) and changes from run to run. The trained model is described in [text_finetuning.md](text_finetuning.md).

## Metrics
- **Accuracy:** 0.5000
- **Precision:** 0.5000
- **Recall:** 1.0000
- **F1 Score:** 0.6667

## Classification Report
```text
              precision    recall  f1-score   support

   Human (0)       0.00      0.00      0.00       100
      AI (1)       0.50      1.00      0.67       100

    accuracy                           0.50       200
   macro avg       0.25      0.50      0.33       200
weighted avg       0.25      0.50      0.33       200

```
