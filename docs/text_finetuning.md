# Fine-Tuned Text Model

**Model:** `microsoft/deberta-v3-base` with a two-class layer (0 = human, 1 = AI)
**Data:** RAID benchmark, built by [`scripts/build_text_finetune_dataset.py`](../scripts/build_text_finetune_dataset.py)
**Trained:** 26 December 2026 on an Apple M4 laptop (11,708 texts, 2 passes, 91 minutes). Form-2 planned a cloud GPU; it was not needed.

## Results

All numbers come from [`results/text/text_finetuned_evaluation.json`](../results/text/text_finetuned_evaluation.json); every single score is in [`results/text/text_finetuned_scores.csv`](../results/text/text_finetuned_scores.csv). A text is marked as AI when its score is 0.8977 or more. That threshold gave the best accuracy on the validation part, and the test parts were not used to choose anything.

| Texts | Human / AI | Accuracy | AUROC | Human texts marked as AI | AI texts missed |
|---|---|---|---|---|---|
| Validation (threshold chosen here) | 712 / 712 | 95.5% | 0.989 | 3.2% | 5.8% |
| Test: new documents | 737 / 737 | 94.4% | 0.990 | 4.5% | 6.7% |
| Unseen AI model: ChatGPT | 737 / 255 | 96.6% | 0.997 | 4.5% | 0.4% |
| Unseen topic: reviews | 678 / 678 | 64.1% | 0.926 | 70.2% | 1.6% |
| Test texts cut to 50 words | 737 / 737 | 87.7% | 0.945 | 14.5% | 10.0% |

"Unseen AI model" compares ChatGPT texts with the human texts of the test part, so its human column repeats the one above it. With the usual threshold of 0.5, test accuracy would be 94.3%.

**By AI model (test)**

| AI model | Texts | Missed |
|---|---|---|
| cohere | 72 | 19.4% |
| cohere-chat | 71 | 7.0% |
| gpt2 | 75 | 14.7% |
| gpt3 | 72 | 1.4% |
| gpt4 | 71 | 0.0% |
| llama-chat | 75 | 1.3% |
| mistral | 75 | 6.7% |
| mistral-chat | 76 | 2.6% |
| mpt | 74 | 13.5% |
| mpt-chat | 76 | 0.0% |

**By topic (test)**

| Topic | Human / AI | Accuracy | Human texts marked as AI | AI texts missed |
|---|---|---|---|---|
| abstracts | 124 / 124 | 97.2% | 0.8% | 4.8% |
| books | 105 / 105 | 92.9% | 4.8% | 9.5% |
| news | 95 / 95 | 92.6% | 2.1% | 12.6% |
| poetry | 107 / 107 | 92.5% | 10.3% | 4.7% |
| recipes | 108 / 108 | 98.2% | 1.8% | 1.8% |
| reddit | 94 / 94 | 93.1% | 8.5% | 5.3% |
| wiki | 104 / 104 | 93.8% | 3.9% | 8.6% |

## Limits

- **It often fails on topics it was not trained on.** 70.2% of human-written reviews are marked as AI. The other seven topics were in the training data, so their results are the good case. Scores still rank reviews fairly well (AUROC 0.926), but the threshold does not fit them.
- **Short texts are harder.** Cut to 50 words, 14.5% of human texts are marked as AI, against 4.5% at full length.
- **Some AI models are missed more often:** Cohere (19.4%), GPT-2 (14.7%) and MPT (13.5%).
- RAID is English only and has no texts from AI models released after 2023. Reworded or altered AI texts were not tested.

A result is a hint, never proof that someone used AI.

## How It Works

- **Data:** eight topics, texts without RAID's text attacks. Human and AI texts written for the same source stay in one part. ChatGPT and all reviews are kept out of training and validation. The old split is not used because its test texts leak into training ([audit](text_dataset_audit.md)).
- **Training:** the word embeddings and the 4 lowest layers are frozen, which saves memory. 30% of the training texts are shortened to 30–150 words so that the model also sees short texts. The pass with the best validation score is kept: the first (macro F1 0.947); the second was worse (0.897).
- **Long texts:** the service reads up to 8 windows of 256 tokens (about 1,500 words) and averages their scores.
- **No model, no answer:** without a trained model the service answers `503` and the website says so. Before, it answered with an untrained model, which was guessing.

## Reproduce

The weights (738 MB) are not in Git.

```bash
pip install -r services/text-service/training/requirements-train.txt
python scripts/build_text_finetune_dataset.py
python services/text-service/training/finetune.py \
    --manifest-path datasets/raid/text_finetune.csv \
    --output-dir services/text-service/outputs/deberta-v3-base-finetuned \
    --epochs 2 --batch-size 8 --max-length 256 \
    --warmup-ratio 0.1 --crop-prob 0.3 --freeze-layers 4
rm results/text/text_finetuned_scores.csv   # otherwise the stored scores are used
python scripts/evaluate_text_finetuned.py
```

The last step also writes `decision.json` with the threshold into the model folder. The service loads that folder by default; `MODEL_PATH` can name another one. Docker mounts `services/text-service/outputs`. A new training run gives slightly different numbers.

Tests: `pytest services/text-service/tests/test_predict.py tests/test_text_finetune_split.py`

## Cloud GPU run

Colab notebook: [`notebooks/text_finetune_colab.ipynb`](../notebooks/text_finetune_colab.ipynb) (runs `finetune.py` with the settings in [Reproduce](#reproduce), writing output to Google Drive with `--epochs 3` and `--save-total-limit 3`).

- **GPU:** T4 (Google Colab), 3 epochs (trained 1 January 2027)
- **Epoch 1 time:** 4.44 minutes (validation macro F1: 0.9445)
- **Epoch 2 time:** 4.52 minutes (validation macro F1: 0.8980)
- **Epoch 3 time:** 4.53 minutes (validation macro F1: 0.9103)
- **Best epoch:** 1 (validation macro F1: 0.9445)
- **Zip size:** 484.9 MB
- **Evaluation:** 2 January 2027, 4.30 minutes on `cuda:0`
- **Chosen threshold (`decision.json`):** 0.7544

| Texts | Human / AI | Accuracy | AUROC | Human texts marked as AI | AI texts missed |
|---|---|---|---|---|---|
| Validation (threshold chosen here) | 712 / 712 | 95.4% | 0.986 | 3.5% | 5.6% |
| Test: new documents | 737 / 737 | 94.4% | 0.988 | 4.3% | 6.9% |
| Unseen AI model: ChatGPT | 737 / 255 | 96.7% | 0.997 | 4.3% | 0.4% |
| Unseen topic: reviews | 678 / 678 | 62.8% | 0.921 | 71.5% | 2.8% |
| Test texts cut to 50 words | 737 / 737 | 85.9% | 0.943 | 19.4% | 8.8% |

This is a second training run, so the numbers differ slightly from the Apple M4 run in the main table above, and unseen `reviews` remain a known weakness.
