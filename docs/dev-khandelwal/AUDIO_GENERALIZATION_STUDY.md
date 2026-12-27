# Audio Detector on Other Attacks and Recordings

**Author:** Dev Khandelwal (23ESKCA035)  
**Model:** AASIST-L with the published weights and the thresholds from [`AUDIO_ACCURACY_OPTIMIZATION.md`](AUDIO_ACCURACY_OPTIMIZATION.md)

**Result:** the detector works on ASVspoof 2019 recordings, including new attack types. It fails with background noise and on recordings from other datasets, where it marks most real voices as fake.

**Terms:** FAR is the share of fake clips accepted as real. FRR is the share of real clips marked as fake. The equal error rate (EER) is where both are equal. An AUROC of 0.5 is guessing.

![Missed fakes per attack, and error rates on altered recordings](../figures/audio_generalization_gap.png)

---

## 1. Attack Types in ASVspoof 2019 LA

The evaluation set has 13 attacks, A07 to A19, with 4,914 clips each. Eleven are new. **A16 and A19 use the same algorithms as the training attacks A04 and A06**, trained on other data ([Todisco et al., 2019](https://arxiv.org/abs/1904.05441)). Each attack is compared with all 7,355 real clips.

| Attack | Type | Method | Clips | Missed, balanced | Missed, high security | Missed, threshold 0 | EER | AUROC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **A07** | TTS | vocoder+GAN | 4,914 | 0.0611% | 0.0611% | 4.8637% | 0.5534% | 0.999343 |
| **A08** | TTS | neural waveform | 4,914 | 0.0000% | 0.0000% | 0.1221% | 0.2037% | 0.999983 |
| **A09** | TTS | vocoder | 4,914 | 0.0000% | 0.0000% | 0.0000% | 0.0000% | 1.000000 |
| **A10** | TTS | neural waveform | 4,914 | 1.0175% | 0.6105% | **22.3647%** | 1.0016% | 0.997840 |
| **A11** | TTS | griffin lim | 4,914 | 0.0000% | 0.0000% | 0.0814% | 0.1392% | 0.999971 |
| **A12** | TTS | neural waveform | 4,914 | 0.1221% | 0.0204% | 7.0208% | 0.6927% | 0.999290 |
| **A13** | TTS_VC | waveform concat + filtering | 4,914 | 0.0000% | 0.0000% | 0.0407% | 0.2037% | 0.999735 |
| **A14** | TTS_VC | vocoder | 4,914 | 0.0000% | 0.0000% | 0.0000% | 0.0577% | 0.999998 |
| **A15** | TTS_VC | neural waveform | 4,914 | 0.2646% | 0.1221% | 1.5670% | 0.5704% | 0.999685 |
| **A16** (known) | TTS | waveform concatenation | 4,914 | 0.3867% | 0.2035% | 1.1803% | 0.6349% | 0.999776 |
| **A17** | VC | waveform filtering | 4,914 | 3.4392% | 1.9536% | 9.8291% | 1.9150% | 0.998537 |
| **A18** | VC | vocoder | 4,914 | **7.0208%** | **4.7416%** | **18.3150%** | **3.0490%** | 0.995747 |
| **A19** (known) | VC | spectral filtering | 4,914 | 0.5698% | 0.4070% | 1.8315% | 0.7096% | 0.999649 |

TTS is text to speech, VC is voice conversion and TTS_VC combines them.

| Type | Attacks | Clips | EER | AUROC | FAR, balanced | FRR, balanced | FAR, high security | FRR, high security |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **TTS** | A07–A12, A16 | 34,398 | 0.6519% | 0.999458 | 0.2268% | 0.9925% | 0.1279% | 1.7403% |
| **TTS_VC** | A13–A15 | 14,742 | 0.3395% | 0.999806 | 0.0882% | 0.9925% | 0.0407% | 1.7403% |
| **VC** | A17–A19 | 14,742 | **2.0949%** | 0.997977 | **3.6766%** | 0.9925% | **2.3674%** | 1.7403% |

**New and known attacks apart** (balanced threshold): on the 11 new attacks together (54,054 clips) 1.08% are missed and the EER is **1.03%**, slightly above the 1.0% target. On A16 and A19 it is 0.48% and 0.65%. The whole table was recomputed on 26 December 2026 with attack labels from a [public copy of the dataset](https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA); every value matched.

Voice conversion is the hardest type. A18 is missed most often: 7.0% with `balanced` and 4.7% with `high_security`.

---

## 2. Altered Recordings

This is a small test: 65 real and 65 fake clips from the evaluation set, each changed in five ways by software. They are not recordings from real phones or rooms. The first row uses 120 other clips from the development set.

| Recording | Accuracy, balanced | FAR, balanced | FRR, balanced | FAR / FRR, high security | FAR / FRR, forensic | EER | AUROC | Time per clip, CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Development set, unchanged** (`A01`–`A06`, `N=120`) | 99.1667% | 0.0000% | 1.6667% | 0.0% / 1.67% | 0.0% / 0.0% | 0.0000% | 1.0000 | 156.03 ms |
| **Evaluation set, unchanged** (`A07`–`A19`, `N=130`) | **100.0000%** | 0.0000% | 0.0000% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0000% | 1.0000 | 170.10 ms |
| **MP3** (`N=130`) | **100.0000%** | 0.0000% | 0.0000% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0000% | 1.0000 | 170.86 ms |
| **OGG** (`N=130`) | **100.0000%** | 0.0000% | 0.0000% | 0.0% / 1.54% | 0.0% / 0.0% | 0.0000% | 1.0000 | 179.58 ms |
| **8 kHz (phone)** (`N=130`) | 99.2308% | 0.0000% | 1.5385% | 0.0% / 4.62% | 0.0% / 0.0% | 0.0000% | 1.0000 | 167.71 ms |
| **Low volume and clipping (0.35x)** (`N=130`) | 94.6154% | 6.1538% | 4.6154% | **1.54%** / 7.69% | 9.23% / **0.0%** | 4.6154% | 0.9953 | 175.42 ms |
| **Added noise, 15 dB** (`N=130`) | **58.4615%** | 0.0000% | **83.0769%** | 0.0% / 89.23% | 0.0% / **67.69%** | 6.1538% | **0.9853** | 174.66 ms |

- With 15 dB of added noise, 83.1% of real voices are marked as fake. `forensic` lowers this only to 67.7%.
- MP3, OGG and 8 kHz changed the results little. With 65 clips per class, one wrong clip is 1.5%.
- All five changes together lower the accuracy from 100% to 90.5%.
- On 26 December 2026 the test was repeated with 70 real and 70 fake clips chosen again. The noise result was about the same: 82.9%, and 62.9% with `forensic`.

---

## 3. Repeat the Tests

```bash
python scripts/evaluate_audio_in_the_wild.py --la_root <ASVspoof2019 LA folder>   # sections 1 and 2
python scripts/evaluate_audio_independent.py                                      # section 4
```

Results: [`audio_in_the_wild_metrics.json`](../../results/audio/audio_in_the_wild_metrics.json) (sections 1 and 2; despite its name it holds ASVspoof 2019 results) and [`audio_independent_evaluation.json`](../../results/audio/audio_independent_evaluation.json) (section 4).

---

## 4. Independent Datasets

On 26 December 2026, 2,000 random clips from each of two other datasets were scored. Nothing was tuned on them.

| Dataset | Clips (real / fake) | EER (95% range) | AUROC | Real voices flagged as fake | Fakes missed |
|---|---|---|---|---|---|
| ASVspoof 2019 LA, half not used for the threshold | 3,638 / 31,947 | – | – | 0.8% | 1.0% |
| In-the-Wild (public figures, online recordings) | 1,275 / 725 | 44.8% (42.6–46.9) | 0.588 | **86.7%** | 2.8% |
| ASVspoof 5 (newer attacks, other speakers, codecs) | 410 / 1,590 | 36.3% (33.7–39.1) | 0.680 | **97.1%** | 0.5% |

The last two columns use the `balanced` threshold of 1.7633.

- **The detector does not carry over to other recordings.** It calls almost everything fake. An AUROC of 0.588 is close to guessing (0.5), so no threshold can repair it. The `forensic` profile still flags 74.7% and 92.9% of real voices.
- **The threshold fits ASVspoof 2019.** Chosen on one half of the scores (1.666) and measured on the other, it gives about the same error as the value in use.
- **The scoring was checked.** 300 ASVspoof 2019 clips scored the same way match the stored scores to within 0.00003.
- **Limits:** clips were drawn in blocks of 100, and speakers can repeat, so the true ranges may be wider.

A model trained on more varied speech is needed before audio results can be relied on.
