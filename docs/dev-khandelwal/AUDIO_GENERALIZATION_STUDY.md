# Audio Deepfake Generalization Study — Unseen Generators (`A07`–`A19`) & Acoustic-Channel Stress

**Author:** Dev Khandelwal (`23ESKCA035`)  
**Track:** Audio Deepfake Detection (`AASIST-L` + `ThresholdCalibrator`)  
**Source Metrics:** [`results/audio_in_the_wild_metrics.json`](../../results/audio_in_the_wild_metrics.json)  
**Reproducibility Script:** [`scripts/evaluate_audio_in_the_wild.py`](../../scripts/evaluate_audio_in_the_wild.py)  
**Unit / Invariant Tests:** [`tests/unit/test_audio_generalization.py`](../../tests/unit/test_audio_generalization.py)

---

## 1. Study Objective & Protocol Alignment

In `ASVspoof 2019 Logical Access (LA)`, training and development splits expose only **6 seen spoofing algorithms (`A01`–`A06`)** recorded as clean 16 kHz lossless studio FLAC audio, whereas production deployment exposes the detector to **unseen synthesis/voice-conversion architectures** (`A07`–`A19`) and **non-studio consumer acoustic channels** (codec transcoding, narrowband telephony resampling, ambient room noise, and consumer microphone gain clipping).

Following the cross-domain methodology used across the repository (`classify_audio_domain`, `compute_generalization_gap`), this study quantifies:

1. **Exhaustive Per-Generator Unseen Attack Generalization** across all **13 unseen ASVspoof 2019 LA evaluation attacks (`A07`–`A19`, `63,882` spoof + `7,355` bonafide = `71,237` utterances)** using saved real `AASIST-L.pth` evaluation logits.
2. **Real PyTorch Acoustic-Channel ("In-the-Wild") Domain Shift** using live `AASIST-L.pth` + `AudioPreprocessor.process_bytes()` + `ThresholdCalibrator` inference (`900` total forward passes, `seed = 42`) across **seen clean studio dev (`A01`–`A06`, `N = 120`)** and **unseen eval (`A07`–`A19`, `N = 130` utterances evaluated identically across 6 acoustic channels = `780` eval passes)**.
3. **External Wild Dataset Readiness:** [`scripts/evaluate_audio_in_the_wild.py`](../../scripts/evaluate_audio_in_the_wild.py) supports `--in_the_wild_dir <path>` for *Müller et al. Release-in-the-Wild* (`meta.csv` + audio files); when not mounted locally, it transparently records `status: "not_mounted"` without fabricating external metrics.

---

## 2. Generalization Visualization

![Audio Generalization across Unseen Generators and Acoustic Channels](../figures/audio_generalization_gap.png)

---

## 3. Unseen Attack Generator Generalization (`A07`–`A19`, `N = 71,237`)

Every unseen evaluation spoofing generator (`4,914` spoof utterances each) is scored against the full `7,355`-utterance bonafide evaluation pool:

| Attack ID | Family | Waveform / Synthesis Method | Spoof Samples | Balanced FAR (%) (`τ = 1.7633`) | High-Sec FAR (%) (`τ = 2.4`) | Uncalibrated FAR (%) (`logit > 0`) | Pooled EER (%) | Pooled ROC AUC |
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
| **A16** | TTS | waveform concatenation | 4,914 | 0.3867% | 0.2035% | 1.1803% | 0.6349% | 0.999776 |
| **A17** | VC | waveform filtering | 4,914 | 3.4392% | 1.9536% | 9.8291% | 1.9150% | 0.998537 |
| **A18** | VC | vocoder | 4,914 | **7.0208%** | **4.7416%** | **18.3150%** | **3.0490%** | 0.995747 |
| **A19** | VC | spectral filtering | 4,914 | 0.5698% | 0.4070% | 1.8315% | 0.7096% | 0.999649 |

### Attack Family Aggregation

| Synthesis Family | Attack Systems | Spoof Samples | EER (%) | ROC AUC | Balanced FAR (%) | Balanced FRR (%) | High-Sec FAR (%) | High-Sec FRR (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **TTS** | A07–A12, A16 | 34,398 | 0.6519% | 0.999458 | 0.2268% | 0.9925% | 0.1279% | 1.7403% |
| **TTS_VC** | A13–A15 | 14,742 | 0.3395% | 0.999806 | 0.0882% | 0.9925% | 0.0407% | 1.7403% |
| **VC** | A17–A19 | 14,742 | **2.0949%** | 0.997977 | **3.6766%** | 0.9925% | **2.3674%** | 1.7403% |

**Key Findings:**
- `AASIST-L` generalizes strongly to unseen `TTS` (`0.6519%` EER) and hybrid `TTS_VC` (`0.3395%` EER) architectures, achieving zero Balanced-mode misses on `A08`, `A09`, `A11`, `A13`, and `A14`.
- **Voice Conversion (`VC`, `A17`–`A19`)** represents the hardest unseen attack surface (`2.0949%` family EER), specifically `A18` (`7.0208%` Balanced FAR) and `A17` (`3.4392%` Balanced FAR), because waveform-preserving VC retains natural speaker prosody.
- **Calibration Impact:** On `A10`, naive softmax argmax (`bonafide_logit > 0`) misses `22.3647%` of spoofs; applying calibrated `Balanced` (`1.7633`) cuts misses to `1.0175%`, and `High Security` (`2.4`) tightens `A10` misses to `0.6105%` and `A18` misses from `7.0208%` down to `4.7416%`.

---

## 4. Real `AASIST-L` Acoustic-Channel Domain Shift (`N = 130` Controlled Cohort)

Using deterministic stratified sampling (`seed = 42`), `65` bonafide and `65` unseen spoof (`5` each from `A07`–`A19`) utterances were processed end-to-end through `AudioPreprocessor.process_bytes()` and `AASISTDetector.predict_sync()` with `AASIST-L.pth` under 6 real acoustic conditions (plus a `120`-utterance `LA_dev` seen-attack clean baseline):

| Cohort / Acoustic Channel | Balanced Acc (%) (`τ = 1.7633`) | Balanced FAR (%) | Balanced FRR (%) | High-Sec FAR / FRR (%) (`τ = 2.4`) | Forensic FAR / FRR (%) (`τ = 0.8`) | Channel EER (%) | ROC AUC | Mean CPU Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seen Dev Clean 16 kHz** (`A01`–`A06`, `N=120`) | 99.1667% | 0.0000% | 1.6667% | 0.0% / 1.67% | 0.0% / 0.0% | 0.0000% | 1.0000 | 156.03 ms |
| **Unseen Eval Clean 16 kHz** (`A07`–`A19`, `N=130`) | **100.0000%** | 0.0000% | 0.0000% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0000% | 1.0000 | 170.10 ms |
| **MP3 Lossy Compression** (`N=130`) | **100.0000%** | 0.0000% | 0.0000% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0000% | 1.0000 | 170.86 ms |
| **OGG Vorbis Compression** (`N=130`) | **100.0000%** | 0.0000% | 0.0000% | 0.0% / 1.54% | 0.0% / 0.0% | 0.0000% | 1.0000 | 179.58 ms |
| **8 kHz Narrowband Telephony** (`N=130`) | 99.2308% | 0.0000% | 1.5385% | 0.0% / 4.62% | 0.0% / 0.0% | 0.0000% | 1.0000 | 167.71 ms |
| **Consumer Gain / Soft Clipping (`0.35x`)** (`N=130`) | 94.6154% | 6.1538% | 4.6154% | **1.54%** / 7.69% | 9.23% / **0.0%** | 4.6154% | 0.9953 | 175.42 ms |
| **Ambient Noise (`SNR = 15 dB`)** (`N=130`) | **58.4615%** | 0.0000% | **83.0769%** | 0.0% / 89.23% | 0.0% / **67.69%** | 6.1538% | **0.9853** | 174.66 ms |

### Domain Generalization Gaps (`compute_generalization_gap`)

| Comparison | Accuracy Drop (pp) | FAR Increase (pp) | FRR Increase (pp) | Bonafide F1 Drop | Severity |
|---|---:|---:|---:|---:|---|
| **Seen Attacks (`A01`–`A06`) vs Unseen Clean (`A07`–`A19`)** | -0.8333 pp | +0.0000 pp | -1.6667 pp | -0.008403 | `minimal` |
| **Clean Eval vs Pooled Consumer Channels** (`N=650`) | **+9.5385 pp** (`100.0% → 90.46%`) | +1.2308 pp | **+17.8462 pp** | +0.104027 | **`significant`** |

---

## 5. Operational Takeaways & Mitigations

1. **Lossy Web Codecs & Telephony Are Highly Resilient:** Under `balanced` mode (`τ = 1.7633`), `AASIST-L` achieves `100.0%` accuracy across both MP3 and OGG Vorbis compression and `99.23%` under 8 kHz telephony downsampling (`0.0%` spoof FAR across all three).
2. **Ambient Noise Shifts Operating Bias Toward False Rejections (Not Spoof Misses):** Even at `SNR = 15 dB`, ranking separability stays strong (`ROC AUC = 0.9853`, `EER = 6.1538%` at `τ = -1.5635`), with `0.0%` spoof misses — **but** additive broadband noise shifts genuine speech logits negative, pushing `balanced` Human FRR to `83.08%`.
3. **Runtime Profile Guidance (`ThresholdCalibrator`):**
   - Use **`high_security` (`τ = 2.4`)** for clean/telephone authentication portals where hard VC attacks (`A17`, `A18`) or low-gain clipped spoofs must be blocked (`consumer_gain_clipping` FAR drops `6.15% → 1.54%`; pooled channel FAR drops `1.23% → 0.31%`).
   - Use **`forensic` (`τ = 0.8`)** when triaging noisy field recordings so genuine human speakers are not overly rejected (`pooled FRR` drops `17.85% → 13.54%`, accuracy rises `90.46% → 92.31%`, human F1 rises `0.8960 → 0.9183`).
4. **Next-Phase Recommendation (Sprint 4):** Add SNR-aware noise estimation / Wiener pre-filtering or noise-augmented fine-tuning if field-recorded noisy consumer clips become primary production traffic.
