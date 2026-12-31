# VoiceGuard: Detecting Cloned Voices in Phone Calls

A research prototype that takes a recorded call and the supplier the caller claims to be, and answers two questions: is the voice synthetic, and is it that supplier? The output is an action: **allow**, **verify** or **hold**.

GenAI course project · Eyal Raveh

[Final slides (PDF)](Slides/VoiceGuard%20Final%20Presentation.pdf) · [PowerPoint](Slides/VoiceGuard%20Final%20Presentation.pptx) · [Final report](Report/VoiceGuard%20Final%20Report.pdf)

![Visual abstract: call audio, detector, speaker verification, decision, and the main results](Visuals/visual_abstract.png)

## Motivation

Voice cloning lets a scammer sound like someone you trust. In 2019 the CEO of a UK energy firm sent [€220,000](https://incidentdatabase.ai/reports/1653/) after a call in his boss's cloned voice. In a 2025 Gartner survey of security leaders, [44% of businesses](https://www.theregister.com/2025/09/23/gartner_ai_attack/) reported at least one deepfake audio call against their staff.

A small business is an easy target. It pays suppliers after a phone call and has no voice-security tool, so it recognises callers by ear. None of the four detection studies reviewed for this project ([ASVspoof 5](https://arxiv.org/abs/2408.08739), [MLAAD](https://arxiv.org/abs/2401.09512), [Marek et al.](https://arxiv.org/abs/2412.17924), [XMAD-Bench](https://arxiv.org/abs/2506.00462)) tests Hebrew on a phone line.

## Problem statement

| | |
|---|---|
| **Input** | A recorded call (16 kHz audio) and the claimed supplier, whose voice was enrolled once with 3 clips |
| **Output** | Synthetic-speech score, speaker-match score, and an action: allow, verify or hold |
| **Task** | Binary detection (real or synthetic) and speaker verification, fused into one decision |
| **Constraints** | Phone band of 300–3400 Hz, short clips (4 s), little Hebrew data |
| **Targets** | Detector EER ≤ 0.10 on phone audio; verification EER ≤ 0.05; FAR ≤ 1% with FRR ≤ 10% for the system |

**Research question:** how robust are synthetic-speech detection and speaker verification under phone compression, language shift and generator shift, with a focus on Hebrew?

### Real inputs and outputs

From the stage 4 integration test ([all 20 calls](Results/audio_stage4_integration_test.csv)):

| Call | Truth | Match score | Synthetic score | Action | |
|---|---|---|---|---|---|
| English, supplier `en_8297` | Real supplier | 0.722 | 0.003 | allow | ✓ |
| English, supplier `en_8297` | **Clone** of the supplier | 0.723 | 0.003 | allow | ✗ The clone matches as well as the real voice, and the detector misses it |
| Hebrew, supplier `he_b6bcd36b200c` | Clone of the supplier | 0.509 | 0.679 | hold | ✓ |
| Hebrew, supplier `he_7c401322bc59` | Another person | 0.055 | 0.003 | hold | ✓ |
| Hebrew, supplier `he_9ce4a741088b` | Real supplier | 0.460 | 0.003 | verify | Real supplier delayed: a weak voice match |

## Pipeline and models

![Pipeline from a recorded call to an action](Visuals/pipeline.png)

| Component | Model | Why | Status in this project |
|---|---|---|---|
| S0 shortcut check | Logistic regression on length, loudness, leading silence | Shows whether real and fake clips differ in how they were recorded | Built here |
| C1 detector | 4-block CNN on 64-band log-mel, about 0.24 M parameters | A simple model that can be trained from scratch on little data | Built and trained here |
| X1 detector | [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m), mean pooling, linear head | Multilingual pretraining, so a fair chance in Hebrew | Pretrained, fine-tuned here |
| A1 detector | [AASIST](https://github.com/clovaai/aasist), ASVspoof 2019 LA weights | What an off-the-shelf detector does here (zero-shot) | Reused as is |
| Verification | [ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Standard speaker embedding, no training needed | Reused as is |
| Fusion | Average, then logistic regression | Two interpretable baselines for combining scores | Built here |

What is new is the evaluation setting: phone audio, Hebrew and an unseen generator tested together, for detection and verification. The architectures are existing ones.

## Datasets

| Dataset | Used for | Size used | Licence | Access |
|---|---|---|---|---|
| [LibriSpeech dev-clean](https://www.openslr.org/12) | Real English, round 1 and verification | 40 speakers | CC BY 4.0 | Downloaded by the stage 1 notebook |
| [Common Voice 27.0 Hebrew](https://commonvoice.mozilla.org/en/datasets) | Real Hebrew, test only | 21 speakers | CC0 | Manual download, then upload to Drive |
| [In-the-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild) | Real and fake English, round 2 | Up to 50 clips per speaker and label | CC BY-SA 4.0 | Downloaded by the stage 3 and 5 notebooks |
| VoiceGuard audio v1 (made here) | Clones of the LibriSpeech and Common Voice speakers | 659 evaluation clips | Research use; follows the source licences | Rebuilt by the stage 1 notebook |

**Splits are by speaker.** Round 1 English: 28 / 6 / 6 speakers. In-the-Wild: 70 / 15 / 15% of speakers. Hebrew: test only. Counts per split: [`Results/audio_v1_counts.csv`](Results/audio_v1_counts.csv).

**Known limits:** 6 English test speakers in round 1, read speech, a simulated phone line, and one Hebrew generator, so language and generator change together. Audio is not stored here because of size and licences.

## Generating the clones

No public set has cloned Hebrew voices over a phone line, so the clones were made here.

- **English:** [XTTS-v2](https://huggingface.co/coqui/XTTS-v2) reads a sentence of another speaker in the target's voice, from 3 reference clips.
- **Hebrew:** XTTS-v2 has no Hebrew, so [kNN-VC](https://github.com/bshall/knn-vc) converts another speaker's recording into the target's voice (4 nearest frames).
- **Controlled:** speaker, language, generator, clean or phone. The same number of real and cloned clips is requested per speaker.
- **Filter:** clips under 2 s or over 15 s, near silence, or clipped are dropped, by the same rule for real and fake: 40 real and 33 XTTS-v2 clips by length, 10 kNN-VC clips by clipping. Log: [`Results/audio_v1_qc_log.json`](Results/audio_v1_qc_log.json).
- **Labels** are known by construction. Reference clips are never evaluated.
- **Phone copy:** 300–3400 Hz, 8 kHz, G.711 μ-law, noise at 10–20 dB SNR.

The second round also tests on fakes that were not made here (In-the-Wild).

## Training

| | C1 CNN, round 1 | C1 CNN, round 2 | X1 XLS-R 300M |
|---|---|---|---|
| Start | Random | Random | `facebook/wav2vec2-xls-r-300m`, conv front end frozen |
| Data | 293 clips, clean + phone | In-the-Wild train, clean + phone | In-the-Wild train, 50% phone simulation on the fly |
| Optimiser | Adam | Adam | AdamW |
| Learning rate | 1e-3 | 1e-3 | 1e-5 (head 1e-3) |
| Batch / epochs | 32 / 30 | 32 / 20 | 8 / 5 |
| Regularisation | Dropout 0.3, weight decay 1e-4, SpecAugment | Same | Dropout 0.2, weight decay 1e-4, gradient clipping |

Loss: binary cross-entropy. Checkpoint: the epoch with the lowest validation EER. Seed: 42. Hardware: one Colab T4 GPU.

These are standard values, not tuned ones, and each reported model was trained once. A search with repeated runs is ready (stage 5 below); its results are not in yet.

## Evaluation

- **Detection:** EER with a 95% bootstrap interval, minDCF, AUC, and clones caught at 1% false alarms.
- **System:** EER against impostors, against clones and against both; FAR and FRR at thresholds set on validation; macro-F1 for the call type.
- **Fairness of the comparison:** all models get the same clips, trimming, phone copies and metrics. Fusion and thresholds never see test speakers.

## Results

EER, lower is better, 0.5 is chance.

### Round 1: LibriSpeech and XTTS-v2 clones

EER, lower is better (0.5 = chance). Full metrics with bootstrap CIs: [`Results/audio_stage2_results.csv`](Results/audio_stage2_results.csv). Notebook: [`Code/audio/VoiceGuard_stage2_detection.ipynb`](Code/audio/).

| Model | EN clean | EN phone | HE clean | HE phone |
|---|---|---|---|---|
| S0 Shortcut check (duration, loudness, silence) | 0.084 | 0.349 | 0.603 | 0.475 |
| C1 CNN on log-mel (trained on EN) | **0.016** | 0.234 | 0.319 | 0.393 |
| A1 AASIST zero-shot | 0.383 | 0.350 | 0.422 | 0.504 |

- **Artefact:** S0 never hears the voice yet reaches 0.08 on EN clean, so the real and cloned English clips differ in recording properties; the CNN result there partly rides on this. Round 2 therefore switches English to In-the-Wild and gives every clip the same preprocessing.
- Phone audio and Hebrew are much harder. The target (EER ≤ 10% on phone audio) was **not met**.

### Round 2: In-the-Wild and fine-tuned XLS-R

Same preprocessing for all clips (trimmed silence, same loudness, 4 s), XLS-R 300M fine-tuned with phone augmentation. Full metrics: [`Results/audio_stage3_results.csv`](Results/audio_stage3_results.csv). Notebook: [`Code/audio/VoiceGuard_stage3_itw_xlsr.ipynb`](Code/audio/).

| Model (EER) | ITW clean | ITW phone | HE kNN-VC clean | HE kNN-VC phone |
|---|---|---|---|---|
| S0 Shortcut check (raw recordings) | 0.407 | 0.407 | 0.500 | 0.500 |
| C1 CNN on log-mel, retrained | 0.147 | **0.132** | 0.355 | **0.372** |
| X1 XLS-R 300M fine-tuned | **0.072** | 0.143 | **0.351** | 0.512 |
| A1 AASIST zero-shot | 0.398 | 0.472 | 0.442 | 0.475 |

![Round 2 EER per model and test condition](Visuals/stage3_eer.png)

- XLS-R halves the CNN's error on clean English. On the phone their intervals overlap, and neither carries over to Hebrew.
- The target (EER ≤ 10% on phone audio) is **not met**: the best phone EER is 0.132.
- S0 is computed on the raw recordings, before preprocessing. It rose from 0.084 to 0.407, so the recording cue is much weaker but not gone.

### Speaker verification and fusion

Full metrics: [`Results/audio_stage4_results.csv`](Results/audio_stage4_results.csv), [`Results/audio_stage4_system_metrics.csv`](Results/audio_stage4_system_metrics.csv), [`Results/audio_stage4_call_type_f1.csv`](Results/audio_stage4_call_type_f1.csv). Notebook: [`Code/audio/VoiceGuard_stage4_verification_fusion.ipynb`](Code/audio/).

| EER | EN clean | EN phone | HE clean | HE phone |
|---|---|---|---|---|
| Verification only, vs. human impostors | 0.000 | 0.065 | 0.008 | 0.080 |
| Verification only, vs. clones | 0.383 | 0.484 | 0.252 | 0.446 |
| Whole system: verification only | 0.127 | **0.154** | **0.096** | **0.157** |
| Whole system: detector only (XLS-R) | 0.478 | 0.489 | 0.481 | 0.505 |
| Whole system: fusion, average | **0.097** | 0.159 | 0.314 | 0.389 |
| Whole system: fusion, logistic regression | 0.100 | 0.159 | 0.212 | 0.302 |

- Verification stops human impostors; its target (EER ≤ 5%) is met on clean audio and missed on the phone. Clones fool it.
- Fusion gives no clear gain in English and is worse in Hebrew. The detector does not carry over to our clones, even in clean English (EER 0.299).
- Using the detector's log-odds instead of its probability does not fix this: with logistic regression, EER is 0.100, 0.135, 0.206 and 0.318 in the four conditions. This check was decided after seeing the test results, so it is exploratory: [`Results/fusion_logodds.csv`](Results/fusion_logodds.csv).
- The proposal's system target (FAR ≤ 1% with FRR ≤ 10%) is **not met**. One decision takes 0.06 s on a T4.

![Confusion matrices of the call type](Visuals/call_type_confusion.png)

Counts: [`Results/audio_stage4_confusion.csv`](Results/audio_stage4_confusion.csv).

### Where it fails and why

| Failure | Evidence | Likely cause |
|---|---|---|
| Phone line | Round 1 CNN: 0.016 → 0.234 | The band limit and noise remove high-frequency traces |
| Clones that sound right | Clone and real call of `en_8297` both match at 0.72 | A good clone copies exactly what verification measures |
| New generator | XLS-R: 0.072 on In-the-Wild, 0.299 on XTTS-v2 clones | It learned the traces of the generators it was trained on |
| Fusion in Hebrew | EER 0.096 → 0.212 | The detector separates real from cloned Hebrew poorly (EER 0.351). Rescaling its score did not help (0.206) |
| Near-perfect round 1 score | S0 reaches 0.084 without hearing the voice | Real and cloned clips came from different pipelines |

## Reproduce

Python 3.11 or newer. A GPU is needed for XLS-R; the CNN also runs on a CPU.

```bash
git clone https://github.com/eyalr321/voiceguard-cloned-voice-detection
cd voiceguard-cloned-voice-detection
pip install -r requirements.txt
python -m pytest tests
```

**The published numbers** come from the notebooks, run in order in Colab on a T4 (Runtime → Run all). They save to Google Drive under `VoiceGuard/`.

| Notebook | What it makes |
|---|---|
| [Stage 1](https://colab.research.google.com/github/eyalr321/voiceguard-cloned-voice-detection/blob/main/Code/audio/VoiceGuard_stage1_audio_v1.ipynb) | The clones, phone copies, quality log and splits |
| [Stage 2](https://colab.research.google.com/github/eyalr321/voiceguard-cloned-voice-detection/blob/main/Code/audio/VoiceGuard_stage2_detection.ipynb) | Round 1 detectors |
| [Stage 3](https://colab.research.google.com/github/eyalr321/voiceguard-cloned-voice-detection/blob/main/Code/audio/VoiceGuard_stage3_itw_xlsr.ipynb) | Round 2 detectors |
| [Stage 4](https://colab.research.google.com/github/eyalr321/voiceguard-cloned-voice-detection/blob/main/Code/audio/VoiceGuard_stage4_verification_fusion.ipynb) | Verification, fusion, decisions, 20-call integration test |
| [Stage 5](https://colab.research.google.com/github/eyalr321/voiceguard-cloned-voice-detection/blob/main/Code/audio/VoiceGuard_stage5_tuning_seeds.ipynb) | Log-odds fusion (done); hyperparameter search and repeated runs (results pending) |

**The same training from the command line:**

```bash
# data: unzip In-the-Wild into data/raw/itw (release_in_the_wild.zip from Hugging Face)
python -m src.prepare --itw data/raw/itw --out data/processed

# train one model, then recompute its metrics from the saved scores
python -m src.train --config configs/cnn.yaml  --out results/runs/cnn
python -m src.train --config configs/xlsr.yaml --out results/runs/xlsr
python -m src.evaluate results/runs/cnn/test_scores.csv results/runs/xlsr/test_scores.csv

# search on validation speakers, then repeat the winner with several seeds
python -m src.sweep --config configs/sweep_cnn.yaml

# figures
python Visuals/make_figures.py
```

Expected output of `src.evaluate`: one row per test condition with the clip counts, EER, two 95% intervals (over clips and over speakers), minDCF, AUC and recall at 1% false alarms. The scripts follow the stage 3 settings, but augmentation is drawn anew every epoch, so numbers will differ slightly from the published run. No API keys are needed; see [`.env.example`](.env.example).

## Repository structure

| Folder | Contents |
|---|---|
| `src/`, `configs/`, `tests/` | Preprocessing, models, training, evaluation, search |
| `Code/audio/` | Colab notebooks for stages 1–5 |
| `Data/` | Data notes; audio is downloaded or rebuilt |
| `Results/` | CSV and JSON results of each stage |
| `Slides/` | Proposal, mid-term and final presentations |
| `Report/` | Final report |
| `Visuals/` | Visual abstract, pipeline and result figures |

`Code/text_pilot/`, `Data/voiceguard_text_*.csv`, `Data/label_check_sample.csv` and the `text_pilot_*` and `label_check_*` results belong to an early text pilot. It is **not part of the project** and is kept only as a record.

## Contributions

Individual project. Eyal Raveh did all parts: problem definition, data generation and quality control, models, experiments, evaluation, slides and documentation. An AI assistant (Claude) helped with code, documentation and slides.

## Licence

The code is under the [MIT licence](LICENSE). Datasets and pretrained models keep their own licences. XTTS-v2 is limited to non-commercial use.
