# VoiceGuard: Detecting Cloned Voices in Phone Calls

GenAI course project · Eyal Raveh

**Status: December 18, 2026.** The project now focuses on the audio only: is the voice real or cloned, and does it belong to the person it claims to be? Mid-term slides: [`Slides/VoiceGuard Mid-Term Presentation (revised).pdf`](Slides/VoiceGuard%20Mid-Term%20Presentation%20%28revised%29.pdf)

## The problem

Voice cloning lets a scammer sound like someone you trust. A small-business owner can get a call in a known supplier's voice asking to send a payment to a new bank account. Banks use voice biometrics, and those have already been bypassed with AI clones. Small businesses usually rely on recognising the voice by ear.

## The project

VoiceGuard is a research prototype that analyses the audio of recorded calls and decides whether the caller is who they claim to be. It combines two audio checks:

- **Synthetic-speech detection:** is the voice real or generated?
- **Speaker verification:** does the voice match the enrolled person? The supplier's voice is enrolled once, over a trusted channel. With no enrollment, only the detector runs and the action is *verify*.

The two scores are fused into a calibrated risk score and an action: **allow**, **verify** or **hold**.

**Research question:** how robust are synthetic-speech detection and speaker verification under phone compression, language shift and generator shift, with a focus on Hebrew?

## Data

| Set | Real speech | Synthetic speech | Use |
|---|---|---|---|
| English, stage 3 | [In-the-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild) (Müller et al., 2022), 58 public figures | Deepfakes of the same speakers from online videos | Train / val / test, speaker-disjoint |
| English, stages 1–2 | LibriSpeech dev-clean | XTTS-v2 clones | First baselines (found a recording artefact, see below) |
| Hebrew | Common Voice 27.0, 21 speakers | kNN-VC voice conversion (ours) and Edge-TTS from [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) (Müller et al., CC BY-NC 4.0) | Test only: unseen language; two generators separate the language effect from the generator effect |

Every clip can be run through a phone simulation: 300–3400 Hz, 8 kHz, G.711 mu-law, noise at 10–20 dB SNR.

## Results so far

### Stage 1: audio set v1

659 evaluation clips, speaker-disjoint, QC passed. Counts: [`Results/audio_v1_counts.csv`](Results/audio_v1_counts.csv). Notebook: [`Code/audio/VoiceGuard_stage1_audio_v1.ipynb`](Code/audio/).

### Stage 2: detection baselines

EER, lower is better (0.5 = chance). Full metrics with bootstrap CIs: [`Results/audio_stage2_results.csv`](Results/audio_stage2_results.csv). Notebook: [`Code/audio/VoiceGuard_stage2_detection.ipynb`](Code/audio/).

| Model | EN clean | EN phone | HE clean | HE phone |
|---|---|---|---|---|
| S0 Shortcut check (duration, loudness, silence) | 0.084 | 0.349 | 0.603 | 0.475 |
| C1 CNN on log-mel (trained on EN) | **0.016** | 0.234 | 0.319 | 0.393 |
| A1 AASIST zero-shot | 0.383 | 0.350 | 0.422 | 0.504 |

- **Artefact:** S0 never hears the voice yet reaches 0.08 on EN clean, so the real and cloned English clips differ in recording properties; the CNN result there partly rides on this. Stage 3 therefore switches English to In-the-Wild and gives every clip the same preprocessing.
- Phone audio and Hebrew are much harder. The target (EER ≤ 10% on phone audio) is **not met yet**.

### Stage 3: In-the-Wild + fine-tuned XLS-R (running)

Notebook: [`Code/audio/VoiceGuard_stage3_itw_xlsr.ipynb`](Code/audio/). Same preprocessing for all clips (trimmed silence, same loudness, 4 s), XLS-R 300M fine-tuned with phone augmentation, tested on In-the-Wild and Hebrew (kNN-VC and MLAAD Edge-TTS fakes), clean and phone.

## Methods

| Component | Model |
|---|---|
| Shortcut check | Logistic regression on duration, loudness, silence |
| Detection baseline | CNN on log-mel spectrograms |
| Deepfake detector | XLS-R 300M + classification head; AASIST zero-shot for comparison |
| Speaker verification | ECAPA-TDNN (pretrained) |
| Fusion | Average (baseline), then logistic regression |

## Evaluation

- Real vs. synthetic: EER (bootstrap 95% CI), minDCF, ROC-AUC, recall at 1% false alarms
- System: FAR / FRR, recall at FAR ≤ 1%, calibration
- Speaker-disjoint splits, clean vs. phone, Hebrew as an unseen language and generator

## Repository structure

| Folder | Contents |
|---|---|
| `Slides/` | Presentations in PPT and PDF format |
| `Code/audio/` | Colab notebooks for stages 1–3 |
| `Data/` | Metadata; audio is not stored here (licences and size), the notebooks rebuild or download it |
| `Results/` | CSV/JSON results of each stage |
| `Visuals/` | Result figures and visual abstract |

`Code/text_pilot/`, `Data/voiceguard_text_*.csv`, `Data/label_check_sample.csv` and the `text_pilot_*` / `label_check_*` results belong to an early text pilot (scam detection from call transcripts). It was shown at the mid-term and is **no longer part of the project**; the files are kept only as a record.

## Next steps

| Stage | Status / target |
|---|---|
| 1. Real audio v1 (EN LibriSpeech + XTTS-v2, HE Common Voice + kNN-VC, phone simulation) | Done, Dec 7 |
| 2. Detection baselines: CNN on log-mel, AASIST zero-shot, shortcut check | Done, Dec 7 |
| 3. English from In-the-Wild, same preprocessing for all clips, XLS-R fine-tuned with phone augmentation | Dec 28, 2026 |
| 4. Speaker verification (ECAPA-TDNN) + fusion; impostors and clones; integration test (notebook ready: `Code/audio/VoiceGuard_stage4_verification_fusion.ipynb`) | Jan 4, 2027 |
| 5. Final evaluation | Jan 11, 2027 |
| 6. Report and final presentation | Course deadline |
