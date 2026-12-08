# VoiceGuard: Detecting Cloned Voices in Phone Calls

GenAI course project · Eyal Raveh

**Status: mid-term (December 8, 2026).** Slides: [`Slides/VoiceGuard Mid-Term Presentation (revised).pdf`](Slides/VoiceGuard%20Mid-Term%20Presentation%20%28revised%29.pdf)

## The problem

Voice cloning lets a scammer sound like someone you trust. A small-business owner can get a call in a known supplier's voice asking to send a payment to a new bank account. Banks use voice biometrics, and those have already been bypassed with AI clones. Small businesses usually rely on recognising the voice by ear.

## The project

VoiceGuard is a research prototype that analyses recorded calls to a small business and decides whether the caller is who they claim to be. It combines:

- **Synthetic-speech detection:** is the voice real or generated?
- **Speaker verification:** does the voice match the enrolled person? The supplier's voice is enrolled once, over a trusted channel. With no enrollment, only the detector runs and the action is *verify*.
- **Knowledge questions** from the business's own records

The scores are fused into a calibrated risk score and an action: **allow**, **verify** or **hold**.

The focus is evaluation under phone conditions (8 kHz, codecs, noise) and in a low-resource language, Hebrew, alongside English and Spanish.

## Mid-term progress (status Dec 8, 2026)

### Content-layer pilot (text), v1

8,500 synthetic call transcripts in 5 languages (EN, ES, RU, AR, HE), 10 scenarios, 35% scam; templates drafted with Claude. Train, validation and test use disjoint templates (test: 1,676 calls, 617 scams). Code: [`Code/text_pilot/`](Code/text_pilot/).

| Baseline | F1 (scam), test |
|---|---|
| B0 Majority class | 0.00 |
| B1 Keyword rules | 0.82 |
| B2 Length only | 0.74 |
| B3 TF-IDF words + logistic regression | 0.87 |
| B4 TF-IDF characters + LR, threshold 0.58 from template-disjoint validation | **0.93 [0.92, 0.94]** |

- **Leakage:** a random split gives F1 = 1.00; only a template-disjoint test is meaningful.
- **Unseen language:** B4 drops sharply in a new script; the model leans on digits (money amounts appear only in scams). A mitigation was tested and did not remove the shortcut.
- **Label check:** 100 calls re-labelled blind by an LLM (not a human): 100/100 agree. A human second annotator is still open.

### Audio set v1 (real vs. synthetic)

- **English:** LibriSpeech dev-clean (real) + XTTS-v2 clones. **Hebrew:** Common Voice (real) + kNN-VC voice conversion, test only (21 speakers).
- Phone simulation: 300–3400 Hz, 8 kHz, mu-law, noise at 10–20 dB SNR.
- 659 evaluation clips, speaker-disjoint, QC passed. Counts: [`Results/audio_v1_counts.csv`](Results/audio_v1_counts.csv). Notebook: [`Code/audio/VoiceGuard_stage1_audio_v1.ipynb`](Code/audio/).

### Detection baselines (stage 2)

EER, lower is better (0.5 = chance). Full metrics with bootstrap CIs: [`Results/audio_stage2_results.csv`](Results/audio_stage2_results.csv). Notebook: [`Code/audio/VoiceGuard_stage2_detection.ipynb`](Code/audio/).

| Model | EN clean | EN phone | HE clean | HE phone |
|---|---|---|---|---|
| S0 Shortcut check (duration, loudness, silence) | 0.084 | 0.349 | 0.603 | 0.475 |
| C1 CNN on log-mel (trained on EN) | **0.016** | 0.234 | 0.319 | 0.393 |
| A1 AASIST zero-shot | 0.383 | 0.350 | 0.422 | 0.504 |

- **Artefact:** S0 never hears the voice yet reaches 0.08 on EN clean, so real and fake EN clips differ in recording properties; the CNN result there partly rides on this.
- Phone audio and Hebrew (unseen language and generator) are much harder. The target (EER <= 10% on phone audio) is **not met yet**.
- Earlier 5-voice pilot (kept): a clean-only model fell from 1.00 to 0.20 on phone audio.

## Planned methods

| Component | Model |
|---|---|
| Detection baseline | CNN on log-mel spectrograms |
| Deepfake detector | XLS-R + classification head; AASIST zero-shot for comparison |
| Speaker verification | ECAPA-TDNN (pretrained) |
| Fusion | Average (baseline), then logistic regression |
| Content check (stretch goal) | Whisper + LLM |

## Evaluation

- Real vs. synthetic: EER, minDCF, ROC-AUC, PR-AUC
- Call type (genuine, clone, impostor, replay): macro-F1, MCC, confusion matrix
- System: FAR / FRR, recall at FAR ≤ 1%, calibration
- Speaker-disjoint splits, one held-out generator, Hebrew as an unseen language

## Repository structure

| Folder | Contents |
|---|---|
| `Slides/` | Presentations in PPT and PDF format |
| `Code/` | Python files and notebooks; `Code/text_pilot/` (text pilot) and `Code/audio/` (Colab notebooks for stages 1–2) |
| `Data/` | Audio/text samples, JSON and CSV metadata; `voiceguard_text_v1.csv` is the text pilot data (v0 kept for reference) |
| `Results/` | CSV/JSON results of experiments; `text_pilot_results_v1.json`, `audio_v1_counts.csv` and `audio_stage2_results.csv` hold the numbers in the mid-term slides |
| `Visuals/` | Result figures and visual abstract |

## Next steps

| Stage | Status / target |
|---|---|
| 0. Text pilot v1 | Done, Dec 7 |
| 1. Real audio v1 (EN LibriSpeech + XTTS-v2, HE Common Voice + kNN-VC, phone simulation) | Done, Dec 7 |
| 2. Detection baselines: CNN on log-mel, AASIST zero-shot, shortcut check | Done, Dec 7 |
| 3. Remove the recording artefact; fine-tune XLS-R with phone augmentation; add Spanish and MMS-TTS | Dec 28, 2026 |
| 4. Speaker verification (ECAPA-TDNN) + fusion; replays and impostors | Jan 4, 2027 |
| 5. Final evaluation | Jan 11, 2027 |
| 6. Report and final presentation | Course deadline |
