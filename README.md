# VoiceGuard: Detecting Cloned Voices in Phone Calls

GenAI course project · Eyal Raveh

**Status: mid-term (December 2026).** Slides: [`Slides/VoiceGuard Mid-Term Presentation (revised).pdf`](Slides/VoiceGuard%20Mid-Term%20Presentation%20%28revised%29.pdf)

## The problem

Voice cloning lets a scammer sound like someone you trust. A small-business owner can get a call in a known supplier's voice asking to send a payment to a new bank account. Banks use voice biometrics, and those have already been bypassed with AI clones. Small businesses usually rely on recognising the voice by ear.

## The project

VoiceGuard is a research prototype that analyses recorded calls to a small business and decides whether the caller is who they claim to be. It combines:

- **Synthetic-speech detection:** is the voice real or generated?
- **Speaker verification:** does the voice match the enrolled person? The supplier's voice is enrolled once, over a trusted channel. With no enrollment, only the detector runs and the action is *verify*.
- **Knowledge questions** from the business's own records

The scores are fused into a calibrated risk score and an action: **allow**, **verify** or **hold**.

The focus is evaluation under phone conditions (8 kHz, codecs, noise) and in a low-resource language, Hebrew, alongside English and Spanish.

## Mid-term progress

### Content-layer pilot (text)

8,500 synthetic call transcripts in 5 languages (EN, ES, RU, AR, HE), 10 scenarios, 35% scam. The test set uses held-out templates: 1,676 calls, 617 of them scams. Code: [`Code/text_pilot/`](Code/text_pilot/).

| Baseline | F1 (scam) |
|---|---|
| B0 Majority class | 0.00 |
| B1 Keyword rules | 0.82 |
| B2 Length only | 0.74 |
| B3 TF-IDF words + logistic regression | 0.87 |
| B4 TF-IDF characters + logistic regression | **0.95** |

What we learned:

- **Leakage:** a random split gives F1 = 1.00. Only a template-disjoint test is meaningful.
- **Threshold:** tuning the threshold on validation from training templates (0.92) drops B4 recall to 0.24. Calibration will be repeated on a fully disjoint validation set.
- **Unseen language** (train on 4, test on the 5th): B4 F1 falls to 0.57–0.79. In a new script (RU, AR, HE) the model catches only scams with a money amount. Digits are the only shared characters, and in this data amounts appear only in scams: a shortcut to remove.

### Audio pilot

400 clips from 5 English TTS (text-to-speech) voices, each clean and through a phone simulation. A model trained on clean audio drops from 1.00 to 0.20 (chance) on phone audio; training with the phone simulation restores it.

Limits: this identifies which of 5 synthetic voices made a clip. It is not deepfake vs. real-speech detection, and 1.00 on 120 clips shows no generalisation. Possible leakage between the clean and phone versions of a clip is not yet checked.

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
| `Code/` | Python files and notebooks; `Code/text_pilot/` reproduces the mid-term text results |
| `Data/` | Audio/text samples, JSON and CSV metadata; `voiceguard_text_v0.csv` is the text pilot data |
| `Results/` | CSV/JSON results of experiments; `text_pilot_results.json` holds every number in the mid-term slides |
| `Visuals/` | Result figures and visual abstract |

## Next steps

| Stage | Target |
|---|---|
| 1. Real audio v1: Common Voice EN, ES, HE; XTTS-v2 clones, MMS-TTS + kNN-VC, replays, impostors; phone simulation | Dec 2, 2026 |
| 2. Detection baselines: CNN on log-mel, AASIST zero-shot | Dec 9, 2026 |
| 3. Fine-tuned detector: XLS-R | Dec 23, 2026 |
| 4. Speaker verification + fusion | Dec 30, 2026 |
| 5. Final evaluation | Jan 6, 2027 |
| 6. Stretch goals, report and final presentation | Course deadline |
