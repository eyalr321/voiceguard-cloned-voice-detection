# VoiceGuard-Text: content-layer pilot

Synthetic caller-side call transcripts in 5 languages (EN, ES, RU, AR, HE) and text baselines for scam vs. legit.

## Run

```
pip install scikit-learn pandas numpy
python generate.py      # -> data.csv (8,500 calls)
python experiments.py   # -> results.json (all numbers in the mid-term deck)
```

Both scripts use seed 42, so the numbers repeat exactly. A copy of the generated data is in `Data/voiceguard_text_v0.csv`, and of the results in `Results/text_pilot_results.json`.

## Files

- `templates.py`: caller sentences for 10 scenarios (5 scam, 5 legit) in 5 languages. All names, banks and companies are fictional.
- `generate.py`: builds calls from an opener, a core sentence, an optional pressure phrase, an ask sentence and a closer, then adds fillers, ASR-style text (no punctuation) and empty rows.
- `experiments.py`: EDA, cleaning, baselines B0–B4, results by group, error analysis and the unseen-language test.

## Design

- **Template-disjoint test:** each scenario has 3 core sentences and 2 ask sentences. The test pool (20%) uses core 2 with ask 1, and train/validation use cores 0–1 with ask 0. No test sentence appears in training.
- **Cleaning after the split:** empty rows are dropped, train is deduplicated, and test rows also in train are removed (there are none).
- **Validation** comes from the training templates. Tuning the threshold on it is overconfident; template-disjoint validation is the next step.

## Baselines

| | Model |
|---|---|
| B0 | Majority class (legit) |
| B1 | Keyword groups (money, credential, pressure, remote app) in all 5 languages; scam if ≥ k groups; k tuned on validation |
| B2 | Logistic regression on word count |
| B3 | TF-IDF word 1–2-grams + logistic regression (C = 4, balanced, threshold 0.5) |
| B4 | TF-IDF character 2–5-grams + logistic regression (same settings) |

## Known limitation

Money amounts (3+ digits) appear only in scam templates; legit calls contain only times. In an unseen script, the model catches only scams with an amount. Next version: add amounts to legit calls (invoices, orders).

## v1 (mid-term)

```
python generate_v1.py      # -> data_v1.csv: validation rebuilt from its own templates (templates_val.py)
python experiments_v1.py   # -> results_v1.json (Results/text_pilot_results_v1.json)
python label_check_blind.py
```

v1 replaces the validation set with validation-only templates, so validation shares no sentence with train or test. The threshold (0.58) is tuned there. It also adds bootstrap CIs, a near-duplicate check and a digit-shortcut test.
