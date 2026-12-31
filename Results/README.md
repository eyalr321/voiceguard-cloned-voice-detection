# Results

| File | Contents |
|---|---|
| `text_pilot_results_v1.json` | Text pilot v1: splits, near-duplicate check, thresholds, bootstrap CIs, per-language results |
| `text_pilot_results.json` | Text pilot v0 (kept for reference) |
| `label_check_results.json` | Blind label check of 100 calls (LLM reviewer, not human) |
| `audio_v1_counts.csv` | Audio set v1: clips, speakers and minutes per language, split and label |
| `audio_v1_qc_log.json` | Clips dropped by quality control and why |
| `audio_stage2_results.csv` | Stage 2 detectors: EER with 95% bootstrap CI, minDCF, AUC, recall at 1% false alarms |
| `audio_stage3_results.csv` | Stage 3 detectors on In-the-Wild and Hebrew: EER with 95% bootstrap CI, minDCF, AUC, recall at 1% false alarms |
| `audio_stage4_results.csv` | Stage 4 verification and fusion: EER vs. impostors, vs. clones and for the whole system |
| `audio_stage4_system_metrics.csv` | FAR and FRR at thresholds set on validation, speaker-level 95% CI |
| `audio_stage4_call_type_f1.csv` | Macro-F1 for genuine / impostor / clone |
| `audio_stage4_confusion.csv` | Confusion matrices of the call type, verification + detector |
| `audio_stage4_integration_test.csv` | 20 held-out calls scored end to end |
| `fusion_logodds.csv` | Whole-system EER with the detector score as probability or as log-odds (exploratory) |
