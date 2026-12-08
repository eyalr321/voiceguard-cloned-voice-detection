# Code

- `text_pilot/`: text generator and baselines. `generate_v1.py` + `experiments_v1.py` reproduce the mid-term text numbers; `label_check_blind.py` runs the label check.
- `audio/VoiceGuard_stage1_audio_v1.ipynb`: builds audio set v1 in Colab (XTTS-v2 clones, kNN-VC, phone simulation, QC, speaker-disjoint splits).
- `audio/VoiceGuard_stage2_detection.ipynb`: stage 2 detectors (shortcut check, CNN on log-mel, AASIST zero-shot) and metrics.
