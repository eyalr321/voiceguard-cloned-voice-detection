# Code

- `audio/VoiceGuard_stage1_audio_v1.ipynb`: builds audio set v1 in Colab (XTTS-v2 clones, kNN-VC, phone simulation, QC, speaker-disjoint splits).
- `audio/VoiceGuard_stage2_detection.ipynb`: stage 2 detectors (shortcut check, CNN on log-mel, AASIST zero-shot) and metrics.
- `audio/VoiceGuard_stage3_itw_xlsr.ipynb`: stage 3, English from In-the-Wild, the same preprocessing for every clip, XLS-R 300M fine-tuned with phone augmentation, tested on In-the-Wild and Hebrew.
- `audio/VoiceGuard_stage4_verification_fusion.ipynb`: stage 4, speaker verification (ECAPA-TDNN) fused with the stage 3 detector; ASV-EER, SPF-EER, SASV-EER, allow / verify / hold decisions and a 20-call integration test.
- `audio/VoiceGuard_stage5_tuning_seeds.ipynb`: stage 5, hyperparameter search on validation speakers and repeated runs, using the code in `src/`.

`text_pilot/` is an early text pilot (scam detection from transcripts). It is no longer part of the project and is kept only as a record.
