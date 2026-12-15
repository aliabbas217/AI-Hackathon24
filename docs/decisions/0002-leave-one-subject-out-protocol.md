# ADR 0002: Evaluate with the 4-fold leave-one-subject-out protocol, no test-set model selection

Date: 2026-12-15 | Status: accepted

## Context
GTEA has 28 videos = 7 activities x 4 subjects. Adjacent clips of one subject share kitchen, clothing, camera
placement and habits, so a random video-level split overstates generalisation.

## Decision
- Use the standard 4 splits (`splits/{train,test}.split{1..4}.bundle`): each fold holds out all 7 videos of one
  subject. `actseg.data.check_no_leakage` raises if a video **or a subject** appears on both sides and runs at the
  start of every fold; it is unit tested.
- Report mean +/- std over the 4 folds. F1@k counts are pooled over a fold's videos (MS-TCN convention); the
  confusion matrix and per-class accuracy are pooled over all 4 folds.
- Train for a fixed number of epochs decided before looking at results (50, the MS-TCN default) and report the
  final-epoch model. No checkpoint is chosen on test performance. Test metrics logged to TensorBoard every 10
  epochs are for learning curves only.
- No validation fold is carved out of the 21 training videos, so hyper-parameters are the published MS-TCN
  defaults and were not tuned on the held-out subject.

## Consequences
Numbers are honest but noisy: each fold has only 7 test videos (~140 action instances), so a one-point
difference between models is within fold-to-fold variance.
