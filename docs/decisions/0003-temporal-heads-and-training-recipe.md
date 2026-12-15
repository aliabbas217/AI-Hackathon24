# ADR 0003: Temporal heads and a fixed training recipe

Date: 2026-12-15 | Status: accepted

## Decision
Compare four heads on frame features (all in `actseg/models.py`):

| Head | Temporal context | Why it is in the study |
|---|---|---|
| `mlp` | none (1x1 convs) | the "per-frame baseline" the task asks for |
| `tcn` | one stage of 10 dilated residual layers (receptive field ~2k frames) | does context help at all? |
| `mstcn` | 4 stages, later stages refine softmax output (MS-TCN) | the standard strong baseline for GTEA |
| `transformer` | 4-layer encoder, local attention window of +/-64 frames | attention-based alternative |

Training recipe is the MS-TCN default and is fixed for every head and every fold: Adam, lr 5e-4 (2e-4 for the
transformer), batch size 1 video, 50 epochs, cross-entropy plus 0.15 x truncated-MSE smoothing loss on every
stage, no learning-rate schedule, no weight decay, seeds 0/1/2.

## Why not tune
There is no validation fold (21 training videos only), and tuning on the held-out subject would leak. The one
deviation, a lower learning rate for the transformer, was chosen before any run because attention models are
less stable at 5e-4; it was not revisited after seeing results.

## Consequences
Differences below roughly one standard deviation across folds are not meaningful.
