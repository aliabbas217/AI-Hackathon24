# ADR 0004: Use the upstream backbones frozen, as feature extractors

Date: 2026-12-15 | Status: accepted

## Context
The task says to build on the provided ResNet / RegNet / DLA backbones. End-to-end fine-tuning on 31k
highly correlated frames of 21 videos per fold, four folds, several backbones, on a laptop CPU with a
slow network was not feasible in the time-box.

## Decision
Run each backbone once per video (ImageNet weights, no GTEA fine-tuning, 192x352 input, global-average-pooled
last stage), save `(C, T)` features per video, and train the same heads on them as for the I3D features.
Features are shared by all four folds, which is legitimate because the backbones never see any GTEA label.

## Consequences
ImageNet-pretrained image features carry no motion, so they are expected to be worse than I3D for actions such
as *open* vs *close*. The backbone comparison measures feature quality, not what fine-tuning could reach.
