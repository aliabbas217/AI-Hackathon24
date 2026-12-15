# ADR 0001: Use the public MS-TCN pre-computed I3D features instead of raw frames

Date: 2026-12-15 | Status: accepted

## Context
The upstream README tells participants to download GTEA frames and XML labels with `curl` commands that
embed another person's Google session cookies. I did not run or copy them. The official GTEA site
(`sites.google.com/view/gtea`) redirects anonymous visitors to a Google sign-in page, and the labels
Drive folder is not reachable without credentials from a script. No public mirror of the raw GTEA
videos or frames was found.

What *is* publicly downloadable is the GTEA part of the MS-TCN data package (Farha and Gall, CVPR 2019),
mirrored on Hugging Face (`dinggd/gtea`) and Zenodo (record 3625992): per-frame 2048-d I3D features
(15 fps), frame-level action labels, a class mapping (11 classes incl. background) and the 4 official
leave-one-subject-out splits. This is exactly the layout that upstream `dataloader/action_dataloader.py`
(`BatchGenerator`) already reads (`features/*.npy` of shape `(D, T)`, `groundTruth/*.txt`, `mapping.txt`),
and its 11-entry `action_mapping` in `config_hyper.yaml` equals the class list in the package.

## Decision
Solve the same task (egocentric fine-grained action recognition / segmentation on GTEA, same label
set, same subject-wise protocol) on the public pre-extracted features. Raw frames and XML are not used.

## Consequences
- The upstream ResNet / RegNet / DLA backbones cannot be run on this data (they need RGB frames), so there
  is no honest ResNet-vs-RegNet-vs-DLA comparison. The "backbone" axis of the ablation is replaced by
  an input-stream ablation (RGB-stream vs flow-stream vs both I3D halves) and by the temporal head.
  This is a stated deviation, not a silent one.
- Features were extracted by the MS-TCN authors with an I3D pretrained on Kinetics and *not* fine-tuned
  on GTEA, so absolute numbers are comparable to the published MS-TCN family, not to an end-to-end model.
- The upstream `utils/xml_loader.py` XML files describe hand boxes/keypoints, a different annotation type; they
  are not needed for the action task.
