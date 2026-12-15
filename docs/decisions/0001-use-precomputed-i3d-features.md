# ADR 0001: Dataset source (MS-TCN package) instead of the hackathon's frames + XML

Date: 2026-12-15 | Status: accepted

## Context
The upstream README tells participants to download GTEA frames and XML labels with `curl` commands that
embed another person's Google session cookies. I did not run or copy them. The official GTEA site
(`sites.google.com/view/gtea`) redirects anonymous visitors to a Google sign-in page, and the labels
Drive folder is not reachable from a script without credentials. So the hackathon's own frames/XML could
not be obtained.

What *is* publicly downloadable is the GTEA part of the MS-TCN data package (Farha and Gall, CVPR 2019),
mirrored on Hugging Face (`dinggd/gtea`, 356,669,550 bytes) and Zenodo (record 3625992). It contains, for the
same 28 GTEA videos: the raw `.mp4` videos (15 fps, 720x404), per-frame 2048-d I3D features, frame-level
action labels (11 classes incl. background), and the 4 official leave-one-subject-out splits. Frame counts of
video, features and labels agree for all 28 videos (31,225 frames). Its class list equals the
`action_mapping` already in `dataloader/dataset.yml` / `config_hyper.yaml`, and its `features/*.npy`,
`groundTruth/*.txt`, `mapping.txt` layout is exactly what `dataloader/action_dataloader.py` reads.

## Decision
Solve the same task (egocentric fine-grained action recognition / segmentation on GTEA, same 10 verbs +
background, same subject-wise protocol) on this public package. Two feature sources are compared:
the shipped I3D features, and frozen features that I extract from the raw videos with the upstream
ResNet / DLA / RegNet backbones (`actseg/backbones.py`).

## Consequences
- The hand-box / keypoint XML annotations used by the 2024 multi-task attempt in this fork
  (`utils/xml_loader.py`, `loop.py`) are not public, so that multi-task model cannot be reproduced; this
  follow-up targets only the action label, which is the graded part of the challenge.
- Backbones are used frozen (ImageNet weights, no fine-tuning on GTEA) because of the time-box and a slow
  network / mostly CPU-only setup; the report discusses the effect.
- The shipped I3D features were extracted by the MS-TCN authors with a Kinetics-pretrained I3D that was not
  fine-tuned on GTEA, so those numbers are comparable to the MS-TCN family.
