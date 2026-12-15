# Devlog

All entries are from the 2026 follow-up session. Times are the machine's local clock (UTC+5) on 2026-12-15 and
are approximate (+/- 10 min; `git log` has the exact commit times). The 2024 work (one commit, see README) is not part of this log.

## 2026-12-15

**15:30** Started the follow-up. Cloned the upstream repo first, then (see 17:00) switched the base to my own fork
once I was told it existed. Read the README: both `curl` download commands embed another person's Google session
cookies. Did not run or copy them; viewed the README with those lines masked.

**15:35** Tried the official GTEA site: it redirects to a Google sign-in, so no anonymous download. Searched for a
public copy and found the MS-TCN data package mirrored on Hugging Face (`dinggd/gtea`) and Zenodo.

**15:45** Slow link (a few hundred kB/s, shared with other jobs on the same machine). Downloading the 357 MB zip took
about an hour. First attempt was corrupted: two overlapping `curl -C -` resumes were writing the same file. Killed
both, re-downloaded into a clean folder; the final zip is exactly 356,669,550 bytes and opens.

**16:00** `uv sync` with the CUDA 12.8 torch wheel (~2.6 GB) did not finish in a sensible time on that link and kept
timing out. Switched the project to `cpu` / `cu128` extras (ADR 0005), built the CPU environment first, and left
the CUDA download running in the background. The CUDA build had not arrived when experiments had to start, so
all numbers below were produced on CPU; the training loop still has AMP support for CUDA but it was only
exercised through the unit test path, not on a GPU.

**16:05-16:47** Wrote and tested, each on its own branch and merged with `--no-ff`: metrics (frame accuracy, edit,
F1@k, confusion matrix), evaluation/aggregation, models (per-frame MLP, single-stage TCN, MS-TCN, local-window
Transformer), data loader with the leakage check, training loop (seeded, AMP, TensorBoard, resume), `main.py`.
A metrics test of mine had a wrong expectation (10/12 frames correct, I wrote 11/12); fixed the test, not the code.

**16:44** Opened the zip. Surprise: besides I3D features and labels it contains the 28 raw `.mp4` videos. Frame counts
match the label files (31,225 frames in total, 15 fps, 720x404). Verified the 4 splits are subject-wise
(7 test videos each), and that the class list equals the `action_mapping` in the fork's `dataset.yml`.

**16:48** Started the I3D-feature experiments on CPU: two parallel chains. First MS-TCN folds: ~4-8 min each on CPU.

**17:00** Was told my own fork of the hackathon repo existed (single commit by me, 2024-12-08, adding `loop.py`,
`arch/model.py`, `utils/xml_loader.py` etc.). Added it as remote `fork`, created a branch from `fork/main`
and merged this work into it (conflicts in `.gitignore` and `utils/xml_loader.py`; kept the fork's
`xml_loader.py`). The fork's history is untouched.

**17:10** Extracting frozen backbone features from the raw videos. Pretrained weights are downloaded by the
upstream code from GitHub; ResNet18 took 8 minutes at ~35 kB/s. ResNet18 extraction ran at ~18 frames/s on
a busy CPU, i.e. ~30 min for all 31k frames.

**17:20-18:00** Backbone features. ResNet-18 (upstream `arch/backbone`) extracted for all 28 videos on CPU. DLA-34
failed: the pretrained URL hard-coded upstream (`http://dl.yf.io/dla/models\imagenet\dla34-ba72cf86.pth`) answers
HTTP 404. RegNet-Y-040 extraction processed 2 videos in ~15 min on the shared CPU, so I killed it and removed the
partial output. ResNet-50 not attempted (download size/speed).

**17:35-18:10** CPU oversubscription: three or four jobs each using all cores made one MS-TCN fold take 2072 s instead of
~260 s. Killed the Transformer sweep (3 seeds, first fold had not finished after 15 min), limited threads per job and
cut `mstcn_both` to seeds 0-1 and the stream / ResNet-18 ablations to seed 0. Stray duplicate processes from my own
shell loops (a second `mstcn_flow`, a second `mstcn_resnet18`) were killed and their partial output deleted.

**19:27** Last training job (Transformer, seed 0, ~16 min per fold) finished. Transformer under the fixed recipe is
poor (65.7 % acc, edit 39.7): reported as a negative result, not tuned. Generated tables, figures and wrote
`docs/report.md` and the README section.

**19:29** Found and fixed a reporting bug: result tables were written in the Windows default encoding and the `±`
sign made them unreadable as UTF-8 (fix committed as `fix(report)`).

**19:30** The CUDA torch download I had left running in the background never completed; no GPU run exists.
