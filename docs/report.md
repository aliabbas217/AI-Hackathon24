# Report: GTEA action segmentation, an independent follow-up

Date of the work: 2026-12-15 (one day). This is a practice challenge done after the VisionRD AI Hackathon 2024; see
the top of the README for how it relates to my single 2024 commit. All numbers below are from runs I did on that
day, produced by `python main.py train` / `report` and reproducible from the commands in the README.

## 1. Task and protocol

Per-frame action labelling of 28 egocentric GTEA videos (10 verbs + background, 31,225 frames at 15 fps). Standard
4-fold **leave-one-subject-out** protocol: each fold trains on 3 subjects (21 videos) and tests on the 4th (7
videos); no video or subject is ever in both sides (checked in code by `check_no_leakage` at the start of every fold, and
by unit tests). Training is fixed to 50 epochs and the **last-epoch** model is evaluated; no model was selected on
held-out data and no hyper-parameter was tuned (ADR 0002, 0003).

Metrics (my own implementation, unit tested): frame accuracy; segmental edit score; segmental F1 at IoU 10/25/50
(MS-TCN convention: background segments are not counted, F1 counts pooled over the 7 test videos of a fold). Tables show
**mean ± std over runs**, where a run is one (seed, fold) pair; rows with more seeds therefore include seed variance
in the std.

## 2. Results

| Experiment | Runs (seeds x folds) | Acc | Edit | F1@10 | F1@25 | F1@50 | Params | Train s/fold |
|---|---|---|---|---|---|---|---|---|
| mlp_both | 12 | 67.3 ± 2.3 | 18.2 ± 1.6 | 25.4 ± 3.2 | 20.4 ± 3.2 | 14.4 ± 3.1 | 0.53M | 69 |
| tcn_both | 12 | 74.0 ± 2.4 | 57.0 ± 8.5 | 65.2 ± 8.0 | 61.2 ± 9.1 | 50.6 ± 9.2 | 0.30M | 151 |
| mstcn_both | 8 | 76.0 ± 2.4 | 81.9 ± 4.3 | 86.8 ± 3.1 | 83.9 ± 5.1 | 70.0 ± 6.2 | 0.80M | 555 |
| transformer_both | 4 | 65.7 ± 2.5 | 39.7 ± 6.1 | 44.9 ± 7.6 | 40.4 ± 8.0 | 30.1 ± 8.0 | 0.79M | 967 |
| mstcn_rgb | 4 | 70.8 ± 3.0 | 79.3 ± 5.3 | 81.7 ± 5.7 | 78.4 ± 6.7 | 62.7 ± 8.8 | 0.73M | 885 |
| mstcn_flow | 4 | 76.6 ± 1.3 | 79.8 ± 4.4 | 84.8 ± 4.0 | 81.5 ± 4.3 | 71.5 ± 5.6 | 0.73M | 430 |
| mlp_rgb | 12 | 55.7 ± 2.4 | 16.6 ± 1.3 | 19.4 ± 3.1 | 14.8 ± 3.2 | 9.0 ± 2.3 | 0.27M | 59 |
| mlp_flow | 12 | 65.5 ± 2.7 | 14.8 ± 1.6 | 20.3 ± 2.6 | 16.6 ± 2.6 | 11.3 ± 2.6 | 0.27M | 58 |
| mlp_resnet18 | 4 | 45.4 ± 2.4 | 12.2 ± 1.2 | 12.8 ± 1.6 | 9.4 ± 1.1 | 6.0 ± 1.2 | 0.13M | 53 |
| mstcn_resnet18 | 4 | 64.9 ± 3.9 | 73.7 ± 4.3 | 74.7 ± 7.0 | 71.2 ± 7.3 | 57.4 ± 6.9 | 0.70M | 573 |

Row guide: `<head>_<features>`. Features: `both` = the 2048-d I3D vector, `rgb`/`flow` = its first/second 1024
channels (assumed RGB/flow, see `docs/data-format.md`), `resnet18` = frozen upstream ResNet-18 (ImageNet, 512-d,
average-pooled). Heads: `mlp` per-frame, `tcn` single-stage TCN, `mstcn` 4-stage MS-TCN, `transformer` local-window.
Seeds: mlp and tcn on `both` and mlp `rgb`/`flow`: 3 seeds; `mstcn_both`: 2 seeds; everything else: seed 0 only.
"Train s/fold" is wall-clock on a shared CPU while up to four jobs ran in parallel, so it is **not** a clean speed
comparison (the same MS-TCN fold took between 257 s and 2072 s); only the parameter count is comparable.

Figures: `docs/results/ablation_edit.png`, `ablation_f1_50.png`, `confusion_*.png`, `timeline_*.png`.

![confusion matrix of MS-TCN on I3D features](results/confusion_mstcn_both.png)
![GT vs prediction on a held-out video: per-frame MLP above temporal MS-TCN](results/timeline_mlp_both.png)
![MS-TCN](results/timeline_mstcn_both.png)

## 3. What the ablations show

**Temporal head vs none (same I3D features).** The per-frame MLP reaches 67 % frame accuracy but an edit score of only
18: it flickers between classes, producing many short wrong segments (see the first timeline). Adding temporal
context with a single-stage TCN lifts edit to 57 and F1@50 from 14 to 51 while frame accuracy rises by about 7
points; the 4-stage MS-TCN adds another ~25 edit and ~19 F1@50 points at roughly equal frame accuracy (76). Most of
the gain is in *segment quality*, not in frame accuracy, which is the usual picture for GTEA. The MS-TCN numbers are in
the neighbourhood of what the MS-TCN paper reports for this dataset (I did not re-check the paper's table while writing).

**Local-window Transformer (negative result).** A 4-layer encoder with a +/-64 frame attention window and lr 2e-4 reached only 65.7 % accuracy, edit 39.7, F1@50 30.1 (seed 0, 4 folds), far below MS-TCN and even below the single-stage TCN on edit/F1. I did not investigate the cause (candidates: too few training steps for a transformer at batch size 1 x 50 epochs, the small 21-video training set, no warm-up/LR schedule, local window + sinusoidal positions). It is reported as a negative result under the fixed recipe, not as evidence that attention cannot work here.

**Input stream (I3D halves, MS-TCN head).** With the per-frame MLP the "flow" half is clearly better than the "RGB"
half (65.5 vs 55.7 % accuracy) and both together are best (67.3). With MS-TCN, flow-only (76.6 acc, F1@50 71.5) is on par
with using both halves (76.0 / 70.0) and RGB-only is worse (70.8 / 62.7). Given 7 test videos per fold and std of 4-9
points on F1/edit, the flow-vs-both difference is within noise; the RGB-vs-both gap is bigger than the noise on
accuracy but not clearly on edit.

**Backbone (frozen ResNet-18 from `arch/backbone` vs I3D).** Frozen ImageNet ResNet-18 features are far worse than I3D:
per-frame accuracy 45 % vs 67 % and, with MS-TCN on top, 64.9 % acc / 57.4 F1@50 vs 76.0 / 70.0. Temporal modelling
still rescues segment quality (edit 12 -> 74 with MS-TCN), the same pattern as for I3D. Single-frame appearance features
without motion are a poor fit for verbs such as open/close/put. This compares *feature extractors*, not
fine-tuned backbones.

**Per-class** (pooled over runs, MS-TCN on `both`, `docs/results/per_class_mstcn_both.md`). Best: pour 90 %, stir 91 %, spread 88 %, take 86 %. Worst: **fold 41 %** (only 266 of 31,225 frames, so it is barely learnable), **shake 51 %**, **put 57 %** and background 68 %. Compared with the per-frame MLP, the temporal model gains most on open (58 -> 74), close (43 -> 74), put (41 -> 57), scoop (51 -> 70) and fold (14 -> 41), i.e. on the verbs that are hard to tell apart from a single frame. Background stays near 65-68 % in both: many errors are boundary and annotator-ambiguity cases, visible in the timeline figure.

## 4. What failed or was not done (honest list)

* **No GPU run.** The CUDA torch wheel (~2.6 GB) did not download in time on this connection, so every number here is
  from the CPU build. AMP (fp16 autocast + GradScaler) is implemented in `actseg/train.py` and only active on CUDA;
  it has never been run on a GPU by me, so treat it as untested beyond code review.
* **Backbone ablation is partial.** Only ResNet-18 was run. DLA-34: the pretrained-weight URL hard-coded upstream
  (`http://dl.yf.io/dla/models\imagenet\dla34-ba72cf86.pth`) returns HTTP 404. RegNet-Y-040: the extraction started but would have taken
  hours on the shared CPU (2 of 28 videos in ~15 min), so I stopped it. ResNet-50: the weight download is ~2.3x bigger than ResNet-18's, which already took 8 min at ~35 kB/s, so I did not start it. The code paths for all four exist
  (`actseg/backbones.py`, `python main.py extract --backbone ...`) but only ResNet-18 has results. Frozen
  features only: no end-to-end fine-tuning.
* **Seeds.** Most rows have one seed (std then only reflects fold-to-fold variance, 4 folds x 7 videos). Differences smaller
  than about one std should not be read as real.
* **Transformer** is under-trained / badly set up (section 3). I did not tune it, on purpose (no validation fold).
* **The 2024 multi-task goal (hand boxes, keypoints, mode) was not attempted**; those XML labels are not public.
* **RGB/flow split of the I3D vector is an assumption** about the package layout (I did not extract features myself).
* **Not compared to the hackathon's own scoring**: I do not know it, and I used a different label source than the one
  the hackathon distributed.
* **Time column** is contended wall-clock (see above).

## 5. Reproduce

```bash
uv sync --extra cpu
uv run python main.py prepare --zip gtea.zip --out data
uv run python main.py extract --backbone resnet18 --data-root data/gtea
uv run python main.py train --exp all --seeds 0         # CPU: many hours; run presets individually
uv run python main.py report --out-dir runs --data-root data/gtea --out docs/results
uv run pytest
```

Run directories (`runs/<preset>/seed<k>/split<n>/`) contain `config.json`, `metrics.json` (summary, per-class, per-video,
confusion matrix), `predictions.npz`, a TensorBoard event file, and `last.pt` (not committed). The seeds fix the training
order; CPU training is deterministic for a given machine and thread count, which the test-suite checks on a tiny fold.
