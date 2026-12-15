# GTEA egocentric action segmentation (VisionRD AI Hackathon 2024 challenge)

## Independent attempt: forked from VisionRD's AI-Hackathon24, solved on my own after the event as a practice challenge

This repository is my fork of [`visionrd-ai/AI-Hackathon24`](https://github.com/visionrd-ai/AI-Hackathon24).
The 2026 work described here was **not** done during the hackathon; the only 2024 content from me is the single commit listed below. This section is the account of what is old and what is new.

| When | What | Evidence |
|---|---|---|
| Dec 2024 | Forked the repo. One commit of mine, `d7d9e28` "My changes", dated **2024-12-08**: a first multi-task model attempt (`arch/model.py`, `loop.py`, `dataloader/CustomImageDataset.py`, `utils/xml_loader.py`) aimed at the hand boxes / keypoints / action XML labels. | `git log` |
| **2026-12-15** | **Start and finish of the work described below**, done in a single day as a practice challenge, after the event. New code is under `actseg/`, `main.py`, `tests/`, `docs/`. Every commit from that day carries its real timestamp. | `git log` |

My 2024 commit was work in progress. Reading it (I did not run it) it could not have trained end to end: for example
`Net.forward` builds a new `nn.Linear` and returns it instead of applying it, and `loop.py` feeds Python lists to
`MSELoss`. Its XML labels (hand boxes, keypoints, hand side) are also not publicly downloadable, see "Data". I kept
the files untouched; the 2026 work is a different, working pipeline that targets only the action label.

### What I built in 2026

* GTEA loading, a **leave-one-subject-out** protocol with an automated leakage check, and a seeded training loop
  (AMP when CUDA is present, TensorBoard, checkpoint/resume), `main.py` as the entry point.
* Per-frame baseline and temporal models (single-stage TCN, multi-stage TCN, local-window Transformer).
* Segmentation metrics implemented and unit tested from scratch: frame accuracy, segmental edit score, F1@{10,25,50},
  per-class accuracy, confusion matrix.
* Feature sources: the shipped I3D features, and frozen features extracted from the raw videos with the upstream
  `arch/backbone` ResNet-18 (VisionRD's backbones, ImageNet weights).
* small commits, 48 unit tests (+1 that needs the dataset), ADRs in `docs/decisions/`, a dated devlog in `docs/devlog.md`, and the write-up in
  `docs/report.md`.

### Data (and a security note)

The upstream README's two `curl` commands for frames/labels embed **someone else's Google session cookies**. I never
ran or copied them and removed them from this README. The official GTEA site requires a Google sign-in, so the
hackathon's frames + XML could not be obtained. What is public is the GTEA part of the MS-TCN data package (Hugging Face
`dinggd/gtea`, Zenodo 3625992): the 28 raw videos, per-frame I3D features, frame-level labels (10 verbs + background,
the same label set as `dataloader/dataset.yml`) and the 4 standard subject-wise splits. All results below use that
package, see `docs/decisions/0001-use-precomputed-i3d-features.md`. The cookies remain visible in this repo's *old*
git history (upstream history that I did not rewrite).

### Setup

```bash
uv sync --extra cpu          # or: uv sync --extra cu128   (NVIDIA GPU; lock pins torch 2.11.0+cu128)
# download gtea.zip (356,669,550 bytes) from https://huggingface.co/datasets/dinggd/gtea  (public, no login)
uv run python main.py prepare --zip path/to/gtea.zip --out data        # extract + verify, prints the 4 folds
uv run python main.py extract --backbone resnet18 --data-root data/gtea # optional: frozen ResNet-18 frame features
uv run python main.py train --exp mstcn_both --seeds 0                  # 4 LOSO folds of one preset
uv run python main.py train --exp all                                   # whole ablation grid (hours on CPU)
uv run python main.py report --out-dir runs --data-root data/gtea       # tables + figures -> docs/results
uv run pytest                                                           # unit tests
```

### Results

Leave-one-subject-out, 4 folds, mean ± std over (seed x fold) runs, CPU-trained, last-epoch model, no tuning on held-out data. Full discussion, per-class results and the list of what failed: [`docs/report.md`](docs/report.md).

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

![confusion](docs/results/confusion_mstcn_both.png)
![timeline](docs/results/timeline_mstcn_both.png)

**Take-aways (details in the report):** temporal context is what matters (edit 18 -> 82 and F1@50 14 -> 70 from per-frame MLP to MS-TCN on the same features; frame accuracy only 67 -> 76); the flow half of I3D carries most of the signal; frozen ImageNet ResNet-18 features are much worse than I3D (MS-TCN F1@50 57 vs 70); my local-window Transformer under the fixed recipe did poorly (negative result).

**Limitations (short):** CPU only (CUDA torch could not be downloaded in time, so AMP is implemented but never run on a GPU); only ResNet-18 of the four upstream backbones produced results (DLA-34's pretrained URL is a 404, RegNet/ResNet-50 were too slow on the available CPU/network), all frozen; most rows have 1 seed; hackathon frames/XML were not obtainable, so the hand box/keypoint/mode targets of the 2024 attempt were not addressed; the RGB/flow split of the I3D vector is an assumption.


---

# Original challenge README (upstream text, kept below)

![alt text](assets/Banner.png)

# VisionRD AI Hackathon 2024 🧠💻

Welcome to the **VisionRD AI Hackathon 2024** repository! This repo contains all the scripts, architectures, and utilities you'll need to build powerful AI models during the hackathon.

---

## 🏗️ Repository Structure
```plaintext

VisionRD-AI-Hackathon-2024/
│
├── data/                         # Place datasets here
├── arches/backbone               # Backbone architectures (ResNet, RegNet, DLA)
├── utils/                        # Utility scripts for data visualization and model visualization
├── requirements.txt              # Python dependencies
└── main.py                       # Entry point script            

```
---

<div style="display: flex; align-items: center;">

<div style="flex: 1; padding-right: 10px;">
  
### Dataset: GTEA (Georgia Tech Egocentric Activity)

The **Georgia Tech Egocentric Activities (GTEA)** dataset contains seven types of daily activities, such as making a sandwich, tea, or coffee. Each activity is performed by four different people, resulting in a total of 28 videos. 

#### Key Details:
- **Number of Videos:** 28
- **Activity Types:** Seven types of daily tasks.
- **Annotations:** Approximately 20 fine-grained action instances per video (e.g., *take bread*, *pour ketchup*).
- **Duration per Video:** ~1 minute.

For more details, refer to the GTEA dataset [website](https://sites.google.com/view/gtea/). Videos should be downloaded separately as instructed.

1. **Download the dataset** using the commands provided.

label link : [labels](https://drive.google.com/drive/folders/1WLRThi__ScZdeQQfCOfNDL5xpvo-YUd4?usp=sharing)
   
a) Frames
```bash
# [removed: the original command embedded a third party's Google session cookies; see the dataset section above]
```
b) XML labels
```bash
# [removed: the original command embedded a third party's Google session cookies; see the dataset section above]

```
3. Place the data files in the `data/` folder.

</div>

<div style="flex: 1;">
  <img src="assets/dataset.jpg" alt="Dataset Image" style="max-width: 100%; height: auto;">
</div>

</div>



---

## 📜 Backbones and Architectures

The `arches/` directory contains subfolders for various backbone architectures. These backbones are modular and can be utilized for a wide range of AI applications, including action recognition.

### Available Architectures
#### ResNet
- **Variants:** ResNet-18, ResNet-34, ResNet-50, ResNet-101
- Description: ResNet (Residual Networks) introduces skip connections to solve the vanishing gradient problem, enabling the training of deeper networks. 

#### RegNet
- **Variants:** RegNet-40, RegNet-80, RegNet-160, RegNet-320
- Description: RegNet (Regular Networks) optimizes network design by varying the depth and width of layers, resulting in efficient architectures.

#### DLA (Deep Layer Aggregation)
- **Variants:** DLA-34, DLA-46, DLA-60, DLA-102
- Description: DLA combines information across layers in a hierarchical manner, improving feature aggregation and task performance.


#### Folder Structure
Each architecture folder contains the following:
- Model definitions and initialization scripts.
- Pretrained weights (if applicable).
- Usage examples documentation in a `README.md` file.
```plaintext
Example:
arches/backbone
│
├── README.md
├── resnet.py
├── regnet.py
├── dla.py
```
Refer to `arches/backbone/README.md` for an overview.

---

## 🔧 Utility Scripts

This folder contains scripts for various utility functions like data processing, model evaluation, and visualization. Below is an overview of the available scripts:

### File Structure
```plaintext
utils/
├── README.md                               # Documentation for utility scripts
├── action_visualization.py                 # Visualize action predictions
├── arch_visualization.py                   # Visualize model architectures
├── data_visualization.py                   # Visualize dataset samples
├── feature_manifold_visualization.py       # Visualize feature manifolds
├── labels_visualization.py                 # Visualize labels and annotations
├── xml_to_coco.py                          # Convert XML annotations to COCO format
├── xml_vis.py                              # Visualize XML annotations

Detailed usage instructions are in `utils/README.md`.

---

## 🚀 Quick Start

Follow these steps to get started with the VisionRD AI Hackathon repository:

### 1. Clone the Repository
First, clone this repository to your local machine:
```bash
git clone https://github.com/<your-username>/VisionRD-AI-Hackathon-2024.git
cd VisionRD-AI-Hackathon-2024
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare the Dataset
```plaintext
VisionRD-AI-Hackathon-2024/
└── data/
    └── GTEA/
```


This markdown provides clear instructions for setting up the repository and starting the project, ensuring participants have a seamless onboarding experience. Start building your custom architectures, writing training & inference scripts, and logging your evaluations on tensorboard!!

