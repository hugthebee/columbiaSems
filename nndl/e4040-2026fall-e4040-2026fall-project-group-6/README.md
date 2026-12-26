# GR-ConvNet in TensorFlow: How Input Modality, Sensor Noise and Lighting Affect Robotic Grasp Detection

**ECBM E4040 Neural Networks and Deep Learning, Fall 2026, Columbia University**
**Team RAJA:** Rachael Gomes (rmg2231), Sreeja Guduri (sg4765)

[Open the main Jupyter notebook](main.ipynb) for the model walkthrough and saved Q0–Q4 results.

---

## Table of contents
1. [Project Summary](#1-project-summary)
2. [Background](#2-background)
3. [Research questions and hypotheses](#3-research-questions-and-hypotheses)
4. [Dataset](#4-dataset)
5. [Technical details](#5-technical-details)
6. [Experiments](#6-experiments)
7. [Repository structure](#7-repository-structure)
8. [Setup and how to run](#8-setup-and-how-to-run)
9. [Results](#9-results)
10. [Limitations](#10-limitations)
11. [References](#11-references)
12. [Acknowledgements](#12-acknowledgements)

---

## 1. Project Summary

A robot arm picking up an object it has never seen must decide where to put its two-finger gripper, at what angle, and how wide to open it. GR-ConvNet [1] answers all three in one forward pass: a fully convolutional generative residual network takes an RGB-D image and outputs, for every pixel, a grasp quality score, the grasp angle (as cos 2θ and sin 2θ) and the gripper width. The best pixel gives the grasp. The paper reports **97.7 %** accuracy on the Cornell Grasping Dataset at about 20 ms per image. We re-implement GR-ConvNet from scratch in TensorFlow 2 / Keras, reproduce the RGB-D baseline on Cornell, and then answer questions the paper does not study: **(1)** how much each input modality (RGB, depth, RGB-D) contributes, **(2)** whether training with simulated depth-camera noise makes the model robust to noisy inputs, and **(3)** whether training with brightness and shadow augmentation makes it robust to lighting changes. The architecture is identical in every experiment, so any difference in results comes from the inputs and the training data.

---

## 2. Background

**Paper:** S. Kumra, S. Joshi, F. Sahin, *"Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network,"* IEEE/RSJ IROS 2020. [arXiv:1909.04810](https://arxiv.org/abs/1909.04810)
**Official code (PyTorch):** https://github.com/skumra/robotic-grasping

### 2.1 What "antipodal grasp" means
A parallel-jaw gripper squeezes an object from two opposite ("antipodal") sides. In the image a grasp is a rotated rectangle described by

`g = (x, y, θ, w, q)`

| Symbol | Meaning |
|---|---|
| (x, y) | centre of the grasp in pixels |
| θ | rotation of the gripper in the image plane, in [−π/2, π/2] |
| w | opening width of the gripper, in pixels |
| q | quality: how likely the grasp is to succeed, in [0, 1] |

### 2.2 How GR-ConvNet works
Instead of proposing a few candidate rectangles and scoring them, GR-ConvNet generates an image for each grasp parameter:

- **Q map:** quality of a grasp centred at each pixel
- **cos 2θ map** and **sin 2θ map:** the angle, encoded so that θ and θ+π (the same physical grasp) map to the same value and there is no jump at ±90°
- **W map:** gripper width

At inference: take the pixel with the highest Q, read off the angle `θ = ½·atan2(sin 2θ, cos 2θ)` and the width at that pixel, and draw the rectangle.

### 2.3 Key results of the paper (Table III of [1])

| Input | Image-wise (%) | Object-wise (%) |
|---|---|---|
| Depth only | 93.2 | 94.3 |
| RGB only | 96.6 | 95.5 |
| **RGB-D** | **97.7** | **96.6** |

Also reported: 94.6 % on Jacquard (RGB-D), 19–20 ms inference per image, and 95.4 % grasp success on a real 7-DoF robot arm with household objects. Results are averaged over 3 random seeds; standard deviations are not reported.

---

## 3. Research questions and hypotheses

The project first establishes a reproduction baseline and then examines four questions that the original paper leaves open. The hypotheses below were recorded before any experiment was run.

*Q0: Reproduction.* Can the published RGB-D result be reproduced with an independent TensorFlow implementation?
H0: Image-wise accuracy will fall within a few percentage points of the reported 97.7 %. A small shortfall is expected, since model selection is performed on a held-out validation set rather than on the test set (§5.8).

*Q1: Input modality.* How much does each input modality contribute to grasp detection accuracy?
H1: Image-wise accuracy will follow the ordering reported in [1] (RGB-D ≥ RGB > depth), with smaller differences between modalities on the object-wise split.

*Q2: Sensor noise.* Does training with simulated sensor noise improve robustness to noisy inputs?
H2: Noise augmentation will yield the largest improvement for the depth-only model under depth noise.

*Q3: Illumination.* Does brightness and shadow augmentation reduce sensitivity to lighting changes?
H3: The augmentation will benefit primarily the RGB-only model. Without it, shadows will degrade the RGB-only model substantially more than the RGB-D model, which can rely on the illumination-invariant depth channel.

*Q4: Modality reliance.* On which input does the RGB-D model chiefly depend?
H4: Removing the depth channel at test time will reduce accuracy more than removing the RGB channels.

Each configuration is trained with three random seeds, and differences smaller than the seed-to-seed standard deviation are not treated as significant.

---

## 4. Dataset

### 4.1 Cornell Grasping Dataset [3]
- **Download (Kaggle mirror, linked from [2]):** https://www.kaggle.com/oneoneliu/cornell-grasp.
- **Size:** about 5.2 GB zipped, about 11.8 GB unzipped.
- **The dataset is NOT stored in this repository.** It is too large for GitHub and is excluded in `.gitignore`.

| Item | Count |
|---|---|
| Images (RGB + depth + labels) | **885**, IDs `pcd0100` … `pcd1034` |
| Positive (graspable) rectangles | **5,111** |
| Negative rectangles | 2,909 (not used, as in [1]) |
| Background-only images (`backgrounds/`) | 11 (not used) |
| Label files containing `NaN` coordinates | 1 (invalid rectangles dropped and logged) |
| Image size | 640 × 480 |
| Distinct objects | about 240 everyday household objects |

### 4.2 Files for each image
Folders `01/` … `10/`, each containing for every image ID `NNNN`:

| File | Content |
|---|---|
| `pcdNNNNr.png` | RGB image, 640×480 |
| `pcdNNNNd.tiff` | depth image (float32), already generated from the point cloud |
| `pcdNNNN.txt` | raw point cloud (only needed to regenerate depth) |
| `pcdNNNNcpos.txt` | positive grasp rectangles: 4 lines (x y) per rectangle, one line per corner |
| `pcdNNNNcneg.txt` | negative grasp rectangles (unused) |

### 4.3 Expected local layout
```
<DATA_ROOT>/cornell/
├── 01/ pcd0100r.png  pcd0100d.tiff  pcd0100cpos.txt ...
├── 02/ ...
└── 10/ ...
```

### 4.4 Data splits
| Split type | Definition | Used for |
|---|---|---|
| **Image-wise (IW)** | Images shuffled randomly; the same object can appear in train and test (from a different pose) | Main comparison with the paper |
| **Object-wise (OW)** | All images of one object go to the same side, so test objects are **never seen** in training | Not used (no reliable object mapping, see §10) |

- Ratios: **80 % train / 10 % validation / 10 % test**, with a fixed shuffle seed.
- The split files also include a "paper protocol" split of **90 % train / 10 % test** (`paper_train.txt`, `paper_test.txt`) matching the official code. It was not used for any reported result.
- Split files (`splits/*.txt`, one image ID per line) are generated **once** and reused by every model.
- **Object IDs:** the Kaggle version has no image-to-object mapping file, and we could not build one reliably, so the object-wise split was not used.

---

## 5. Technical details

### 5.1 Pre-processing (each image)
1. Load the positive rectangles and drop any with NaN or degenerate corners.
2. Find the centre of all of the image's grasps and **crop 224 × 224** around it, clamped to the image border.
3. **Depth:** fill missing pixels, subtract the image mean, clip to [−1, 1].
4. **RGB:** scale to [0, 1], subtract the image mean.
5. Stack the channels into the network input: **RGB-D = 4 channels** (depth + RGB), **RGB = 3**, **Depth = 1**.

### 5.2 Target maps
For each positive rectangle, draw on four 224 × 224 maps:

| Map | Value inside the rectangle | Range |
|---|---|---|
| Q | 1.0 in the central third of the rectangle's length, 0 elsewhere | {0, 1} |
| cos 2θ | cos(2θ) of that rectangle | [−1, 1] |
| sin 2θ | sin(2θ) of that rectangle | [−1, 1] |
| Width | rectangle width ÷ 112 (half the input size), clipped | [0, 1] |

Using only the central third of the rectangle for Q teaches the network to put its peak where the gripper centre should be.

### 5.3 Geometric augmentation (training images only, every experiment)
- Random rotation by 0°, 90°, 180° or 270°.
- Random zoom with a factor in [0.5, 1.0].
- The same transform is applied to the image and to the rectangle corners, and the target maps are drawn after transforming, so labels always match the image.

### 5.4 Network architecture (GR-ConvNet, channel size 32, about 1.9 M parameters)

```
Input (224×224×C, C = 4 / 3 / 1)
 │
 ├─ Conv 9×9, 32,  stride 1 → BN → ReLU            224×224×32
 ├─ Conv 4×4, 64,  stride 2 → BN → ReLU            112×112×64
 ├─ Conv 4×4, 128, stride 2 → BN → ReLU             56×56×128
 │
 ├─ 5 × Residual block (128 ch):                     56×56×128
 │     x → Conv3×3 → BN → ReLU → Conv3×3 → BN → (+x)
 │
 ├─ ConvTranspose 4×4, 64,  stride 2 → BN → ReLU   112×112×64
 ├─ ConvTranspose 4×4, 32,  stride 2 → BN → ReLU   224×224×32
 ├─ ConvTranspose 9×9, 32,  stride 1
 │
 └─ Dropout(0.1) → 4 separate output heads (Conv 2×2, 1 ch each):
        Q map | cos 2θ map | sin 2θ map | Width map  (each 224×224×1)
```
- Weight initialisation: Xavier/Glorot uniform, as in [2].
- Layer sizes are taken from the official code [2] because the paper does not list them all. We check our Keras parameter count against [2].

### 5.5 Loss function
Smooth-L1 (Huber) loss on each output map, summed:

`L = Huber(Q̂, Q) + Huber(coŝ, cos) + Huber(sin̂, sin) + Huber(Ŵ, W)`

### 5.6 Training hyper-parameters

| Setting | Value |
|---|---|
| Optimiser | Adam, learning rate 1e-3 |
| Batch size | 8 |
| Input size | 224 × 224 |
| Training budget | 32 epochs × 89 batches = 2,848 optimizer steps for every reported run. The official code [2] uses 50 × 1,000; we shortened it to fit our GPU budget. The YAML configs still say 50 × 1,000, so the run commands pass `--epochs 32 --batches-per-epoch 89`. |
| Dropout | 0.1 before the output heads |
| Seeds | **3 per configuration** (0, 1, 2); we report mean ± std |
| Model selection | epoch with the best validation accuracy |

### 5.7 Post-processing (from network output to one grasp)
1. `θ = ½ · atan2(sin 2θ, cos 2θ)`; `width = Ŵ × 112` (the inverse of the target scaling).
2. Gaussian blur: σ = 2 on Q and θ, σ = 1 on width (as in [2]).
3. Pick the highest local peak of Q (minimum distance 20 px, threshold 0.2).
4. Build the rotated rectangle from (x, y, θ, width).

### 5.8 Evaluation metric: the "rectangle metric" [5]
A predicted grasp is **correct** if, for **at least one** ground-truth rectangle:
- **Intersection-over-Union > 25 %**, and
- **angle difference < 30°**.

**Accuracy = correct test images ÷ total test images** (top-1 grasp per image).

How our approach differs from the official code: the official code [2] chooses the best epoch by looking at the **test** set, and its test images are randomly rotated and zoomed on every pass. We use a **separate validation set** to choose the epoch and the headline accuracy is measured on the **clean test set**: the original test images with no random augmentation, identical on every evaluation. This is stricter, so our number may be slightly lower.

### 5.9 Our modifications (labelled C1–C3 in the proposal's block diagram)

**C1: input modality.** Only the number of input channels changes (4 / 3 / 1).

**C2: lighting augmentation** (training only, RGB channels only; depth and labels untouched):
- brightness shift: add a value drawn from Uniform[−0.3, 0.3]
- contrast scaling: scale deviations from the RGB mean by a value drawn from Uniform[0.6, 1.4]
- soft-edged shadow: darken the region on one side of a randomly oriented line by a factor in [0.3, 0.7], with a Gaussian transition at the edge
- each applied with probability 0.5

For lighting runs, clip perturbed RGB to [0, 1] and subtract the RGB mean measured before applying lighting. This preserves brightness shifts in the model input while using the same centering for clean crops.

**C3: sensor-noise augmentation** (training only, applied after normalisation; labels untouched):
- Gaussian noise on RGB with σ ~ U[0, 0.2]
- Gaussian noise on depth with σ ~ U[0, 0.01] (metres, up to 1 cm)
- random depth pixel dropout (set to 0) with p ~ U[0, 0.2], imitating the holes left by low-cost depth cameras

### 5.10 Perturbed test sets (fixed seeds, so every model sees identical images)
These are additional, fixed copies of the same test images, used only for the robustness questions (Q2–Q4). They do not replace the clean test set of §5.8. Each perturbation is generated once from a fixed seed, so every model is scored on exactly the same corrupted images.

- **Noise:** three severities applied to RGB only, depth only, and both: RGB σ ∈ {0.05, 0.1, 0.2}; depth σ ∈ {2.5, 5, 10} mm plus depth dropout p ∈ {0.05, 0.1, 0.2}. The noise for each image is seeded by the evaluation seed and Cornell image ID, so every model sees identical corrupted inputs.
- **Lighting:** fixed brightness shifts {−0.3, −0.15, +0.15, +0.3} and a soft shadow with 0.5 transmittance. Shadow placement is seeded by the evaluation seed and Cornell image ID, so RGB and RGB-D models see identical RGB perturbations.
- **Channel ablation:** the RGB-D model tested with the depth channel set to 0, and with the RGB channels set to 0.

---

## 6. Experiments

### 6.1 Completed (24 training runs)
| ID | Experiment | Split | Inputs | Augmentation | Seeds | Runs |
|---|---|---|---|---|---|---|
| E1 | Baselines | IW | RGB-D, RGB, Depth | geometric | 3 | 9 |
| E2 | Noise-trained | IW | RGB-D, RGB, Depth | geometric + C3 | 3 | 9 |
| E3 | Lighting-trained | IW | RGB-D, RGB | geometric + C2 | 3 | 6 |
| E5 | Noisy and lighting test sets, channel ablation | IW | all E1–E3 models | (evaluation only) | – | 0 |

**The RGB-D image-wise baseline (E1) was frozen before any other experiment started.** After that, its code and settings did not change.

**Status:** all experiments are complete. E1 RGB-D is the frozen Q0 run set (`results/rgbd_seed{0,1,2}`). E1 RGB and depth, E2 and E3 are trained, and all E5 evaluations are done. E4 (object-wise baseline) was dropped because no reliable image-to-object mapping could be built for the Kaggle copy of Cornell.

### 6.2 Not done
- Object-wise evaluation (E4 and the stretch runs)
- Brightness-only vs shadow-only ablation
- Jacquard dataset [4]

### 6.3 Compute
- Google Cloud VM: **1 × NVIDIA L4**, g2-standard-4, Deep Learning VM image with CUDA 12.9, set up following the course GCP guide.
- Measured: about 9 minutes per run on the L4 (2,848 steps plus validation after every epoch).

---

## 7. Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore              ← excludes dataset, cache, checkpoints, run folders
├── configs/
│   ├── paths.yaml          ← data_root
│   ├── rgbd.yaml  rgb.yaml  depth.yaml
│   ├── rgbd_noise.yaml  rgb_noise.yaml  depth_noise.yaml
│   └── rgbd_light.yaml  rgb_light.yaml
├── src/
│   ├── data.py             ← Cornell loading, cropping, normalisation, target maps, tf.data, eval items
│   ├── grasp.py            ← grasp rectangle class
│   ├── augment.py          ← geometric (all runs), noise (C3), lighting (C2), fixed test perturbations
│   ├── splits.py           ← creates IW and paper-protocol split files
│   ├── model.py            ← GR-ConvNet in Keras
│   ├── train.py            ← training loop, best-checkpoint selection on iw_val, reload check
│   ├── postprocess.py      ← maps → grasp
│   ├── metrics.py          ← rectangle metric
│   └── evaluate.py         ← scoring helpers
├── scripts/
│   ├── setup_vm.sh                         ← VM setup and Cornell download
│   ├── run_baselines.sh   run_noise.sh     ← E1 (RGB, depth) and E2 training
│   ├── summarize_baselines.py  summarize_noise.py
│   ├── evaluate_q0.py                      ← Q0 freeze and clean test scoring
│   ├── evaluate_noise_tests.py             ← E5 noisy test sets
│   ├── evaluate_ablation.py                ← Q4 channel ablation
│   ├── evaluate_l3_rgbd.py  evaluate_l3_rgb.py   ← E5 lighting test sets
│   ├── evaluate_l3_controls.py             ← lighting test sets for clean RGB and depth
│   ├── evaluate_q2_q4.py                   ← final Q2 and Q4 summaries and plots
│   ├── benchmark_l4_inference.py           ← inference timing on the L4
│   └── plot_q0_grasps.py                   ← grasp overlays, output maps, failure gallery
├── splits/                 ← iw_train/val/test.txt, paper_train/test.txt
├── tests/                  ← unit tests for metric, model, lighting, training/evaluation
├── results/                ← summaries, hashes, lighting/inference/figure folders (checkpoints excluded)
├── overleaf_figures/       ← figures used in the report
└── E4040.2026Fall.RAJA.report.rmg2231.sg4765.pdf ← final report
```
---

## 8. Setup and how to run

### Model weights

Download [the shared model weights archive](https://drive.google.com/drive/folders/1kkpQWmLID63KdaK2BNcP1-M4fftc3LUb). The evaluation scripts expect each run's `best.keras`, `config.yaml`, and split manifests in its run directory under `results/`.

### Local model checks on Apple Silicon

From the repository root, use Python 3.12 to create the project environment and install its dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_model.py
```

In later shell sessions, run `source .venv/bin/activate` from the repository root before working on the project.

### 8.1 Environment (GCP VM, following the course guide)
```bash
conda create -n e4040 python=3.13
conda activate e4040
pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### 8.2 Data
1. Download the Cornell dataset from Kaggle (link in §4.1) and unzip it.
2. Set `data_root` in `configs/paths.yaml`.
3. Audit the dataset and create the splits:
```bash
python -m src.data --audit
python -m src.splits --seed 42
```

### 8.3 Train
```bash
# one run (every reported run used 32 x 89)
python -m src.train --config configs/rgbd.yaml --seed 0 --epochs 32 --batches-per-epoch 89

# experiment groups (finished runs are skipped)
bash scripts/run_baselines.sh   # E1 RGB-only and depth-only, seeds 0-2
bash scripts/run_noise.sh       # E2, seeds 0-2

# summaries (validation scores, curves, checkpoint hashes)
python -m scripts.summarize_baselines
python -m scripts.summarize_noise
```

The Q0 RGB-D runs (`configs/rgbd.yaml`) and E3 lighting runs (`configs/rgbd_light.yaml`, `configs/rgb_light.yaml`) use the one-run command above with seeds 0, 1 and 2.

### 8.4 Evaluate
```bash
python -m scripts.evaluate_q0                 # Q0: verify and freeze RGB-D checkpoints, score clean iw_test
python -m scripts.evaluate_noise_tests results/{rgbd,rgb,depth}_seed{0,1,2} results/{rgbd,rgb,depth}_noise_seed{0,1,2}
python -m scripts.evaluate_ablation results/rgbd_seed{0,1,2}
python -m scripts.benchmark_l4_inference      # needs the GPU
python -m scripts.plot_q0_grasps
python -m scripts.evaluate_q2_q4               # final Q2 and Q4 summaries and plots
python -m scripts.evaluate_l3_controls         # lighting test sets for clean RGB and depth models
```

With the frozen Q0 and lighting-trained checkpoints in place, run the lighting evaluations in this order from the repository root:

```bash
python -m scripts.evaluate_l3_rgbd
python -m scripts.evaluate_l3_rgb
```

The RGB-D evaluator writes `results/l3_rgbd/protocol.json`. The RGB-only evaluator reads that file and verifies that it uses the same image IDs, lighting conditions, and seed.

### 8.5 Figures
The scripts write their figures to `results/q0_figures/` (grasp overlays, output maps, failure gallery), `results/l3_rgbd/`, `results/l3_rgb/` and `results/l3_controls/` (lighting), `results/q2_q4/` (noise and channel ablation), and `training_curves.png` inside each run folder (summary scripts). The figures used in the report are copied to `overleaf_figures/`.

---

## 9. Results

All numbers are mean ± sample std over 3 seeds on the 89 clean `iw_test` images, top-1 rectangle metric. The full write-up is `E4040.2026Fall.RAJA.report.rmg2231.sg4765.pdf`.

### 9.1 Reproduction and modality (Q0, Q1)
| Input | Ours (%) | Successes by seed | Paper, image-wise (%) |
|---|---|---|---|
| Depth | 76.03 ± 1.30 | 67, 67, 69 | 93.2 |
| RGB | 85.02 ± 5.66 | 75, 71, 81 | 96.6 |
| RGB-D | 82.02 ± 2.97 | 76, 71, 72 | 97.7 |

Our shorter 32-epoch schedule is one likely cause of the gap to the paper. RGB-only had the highest mean, but its 3.00 pp lead over RGB-D is smaller than its seed-to-seed std.

### 9.2 Noise robustness (Q2, strongest severity)
| Input | Training | Clean | RGB noise | Depth noise | Both |
|---|---|---|---|---|---|
| RGB-D | Clean | 82.02 | 82.40 | 81.27 | 84.27 |
| RGB-D | Noise | 82.40 | 83.15 | 81.27 | 79.03 |
| RGB | Clean | 85.02 | 68.54 | 85.02 | 68.16 |
| RGB | Noise | 76.78 | 77.53 | 76.78 | 77.90 |
| Depth | Clean | 76.03 | 76.03 | 53.56 | 57.30 |
| Depth | Noise | 61.05 | 61.05 | 61.42 | 57.68 |

Noise training gained 9.0 pp for RGB-only under RGB noise and 7.9 pp for depth-only under depth noise, at a clean cost of 8.2 and 15.0 pp. All severities: `results/c3_noise_test_summary.json`, plot: `results/q2_q4/q2_noise_robustness.png`.

### 9.3 Lighting robustness (Q3)
| Condition | RGB-D clean | RGB-D lighting | RGB clean | RGB lighting | Depth control |
|---|---|---|---|---|---|
| Clean | 82.02 | 80.15 | 85.02 | 80.15 | 76.03 |
| Darken 0.30 | 44.57 | 79.03 | 41.95 | 79.78 | 76.03 |
| Darken 0.15 | 64.04 | 79.40 | 57.30 | 79.78 | 76.03 |
| Brighten 0.15 | 73.41 | 77.15 | 70.04 | 74.91 | 76.03 |
| Brighten 0.30 | 55.06 | 65.54 | 53.56 | 58.43 | 76.03 |
| Soft shadow | 34.83 | 71.16 | 31.84 | 74.91 | 76.03 |

Lighting training gained 36.3 pp (RGB-D) and 43.1 pp (RGB) under soft shadow. Std values: `results/l3_rgbd/`, `results/l3_rgb/`, `results/l3_controls/`.

### 9.4 Channel ablation (Q4, RGB-D model)
| RGB-D training | Full input | Depth zeroed | RGB zeroed |
|---|---|---|---|
| Clean | 82.02 | 80.52 | 0.75 |
| Noise | 82.40 | 79.78 | 0.00 |

Summary: `results/q4_ablation_summary.json`, plot: `results/q2_q4/q4_channel_ablation.png`.

### 9.5 Inference time (NVIDIA L4, batch size 1, TF 2.21)
| Timed operation | Median (ms) | 95th percentile (ms) |
|---|---|---|
| Forward pass | 3.95 | 4.42 |
| Forward pass + grasp decoding | 9.75 | 10.46 |

### 9.6 Hypotheses
- **H0:** not supported. 82.02 % against the published 97.7 %.
- **H1:** not supported. The order was RGB > RGB-D > depth, and RGB versus RGB-D is within seed variation.
- **H2:** not clearly supported. Depth-only gained 7.9 pp and RGB-only gained 9.0 pp, about one image per seed apart.
- **H3:** not supported. Shadow hurt RGB-only and RGB-D about equally, and the augmentation helped both.
- **H4:** not supported. Zeroing RGB hurt far more than zeroing depth.

### 9.7 Qualitative results
Grasp overlays, output maps and the failure gallery are in `results/q0_figures/`. Report figures are in `overleaf_figures/`.

---

## 10. Limitations
- Cornell only (Jacquard access not granted), the dataset is small.
- Offline evaluation only; no physical robot.
- The paper does not give its exact split or number of epochs; we follow the official code's settings except for the training budget (see §5.6) and publish our split files.
- Noise and shadows are synthetic approximations of real sensor and lighting effects.
- No object-wise evaluation: the Kaggle copy has no image-to-object mapping, and we could not build one reliably, so results measure performance on held-out images, not unseen objects.
- Every run used 2,848 optimizer steps instead of the official 50,000, and most runs chose their best epoch in the last few epochs, so the models were probably still improving.
- We use one fixed image-wise split; the paper reports cross-validation.

---

## 11. References
[1] S. Kumra, S. Joshi, and F. Sahin, "Antipodal robotic grasping using generative residual convolutional neural network," in *Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems (IROS)*, 2020, pp. 9626–9633. [Online]. Available: https://arxiv.org/abs/1909.04810

[2] S. Kumra, "robotic-grasping," GitHub repository. [Online]. Available: https://github.com/skumra/robotic-grasping

[3] I. Lenz, H. Lee, and A. Saxena, "Deep learning for detecting robotic grasps," *Int. J. Robotics Research*, vol. 34, no. 4–5, pp. 705–724, 2015. Dataset mirror: https://www.kaggle.com/oneoneliu/cornell-grasp

[4] A. Depierre, E. Dellandréa, and L. Chen, "Jacquard: A large scale dataset for robotic grasp detection," in *Proc. IEEE/RSJ IROS*, 2018. [Online]. Available: https://jacquard.liris.cnrs.fr/

[5] Y. Jiang, S. Moseson, and A. Saxena, "Efficient grasping from RGBD images: Learning using a new rectangle representation," in *Proc. IEEE Int. Conf. Robotics and Automation (ICRA)*, 2011, pp. 3304–3311.

[6] ECBM E4040 Fall 2026, "Google Cloud Platform VM instance setup," course guide.

---

## 12. Acknowledgements
We thank the ECBM E4040 instructors and TAs for guidance and GCP credits, and the authors of [1] for releasing their code [2], which we used only to check details the paper leaves out (layer sizes and target-map generation). All code in this repository was written for this project in TensorFlow; no code from [2] was copied.
