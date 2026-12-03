# DCGFormer: Surface-Anchored Attention for Anatomy-Aware Retinal Layer Segmentation in OCT Volumes

**A compact volumetric transformer in which the retinal surfaces predicted by the network guide its own attention and decoding.**

> Under review · [Project page](https://mohmedelsharkawy.github.io/DCGFormer)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch%202.4-orange.svg)](https://pytorch.org/)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)

Mohamed Elsharkawy\*, Ibrahim Abdelhalim\*, Sadman Sakib, Moumen El-Melegy, Asem Ali, Ali Mahmoud, Wei Wang, and Ayman El-Baz

\* Equal contribution. Department of Bioengineering and Department of Ophthalmology and Visual Sciences (Kentucky Lions Eye Center), University of Louisville, Louisville, KY, USA.

## Introduction

Retinal layer thickness from optical coherence tomography (OCT) is a key biomarker of retinal and neurodegenerative disease, and its accuracy hinges on boundary placement. Yet volumetric networks relate features over fixed image neighborhoods, although layers shift between sparse B-scans and bend around lesions.

**DCGFormer** is a transformer-based framework in which the retinal surfaces predicted by the network guide its own attention and decoding. Its core is **surface-anchored attention (SAA)**, which uses the predicted surfaces to shift inter-B-scan features, adapts the lateral and inter-B-scan attention spans to the predicted surface curvature, and weights this geometric guidance by surface confidence. An anisotropic encoder processes each B-scan separately, avoiding direct convolution across B-scans, and a surface-guided decoder refines the surfaces from coarse to fine and uses their signed-distance maps.

The paper also introduces **LOUVRE**, a two-device benchmark of 244 macular OCT volumes (2,684 annotated B-scans) from healthy and diseased eyes with 11 separately annotated layers and bands. In patient-level five-fold cross-validation on LOUVRE and two public datasets (Duke DME and HCMS) against 16 retrained methods, DCGFormer attains the lowest boundary and thickness errors on all three.

This repository provides the model, the training and evaluation code with the paper's metrics, converters for the two public datasets, the cross-validation splits, and the pretrained DCGFormer-S checkpoints of all folds.

## Key Features

* **Surface-Anchored Attention (SAA).** Predicted retinal geometry enters the attention operator directly: surface-derived alignment of the B-scans, curvature-adaptive attention spans and confidence gating regulate the volumetric feature interactions.
* **Anisotropic backbone.** All convolutions and resamplings act within B-scans; information crosses the sparsely sampled B-scans only in the attention.
* **Coarse-to-fine surface-guided decoding.** Ordered retinal surfaces are refined at every decoder level, and their gated signed-distance maps are fed to the decoder features.
* **Differentiable rasterization.** The predicted surfaces are rendered into soft layer masks, which trains the surfaces with a region criterion.
* **Optional ordering projection.** An inference-time projection that guarantees anatomically ordered layers (no layer-order violations by construction).
* **Clinically relevant evaluation.** Dice, HD95, boundary error (BE) and layer-thickness error in µm (per-B-scan axial pixel size), and the topological error rate, with the definitions of the paper.
* **Compact.** The default DCGFormer-S has 2.00 M parameters and 59.7 GFLOPs for an 11 × 256 × 256 volume (235 ms per volume on an NVIDIA A2 GPU in the paper); the configurations XS, M and L are available through `model_size`.

## Overview

<p align="center">
  <img src="assets/dcgformer_overview.png" width="100%" alt="DCGFormer architecture">
</p>

**Overview of DCGFormer.** The anisotropic encoder (AEB) extracts volumetric features, and the coarse surface head (CSH) predicts ordered retinal surfaces that guide surface-anchored attention (SAA) through alignment, curvature adaptation, and confidence gating. Surface refinement heads (SRH) guide the decoder (SGD) through distance maps. BH and SH denote the boundary and segmentation heads.

## Project Structure

```
DCGFormer/
├── dcgformer/
│   ├── models/
│   │   ├── dcgformer.py      # DCGFormer network, rasterization, ordering projection
│   │   ├── attention.py      # Surface-Anchored Attention (SAA) bottleneck
│   │   ├── geometry.py       # surface read-out, curvature, distance maps, reference surfaces
│   │   └── blocks.py         # anisotropic conv blocks, encoder/decoder stages, confidence gate
│   ├── losses.py             # Dice + CE + boundary + surface L1 + rasterization losses
│   ├── data.py               # .npz volume dataset, splits, augmentation
│   ├── metrics.py            # Dice, IoU, HD95, boundary/thickness error (µm), topology
│   └── utils.py              # config, model construction, checkpoints
├── configs/                  # duke.yaml, hcms.yaml, louvre.yaml
│   └── splits/hcms_cv5.json  # the five HCMS folds of the paper
├── tools/
│   ├── prepare_duke.py       # Duke DME .mat files -> .npz volumes
│   ├── prepare_hcms.py       # HCMS data resource .mat files -> .npz volumes
│   ├── make_cv_splits.py     # patient-level cross-validation split file for your own data
│   └── pool_results.py       # mean (SD) over the test volumes of several folds
├── checkpoints/              # pretrained DCGFormer-S weights of the paper (15 files, ~8 MB each)
├── assets/                   # figures
├── train.py                  # training
├── test.py                   # evaluation and inference
├── requirements.txt
└── LICENSE
```

## Environment / Installation

The code was tested with **Python 3.10** and **PyTorch 2.4.1** on Linux (training on CUDA GPUs; evaluation and the smoke test below also on CPU).

```bash
git clone https://github.com/mohmedelsharkawy/DCGFormer.git
cd DCGFormer
conda create -n dcgformer python=3.10 -y
conda activate dcgformer
pip install -r requirements.txt
```

Pinned versions (`requirements.txt`): `torch==2.4.1`, `numpy==2.2.6`, `scipy==1.15.3`, `PyYAML==6.0.3`, `Pillow==10.4.0`, and for the dataset converters `opencv-python-headless==4.10.0.84`, `h5py==3.16.0`. For GPU training, install the CUDA build of `torch==2.4.1` that matches your driver.

## Datasets

| Dataset | Cohort | Scanner | Volumes | Annotated B-scans per volume | Layers (surfaces) | Model input | Access |
|---|---|---|---|---|---|---|---|
| Duke DME | DME | Spectralis | 10 | 11 | 7 (8) | 11 × 256 × 256 | public: [dataset page](https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm) |
| HCMS | 14 HC, 21 MS | Spectralis | 35 | 49 | 8 (9) | 32 × 256 × 256 (central B-scans) | public: [IACL resources page](https://iacl.ece.jhu.edu/index.php?title=Resources) |
| LOUVRE (ours) | Healthy, AMD, NPDR, PDR | Spectralis, Cirrus | 244 | 11 | 11 (12) | 11 × 256 × 256 | to be released upon acceptance |

* **Duke DME.** Chiu et al., "Kernel regression based segmentation of optical coherence tomography images with diabetic macular edema," *Biomed. Opt. Express* 6(4), 2015, [doi:10.1364/BOE.6.001172](https://doi.org/10.1364/BOE.6.001172). Download: <https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm>.
* **HCMS.** He et al., "Retinal layer parcellation of optical coherence tomography images: Data resource for multiple sclerosis and healthy controls," *Data in Brief* 22, 2019, [doi:10.1016/j.dib.2018.12.073](https://doi.org/10.1016/j.dib.2018.12.073). Download: <https://iacl.ece.jhu.edu/index.php?title=Resources> (entry "OCT MS and Healthy Controls Data" of the Image Analysis and Communications Lab, Johns Hopkins University).
* **LOUVRE.** 244 macular OCT volumes (179 Heidelberg Spectralis, 65 Zeiss Cirrus HD-OCT 5000) of healthy eyes and eyes with AMD or diabetic retinopathy, with 11 layers and bands annotated on the 11 central B-scans of each volume (2,684 B-scans). It is not part of this repository; it will be released upon acceptance of the paper through the [project page](https://mohmedelsharkawy.github.io/DCGFormer).

Duke DME and HCMS are subject to the terms of their providers.

## Data Preparation

Every volume is one compressed `.npz` file that already holds the network input on the model grid; all volumes of a dataset sit in one folder:

```
data/
├── duke_npz/   Subject_01.npz ... Subject_10.npz
├── hcms_npz/   hc01_spectralis_macula_v1_s1_R.npz ... ms21_spectralis_macula_v1_s1_R.npz
└── LOUVRE/     your own volumes in the same format
```

| key | dtype, shape | content |
|---|---|---|
| `image` | float32, (D, 256, 256) | B-scans on the 256 × 256 grid, intensities in [0, 1] |
| `label` | uint8, (D, 256, 256) | layer labels (see [label definitions](#label-definitions)); 255 = not annotated (ignored) |
| `axial_um_per_px` | float32, (D,) | axial size of one row of the 256-row grid for each B-scan, in µm (used for BE and thickness error) |
| `scanner` | str (optional) | acquisition device, informative only |

`label` may be omitted for inference-only volumes.

**Duke DME.** Download the ten `Subject_XX.mat` files and run

```bash
python tools/prepare_duke.py --mat-dir /path/to/duke_mat_files --out-dir data/duke_npz
```

The converter labels the 7 layers from the boundaries of expert 1 (`manualLayers1`), keeps the 11 annotated B-scans, crops every B-scan in depth around the retina, resizes to 256 × 256, crops to the annotated columns and pads them back to 256 centred columns (label 255 outside), as in the paper. The axial pixel size of each B-scan follows from its crop height (crop rows × 3.87 µm / 256).

**HCMS.** Download the per-eye `.mat` files (`img_vol`, `bd_pts`) and run

```bash
python tools/prepare_hcms.py --mat-dir /path/to/hcms --out-dir data/hcms_npz
```

The converter rasterizes the 9 manual boundaries into background + 8 layers, keeps the 32 central of the 49 B-scans and resizes every B-scan from 496 × 1024 to 256 × 256 (3.9 µm × 496 / 256 per row).

**Your own data.** Write one `.npz` per volume in the format above (e.g. with `numpy.savez_compressed`), with D equal to the depth of the checkpoint you use (11 for Duke DME / LOUVRE, 32 for HCMS). For training with patient-level cross-validation, as in the paper, write a split file that keeps all volumes of a patient in one fold:

```bash
# patients.csv: one line "volume_name,patient_id" per volume
python tools/make_cv_splits.py --data-dir data/LOUVRE --patients patients.csv --out data/louvre_cv5.json
```

> Both converters were checked against the inputs used in the paper: the HCMS converter reproduces them exactly from the data-resource `.mat` files for all 35 eyes, and the Duke converter reproduces them exactly from the depth-cropped B-scans (its crop rule matches all 110 recorded crops). The first Duke step (reading the raw `.mat` files) could not be re-run on our side and is therefore untested.

## Pretrained Weights

`checkpoints/` holds the DCGFormer-S models of the paper's five-fold cross-validation, one per fold and dataset (plain PyTorch `state_dict`s; 2.00 M parameters as reported in the paper, the exact count depends on the number of classes and B-scans: 2,004,261 for Duke DME, 2,009,118 for HCMS, 2,007,486 for LOUVRE):

| Files | Dataset | Input (D × H × W) | Classes | Training | Weights |
|---|---|---|---|---|---|
| `dcgformer_s_duke_fold{0..4}.pth` | Duke DME | 11 × 256 × 256 | 7 | 300 epochs per fold | EMA (0.995), best validation mIoU |
| `dcgformer_s_hcms_fold{0..4}.pth` | HCMS | 32 × 256 × 256 | 9 | 100 epochs per fold | EMA (0.995), best validation mIoU |
| `dcgformer_s_louvre_fold{0..4}.pth` | LOUVRE | 11 × 256 × 256 | 12 | 100 epochs per fold | best validation mIoU (no EMA) |

Cross-validation folds (every volume is a test volume of exactly one fold):

* **Duke DME** (6 / 2 / 2 training / validation / test eyes): fold k tests the sorted volumes `Subject_{2k+1}` and `Subject_{2k+2}` (fold 0: Subject_01, Subject_02) and validates on the next two.
* **HCMS** (23 / 5 / 7 eyes): the folds are listed in [`configs/splits/hcms_cv5.json`](configs/splits/hcms_cv5.json).
* **LOUVRE** (162–170 / 25–34 / 48–49 volumes, patient level): the fold lists will be released with the dataset. Each LOUVRE checkpoint was trained on 162 to 170 of the 244 volumes; any of the five can be used for inference on new data.

Run the snippet below from the repository root (or add the repository folder to `PYTHONPATH`); there is no pip package. The model checks that the input matches its `img_size`.

```python
import torch
from dcgformer import DCGFormer

model = DCGFormer(num_classes=12, background_class=0, img_size=(11, 256, 256))
model.load_state_dict(torch.load("checkpoints/dcgformer_s_louvre_fold0.pth", map_location="cpu", weights_only=True))
model.eval()
seg_logits, boundary_logits = model(volume)  # volume: (B, 1, 11, 256, 256) in [0, 1]
```

## Try It on the Public Datasets

The released checkpoints reproduce the Duke DME and HCMS results of DCGFormer-S in the paper (Table V). After downloading and converting the two datasets ([Data Preparation](#data-preparation)):

```bash
# Duke DME: the two test eyes of each fold
for k in 0 1 2 3 4; do
  python test.py --config configs/duke.yaml --data-dir data/duke_npz --fold $k \
      --checkpoint checkpoints/dcgformer_s_duke_fold$k.pth
done
python tools/pool_results.py results/dcgformer_s_duke_fold*_test

# HCMS: the seven test eyes of each fold
for k in 0 1 2 3 4; do
  python test.py --config configs/hcms.yaml --data-dir data/hcms_npz --fold $k \
      --checkpoint checkpoints/dcgformer_s_hcms_fold$k.pth
done
python tools/pool_results.py results/dcgformer_s_hcms_fold*_test
```

`tools/pool_results.py` prints the mean (SD) over all test volumes of the five folds, as reported in the paper:

| Dataset | Volumes | Dice (%) | HD95 (vox) | BE (µm) | Thick. (µm) |
|---|:-:|:-:|:-:|:-:|:-:|
| Duke DME | 10 | 85.56 (2.62) | 1.25 (0.26) | 7.9 (2.7) | 8.6 (2.4) |
| HCMS | 35 | 89.73 (4.34) | 1.66 (3.37) | 6.0 (12.8) | 7.3 (11.6) |

The table was reproduced with the released code and checkpoints on a CPU (`--device cpu`, fp32; about 2 s per Duke DME volume and 7 s per HCMS volume for the forward pass); on CUDA the default is fp16 autocast, as in the paper, and the numbers can differ in the last digit. To compare another method with DCGFormer under the paper's protocol, train and test it on the same folds and score its label volumes with `dcgformer.metrics.volume_metrics`.

## Usage

### Training

```bash
# Duke DME and HCMS, fold 0 (repeat for --fold 1..4)
python train.py --config configs/duke.yaml --data-dir data/duke_npz --fold 0
python train.py --config configs/hcms.yaml --data-dir data/hcms_npz --fold 0

# your own data in the LOUVRE format, with your patient-level split file
python train.py --config configs/louvre.yaml --data-dir data/LOUVRE --split-file data/louvre_cv5.json --fold 0

# quick smoke test (CPU, 2 iterations)
python train.py --config configs/duke.yaml --data-dir data/duke_npz --fold 0 --device cpu --max-iters 2 --out-dir runs/smoke
```

Key arguments: `--config` (dataset, model, protocol), `--data-dir` (folder of `.npz` volumes), `--fold` (cross-validation fold, 0–4), `--split-file` (JSON split file), `--seed`, `--epochs`, `--device` (`cuda`/`cpu`/`auto`), `--no-amp`, `--max-iters`, `--out-dir` (default `runs/<dataset>_fold<k>_seed<seed>`). The run folder receives `best_model.pth` (selected on validation mIoU; EMA weights when EMA is on), `last.pth`, `history.json` and `split.json`.

The configs reproduce the paper's protocol: AdamW (learning rate 1e-4, weight decay 0.01) with cosine annealing, 20 × learning rate and no weight decay for the span predictors and confidence gates, batch size 1, mixed precision, gradient clipping at 1.0, weight EMA 0.995 on Duke DME and HCMS (none on LOUVRE), random in-plane translation of up to ±8 px (plus horizontal flips and brightness/contrast jitter on Duke DME), 300 epochs on Duke DME and 100 on HCMS and LOUVRE, one run per fold with seed 42. Set `model.model_size` to `XS`, `S`, `M` or `L` for the four configurations of the paper (16, 24, 32 and 48 initial channels; one to four SAA blocks).

### Testing

```bash
# Duke DME fold 0 test eyes, with predictions and the ordering projection
python test.py --config configs/duke.yaml --data-dir data/duke_npz --fold 0 \
    --checkpoint checkpoints/dcgformer_s_duke_fold0.pth --save-predictions --ordering-projection
```

`test.py` writes `per_volume.csv` (Dice, IoU, HD95, BE, thickness error, topology violations and per-layer Dice of every volume) and `summary.json` (mean and SD over volumes) to `--out-dir` (default `results/<checkpoint>_<split>`). Key arguments: `--split {test,val,train,all}`, `--fold`, `--split-file`, `--device`, `--no-amp` (on CUDA the default is fp16 autocast, as in the paper; the CPU always runs in fp32), `--save-predictions`, `--ordering-projection` (also reports the metrics of the order-guaranteed projection).

### Inference

```bash
python test.py --config configs/louvre.yaml --data-dir my_volumes --split all \
    --checkpoint checkpoints/dcgformer_s_louvre_fold0.pth --save-predictions --ordering-projection
```

Every `.npz` in `my_volumes` is segmented (volumes without `label` are only predicted). `predictions/<name>.npz` holds `prediction` (uint8, D × 256 × 256, arg-max labels), `surfaces` (float32, S × D × 256, the finest predicted surfaces in rows of the 256-row grid) and, with `--ordering-projection`, `projection` (labels with guaranteed layer order). The paper reports the arg-max labels unless stated otherwise.

## Results

LOUVRE, patient-level five-fold cross-validation: mean (SD) over the 244 volumes, the overall metrics of **Table II** of the paper (the per-layer Dice, the statistical tests, the public-dataset comparison and the ablations are in the paper). BE: boundary error; Thick.: layer-thickness error; Topo.: A-scans with a topological error. Best value of each column in bold.

| Method | Dice (%) ↑ | HD95 (vox) ↓ | BE (µm) ↓ | Thick. (µm) ↓ | Topo. (%) ↓ | Params (M) ↓ | GFLOPs ↓ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 3D U-Net | 77.51 (7.28) | 2.91 (5.54) | 20.1 (36.0) | 11.4 (11.5) | 17.2 (24.4) | 72.92 | 258.2 |
| nnU-Net | 78.12 (7.67) | 1.87 (2.44) | 11.9 (14.5) | 9.7 (6.0) | 23.8 (26.6) | 16.55 | 237.3 |
| ResEnc-M | 82.49 (5.37) | 1.22 (1.23) | 5.3 (4.3) | 6.3 (2.0) | 4.6 (7.5) | 98.75 | 693.4 |
| UNETR | 75.29 (9.22) | 2.11 (1.83) | 16.2 (19.0) | 11.6 (7.8) | 38.6 (30.4) | 92.81 | 87.4 |
| UNETR++ | 78.84 (6.87) | 1.53 (1.27) | 10.3 (12.0) | 8.4 (4.2) | 20.0 (21.6) | 42.95 | 47.7 |
| nnFormer | 78.10 (7.04) | 1.76 (2.58) | 11.8 (15.9) | 9.2 (5.7) | 19.1 (23.4) | 149.14 | 209.5 |
| Swin UNETR | 79.06 (7.21) | 1.71 (1.56) | 10.9 (11.5) | 9.4 (5.8) | 25.5 (26.5) | 62.19 | 767.7 |
| MedNeXt-S | 76.32 (8.28) | 1.91 (2.27) | 13.1 (14.8) | 10.2 (6.5) | 26.9 (27.9) | 5.55 | 61.4 |
| U-Mamba | 82.96 (5.31) | 1.22 (1.28) | 5.0 (3.8) | 6.2 (1.9) | 3.9 (7.0) | 38.95 | 493.2 |
| SegMamba | 79.70 (6.92) | 1.74 (2.26) | 10.9 (15.2) | 9.1 (5.5) | 20.4 (24.0) | 67.36 | 725.7 |
| Y-Net | 80.26 (7.23) | 2.15 (3.85) | 12.4 (23.4) | 9.3 (8.8) | 11.6 (20.6) | 6.93 | 124.3 |
| TCCT | 76.54 (10.36) | 3.49 (6.63) | 34.9 (80.9) | 13.8 (16.3) | 21.8 (29.1) | 0.99 | 81.2 |
| UniOCTSeg | 81.17 (6.53) | 2.06 (3.75) | 10.6 (19.7) | 8.8 (7.4) | 9.5 (15.2) | 120.88 | 124.5 |
| LightReSeg | 77.58 (7.84) | 6.83 (11.38) | 58.3 (82.1) | 21.1 (18.7) | 25.1 (26.0) | 3.31 | 32.2 |
| JCNet | 77.49 (8.56) | 3.21 (6.46) | 18.5 (37.9) | 10.5 (10.4) | 9.9 (19.8) | 9.91 | 81.5 |
| Liu et al.† | 78.45 (8.15) | 1.69 (2.45) | 7.0 (8.4) | 6.7 (1.9) | **0.0** (0.0) | 4.28 | 397.2 |
| DCGFormer-XS | 82.50 (5.69) | 1.27 (1.62) | 5.2 (8.2) | 6.2 (2.2) | 2.9 (7.1) | **0.57** | **24.1** |
| **DCGFormer-S (default)** | 83.06 (5.32) | 1.13 (0.35) | 4.5 (2.1) | 6.0 (1.7) | 1.9 (6.0) | 2.00 | 59.7 |
| DCGFormer-M | 83.17 (5.23) | 1.11 (0.36) | 4.5 (1.9) | 6.0 (1.6) | 2.2 (5.0) | 4.86 | 118.4 |
| DCGFormer-L | **83.54** (5.09) | **1.10** (0.31) | **4.3** (1.8) | **5.9** (1.5) | 1.4 (3.6) | 13.84 | 293.3 |

† Surface regression: the mask follows from ordered surfaces, so it has no topological errors by construction.

The boundary error and thickness error of DCGFormer-S are significantly lower, and its Dice significantly higher, than those of all 16 baselines (two-sided Wilcoxon signed-rank tests paired by volume, Holm-corrected; p < 0.001, U-Mamba's Dice: p = 0.021).

On Duke DME (ten eyes), DCGFormer-S has a lower HD95 (1.25 voxels), boundary error (7.9 µm) and thickness error (8.6 µm) than all 16 baselines, with a Dice of 85.56 %. On HCMS (35 eyes), DCGFormer-L attains the lowest HD95 (1.04 voxels), boundary error (3.2 µm) and thickness error (4.8 µm) of all methods with a Dice of 90.76 %; the default DCGFormer-S reaches 89.73 % Dice and a boundary error of 6.0 µm.

## Compared Methods

The 16 baselines of the paper were retrained on identical patient-level folds with their recommended training settings. Their papers and public code:

| # | Method | Venue | Paper | Code |
|:-:|---|---|---|---|
| 1 | 3D U-Net | MICCAI 2016 | [doi:10.1007/978-3-319-46723-8_49](https://doi.org/10.1007/978-3-319-46723-8_49) | [ZFTurbo/segmentation_models_pytorch_3d](https://github.com/ZFTurbo/segmentation_models_pytorch_3d) (PyTorch package used for our retraining; the authors' original release is in Caffe) |
| 2 | nnU-Net | Nature Methods 2021 | [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z) | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) |
| 3 | ResEnc-M | MICCAI 2024 | [doi:10.1007/978-3-031-72114-4_47](https://doi.org/10.1007/978-3-031-72114-4_47) | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md) (residual-encoder presets) |
| 4 | UNETR | WACV 2022 | [doi:10.1109/WACV51458.2022.00181](https://doi.org/10.1109/WACV51458.2022.00181) | [Project-MONAI/research-contributions](https://github.com/Project-MONAI/research-contributions/tree/main/UNETR/BTCV) |
| 5 | UNETR++ | IEEE TMI 2024 | [doi:10.1109/TMI.2024.3398728](https://doi.org/10.1109/TMI.2024.3398728) | [Amshaker/unetr_plus_plus](https://github.com/Amshaker/unetr_plus_plus) |
| 6 | nnFormer | IEEE TIP 2023 | [doi:10.1109/TIP.2023.3293771](https://doi.org/10.1109/TIP.2023.3293771) | [282857341/nnFormer](https://github.com/282857341/nnFormer) |
| 7 | Swin UNETR | BrainLes 2022 | [doi:10.1007/978-3-031-08999-2_22](https://doi.org/10.1007/978-3-031-08999-2_22) | [Project-MONAI/research-contributions](https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR) |
| 8 | MedNeXt-S | MICCAI 2023 | [doi:10.1007/978-3-031-43901-8_39](https://doi.org/10.1007/978-3-031-43901-8_39) | [MIC-DKFZ/MedNeXt](https://github.com/MIC-DKFZ/MedNeXt) |
| 9 | U-Mamba | arXiv 2024 | [arXiv:2401.04722](https://arxiv.org/abs/2401.04722) | [bowang-lab/U-Mamba](https://github.com/bowang-lab/U-Mamba) |
| 10 | SegMamba | MICCAI 2024 | [doi:10.1007/978-3-031-72111-3_54](https://doi.org/10.1007/978-3-031-72111-3_54) | [ge-xing/SegMamba](https://github.com/ge-xing/SegMamba) |
| 11 | Y-Net | MICCAI 2022 | [doi:10.1007/978-3-031-16434-7_56](https://doi.org/10.1007/978-3-031-16434-7_56) | [azadef/ynet](https://github.com/azadef/ynet) |
| 12 | TCCT | IEEE TMI 2024 | [doi:10.1109/TMI.2023.3317072](https://doi.org/10.1109/TMI.2023.3317072) | [tyb311/TCCT](https://github.com/tyb311/TCCT) |
| 13 | UniOCTSeg | MICCAI 2025 | [doi:10.1007/978-3-032-05325-1_60](https://doi.org/10.1007/978-3-032-05325-1_60) | [Halcyon1010/UniOCTSeg](https://github.com/Halcyon1010/UniOCTSeg) |
| 14 | LightReSeg | IEEE TIM 2024 | [doi:10.1109/TIM.2024.3400305](https://doi.org/10.1109/TIM.2024.3400305) | [Medical-Image-Analysis/LightReSeg](https://github.com/Medical-Image-Analysis/LightReSeg) |
| 15 | JCNet | Knowl.-Based Syst. 2026 | [doi:10.1016/j.knosys.2026.116593](https://doi.org/10.1016/j.knosys.2026.116593) | [NuistSMS/JCNet](https://github.com/NuistSMS/JCNet) |
| 16 | Liu et al. | Med. Image Anal. 2024 | [doi:10.1016/j.media.2023.103019](https://doi.org/10.1016/j.media.2023.103019) | [ccarliu/Retinal-OCT-LayerSeg](https://github.com/ccarliu/Retinal-OCT-LayerSeg/tree/following-work) (branch `following-work`) |

## Label Definitions

| Dataset | `num_classes` | `background_class` | Labels |
|---|---|---|---|
| Duke DME | 7 | `null` | 0 NFL, 1 GCL+IPL, 2 INL, 3 OPL, 4 ONL+IS, 5 OS, 6 RPE; 255 outside the annotated retina (ignored) |
| HCMS | 9 | 0 | 0 background, 1 RNFL, 2 GCL+IPL, 3 INL, 4 OPL, 5 ONL, 6 IS, 7 OS, 8 RPE |
| LOUVRE | 12 | 0 | 0 background, 1 NFL, 2 GCL, 3 IPL, 4 INL, 5 OPL, 6 ONL, 7 ELM, 8 MZ, 9 EZ, 10 OPR, 11 RPE |

Label 255 is ignored everywhere (also for the pixels uncovered by the translation augmentation). The surfaces used by the model and by the metrics are read from the labels top to bottom: with a background class, surface 1 is the top of the first layer and the last surface the bottom of the last layer.

## Loss Functions

$$\mathcal L=\mathcal L_{\mathrm{Dice}}+\mathcal L_{\mathrm{CE}}+0.5\,\mathcal L_{\mathrm{bnd}}+0.02\,\mathcal L_{\mathrm{surf}}+0.5\,\mathcal L_{\mathrm{rast}}$$

* $\mathcal L_{\mathrm{Dice}}$, $\mathcal L_{\mathrm{CE}}$: soft Dice and cross-entropy over the labelled voxels.
* $\mathcal L_{\mathrm{bnd}}$: boundary head; binary cross-entropy (positive weight 5, focal factor $1-p_t$, averaged over the 60 % of voxels with the largest loss) plus 0.5 × a Dice loss.
* $\mathcal L_{\mathrm{surf}}$: column-masked $L_1$ distance between the predicted surfaces and the reference pooled to each level, averaged over the four levels (coarse head and three refinement heads).
* $\mathcal L_{\mathrm{rast}}$: Dice loss of the rasterized surfaces $R_k=\varsigma((r-\hat h_k)/\tau)\,\varsigma((\hat h_{k+1}-r)/\tau)$, $\tau=0.5$ px, against the one-hot reference, with a background channel $\max(0,1-\sum_k R_k)$ where a background class exists.

Implemented in [`dcgformer/losses.py`](dcgformer/losses.py) (`DCGFormerLoss`); the weights are set in the `loss` section of the configs.

## License

This project is released under the [MIT License](LICENSE). Duke DME and HCMS are subject to the terms of their providers.

## Contact

For questions, bug reports or requests, please open an issue on [GitHub Issues](https://github.com/mohmedelsharkawy/DCGFormer/issues).
