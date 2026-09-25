# HDR Exposure Synthesis

Predicting under- and overexposed versions of a single photo with a U-Net in PyTorch, then merging them into an HDR image with the Debevec algorithm (OpenCV).

> University project for *Artificial Intelligence in Computer Graphics* (SIGK), Warsaw University of Technology, 2026 (team project). This is a prototype: the pipeline works end to end, but the trained model does not recover a realistic dynamic range (see [Results](#results)).

![Input, target and predicted underexposed image for scene C40](results/images/C40_montage.png)

*Scene C40 from HDR-Eye: input (0 EV), real −2.7 EV frame, and the network's prediction of the −2.7 EV frame.*

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Limitations](#limitations)

---

## Overview

A single LDR photo loses information in shadows and highlights. This project trains a network to *synthesize* two additional exposures of the same scene, −2.7 EV and +2.7 EV, and then uses the three images as a virtual exposure bracket:

```
LDR input (0 EV) ──► ExposureSynthesizer (U-Net) ──► under (−2.7 EV) ┐
        │                                            over  (+2.7 EV) ├──► Debevec merge ──► HDR image
        └────────────────────────────────────────────────────────────┘
```

The network outputs six channels at once (two RGB images). The HDR merge uses the exposure times read from the EXIF metadata of the original photo.

## Features

- **EXIF-driven dataset loader** – builds (0 EV, −2.7 EV, +2.7 EV) triplets from the HDR-Eye bracketed images by sorting frames by exposure time and choosing the ones closest to ±2.7 EV, independent of file names
- **U-Net synthesizer** – 5 levels, batch normalisation, padding-safe skip connections, 6-channel sigmoid output
- **Training** – patch-based training with random crops, flips and rotations; L1 or MSE loss; validation with best-checkpoint saving; resume from checkpoint; optional L1 + LPIPS loss (`losses/losses.py`)
- **Evaluation pipeline** – tiled full-resolution inference, Debevec HDR merge, Reinhard tone mapping, PSNR and LPIPS of generated exposures, dynamic range (EV) of reconstructed vs. reference HDR
- **Device selection** – DirectML, CUDA or CPU (`USE_CPU=1` forces CPU)

## Results

Evaluated on the three HDR-Eye scenes with usable EXIF data that were held out for testing (C40, C41, C43); details in [docs/report.md](docs/report.md).

| Generated exposure | PSNR (dB) | LPIPS |
|---|---|---|
| Underexposed (−2.7 EV) | 15.78 | 0.555 |
| Overexposed (+2.7 EV) | 18.60 | 0.573 |

| Scene | Reference HDR dynamic range (EV) | Reconstructed HDR dynamic range (EV) |
|---|---|---|
| C40 | 18.74 | 3.89 |
| C41 | 19.67 | 4.27 |
| C43 | 24.89 | 3.87 |

The synthesized exposures are too inaccurate (colour casts and artefacts around high-contrast edges) to reconstruct the wide dynamic range of the reference HDR images: the merged results cover about 4 EV instead of roughly 19–25 EV.

## Tech Stack

Python 3.11, PyTorch, OpenCV (Debevec merge, Reinhard tone mapping), Pillow (EXIF), piq / lpips (LPIPS), scikit-image, matplotlib, tqdm, DirectML (optional).

## Project Structure

```
train.py             training loop, validation, checkpointing
evaluate.py          tiled inference, Debevec merge, metrics, montages
models/synthesizer.py  U-Net with 6-channel output
datasets/hdr_dataset.py  EXIF-based triplet loader, crops, augmentation
losses/losses.py     L1 + LPIPS loss
utils/device.py      DirectML / CUDA / CPU selection
download_dataset.py  helper for downloading the dataset archive
docs/report.md       engineering notes and results
results/images/      example montages
```

## Getting Started

Python 3.11 is recommended (for example in a conda environment):

```bash
conda create -n hdr-exposure-synthesis python=3.11 -y
conda activate hdr-exposure-synthesis
pip install -r requirements.txt
```

The project uses the **HDR-Eye** dataset. Extract it to `data/HDREye/` so that it looks like this:

```
data/HDREye/
└── images/
    ├── Bracketed_images/   # bracketed sets (training and test scenes)
    ├── HDR/                # reference HDR images used for the dynamic-range comparison
    └── LDR/                # input LDR images
```

## Usage

### Training

```bash
python train.py --data_dir data/HDREye/images/Bracketed_images --epochs 10 --batch_size 4 --lr 1e-4 --loss l1
```

Options: `--data_dir`, `--val_dir` (empty string disables validation), `--epochs`, `--batch_size`, `--lr`, `--loss {l1,mse}`, `--eval_every`, `--resume_from`, `--save_path`, `--best_save_path`.

### Evaluation

```bash
python evaluate.py --test_dir data/HDREye/images/Bracketed_images --model_path models/exposure_best.pth
```

Writes generated exposures and HDR results to `results/images/` and CSV tables (PSNR/LPIPS of the exposures, dynamic range of the HDR results) to `results/tables/`. Trained weights are not included in the repository.

## Limitations

- Only 16 scenes with complete EXIF data were usable for training and 3 for testing; the model overfits quickly and validation PSNR stays around 15–18 dB.
- The reconstructed HDR images have a much smaller dynamic range than the references (see [Results](#results)).
- A smaller U-Net with dropout was identified as a next step but has not been implemented or evaluated.
- `results/tables/` is git-ignored, so the CSV files must be regenerated locally.
