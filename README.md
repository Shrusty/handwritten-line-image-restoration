# Diffusion-Based Restoration of Degraded Handwritten Line Images
[![GitHub license](https://img.shields.io/github/license/Shrusty/handwritten-line-image-restoration)](https://github.com/Shrusty/handwritten-line-image-restoration/blob/main/LICENSE)
[![IEEE Publication](https://img.shields.io/badge/Published-IEEE%20ICNPCV%202026-blue)](https://doi.org/10.1109/ICNPCV69434.2026.11708847)
[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Datasets-yellow?logo=huggingface&logoColor=black)]https://huggingface.co/datasets/Teklia/IAM-line)

This repository contains the research and implementation work for **Diffusion-Based Restoration of Degraded Handwritten Line Images**, published at the 2026 International Conference on Natural Language Processing and Computer Vision (ICNPCV).

The project explores diffusion-based image restoration to improve the visual quality of degraded handwritten text-line images while preserving their structural details.

## Research Publication

- **Conference:** 2026 International Conference on Natural Language Processing and Computer Vision (ICNPCV)
- **DOI:** [10.1109/ICNPCV69434.2026.11708847](https://doi.org/10.1109/ICNPCV69434.2026.11708847)

## Project Overview

Handwritten document images can suffer from degradation such as low resolution, noise, and blur. These distortions make handwritten text difficult to read and process.

This project investigates a diffusion-based restoration approach using a conditional U-Net architecture to reconstruct degraded handwritten line images.

The proposed Full-Line DDPM approach processes handwritten text-line images at their original line-level aspect ratio rather than relying exclusively on small image patches.

## Dataset

The project uses the **IAM Handwriting Database**, accessed through the Hugging Face dataset:

[ Teklia/IAM-line ](https://huggingface.co/datasets/Teklia/IAM-line)

Dataset details reported in the paper:

- Training images: 6,482
- Testing images: 2,915
- Image dimensions: 512 × 64
- Writers: 657
- Pages: 1,539

The dataset is loaded programmatically using the Hugging Face `datasets` library. Dataset files are not included in this repository.

## Methodology

The published approach uses the following degradation pipeline:

1. Bicubic downsampling by a factor of 2.
2. Addition of Gaussian noise (σ = 10).
3. Gaussian blur using a 3 × 3 kernel.

A conditional diffusion model based on a U-Net architecture is used for restoration.

**Published model configuration:**
- Model: Full-Line Conditional DDPM
- Architecture: U-Net
- Parameters: Approximately 106.4 million
- Training: 120 epochs, as reported in the paper

## Published Results

The following table reproduces the quantitative results reported in the published paper.

| Method | SSIM ↑ | PSNR ↑ | MSE ↓ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Degraded Input | 0.7061 | 19.87 | 718.14 | 0.4062 |
| Real-ESRGAN | 0.8557 | 21.84 | 445.57 | 0.0986 |
| Generic DDPM | 0.8207 | 21.96 | 451.02 | 0.2446 |
| Fine-tuned DDPM | 0.7055 | 19.43 | 792.56 | 0.4354 |
| Palette DDPM (Patches) | 0.5519 | 13.46 | 3067.82 | 0.2718 |
| **Full-Line DDPM (Proposed)** | **0.9369** | **28.98** | **88.79** | **0.0239** |

### OCR Evaluation

Character Error Rate (CER) reported in the paper:

| Image Type | CER |
|---|---:|
| Clean Images | 0.5613 |
| Degraded Images | 0.7542 |
| Restored Images | 0.5592 |

The paper reports a 25.9% improvement in CER after restoration compared with degraded images.

## Repository Structure

```text
handwritten-line-image-restoration/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md
│
├── implementation/
│   ├── training/
│   ├── evaluation/
│   ├── checkpoints/
│   ├── earlier_experiments/
│   └── handwritten_restoration_inference.ipynb
│
└── published-results/
    ├── metrics.md
    └── figures/
```

### Implementation

The implementation directory contains:

- Training scripts for the recovered mild-degradation pipeline.
- Evaluation scripts for image restoration and model comparisons.
- Earlier experimental implementations, including conditional DDPM, Palette DDPM, and GAN-assisted DDPM experiments.
- A Kaggle inference notebook.
- Model checkpoints retained separately.

**Note:** The repository includes recovered implementation code and experimental scripts. Not every recovered script has been verified to reproduce the published paper results exactly. Experimental configurations and results are kept separate from the published findings.

## Evaluation Metrics

The project uses the following image-quality metrics:

- **SSIM:** Structural Similarity Index Measure.
- **PSNR:** Peak Signal-to-Noise Ratio.
- **MSE:** Mean Squared Error.
- **LPIPS:** Learned Perceptual Image Patch Similarity.
- **CER:** Character Error Rate, for OCR-based evaluation.

## Technologies Used

- Python
- PyTorch
- Hugging Face Diffusers
- Hugging Face Datasets
- OpenCV
- NumPy
- Scikit-image
- LPIPS
- EasyOCR

## Reproducibility

The scripts and notebook are provided as research implementation materials. Paths, dependencies, pretrained weights, and checkpoint locations may need to be adjusted for the execution environment.

The earlier experiments are exploratory implementations and should not be treated as exact reproductions of the final published model.

## License

The original source code in this repository is licensed under the MIT License.

The research paper and its published materials are subject to IEEE copyright and publication terms. The IAM dataset is subject to its own licensing and usage conditions. Third-party libraries and resources retain their respective licenses.