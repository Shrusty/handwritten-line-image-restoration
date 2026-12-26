# Diffusion-Based Restoration of Degraded Handwritten Line Images
[![IEEE Publication](https://img.shields.io/badge/Published-IEEE%20ICNPCV%202026-blue)](https://doi.org/10.1109/ICNPCV69434.2026.11708847)
[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Datasets-yellow?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Teklia/IAM-line)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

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

The experiments use the **IAM Handwriting Database**, accessed through the [Teklia/IAM-line dataset on Hugging Face](https://huggingface.co/datasets/Teklia/IAM-line).

The dataset contains handwritten text-line images from multiple writers and serves as the data source for training and evaluating the restoration models.

### Dataset at a Glance

\<table>   \<tr>     \<td align="center" width="50%">       \<h2>10,373\</h2>       \<sub>Total line images\</sub>     \</td>     \<td align="center" width="50%">       \<h2>657\</h2>       \<sub>Unique writers\</sub>     \</td>   \</tr>   \<tr>     \<td align="center">       \<h2>1,539\</h2>       \<sub>Pages\</sub>     \</td>     \<td align="center">       \<h2>512 × 64\</h2>       \<sub>Preprocessed image dimensions\</sub>     \</td>   \</tr> \</table>

### Dataset Split

| Split      | Images | Distribution |
| ---------- | -----: | -----------: |
| Training   |  6,482 |        62.5% |
| Validation |    976 |         9.4% |
| Testing    |  2,915 |        28.1% |

**Split distribution**

```text
Training    █████████████░░░░░░░  62.5%
Validation  ██░░░░░░░░░░░░░░░░░░   9.4%
Testing     ██████░░░░░░░░░░░░░░  28.1%
```

> **Dataset access:** Dataset files are not redistributed in this repository. Refer to the [original dataset source](https://huggingface.co/datasets/Teklia/IAM-line) for access and usage conditions.

## Methodology

## Proposed Methodology

The restoration workflow consists of three key stages:

### 1. Image Degradation

![Image Degradation Pipeline](<published results/figures/architecture/newPipeline.png>)

Clean handwritten line images are degraded using 2× bicubic downsampling, Gaussian noise (σ = 10), and 3 × 3 Gaussian blur.

### 2. Diffusion-Based Restoration

![Proposed Methodology](<published results/figures/architecture/proposed_methodology_diagram.png>)

A conditional U-Net-based DDPM learns to reconstruct clean handwritten lines from degraded inputs.

### 3. Full-Line Reconstruction

Unlike patch-based approaches, the proposed model processes complete handwritten text lines, preserving their spatial and structural context.

**Published model configuration:** Full-Line Conditional DDPM · U-Net · 106.4M parameters · 120 training epochs

## Published Results

The proposed Full-Line DDPM achieved the best performance across all four image-quality metrics.

### Quantitative Comparison

![Quantitative Metrics Comparison](<published results/figures/quantitative_results/Figure_5_Quantitative_Metrics_Comparison.png>)

### Performance Summary

| Metric | Full-Line DDPM |
|---|---:|
| SSIM ↑ | **0.9369** |
| PSNR ↑ | **28.98 dB** |
| MSE ↓ | **88.79** |
| LPIPS ↓ | **0.0239** |

### OCR Evaluation

<sub>Character Error Rate (lower is better)</sub>

| Clean | Degraded | Restored |
|---:|---:|---:|
| 0.5613 | 0.7542 | **0.5592** |

**25.9% relative CER reduction** compared with degraded images.

*Source: IEEE ICNPCV 2026 publication.*

## Repository Structure

```text
handwritten-line-image-restoration/
│
├── data/
│   ├── README.md
│   └── .gitkeep
│
├── implementation/
│   ├── training/
│   │
│   ├── evaluation/
│   │
│   ├── earlier_experiments/
│   │
│   ├── checkpoints/
│   │   ├── fullline_unet_best.pt
│   │   ├── mild_unet_best.pt
│   │   └── gan_ddpm/
│   │
│   └── restoration_inference.ipynb
│
├── published results/
│   ├── metrics.md
│   └── figures/
│
├── inspect_checkpoints.py
├── requirements.txt
├── LICENSE
├── README.md
├── .gitignore
└── .gitattributes
```
**Note:** The repository includes recovered implementation code and experimental scripts. Not every recovered script has been verified to reproduce the published paper results exactly. Experimental configurations and results are kept separate from the published findings.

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

## License

The original source code in this repository is licensed under the MIT License.

The research paper and its published materials are subject to IEEE copyright and publication terms. The IAM dataset is subject to its own licensing and usage conditions. Third-party libraries and resources retain their respective licenses.