# Published Research Results

This document presents the quantitative results reported in the published paper:

**Diffusion-Based Restoration of Degraded Handwritten Line Images**

Conference: 2026 International Conference on Natural Language Processing and Computer Vision (ICNPCV)

DOI: [10.1109/ICNPCV69434.2026.11708847](https://doi.org/10.1109/ICNPCV69434.2026.11708847)

## 1. Image Restoration Evaluation

The proposed Full-Line DDPM was compared against the degraded input, Real-ESRGAN, a generic DDPM, a fine-tuned DDPM, and Palette DDPM using image-quality metrics.

| Method | SSIM ↑ | PSNR ↑ | MSE ↓ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Degraded Input | 0.7061 | 19.87 | 718.14 | 0.4062 |
| Real-ESRGAN | 0.8557 | 21.84 | 445.57 | 0.0986 |
| Generic DDPM | 0.8207 | 21.96 | 451.02 | 0.2446 |
| Fine-tuned DDPM | 0.7055 | 19.43 | 792.56 | 0.4354 |
| Palette DDPM (Patches) | 0.5519 | 13.46 | 3067.82 | 0.2718 |
| **Full-Line DDPM (Proposed)** | **0.9369** | **28.98** | **88.79** | **0.0239** |

The proposed Full-Line DDPM achieved the best results across all four reported image-quality metrics.

## 2. OCR Evaluation

Character Error Rate (CER) was used to evaluate the effect of restoration on handwritten text recognition.

| Image Type | CER |
|---|---:|
| Clean Images | 0.5613 |
| Degraded Images | 0.7542 |
| Restored Images | 0.5592 |

The paper reports a 25.9% improvement in CER after restoration compared with degraded images.

## 3. Key Findings

- The proposed model achieved an SSIM of 0.9369, indicating improved structural similarity to the clean reference images.
- PSNR improved to 28.98 dB.
- MSE decreased to 88.79.
- LPIPS decreased to 0.0239, indicating improved perceptual similarity.
- OCR evaluation showed that restoration reduced the character error rate from 0.7542 to 0.5592.

## 4. Source

All metrics in this document are taken from the published IEEE conference paper. They represent the reported research results and are distinct from additional experiments and evaluation scripts included in this repository.

**Publication DOI:** https://doi.org/10.1109/ICNPCV69434.2026.11708847