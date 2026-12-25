# Dataset

This project uses the **Teklia/IAM-line** handwritten line image dataset.

**Source:** https://huggingface.co/datasets/Teklia/IAM-line

## Dataset Details

- Training split: 6,482 images
- Test split: 2,915 images
- Image format: Grayscale
- Input dimensions used: 512 × 64 pixels

## Loading the Dataset

The dataset is loaded directly from Hugging Face using the `datasets` library:

```python
from datasets import load_dataset

dataset = load_dataset("Teklia/IAM-line", split="train")
```

The dataset is automatically downloaded and cached by Hugging Face when the script runs.

**Note:** Dataset files are not included in this repository. Please obtain the dataset from its original source and follow its access and usage conditions.