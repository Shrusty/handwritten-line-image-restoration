import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import numpy as np
import cv2
import os
from PIL import Image
from diffusers import UNet2DModel, DDPMScheduler
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

os.makedirs('/home/ise/conditional_checkpoints', exist_ok=True)
os.makedirs('/home/ise/conditional_results', exist_ok=True)

PATCH_SIZE = 128
BATCH_SIZE = 16
NUM_EPOCHS = 30
LR = 2e-4
DEVICE = "cuda"

print("Setting up degradation pipeline...")

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//4, img_np.shape[0]//4),
                       interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 15, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    result = cv2.resize(blurred, (img_np.shape[1], img_np.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    return np.clip(result, 0, 255).astype(np.uint8)

class IAMFormsDataset(Dataset):
    def __init__(self, data_dir, patch_size=256, patches_per_image=80):
        self.patches = []
        self.patch_size = patch_size
        print("Loading IAM forms and extracting patches...")
        
        for writer_folder in sorted(os.listdir(data_dir)):
            writer_path = os.path.join(data_dir, writer_folder)
            if not os.path.isdir(writer_path):
                continue
            for img_file in os.listdir(writer_path):
                if not img_file.endswith('.png'):
                    continue
                img_path = os.path.join(writer_path, img_file)
                img = np.array(Image.open(img_path).convert('L'))
                h, w = img.shape
                count = 0
                for _ in range(patches_per_image * 3):
                    if count >= patches_per_image:
                        break
                    y = np.random.randint(0, h - patch_size)
                    x = np.random.randint(0, w - patch_size)
                    patch = img[y:y+patch_size, x:x+patch_size]
                    # skip mostly white/blank patches
                    if patch.std() > 10:
                        self.patches.append(patch)
                        count += 1

        print(f"Total patches extracted: {len(self.patches)}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        clean = self.patches[idx].astype(np.float32)
        degraded = degrade(clean.astype(np.uint8)).astype(np.float32)
        # normalize to [-1, 1]
        clean_t = torch.tensor(clean / 127.5 - 1.0).unsqueeze(0)
        degraded_t = torch.tensor(degraded / 127.5 - 1.0).unsqueeze(0)
        return clean_t, degraded_t

print("Building conditional U-Net...")
# 2 input channels — noisy image + degraded condition
# both grayscale so 1+1=2 channels
unet = UNet2DModel(
    sample_size=128,
    in_channels=2,
    out_channels=1,
    layers_per_block=2,
    block_out_channels=(64, 128, 128, 256),
    down_block_types=(
        "DownBlock2D",
        "DownBlock2D",
        "DownBlock2D",
        "AttnDownBlock2D",
    ),
    up_block_types=(
        "AttnUpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
    ),
).to(DEVICE)

total_params = sum(p.numel() for p in unet.parameters())
print(f"Model parameters: {total_params/1e6:.1f}M")

noise_scheduler = DDPMScheduler(num_train_timesteps=1000)

dataset = IAMFormsDataset('/home/ise/iam_forms/data', 
                           patch_size=PATCH_SIZE, 
                           patches_per_image=80)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, 
                        shuffle=True, num_workers=0, pin_memory=False)
print(f"Training batches per epoch: {len(dataloader)}")

optimizer = AdamW(unet.parameters(), lr=LR)

print(f"Starting training for {NUM_EPOCHS} epochs...")
unet.train()

for epoch in range(NUM_EPOCHS):
    epoch_loss = 0
    for clean, degraded in dataloader:
        clean = clean.to(DEVICE)
        degraded = degraded.to(DEVICE)

        # sample noise and timesteps
        noise = torch.randn_like(clean)
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                  (clean.shape[0],), device=DEVICE).long()

        # add noise to clean image
        noisy_clean = noise_scheduler.add_noise(clean, noise, timesteps)

        # concatenate noisy image with degraded condition
        model_input = torch.cat([noisy_clean, degraded], dim=1)

        # predict noise
        noise_pred = unet(model_input, timesteps).sample

        loss = F.mse_loss(noise_pred, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {avg_loss:.4f}")
    torch.save(unet.state_dict(), 
               f'/home/ise/conditional_checkpoints/unet_epoch_{epoch+1}.pt')

print("Training complete!")