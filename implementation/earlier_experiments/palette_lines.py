import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from diffusers import UNet2DModel, DDPMScheduler
import numpy as np
import cv2
import os
from datasets import load_dataset

os.makedirs('/home/ise/palette_lines_checkpoints', exist_ok=True)

PATCH_SIZE = 128
BATCH_SIZE = 16
NUM_EPOCHS = 200
LR = 2e-4
DEVICE = "cuda"

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//4, img_np.shape[0]//4),
                       interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 15, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    result = cv2.resize(blurred, (img_np.shape[1], img_np.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    return np.clip(result, 0, 255).astype(np.uint8)

class IAMLinesDataset(Dataset):
    def __init__(self, hf_dataset, patch_size=128, patches_per_image=10):
        self.patches = []
        self.patch_size = patch_size
        print("Extracting patches from IAM lines...")

        for i in range(len(hf_dataset)):
            img = np.array(hf_dataset[i]['image'].convert('L'))
            h, w = img.shape

            # skip if too small
            if h < patch_size or w < patch_size:
                continue

            count = 0
            for _ in range(patches_per_image * 3):
                if count >= patches_per_image:
                    break
                y = np.random.randint(0, h - patch_size + 1)
                x = np.random.randint(0, w - patch_size + 1)
                patch = img[y:y+patch_size, x:x+patch_size]
                if patch.std() > 8:
                    self.patches.append(patch)
                    count += 1

        print(f"Total patches: {len(self.patches)}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        clean = self.patches[idx].astype(np.float32)
        degraded = degrade(clean.astype(np.uint8)).astype(np.float32)
        clean_t = torch.tensor(clean / 127.5 - 1.0).unsqueeze(0)
        degraded_t = torch.tensor(degraded / 127.5 - 1.0).unsqueeze(0)
        return clean_t, degraded_t

print("Loading IAM line dataset...")
dataset = load_dataset("Teklia/IAM-line", split="train")
print(f"Loaded {len(dataset)} line images")

print("Building U-Net...")
unet = UNet2DModel(
    sample_size=PATCH_SIZE,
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

print(f"Parameters: {sum(p.numel() for p in unet.parameters())/1e6:.1f}M")

noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
optimizer = AdamW(unet.parameters(), lr=LR)

train_dataset = IAMLinesDataset(dataset, patch_size=PATCH_SIZE, patches_per_image=10)
dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                        shuffle=True, num_workers=0)
print(f"Batches per epoch: {len(dataloader)}")

print(f"Starting training for {NUM_EPOCHS} epochs...")
unet.train()
best_loss = float('inf')

for epoch in range(NUM_EPOCHS):
    epoch_loss = 0
    for clean, degraded in dataloader:
        clean = clean.to(DEVICE)
        degraded = degraded.to(DEVICE)

        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps,
            (clean.shape[0],), device=DEVICE).long()

        noise = torch.randn_like(clean)
        noisy_clean = noise_scheduler.add_noise(clean, noise, timesteps)

        model_input = torch.cat([noisy_clean, degraded], dim=1)
        x0_pred = unet(model_input, timesteps).sample
        loss = F.mse_loss(x0_pred, clean)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {avg_loss:.4f}")

    if (epoch+1) % 10 == 0:
        torch.save(unet.state_dict(),
                   f'/home/ise/palette_lines_checkpoints/unet_epoch_{epoch+1}.pt')

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(unet.state_dict(),
                   '/home/ise/palette_lines_checkpoints/unet_best.pt')

print(f"Training complete! Best loss: {best_loss:.4f}")