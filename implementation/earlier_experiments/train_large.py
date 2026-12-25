cat > /home/user08/train_large.py << 'PYEOF'
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from diffusers import UNet2DModel, DDPMScheduler
import numpy as np
import cv2
import os
from datasets import load_dataset

os.makedirs('/home/user08/large_checkpoints', exist_ok=True)

IMAGE_H = 64
IMAGE_W = 512
BATCH_SIZE = 8  # smaller batch due to larger model
NUM_EPOCHS = 300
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

class IAMFullLineDataset(Dataset):
    def __init__(self, hf_dataset):
        self.data = hf_dataset
        print(f"Dataset size: {len(self.data)} line images")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = np.array(self.data[idx]['image'].convert('L'))
        clean = cv2.resize(img, (IMAGE_W, IMAGE_H))
        degraded = degrade(clean)
        clean_t = torch.tensor(clean.astype(np.float32)/127.5-1.0).unsqueeze(0)
        degraded_t = torch.tensor(degraded.astype(np.float32)/127.5-1.0).unsqueeze(0)
        return clean_t, degraded_t

print("Loading IAM dataset...")
dataset = load_dataset("Teklia/IAM-line", split="train")

print("Building larger U-Net...")
unet = UNet2DModel(
    sample_size=(IMAGE_H, IMAGE_W),
    in_channels=2,
    out_channels=1,
    layers_per_block=2,
    block_out_channels=(128, 256, 512, 512),  # doubled from original
    down_block_types=(
        "DownBlock2D",
        "DownBlock2D",
        "AttnDownBlock2D",
        "AttnDownBlock2D",
    ),
    up_block_types=(
        "AttnUpBlock2D",
        "AttnUpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
    ),
).to(DEVICE)

total_params = sum(p.numel() for p in unet.parameters())
print(f"Parameters: {total_params/1e6:.1f}M")

# check VRAM
print(f"VRAM available: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
optimizer = AdamW(unet.parameters(), lr=LR, weight_decay=1e-4)

train_dataset = IAMFullLineDataset(dataset)
dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                        shuffle=True, num_workers=4)
print(f"Batches per epoch: {len(dataloader)}")

print(f"Starting large model training for {NUM_EPOCHS} epochs...")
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
                   f'/home/user08/large_checkpoints/unet_epoch_{epoch+1}.pt')
        print(f"Checkpoint saved epoch {epoch+1}")

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(unet.state_dict(),
                   '/home/user08/large_checkpoints/unet_best.pt')

print(f"Training complete! Best loss: {best_loss:.4f}")
PYEOF