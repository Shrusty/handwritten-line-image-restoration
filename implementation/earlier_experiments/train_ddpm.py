import torch
import cv2
import numpy as np
import os
from datasets import load_dataset
from diffusers import DDPMPipeline, DDIMScheduler
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch.optim import AdamW
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

os.makedirs('/home/ise/checkpoints', exist_ok=True)
os.makedirs('/home/ise/results', exist_ok=True)

print("Loading IAM dataset...")
dataset = load_dataset("Teklia/IAM-line", split="train")
print(f"Loaded {len(dataset)} samples")

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//4, img_np.shape[0]//4),
                       interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 15, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    return blurred.astype(np.uint8)

class IAMDataset(Dataset):
    def __init__(self, hf_dataset, size=256, n=6482):
        self.data = hf_dataset
        self.size = size
        self.n = min(n, len(hf_dataset))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        img = np.array(self.data[idx]['image'])
        img = cv2.resize(img, (self.size, self.size))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        tensor = torch.tensor(img_rgb).float().permute(2,0,1) / 127.5 - 1.0
        return tensor

print("Loading pretrained DDPM...")
pipe = DDPMPipeline.from_pretrained("google/ddpm-ema-celebahq-256")
pipe = pipe.to("cuda")
unet = pipe.unet
noise_scheduler = pipe.scheduler
print("Model loaded")

train_dataset = IAMDataset(dataset, size=256, n=6482)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
print(f"Training batches: {len(train_loader)}")

optimizer = AdamW(unet.parameters(), lr=1e-6)
unet.train()

num_epochs = 30
print(f"Starting training for {num_epochs} epochs...")

for epoch in range(num_epochs):
    epoch_loss = 0
    for batch in train_loader:
        batch = batch.to("cuda")
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                  (batch.shape[0],), device="cuda").long()
        noise = torch.randn_like(batch)
        noisy_images = noise_scheduler.add_noise(batch, noise, timesteps)
        noise_pred = unet(noisy_images, timesteps).sample
        loss = F.mse_loss(noise_pred, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.4f}")
    torch.save(unet.state_dict(), f'/home/ise/checkpoints/unet_epoch_{epoch+1}.pt')

print("Training complete — all checkpoints saved to /home/ise/checkpoints/")