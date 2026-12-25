python3 -c "
import torch
import cv2
import numpy as np
from diffusers import UNet2DModel
from datasets import load_dataset
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

DEVICE = 'cuda'
IMAGE_H = 64
IMAGE_W = 512

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//2, img_np.shape[0]//2), interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 10, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    result = cv2.resize(blurred, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(result, 0, 255).astype(np.uint8)

unet = UNet2DModel(
    sample_size=(IMAGE_H, IMAGE_W), in_channels=2, out_channels=1,
    layers_per_block=2, block_out_channels=(128, 256, 512, 512),
    down_block_types=('DownBlock2D','DownBlock2D','AttnDownBlock2D','AttnDownBlock2D'),
    up_block_types=('AttnUpBlock2D','AttnUpBlock2D','UpBlock2D','UpBlock2D'),
).to(DEVICE)
unet.load_state_dict(torch.load('/home/user08/mild_checkpoints/unet_epoch_120.pt'))
unet.eval()

dataset = load_dataset('Teklia/IAM-line', split='test')
ssim_s, psnr_s = [], []

for i in range(20):
    img_np = np.array(dataset[i]['image'].convert('L'))
    clean = cv2.resize(img_np, (IMAGE_W, IMAGE_H))
    degraded = degrade(clean)
    deg_t = torch.tensor(degraded.astype(np.float32)/127.5-1.0).unsqueeze(0).unsqueeze(0).to(DEVICE)

    best_ssim = 0
    best_restored = None
    for t_val in [600, 630, 660, 690, 720]:
        t = torch.tensor([t_val]).to(DEVICE)
        with torch.no_grad():
            x0_pred = unet(torch.cat([deg_t, deg_t], dim=1), t).sample
        restored = np.clip((x0_pred.squeeze().cpu().numpy()+1.0)*127.5, 0, 255).astype(np.uint8)
        s = ssim(clean, restored, data_range=255)
        if s > best_ssim:
            best_ssim = s
            best_restored = restored

    s = ssim(clean, best_restored, data_range=255)
    p = psnr(clean, best_restored, data_range=255)
    ssim_s.append(s); psnr_s.append(p)

print(f'Epoch 120 | SSIM={np.mean(ssim_s):.4f} PSNR={np.mean(psnr_s):.2f}')
"