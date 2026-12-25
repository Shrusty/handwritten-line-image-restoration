python3 -c "
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from diffusers import UNet2DModel
from datasets import load_dataset
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import os

os.makedirs('/home/user08/mild_results', exist_ok=True)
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

for i in range(5):
    img_np = np.array(dataset[i]['image'].convert('L'))
    clean = cv2.resize(img_np, (IMAGE_W, IMAGE_H))
    degraded = degrade(clean)
    deg_t = torch.tensor(degraded.astype(np.float32)/127.5-1.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    t = torch.tensor([660]).to(DEVICE)
    with torch.no_grad():
        x0_pred = unet(torch.cat([deg_t, deg_t], dim=1), t).sample
    restored = np.clip((x0_pred.squeeze().cpu().numpy()+1.0)*127.5, 0, 255).astype(np.uint8)

    s = ssim(clean, restored, data_range=255)
    p = psnr(clean, restored, data_range=255)

    fig, axes = plt.subplots(3, 1, figsize=(16, 7))
    fig.patch.set_facecolor('white')
    fig.suptitle(f'Sample {i+1} — Mild Degradation Model', fontsize=13, fontweight='bold')
    axes[0].imshow(clean, cmap='gray', aspect='auto')
    axes[0].set_title('Original (Ground Truth)', fontsize=12, fontweight='bold', loc='left', pad=8)
    axes[0].axis('off')
    axes[1].imshow(degraded, cmap='gray', aspect='auto')
    axes[1].set_title('Degraded Input', fontsize=12, fontweight='bold', loc='left', pad=8)
    axes[1].axis('off')
    axes[2].imshow(restored, cmap='gray', aspect='auto')
    axes[2].set_title(f'Restored — SSIM={s:.3f} PSNR={p:.2f} dB', fontsize=12, fontweight='bold', loc='left', pad=8)
    axes[2].axis('off')
    plt.tight_layout(h_pad=2.0)
    plt.savefig(f'/home/user08/mild_results/sample_{i+1}.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Sample {i+1} SSIM={s:.3f} PSNR={p:.2f}')
print('Done!')
"