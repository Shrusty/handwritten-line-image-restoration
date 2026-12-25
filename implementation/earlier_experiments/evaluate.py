import torch
import torch.nn.functional as F
import cv2
import numpy as np
import os
from PIL import Image
from diffusers import UNet2DModel, DDIMScheduler, DDPMScheduler
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
import matplotlib.pyplot as plt
from datasets import load_dataset

os.makedirs('/home/ise/conditional_results', exist_ok=True)

DEVICE = "cuda"
PATCH_SIZE = 128

print("Loading IAM line dataset for evaluation...")
dataset = load_dataset("Teklia/IAM-line", split="train")

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//4, img_np.shape[0]//4),
                       interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 15, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    result = cv2.resize(blurred, (img_np.shape[1], img_np.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    return np.clip(result, 0, 255).astype(np.uint8)

print("Loading conditional U-Net...")
unet = UNet2DModel(
    sample_size=PATCH_SIZE,
    in_channels=2,
    out_channels=1,
    layers_per_block=2,
    block_out_channels=(64, 128, 128, 256),
    down_block_types=('DownBlock2D','DownBlock2D','DownBlock2D','AttnDownBlock2D'),
    up_block_types=('AttnUpBlock2D','UpBlock2D','UpBlock2D','UpBlock2D'),
).to(DEVICE)

unet.load_state_dict(torch.load('/home/ise/palette_checkpoints/unet_best.pt'))
unet.eval()

scheduler = DDIMScheduler(num_train_timesteps=1000)
scheduler.set_timesteps(20)

loss_fn = lpips.LPIPS(net='alex').to(DEVICE)

def restore_conditional(degraded_gray):
    patch_size = PATCH_SIZE
    h, w = degraded_gray.shape
    
    # use center crop for simplicity
    if h < patch_size:
        degraded_gray = cv2.resize(degraded_gray, (w, patch_size))
        h = patch_size
    if w < patch_size:
        degraded_gray = cv2.resize(degraded_gray, (patch_size, h))
        w = patch_size
    
    y = (h - patch_size) // 2
    x = (w - patch_size) // 2
    patch = degraded_gray[y:y+patch_size, x:x+patch_size].astype(np.float32)
    
    deg_t = torch.tensor(patch / 127.5 - 1.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    
    # start from degraded image — not random noise
    x_t = deg_t.clone()
    
    # use very few steps with high guidance
    scheduler2 = DDIMScheduler(num_train_timesteps=1000)
    scheduler2.set_timesteps(10)
    
    for t in scheduler2.timesteps:
        with torch.no_grad():
            model_input = torch.cat([x_t, deg_t], dim=1)
            noise_pred = unet(model_input, t).sample
        x_t = scheduler2.step(noise_pred, t, x_t).prev_sample
        # blend with degraded to stay faithful
        x_t = 0.8 * x_t + 0.2 * deg_t
    
    restored = (x_t.squeeze().cpu().numpy() + 1.0) * 127.5
    restored = np.clip(restored, 0, 255).astype(np.uint8)
    
    # resize back to full image size
    restored_full = cv2.resize(restored, (w, h))
    return restored_full

def compute_metrics(clean, restored):
    s = ssim(clean, restored, data_range=255)
    p = psnr(clean, restored, data_range=255)
    mse = np.mean((clean.astype(float) - restored.astype(float))**2)
    ct = torch.tensor(clean).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1) / 127.5 - 1.0
    rt = torch.tensor(restored).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1) / 127.5 - 1.0
    lp = loss_fn(ct.to(DEVICE), rt.to(DEVICE)).item()
    return s, p, mse, lp

ssim_before, ssim_after = [], []
psnr_before, psnr_after = [], []
mse_before, mse_after = [], []
lpips_before, lpips_after = [], []
samples = {'clean': [], 'degraded': [], 'restored': []}

print("Evaluating on 20 IAM line images...")
for i in range(20):
    img_np = np.array(dataset[i]['image'].convert('L'))
    clean = cv2.resize(img_np, (512, 64))
    degraded = degrade(clean)

    s_b, p_b, m_b, l_b = compute_metrics(clean, degraded)
    ssim_before.append(s_b)
    psnr_before.append(p_b)
    mse_before.append(m_b)
    lpips_before.append(l_b)

    restored = restore_conditional(degraded)
    restored_resized = cv2.resize(restored, (512, 64))

    s_a, p_a, m_a, l_a = compute_metrics(clean, restored_resized)
    ssim_after.append(s_a)
    psnr_after.append(p_a)
    mse_after.append(m_a)
    lpips_after.append(l_a)

    if i < 5:
        samples['clean'].append(clean)
        samples['degraded'].append(degraded)
        samples['restored'].append(restored_resized)
        cv2.imwrite(f'/home/ise/conditional_results/clean_{i}.png', clean)
        cv2.imwrite(f'/home/ise/conditional_results/degraded_{i}.png', degraded)
        cv2.imwrite(f'/home/ise/conditional_results/restored_{i}.png', restored_resized)

    print(f"Image {i+1}/20 | SSIM: {s_b:.3f}→{s_a:.3f} | PSNR: {p_b:.2f}→{p_a:.2f} | LPIPS: {l_b:.3f}→{l_a:.3f}")

print("\n========== CONDITIONAL DDPM RESULTS ==========")
print(f"SSIM:  {np.mean(ssim_before):.4f} → {np.mean(ssim_after):.4f}")
print(f"PSNR:  {np.mean(psnr_before):.2f} → {np.mean(psnr_after):.2f} dB")
print(f"MSE:   {np.mean(mse_before):.2f} → {np.mean(mse_after):.2f}")
print(f"LPIPS: {np.mean(lpips_before):.4f} → {np.mean(lpips_after):.4f}")

# Save comparison figure
fig, axes = plt.subplots(3, 5, figsize=(22, 8))
fig.patch.set_facecolor('white')
row_labels = ['Ground Truth', 'Degraded', 'Conditional DDPM']
for col in range(5):
    axes[0,col].set_title(f'Sample {col+1}', fontsize=11, fontweight='bold')
for row, key in enumerate(['clean','degraded','restored']):
    for col in range(5):
        axes[row,col].imshow(samples[key][col], cmap='gray', aspect='auto')
        axes[row,col].axis('off')
    axes[row,0].set_ylabel(row_labels[row], fontsize=10, fontweight='bold', rotation=90, labelpad=12)
plt.suptitle('Conditional DDPM Restoration — IAM Dataset', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/ise/conditional_results/conditional_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
print("Saved comparison figure")