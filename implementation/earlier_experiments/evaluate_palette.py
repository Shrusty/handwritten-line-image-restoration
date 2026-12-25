import torch
import cv2
import numpy as np
import os
from PIL import Image
from diffusers import UNet2DModel, DDIMScheduler
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
import matplotlib.pyplot as plt
from datasets import load_dataset

os.makedirs('/home/ise/palette_results', exist_ok=True)

DEVICE = "cuda"
PATCH_SIZE = 128

print("Loading IAM line dataset...")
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

print("Loading Palette U-Net...")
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

unet.load_state_dict(torch.load('/home/ise/palette_checkpoints/unet_best.pt'))
unet.eval()
print("Model loaded")

scheduler = DDIMScheduler(num_train_timesteps=1000)
scheduler.set_timesteps(20)

loss_fn = lpips.LPIPS(net='alex').to(DEVICE)

def restore_palette(degraded_gray):
    h, w = degraded_gray.shape
    stride = PATCH_SIZE // 2
    output = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    ys = list(range(0, max(1, h - PATCH_SIZE + 1), stride))
    xs = list(range(0, max(1, w - PATCH_SIZE + 1), stride))
    if not ys: ys = [0]
    if not xs: xs = [0]

    for y in ys:
        for x in xs:
            y2 = min(y + PATCH_SIZE, h)
            x2 = min(x + PATCH_SIZE, w)
            y1 = max(0, y2 - PATCH_SIZE)
            x1 = max(0, x2 - PATCH_SIZE)
            patch = degraded_gray[y1:y2, x1:x2]
            if patch.shape[0] < PATCH_SIZE or patch.shape[1] < PATCH_SIZE:
                patch = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE))

            deg_t = torch.tensor(
                patch.astype(np.float32) / 127.5 - 1.0
            ).unsqueeze(0).unsqueeze(0).to(DEVICE)

            # direct prediction at t=1 (low noise level)
            t = torch.tensor([1]).to(DEVICE)
            with torch.no_grad():
                # noisy input = degraded + very small noise
                x_noisy = deg_t + 0.01 * torch.randn_like(deg_t)
                model_input = torch.cat([x_noisy, deg_t], dim=1)
                x0_pred = unet(model_input, t).sample

            restored_patch = (x0_pred.squeeze().cpu().numpy() + 1.0) * 127.5
            restored_patch = np.clip(restored_patch, 0, 255)

            ph, pw = y2-y1, x2-x1
            output[y1:y2, x1:x2] += restored_patch[:ph, :pw]
            count[y1:y2, x1:x2] += 1

    count = np.maximum(count, 1)
    return (output / count).astype(np.uint8)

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

    restored = restore_palette(degraded)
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
        cv2.imwrite(f'/home/ise/palette_results/clean_{i}.png', clean)
        cv2.imwrite(f'/home/ise/palette_results/degraded_{i}.png', degraded)
        cv2.imwrite(f'/home/ise/palette_results/restored_{i}.png', restored_resized)

    print(f"Image {i+1}/20 | SSIM: {s_b:.3f}→{s_a:.3f} | PSNR: {p_b:.2f}→{p_a:.2f} | LPIPS: {l_b:.3f}→{l_a:.3f}")

print("\n========== PALETTE DDPM RESULTS ==========")
print(f"SSIM:  {np.mean(ssim_before):.4f} → {np.mean(ssim_after):.4f}")
print(f"PSNR:  {np.mean(psnr_before):.2f} → {np.mean(psnr_after):.2f} dB")
print(f"MSE:   {np.mean(mse_before):.2f} → {np.mean(mse_after):.2f}")
print(f"LPIPS: {np.mean(lpips_before):.4f} → {np.mean(lpips_after):.4f}")

# Save comparison figure
fig, axes = plt.subplots(3, 5, figsize=(22, 8))
fig.patch.set_facecolor('white')
row_labels = ['Ground Truth', 'Degraded', 'Palette DDPM']
for col in range(5):
    axes[0,col].set_title(f'Sample {col+1}', fontsize=11, fontweight='bold')
for row, key in enumerate(['clean','degraded','restored']):
    for col in range(5):
        axes[row,col].imshow(samples[key][col], cmap='gray', aspect='auto')
        axes[row,col].axis('off')
    axes[row,0].set_ylabel(row_labels[row], fontsize=10,
                            fontweight='bold', rotation=90, labelpad=12)
plt.suptitle('Palette DDPM Restoration — IAM Dataset',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/ise/palette_results/palette_comparison.png',
            dpi=150, bbox_inches='tight', facecolor='white')
print("Saved comparison figure to /home/ise/palette_results/")