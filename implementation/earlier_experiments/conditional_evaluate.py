import torch
import cv2
import numpy as np
import os
from datasets import load_dataset
from diffusers import DDPMPipeline, DDIMScheduler
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
import matplotlib.pyplot as plt

os.makedirs('/home/ise/eval_results', exist_ok=True)

print("Loading IAM dataset...")
dataset = load_dataset("Teklia/IAM-line", split="train")

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//4, img_np.shape[0]//4),
                       interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 15, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    return blurred.astype(np.uint8)

print("Loading pretrained DDPM...")
pipe = DDPMPipeline.from_pretrained("google/ddpm-ema-celebahq-256")
pipe = pipe.to("cuda")
unet = pipe.unet

print("Loading fine-tuned weights (epoch 30)...")
unet.load_state_dict(torch.load('/home/ise/checkpoints/unet_epoch_30.pt'))
unet.eval()

scheduler = DDIMScheduler.from_pretrained("google/ddpm-ema-celebahq-256")
scheduler.set_timesteps(20)

loss_fn = lpips.LPIPS(net='alex').to('cuda')

def restore_finetuned(degraded_gray, guidance=0.7):
    img = cv2.resize(degraded_gray, (256, 256))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    deg_t = torch.tensor(img_rgb).float().permute(2,0,1) / 127.5 - 1.0
    deg_t = deg_t.unsqueeze(0).to("cuda")
    x = deg_t + 0.3 * torch.randn_like(deg_t)
    for t in scheduler.timesteps:
        with torch.no_grad():
            noise_pred = unet(x, t).sample
        x = scheduler.step(noise_pred, t, x).prev_sample
        x = guidance * x + (1 - guidance) * deg_t
    out = (x.squeeze().permute(1,2,0).cpu().numpy() + 1.0) * 127.5
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)

def compute_metrics(clean, restored):
    s = ssim(clean, restored, data_range=255)
    p = psnr(clean, restored, data_range=255)
    mse = np.mean((clean.astype(float) - restored.astype(float))**2)
    ct = torch.tensor(clean).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1) / 127.5 - 1.0
    rt = torch.tensor(restored).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1) / 127.5 - 1.0
    lp = loss_fn(ct.cuda(), rt.cuda()).item()
    return s, p, mse, lp

ssim_before, ssim_after = [], []
psnr_before, psnr_after = [], []
mse_before, mse_after = [], []
lpips_before, lpips_after = [], []

samples = {'clean': [], 'degraded': [], 'restored': []}

print("Running evaluation on 20 test images...")
for i in range(20):
    img_np = np.array(dataset[i]['image'])
    clean = cv2.resize(img_np, (512, 64))
    degraded = degrade(clean)
    degraded_resized = cv2.resize(degraded, (512, 64))

    s_b, p_b, m_b, l_b = compute_metrics(clean, degraded_resized)
    ssim_before.append(s_b)
    psnr_before.append(p_b)
    mse_before.append(m_b)
    lpips_before.append(l_b)

    restored = restore_finetuned(degraded)
    restored_resized = cv2.resize(restored, (512, 64))

    s_a, p_a, m_a, l_a = compute_metrics(clean, restored_resized)
    ssim_after.append(s_a)
    psnr_after.append(p_a)
    mse_after.append(m_a)
    lpips_after.append(l_a)

    if i < 5:
        samples['clean'].append(clean)
        samples['degraded'].append(degraded_resized)
        samples['restored'].append(restored_resized)
        cv2.imwrite(f'/home/ise/eval_results/clean_{i}.png', clean)
        cv2.imwrite(f'/home/ise/eval_results/degraded_{i}.png', degraded_resized)
        cv2.imwrite(f'/home/ise/eval_results/restored_{i}.png', restored_resized)

    print(f"Image {i+1}/20 | SSIM: {s_b:.3f}→{s_a:.3f} | PSNR: {p_b:.2f}→{p_a:.2f} | LPIPS: {l_b:.3f}→{l_a:.3f}")

print("\n========== FINE-TUNED DDPM RESULTS ==========")
print(f"SSIM:  {np.mean(ssim_before):.4f} → {np.mean(ssim_after):.4f}")
print(f"PSNR:  {np.mean(psnr_before):.2f} → {np.mean(psnr_after):.2f} dB")
print(f"MSE:   {np.mean(mse_before):.2f} → {np.mean(mse_after):.2f}")
print(f"LPIPS: {np.mean(lpips_before):.4f} → {np.mean(lpips_after):.4f}")

fig, axes = plt.subplots(3, 5, figsize=(22, 8))
fig.patch.set_facecolor('white')
row_labels = ['Ground Truth', 'Degraded', 'Fine-tuned DDPM']

for col in range(5):
    axes[0,col].set_title(f'Sample {col+1}', fontsize=11, fontweight='bold')

for row, key in enumerate(['clean','degraded','restored']):
    for col in range(5):
        axes[row,col].imshow(samples[key][col], cmap='gray', aspect='auto')
        axes[row,col].axis('off')
    axes[row,0].set_ylabel(row_labels[row], fontsize=10, fontweight='bold', rotation=90, labelpad=12)

plt.suptitle('Fine-tuned DDPM Restoration — IAM Dataset', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/ise/eval_results/finetuned_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
print("Saved comparison figure to /home/ise/eval_results/finetuned_comparison.png")