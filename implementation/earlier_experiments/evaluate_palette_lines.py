
import torch
import cv2
import numpy as np
from diffusers import UNet2DModel
from datasets import load_dataset
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips

DEVICE = 'cuda'
PATCH_SIZE = 128

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//4, img_np.shape[0]//4), interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 15, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    result = cv2.resize(blurred, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(result, 0, 255).astype(np.uint8)

unet = UNet2DModel(
    sample_size=PATCH_SIZE, in_channels=2, out_channels=1,
    layers_per_block=2, block_out_channels=(64, 128, 128, 256),
    down_block_types=('DownBlock2D','DownBlock2D','DownBlock2D','AttnDownBlock2D'),
    up_block_types=('AttnUpBlock2D','UpBlock2D','UpBlock2D','UpBlock2D'),
).to(DEVICE)
unet.load_state_dict(torch.load('/home/ise/palette_lines_checkpoints/unet_best.pt'))
unet.eval()

loss_fn = lpips.LPIPS(net='alex').to(DEVICE)
dataset = load_dataset('Teklia/IAM-line', split='train')

ssim_b, ssim_a = [], []
psnr_b, psnr_a = [], []
mse_b, mse_a = [], []
lpips_b, lpips_a = [], []

for i in range(20):
    img = np.array(dataset[i]['image'].convert('L'))
    clean = cv2.resize(img, (512, 64))
    degraded = degrade(clean)

    deg_128 = cv2.resize(degraded, (PATCH_SIZE, PATCH_SIZE))
    deg_t = torch.tensor(deg_128.astype(np.float32)/127.5-1.0).unsqueeze(0).unsqueeze(0).to(DEVICE)

    x = deg_t.clone()
    for step in range(5):
        t = torch.tensor([1]).to(DEVICE)
        with torch.no_grad():
            model_input = torch.cat([x, deg_t], dim=1)
            x0_pred = unet(model_input, t).sample
        x = 0.1 * x0_pred + 0.9 * deg_t

    restored_128 = np.clip((x.squeeze().cpu().numpy()+1.0)*127.5, 0, 255).astype(np.uint8)
    restored = cv2.resize(restored_128, (512, 64))

    # all metrics
    sb = ssim(clean, degraded, data_range=255)
    pb = psnr(clean, degraded, data_range=255)
    mb = np.mean((clean.astype(float)-degraded.astype(float))**2)
    ct = torch.tensor(clean).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    dt = torch.tensor(degraded).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    lb = loss_fn(ct.to(DEVICE), dt.to(DEVICE)).item()

    sa = ssim(clean, restored, data_range=255)
    pa = psnr(clean, restored, data_range=255)
    ma = np.mean((clean.astype(float)-restored.astype(float))**2)
    rt = torch.tensor(restored).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    la = loss_fn(ct.to(DEVICE), rt.to(DEVICE)).item()

    ssim_b.append(sb); ssim_a.append(sa)
    psnr_b.append(pb); psnr_a.append(pa)
    mse_b.append(mb); mse_a.append(ma)
    lpips_b.append(lb); lpips_a.append(la)

    print(f'Image {i+1}/20 | SSIM: {sb:.3f}→{sa:.3f} | PSNR: {pb:.2f}→{pa:.2f} | MSE: {mb:.1f}→{ma:.1f} | LPIPS: {lb:.3f}→{la:.3f}')

print(f'SSIM:  {np.mean(ssim_b):.4f} → {np.mean(ssim_a):.4f}')
print(f'PSNR:  {np.mean(psnr_b):.2f} → {np.mean(psnr_a):.2f} dB')
print(f'MSE:   {np.mean(mse_b):.2f} → {np.mean(mse_a):.2f}')
print(f'LPIPS: {np.mean(lpips_b):.4f} → {np.mean(lpips_a):.4f}')
