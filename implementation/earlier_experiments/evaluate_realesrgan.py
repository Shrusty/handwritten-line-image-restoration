python3 -c "
import types, sys
import torchvision.transforms.functional as F
mod = types.ModuleType('torchvision.transforms.functional_tensor')
mod.rgb_to_grayscale = F.rgb_to_grayscale
sys.modules['torchvision.transforms.functional_tensor'] = mod

import torch
import cv2
import numpy as np
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from datasets import load_dataset
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
import urllib.request

DEVICE = 'cuda'
IMAGE_H = 64
IMAGE_W = 512

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//4, img_np.shape[0]//4), interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 15, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    result = cv2.resize(blurred, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(result, 0, 255).astype(np.uint8)

urllib.request.urlretrieve(
    'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
    'RealESRGAN_x4plus.pth')

model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
upsampler = RealESRGANer(scale=4, model_path='RealESRGAN_x4plus.pth',
                         model=model, tile=128, tile_pad=10, pre_pad=0, half=False)

loss_fn = lpips.LPIPS(net='alex').to(DEVICE)
dataset = load_dataset('Teklia/IAM-line', split='test')

ssim_b, ssim_a = [], []
psnr_b, psnr_a = [], []
mse_b, mse_a = [], []
lpips_b, lpips_a = [], []

for i in range(20):
    img_np = np.array(dataset[i]['image'].convert('L'))
    clean = cv2.resize(img_np, (IMAGE_W, IMAGE_H))
    degraded = degrade(clean)

    sb = ssim(clean, degraded, data_range=255)
    pb = psnr(clean, degraded, data_range=255)
    mb = np.mean((clean.astype(float)-degraded.astype(float))**2)
    ct = torch.tensor(clean).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    dt = torch.tensor(degraded).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    lb = loss_fn(ct.to(DEVICE), dt.to(DEVICE)).item()
    ssim_b.append(sb); psnr_b.append(pb); mse_b.append(mb); lpips_b.append(lb)

    rgb = cv2.cvtColor(degraded, cv2.COLOR_GRAY2RGB)
    restored_rgb, _ = upsampler.enhance(rgb, outscale=2)
    restored = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2GRAY)
    restored = cv2.resize(restored, (IMAGE_W, IMAGE_H))

    sa = ssim(clean, restored, data_range=255)
    pa = psnr(clean, restored, data_range=255)
    ma = np.mean((clean.astype(float)-restored.astype(float))**2)
    rt = torch.tensor(restored).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    la = loss_fn(ct.to(DEVICE), rt.to(DEVICE)).item()
    ssim_a.append(sa); psnr_a.append(pa); mse_a.append(ma); lpips_a.append(la)

    print(f'Image {i+1}/20 | SSIM: {sb:.3f}→{sa:.3f} | PSNR: {pb:.2f}→{pa:.2f}')

print(f'SSIM:  {np.mean(ssim_b):.4f} → {np.mean(ssim_a):.4f}')
print(f'PSNR:  {np.mean(psnr_b):.2f} → {np.mean(psnr_a):.2f} dB')
print(f'MSE:   {np.mean(mse_b):.2f} → {np.mean(mse_a):.2f}')
print(f'LPIPS: {np.mean(lpips_b):.4f} → {np.mean(lpips_a):.4f}')
"