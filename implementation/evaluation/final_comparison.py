cat > /home/user08/final_comparison.py << 'PYEOF'
import types, sys
import torchvision.transforms.functional as F
mod = types.ModuleType('torchvision.transforms.functional_tensor')
mod.rgb_to_grayscale = F.rgb_to_grayscale
sys.modules['torchvision.transforms.functional_tensor'] = mod

import torch, cv2, numpy as np, urllib.request, os
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from diffusers import UNet2DModel, DDPMPipeline, DDIMScheduler
from datasets import load_dataset
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips, easyocr

DEVICE = 'cuda'
IMAGE_H = 64
IMAGE_W = 512

def degrade(img_np):
    small = cv2.resize(img_np, (img_np.shape[1]//2, img_np.shape[0]//2),
                       interpolation=cv2.INTER_LINEAR)
    noise = np.random.normal(0, 10, small.shape).astype(np.float32)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255)
    blurred = cv2.GaussianBlur(noisy, (3,3), 0)
    result = cv2.resize(blurred, (img_np.shape[1], img_np.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    return np.clip(result, 0, 255).astype(np.uint8)

def cer(gt, pred):
    gt = gt.strip().lower(); pred = pred.strip().lower()
    if len(gt) == 0: return 0
    m, n = len(gt), len(pred)
    dp = list(range(n+1))
    for i in range(1, m+1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n+1):
            if gt[i-1] == pred[j-1]: dp[j] = prev[j-1]
            else: dp[j] = 1 + min(prev[j], dp[j-1], prev[j-1])
    return dp[n] / len(gt)

def ocr_text(reader, img):
    img_up = cv2.resize(img, (IMAGE_W*2, IMAGE_H*2))
    results = reader.readtext(img_up, detail=0, paragraph=True)
    return ' '.join(results)

def compute_metrics(clean, restored, reader, gt_text, loss_fn):
    s = ssim(clean, restored, data_range=255)
    p = psnr(clean, restored, data_range=255)
    m = np.mean((clean.astype(float)-restored.astype(float))**2)
    ct = torch.tensor(clean).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    rt = torch.tensor(restored).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    l = loss_fn(ct.to(DEVICE), rt.to(DEVICE)).item()
    c = cer(gt_text, ocr_text(reader, restored)) if gt_text else 0
    return s, p, m, l, c

print("Loading all models...")
reader = easyocr.Reader(['en'], gpu=True)
loss_fn = lpips.LPIPS(net='alex').to(DEVICE)

# Real-ESRGAN
urllib.request.urlretrieve(
    'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
    'RealESRGAN_x4plus.pth')
esrgan_model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                       num_block=23, num_grow_ch=32, scale=4)
upsampler = RealESRGANer(scale=4, model_path='RealESRGAN_x4plus.pth',
                         model=esrgan_model, tile=128, tile_pad=10,
                         pre_pad=0, half=False)

# Generic DDPM
pipe = DDPMPipeline.from_pretrained('google/ddpm-ema-celebahq-256')
unet_generic = pipe.unet.to(DEVICE)
unet_generic.eval()
scheduler_generic = DDIMScheduler.from_pretrained('google/ddpm-ema-celebahq-256')
scheduler_generic.set_timesteps(20)

# Fine-tuned DDPM
pipe2 = DDPMPipeline.from_pretrained('google/ddpm-ema-celebahq-256')
unet_ft = pipe2.unet.to(DEVICE)
unet_ft.load_state_dict(torch.load('/home/user08/unet_epoch_30.pt', map_location=DEVICE))
unet_ft.eval()
scheduler_ft = DDIMScheduler.from_pretrained('google/ddpm-ema-celebahq-256')
scheduler_ft.set_timesteps(20)

# Full Line DDPM (mild)
unet_mild = UNet2DModel(
    sample_size=(IMAGE_H, IMAGE_W), in_channels=2, out_channels=1,
    layers_per_block=2, block_out_channels=(128, 256, 512, 512),
    down_block_types=('DownBlock2D','DownBlock2D','AttnDownBlock2D','AttnDownBlock2D'),
    up_block_types=('AttnUpBlock2D','AttnUpBlock2D','UpBlock2D','UpBlock2D'),
).to(DEVICE)
unet_mild.load_state_dict(torch.load('/home/user08/mild_checkpoints/unet_best.pt'))
unet_mild.eval()

def restore_esrgan(deg):
    rgb = cv2.cvtColor(deg, cv2.COLOR_GRAY2RGB)
    out, _ = upsampler.enhance(rgb, outscale=2)
    gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (IMAGE_W, IMAGE_H))

def restore_generic(deg):
    img = cv2.resize(deg, (256, 256))
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    t = torch.tensor(rgb).float().permute(2,0,1)/127.5-1.0
    t = t.unsqueeze(0).to(DEVICE)
    x = t
    for ts in scheduler_generic.timesteps:
        with torch.no_grad():
            noise_pred = unet_generic(x, ts).sample
        x = scheduler_generic.step(noise_pred, ts, x).prev_sample
        x = 0.7*x + 0.3*t
    out = (x.squeeze().permute(1,2,0).cpu().numpy()+1.0)*127.5
    out = np.clip(out, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (IMAGE_W, IMAGE_H))

def restore_finetuned(deg):
    img = cv2.resize(deg, (256, 256))
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    t = torch.tensor(rgb).float().permute(2,0,1)/127.5-1.0
    t = t.unsqueeze(0).to(DEVICE)
    x = t + 0.3*torch.randn_like(t)
    for ts in scheduler_ft.timesteps:
        with torch.no_grad():
            noise_pred = unet_ft(x, ts).sample
        x = scheduler_ft.step(noise_pred, ts, x).prev_sample
        x = 0.7*x + 0.3*t
    out = (x.squeeze().permute(1,2,0).cpu().numpy()+1.0)*127.5
    out = np.clip(out, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (IMAGE_W, IMAGE_H))

def restore_mild(deg):
    deg_t = torch.tensor(deg.astype(np.float32)/127.5-1.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    t = torch.tensor([660]).to(DEVICE)
    with torch.no_grad():
        x0_pred = unet_mild(torch.cat([deg_t, deg_t], dim=1), t).sample
    return np.clip((x0_pred.squeeze().cpu().numpy()+1.0)*127.5, 0, 255).astype(np.uint8)

methods = {
    'Degraded':          lambda x: x,
    'Real-ESRGAN':       restore_esrgan,
    'Generic DDPM':      restore_generic,
    'Fine-tuned DDPM':   restore_finetuned,
    'Full Line DDPM':    restore_mild,
}

results = {k: {'ssim':[],'psnr':[],'mse':[],'lpips':[],'cer':[]} for k in methods}

dataset = load_dataset('Teklia/IAM-line', split='test')
print("Evaluating all methods on 20 test images...")

for i in range(20):
    img_np = np.array(dataset[i]['image'].convert('L'))
    clean = cv2.resize(img_np, (IMAGE_W, IMAGE_H))
    degraded = degrade(clean)
    gt_text = dataset[i].get('text', '')

    for name, fn in methods.items():
        restored = fn(degraded)
        if restored.shape != clean.shape:
            restored = cv2.resize(restored, (IMAGE_W, IMAGE_H))
        s,p,m,l,c = compute_metrics(clean, restored, reader, gt_text, loss_fn)
        results[name]['ssim'].append(s)
        results[name]['psnr'].append(p)
        results[name]['mse'].append(m)
        results[name]['lpips'].append(l)
        results[name]['cer'].append(c)

    print(f'Image {i+1}/20 done')

print(f'\n{"Method":<20} {"SSIM":>7} {"PSNR":>7} {"MSE":>9} {"LPIPS":>7} {"CER":>7}')
print('='*65)
for name in methods:
    s = np.mean(results[name]['ssim'])
    p = np.mean(results[name]['psnr'])
    m = np.mean(results[name]['mse'])
    l = np.mean(results[name]['lpips'])
    c = np.mean(results[name]['cer'])
    print(f'{name:<20} {s:>7.4f} {p:>7.2f} {m:>9.2f} {l:>7.4f} {c:>7.4f}')
PYEOF