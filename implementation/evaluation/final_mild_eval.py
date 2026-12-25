cat > /home/user08/final_mild_eval.py << 'PYEOF'
import torch
import cv2
import numpy as np
from diffusers import UNet2DModel
from datasets import load_dataset
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
import easyocr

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

def cer(gt, pred):
    gt = gt.strip().lower()
    pred = pred.strip().lower()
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

print('Loading models...')
reader = easyocr.Reader(['en'], gpu=True)
loss_fn = lpips.LPIPS(net='alex').to(DEVICE)

unet = UNet2DModel(
    sample_size=(IMAGE_H, IMAGE_W), in_channels=2, out_channels=1,
    layers_per_block=2, block_out_channels=(128, 256, 512, 512),
    down_block_types=('DownBlock2D','DownBlock2D','AttnDownBlock2D','AttnDownBlock2D'),
    up_block_types=('AttnUpBlock2D','AttnUpBlock2D','UpBlock2D','UpBlock2D'),
).to(DEVICE)
unet.load_state_dict(torch.load('/home/user08/mild_checkpoints/unet_best.pt'))
unet.eval()

dataset = load_dataset('Teklia/IAM-line', split='test')

ssim_b, ssim_a = [], []
psnr_b, psnr_a = [], []
mse_b, mse_a = [], []
lpips_b, lpips_a = [], []
cer_b, cer_a = [], []

print('Evaluating on 20 test images...')
for i in range(20):
    img_np = np.array(dataset[i]['image'].convert('L'))
    clean = cv2.resize(img_np, (IMAGE_W, IMAGE_H))
    degraded = degrade(clean)
    deg_t = torch.tensor(degraded.astype(np.float32)/127.5-1.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    t = torch.tensor([660]).to(DEVICE)
    with torch.no_grad():
        x0_pred = unet(torch.cat([deg_t, deg_t], dim=1), t).sample
    restored = np.clip((x0_pred.squeeze().cpu().numpy()+1.0)*127.5, 0, 255).astype(np.uint8)

    s_b = ssim(clean, degraded, data_range=255)
    s_a = ssim(clean, restored, data_range=255)
    p_b = psnr(clean, degraded, data_range=255)
    p_a = psnr(clean, restored, data_range=255)
    m_b = np.mean((clean.astype(float)-degraded.astype(float))**2)
    m_a = np.mean((clean.astype(float)-restored.astype(float))**2)

    ct = torch.tensor(clean).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    dt = torch.tensor(degraded).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    rt = torch.tensor(restored).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)/127.5-1.0
    l_b = loss_fn(ct.to(DEVICE), dt.to(DEVICE)).item()
    l_a = loss_fn(ct.to(DEVICE), rt.to(DEVICE)).item()

    gt_text = dataset[i].get('text', '')
    if gt_text:
        t_d = ocr_text(reader, degraded)
        t_r = ocr_text(reader, restored)
        cer_b.append(cer(gt_text, t_d))
        cer_a.append(cer(gt_text, t_r))

    ssim_b.append(s_b); ssim_a.append(s_a)
    psnr_b.append(p_b); psnr_a.append(p_a)
    mse_b.append(m_b); mse_a.append(m_a)
    lpips_b.append(l_b); lpips_a.append(l_a)
    print(f'Image {i+1}/20 | SSIM: {s_b:.3f}→{s_a:.3f} | PSNR: {p_b:.2f}→{p_a:.2f}')

print(f'\n========== FINAL RESULTS ==========')
print(f'SSIM:  {np.mean(ssim_b):.4f} → {np.mean(ssim_a):.4f}')
print(f'PSNR:  {np.mean(psnr_b):.2f} → {np.mean(psnr_a):.2f} dB')
print(f'MSE:   {np.mean(mse_b):.2f} → {np.mean(mse_a):.2f}')
print(f'LPIPS: {np.mean(lpips_b):.4f} → {np.mean(lpips_a):.4f}')
print(f'CER:   {np.mean(cer_b):.4f} → {np.mean(cer_a):.4f}')
print(f'CER improvement: {(np.mean(cer_b)-np.mean(cer_a))/np.mean(cer_b)*100:.1f}%')
PYEOF