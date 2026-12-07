# -*- coding: utf-8 -*-
"""实测 AMP(fp16) 下 AdaIN 统计量的数值风险。
对比 fp16 直算与 fp32 的 std，检查是否有零方差通道 / inf。
"""
import sys, glob, torch
sys.path.insert(0, 'src')
from model import StyleNet, normalize_batch, STYLE_LAYERS
from PIL import Image
from torchvision import transforms

dev = 'cuda'
net = StyleNet(width=128).to(dev).eval()
tf = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor()])
fs = sorted(glob.glob('../数据/coco_val2017/val2017/*.jpg'))[400:404]
x = torch.stack([tf(Image.open(f).convert('RGB')) for f in fs]).to(dev)
print('样本', len(fs), '尺寸 512')

hdr = f"{'层':>4}{'fp16最小var':>15}{'fp32最小var':>15}{'零方差通道':>12}{'std相对误差max':>16}"
print(hdr)
worst = 0.0
with torch.no_grad():
    for L in STYLE_LAYERS:
        with torch.autocast('cuda', dtype=torch.float16):
            f16 = net.encoder(normalize_batch(x))[L]
        f32 = net.encoder(normalize_batch(x))[L].float()
        b, c, _, _ = f16.shape
        v16 = f16.view(b, c, -1).var(dim=2)          # 真 fp16 方差
        v32 = f32.view(b, c, -1).var(dim=2)          # fp32 方差
        zero = int((v16 == 0).sum())
        s16 = (v16 + 1e-5).sqrt()
        s32 = (v32 + 1e-5).sqrt()
        rel = float(((s16 - s32).abs() / s32).max())
        worst = max(worst, rel)
        print(f"{L:>4}{float(v16.min()):>15.3e}{float(v32.min()):>15.3e}{zero:>12}{rel:>16.2e}")

print()
print(f'fp16 直算 vs fp32：std 最大相对误差 {worst:.2e}')
print(f'fp16 最小正规数 6.10e-05，eps=1e-5 在 fp16 中为次正规数（非零，但有效位不足）')
