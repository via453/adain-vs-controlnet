# -*- coding: utf-8 -*-
"""验证 calc_mean_std 改为 fp32 累计后：
1) fp32 路径与旧实现数值一致（评估链路不应被改变）
2) fp16 路径的 std 误差显著下降
"""
import sys, glob, torch
sys.path.insert(0, 'src')
from model import StyleNet, normalize_batch, calc_mean_std, STYLE_LAYERS
from PIL import Image
from torchvision import transforms


def old_calc(feat, eps=1e-5):
    b, c = feat.shape[:2]
    var = feat.view(b, c, -1).var(dim=2) + eps
    return feat.view(b, c, -1).mean(dim=2).view(b, c, 1, 1), var.sqrt().view(b, c, 1, 1)


dev = 'cuda'
net = StyleNet(width=128).to(dev).eval()
tf = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor()])
fs = sorted(glob.glob('../数据/coco_val2017/val2017/*.jpg'))[400:404]
x = torch.stack([tf(Image.open(f).convert('RGB')) for f in fs]).to(dev)

print(f"{'层':>4}{'fp32改动前后最大差':>22}{'fp16误差(旧)':>15}{'fp16误差(新)':>15}")
with torch.no_grad():
    for L in STYLE_LAYERS:
        with torch.autocast('cuda', dtype=torch.float16):
            f16 = net.encoder(normalize_batch(x))[L]
        f32 = net.encoder(normalize_batch(x))[L].float()

        # 1) fp32 路径：新旧实现是否一致
        m_new, s_new = calc_mean_std(f32)
        m_old, s_old = old_calc(f32)
        d_fp32 = max(float((m_new - m_old).abs().max()), float((s_new - s_old).abs().max()))

        # 2) fp16 路径：以 fp32 为基准
        _, s16_old = old_calc(f16)
        _, s16_new = calc_mean_std(f16)
        _, s_ref = old_calc(f32)
        e_old = float(((s16_old.float() - s_ref).abs() / s_ref).max())
        e_new = float(((s16_new.float() - s_ref).abs() / s_ref).max())
        print(f"{L:>4}{d_fp32:>22.3e}{e_old:>15.2e}{e_new:>15.2e}")

print()
print('fp32 一列应为 0（评估链路不受影响）；fp16 两列应显著下降')
