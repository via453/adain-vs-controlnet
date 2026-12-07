"""给 Gram 相对误差补两个参照系。

问题：报告里 Gram 相对误差从 0.312 到 2.132，但没有"多少算好"的锚点。
0.537 是"贴得住"还是"什么也没做"，需要一个最便宜的 baseline ——
**原图直接和参考图比**。有了它才能说"A 把误差从 X 压到 0.54，降了多少"。

同时输出"Gram 能量比" ΣG_out² / ΣG_ref²：
相对误差 > 1 意味着 ‖G_out − G_ref‖² 超过 ‖G_ref‖² 本身。
这可能是"不像"（方向错），也可能是"过头"（能量过大，即过饱和/纹理过密）。
能量比能区分这两种情况：约等于 1 说明量级正常、差异来自方向；明显 > 1 说明过冲。

用法：python tools/gram_baseline.py
"""
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from model import STYLE_LAYERS, VGGEncoder, normalize_batch  # noqa: E402

# (组名, 原图目录/模式, A 组目录, B 组目录, 参考图)
GROUPS = [
    ('主表 a6', '测试图/*.jpg', 'outputs/adain_v2/*.jpg', 'outputs/sd_v2/*_sd.png',
     '../风格集/按用途分组/A组参考图/a6_001.jpg'),
    ('主表 a6 + LoRA300', '测试图/*.jpg', 'outputs/adain_v2/*.jpg', 'outputs/sd_lora300/*_sd.png',
     '../风格集/按用途分组/A组参考图/a6_001.jpg'),
    ('副表 image_011', '测试图/*.jpg', 'outputs/adain_comic/*.jpg', 'outputs/sd_comic/*_sd.png',
     '../风格候选/目光所及/image_011.jpg'),
    ('失败案例 image_006', '测试图/*.jpg', 'outputs/adain_ood_10k/*.jpg', 'outputs/sd_ood/*_sd.png',
     '../风格候选/目光所及/image_006.jpg'),
    ('补充 kb_001', '测试图/*.jpg', 'outputs/adain_indomain_10k/*.jpg', 'outputs/sd_indomain/*_sd.png',
     '../风格集/海岛千本原图/kb_001.jpg'),
]


def gram(feat):
    b, c, h, w = feat.shape
    f = feat.view(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


@torch.no_grad()
def stats(enc, p_out, p_ref, size=512):
    """返回 (相对误差, 能量比)。相对误差 = Σ‖Gout−Gref‖²/Σ‖Gref‖²，能量比 = Σ‖Gout‖²/Σ‖Gref‖²"""
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    dev = next(enc.parameters()).device

    def feats(p):
        x = tf(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
        return enc(normalize_batch(x))

    f1, f2 = feats(p_out), feats(p_ref)
    d = e1 = e2 = 0.0
    for l in STYLE_LAYERS:
        g1, g2 = gram(f1[l]), gram(f2[l])
        d += torch.mean((g1 - g2) ** 2).item()
        e1 += torch.mean(g1 ** 2).item()
        e2 += torch.mean(g2 ** 2).item()
    return d / e2, e1 / e2


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc = VGGEncoder().to(dev).eval()
    print(f'设备 {dev}\n')

    for name, orig_pat, a_pat, b_pat, ref in GROUPS:
        ref_path = os.path.join(ROOT, ref)
        origs = sorted(glob.glob(os.path.join(ROOT, orig_pat)))
        As = sorted(glob.glob(os.path.join(ROOT, a_pat)))
        Bs = sorted(glob.glob(os.path.join(ROOT, b_pat)))
        if not (As and Bs):
            print(f'{name}: 缺文件，跳过'); continue

        rows = []
        for o, a, b in zip(origs, As, Bs):
            r0, e0 = stats(enc, o, ref_path)
            ra, ea = stats(enc, a, ref_path)
            rb, eb = stats(enc, b, ref_path)
            rows.append((r0, e0, ra, ea, rb, eb))
        m = np.array(rows).mean(0)

        print(f'【{name}】参考图 {os.path.basename(ref)}')
        print(f"  {'':14s}{'相对误差':>10s}{'能量比':>10s}")
        print(f"  {'原图(baseline)':14s}{m[0]:>10.3f}{m[1]:>10.3f}")
        print(f"  {'A 组':14s}{m[2]:>10.3f}{m[3]:>10.3f}")
        print(f"  {'B 组':14s}{m[4]:>10.3f}{m[5]:>10.3f}")
        print(f"  A 相对 baseline 降 {(1-m[2]/m[0])*100:.1f}%  |  "
              f"B 相对 baseline 降 {(1-m[4]/m[0])*100:.1f}%")
        print()


if __name__ == '__main__':
    main()
