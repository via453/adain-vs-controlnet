"""过冲随训练步数怎么长？以及过冲惩罚会不会把画面压得更淡。

两个用途：
1. 扫系数前先确认"2000 步能不能看出差别"——过冲如果是后期才恶化的，短步数扫描会全部显示"无差别"。
2. 判断惩罚是否过头：**光看 >1 占比会误判**。A 组本来就偏淡（能量比 < 0.5），
   如果惩罚太强，模型会靠"压平高光"来避免越界 —— 占比降到 0，但能量比从 0.5 掉到 0.3，
   那是把画面压死了，不是修好了。所以必须同时报能量比。

用法：
  python tools/overflow_vs_steps.py --ckpts runs/final512/ckpt_03000.pt runs/final512/ckpt_40000.pt
  python tools/overflow_vs_steps.py --ckpts runs/final512_os/ckpt_02000.pt --tag "OS w=100"
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(ROOT)

from model import CONTENT_LAYER, STYLE_LAYERS, StyleNet, adain, calc_mean_std, normalize_batch  # noqa: E402

SIZE = 512
REFS = [('a6', '../风格集/按用途分组/A组参考图/a6_001.jpg'),
        ('kb', '../风格集/海岛千本原图/kb_001.jpg')]
# 用全部 10 张：能量比要和 gram_baseline.py 的口径一致（那里也是 10 张），否则两处数字对不上
IMGS = sorted(glob.glob('测试图/*.jpg'))


def gram(feat):
    b, c, h, w = feat.shape
    f = feat.view(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--alpha', type=float, default=0.5, help='交付口径是 0.5')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor()])
    enc = None

    print(f'alpha = {args.alpha} | 设备 {dev}')
    print(f"{'权重':26s}{'参考':5s}{'>1 占比':>10s}{'<0 占比':>10s}{'能量比':>9s}{'饱和':>8s}")
    print('-' * 72)

    from model import VGGEncoder
    enc = VGGEncoder().to(dev).eval()

    for ck_path in args.ckpts:
        if not os.path.exists(ck_path):
            print(f'{os.path.basename(ck_path):26s} 缺文件')
            continue
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        net = StyleNet(width=ck.get('args', {}).get('width', 128))
        net.decoder.load_state_dict(ck['decoder'])
        net.to(dev).eval()
        step = ck.get('step', '?')

        for rtag, ref in REFS:
            with torch.no_grad():
                s_feats = net.encoder(normalize_batch(tf(Image.open(ref).convert('RGB')).unsqueeze(0).to(dev)))
                s_mean, s_std = calc_mean_std(s_feats[CONTENT_LAYER])
                ref_g = None
                rf = enc(normalize_batch(tf(Image.open(ref).convert('RGB')).unsqueeze(0).to(dev)))
                ref_g = {l: gram(rf[l]) for l in STYLE_LAYERS}
                ref_e = sum(torch.mean(g ** 2).item() for g in ref_g.values())

            ov, un, en, sat = [], [], [], []
            for p in IMGS:
                c = tf(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
                with torch.no_grad():
                    cf = net.encoder(normalize_batch(c))[CONTENT_LAYER]
                    mix = (1 - args.alpha) * cf + args.alpha * adain(cf, s_mean, s_std)
                    out = net.decoder(mix)          # 不 clamp，看原始分布
                    out_c = out.clamp(0, 1)         # 模拟硬截断后再算感知量
                    of = enc(normalize_batch(out_c))
                ov.append((out > 1).float().mean().item())
                un.append((out < 0).float().mean().item())
                e = sum(torch.mean(gram(of[l]) ** 2).item() for l in STYLE_LAYERS)
                en.append(e / ref_e)
                sat.append(float((out_c.max(1).values - out_c.min(1).values).mean()))

            print(f'step {str(step):<20s}{rtag:5s}{np.mean(ov) * 100:>9.2f}%{np.mean(un) * 100:>9.2f}%'
                  f'{np.mean(en):>9.3f}{np.mean(sat):>8.3f}')


if __name__ == '__main__':
    main()
