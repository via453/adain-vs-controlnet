# -*- coding: utf-8 -*-
"""
评估脚本：给一组固定的验证图 + 固定的几张风格图，算两个指标，出两张图

用法：
    python src/eval.py --ckpt runs/modern128/last.pt --out runs/eval_l10

产出：
    metrics.md        每张风格图上的 content / style 损失
    grid_styles.jpg   同一张照片 × 五种风格（看"风格有没有区分开"）
    grid_alpha.jpg    同一张照片 × 四档风格强度（你的增量：强度滑块）

两个指标的含义：
    content 越小 → 原图的构图和内容保得越好
    style   越小 → 越接近参考风格
    这两个是跷跷板，一个降另一个通常升。报告里要的是"给定 λ，它们落在哪"
"""
import argparse
import os
import sys
import glob

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import StyleNet, STYLE_LAYERS, CONTENT_LAYER, adain, normalize_batch, calc_mean_std

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
VAL_DIR = os.path.join(ROOT, '数据', 'coco_val2017', 'val2017')

# 故意从四个不同来源各取一张，外加一张，保证"风格确实不同"
STYLE_PICKS = [
    ('海岛千本', os.path.join(ROOT, '风格集', '海岛千本原图')),
    ('浮世绘',   os.path.join(ROOT, '风格集', '浮世绘')),
    ('治愈手绘', os.path.join(ROOT, '风格集', '文章2')),
    ('相册B',    os.path.join(ROOT, '相册钟爱', 'EB85B1213B76E5320BFB3B989F82F165等46项文件')),
    ('目光所及', os.path.join(ROOT, '风格候选', '目光所及')),
]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--size', type=int, default=128)
    p.add_argument('--n-val', type=int, default=50, help='用多少张验证图算指标')
    p.add_argument('--device', default='auto', help='auto / cuda / cpu')
    p.add_argument('--out', default='runs/eval')
    return p.parse_args()


def first_image(d):
    for ext in ('*.jpg', '*.jpeg', '*.png'):
        fs = sorted(glob.glob(os.path.join(d, ext)))
        if fs:
            return fs[0]
    return None


@torch.no_grad()
def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    net = StyleNet(width=ck.get('args', {}).get('width', 128)).to(device)
    net.decoder.load_state_dict(ck['decoder'])
    net.eval()
    print(f"载入 {args.ckpt}（第 {ck.get('step','?')} 步，λ={ck.get('args',{}).get('style_weight','?')}）"
          f" | 设备 {device}")

    tf = transforms.Compose([transforms.Resize((args.size, args.size)), transforms.ToTensor()])
    val_files = [os.path.join(VAL_DIR, f) for f in sorted(os.listdir(VAL_DIR))[:args.n_val]]
    contents = torch.stack([tf(Image.open(f).convert('RGB')) for f in val_files]).to(device)

    rows, lines = [], ["| 风格来源 | content 损失 | style 损失 |", "|---|---|---|"]
    demo_rows = []
    for name, folder in STYLE_PICKS:
        p = first_image(folder)
        if not p:
            continue
        s = tf(Image.open(p).convert('RGB')).unsqueeze(0).to(device)
        sf = net.encoder(normalize_batch(s))
        stats = {l: calc_mean_std(sf[l]) for l in STYLE_LAYERS}

        c_sum = s_sum = 0.0
        for i in range(0, len(contents), 8):
            c = contents[i:i + 8]
            cf = net.encoder(normalize_batch(c))[CONTENT_LAYER]
            m, sd = stats[CONTENT_LAYER]
            t = adain(cf, m, sd)
            out = net.decoder(t).clamp(0, 1)
            fo = net.encoder(normalize_batch(out))
            c_sum += nn.functional.mse_loss(fo[CONTENT_LAYER], t).item() * c.shape[0]
            sl = 0.0
            for l in STYLE_LAYERS:
                mo, so = calc_mean_std(fo[l])
                b = mo.shape[0]
                ml = stats[l][0].expand(b, -1, -1, -1)
                sl_ = stats[l][1].expand(b, -1, -1, -1)
                sl += nn.functional.mse_loss(mo, ml) + nn.functional.mse_loss(so, sl_)
            s_sum += sl.item() * c.shape[0]
        n = len(contents)
        lines.append(f"| {name} | {c_sum/n:.3f} | {s_sum/n:.3f} |")
        print(f"  {name:<8} content {c_sum/n:7.3f} | style {s_sum/n:7.3f}")

        # 演示用：拿前 4 张内容图做这一种风格
        c4 = contents[:4]
        cf4 = net.encoder(normalize_batch(c4))[CONTENT_LAYER]
        demo_rows.append(net.decoder(adain(cf4, stats[CONTENT_LAYER][0], stats[CONTENT_LAYER][1])).clamp(0, 1))

    if demo_rows:
        rows = [contents[:4]] + demo_rows
        save_image(torch.cat(rows, 0), os.path.join(args.out, 'grid_styles.jpg'), nrow=4)
        print('已存 grid_styles.jpg（第1行原图，后几行是不同风格）')

    # 风格强度四档（只对第一张风格图）
    name, folder = STYLE_PICKS[0]
    p = first_image(folder)
    s = tf(Image.open(p).convert('RGB')).unsqueeze(0).to(device)
    sf = net.encoder(normalize_batch(s))
    m, sd = calc_mean_std(sf[CONTENT_LAYER])
    c = contents[:4]
    cf = net.encoder(normalize_batch(c))[CONTENT_LAYER]
    t = adain(cf, m, sd)
    alpha_rows = [c]
    for a in (0.25, 0.5, 0.75, 1.0):
        mixed = (1 - a) * cf + a * t
        alpha_rows.append(net.decoder(mixed).clamp(0, 1))
    save_image(torch.cat(alpha_rows, 0), os.path.join(args.out, 'grid_alpha.jpg'), nrow=4)
    print('已存 grid_alpha.jpg（第1行原图，后4行 alpha=0.25/0.5/0.75/1.0）')

    with open(os.path.join(args.out, 'metrics.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('已存 metrics.md')


if __name__ == '__main__':
    main()
