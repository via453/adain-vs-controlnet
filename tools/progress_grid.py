# -*- coding: utf-8 -*-
"""训练进度对比图：同一张内容图 + 同一张风格图，不同步数的权重各自输出，横向并排。

为什么要专门写：train.py 的 save_samples 每次 `next(val_iter)` 取的是**新的一批**验证图，
所以 runs/final512/step_XXXXX.jpg 之间的内容不同，不能当进度胶片用。
这个脚本用固定的内容图和固定的风格图，保证跨步数严格可比。

用法：
    python tools/progress_grid.py \
        --ckpts runs/final512/ckpt_03000.pt runs/final512/ckpt_04500.pt \
        --content 测试图/0001.jpg --style ../风格集/海岛千本原图/kb_001.jpg \
        --size 512 --out runs/progress/progress_512.jpg
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from model import (StyleNet, CONTENT_LAYER, normalize_batch,
                   calc_mean_std, adain)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpts', nargs='+', required=True)
    p.add_argument('--content', required=True)
    p.add_argument('--style', required=True)
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--device', default='auto')
    p.add_argument('--out', default='runs/progress/progress.jpg')
    return p.parse_args()


def label_bar(width, text, height=28):
    """造一条带文字的标签栏，贴在图上方。"""
    bar = Image.new('RGB', (width, height), 'white')
    d = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    except Exception:
        font = ImageFont.load_default()
    bbox = d.textbbox((0, 0), text, font=font)
    d.text(((width - (bbox[2] - bbox[0])) // 2, (height - (bbox[3] - bbox[1])) // 2 - 1),
           text, fill='black', font=font)
    return bar


def main():
    args = parse()
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'设备: {device}')

    tf = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.ToTensor(),
    ])
    to_pil = transforms.ToPILImage()

    content = tf(Image.open(args.content).convert('RGB')).unsqueeze(0).to(device)
    style = tf(Image.open(args.style).convert('RGB')).unsqueeze(0).to(device)

    # 编码器只建一次，所有 checkpoint 共用
    enc = StyleNet(width=128).encoder.to(device).eval()

    with torch.no_grad():
        c_feat = enc(normalize_batch(content))[CONTENT_LAYER]
        s_feats = enc(normalize_batch(style))
        s_mean, s_std = calc_mean_std(s_feats[CONTENT_LAYER])
        stylized_feat = adain(c_feat, s_mean, s_std)

    panels = [('原图', to_pil(content[0].cpu()))]

    for path in args.ckpts:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        step = ck.get('step', -1)
        width = ck.get('args', {}).get('width', 128)
        net = StyleNet(width=width).to(device)
        net.decoder.load_state_dict(ck['decoder'])
        net.eval()
        with torch.no_grad():
            out = net.decoder(stylized_feat).clamp(0, 1)
        panels.append((f'{step:,} 步', to_pil(out[0].cpu())))
        del net

    # 拼成横条：每格下方留标签栏
    pad = 6
    bar_h = 28
    W = len(panels) * args.size + (len(panels) + 1) * pad
    H = args.size + bar_h + pad * 2
    sheet = Image.new('RGB', (W, H), '#f2f2f2')
    for i, (text, im) in enumerate(panels):
        x = pad + i * (args.size + pad)
        sheet.paste(im, (x, pad))
        sheet.paste(label_bar(args.size, text, bar_h), (x, pad + args.size))

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    sheet.save(args.out, quality=95)
    print(f'已存 {args.out}  ({sheet.width}x{sheet.height}, {len(panels)} 格)')


if __name__ == '__main__':
    main()
