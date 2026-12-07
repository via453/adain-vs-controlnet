# -*- coding: utf-8 -*-
"""
用训好的模型给照片换风格

用法：
    python src/stylize.py --ckpt runs/adain/last.pt --content 我的照片.jpg --style 风格.jpg --alpha 0.8
    python src/stylize.py --ckpt runs/adain/last.pt --content 某文件夹/ --style 风格.jpg --alpha 0.6 --out 输出/

--alpha 是风格强度：
    0.0 → 输出等于原图
    1.0 → 完整风格
    0.5 → 内容保留和风格各占一半（演示时最有观赏性的通常是 0.6–0.8）

实现上是在特征空间做线性插值：
    t = (1 - alpha) * 内容特征 + alpha * AdaIN(内容特征, 风格)
这样强度是连续可调的，不用重训。
"""
import argparse
import os
import sys

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import StyleNet, CONTENT_LAYER, adain, normalize_batch, calc_mean_std
from data import list_images


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--content', required=True, help='一张图或一个文件夹')
    p.add_argument('--style', required=True, help='风格参考图')
    p.add_argument('--alpha', type=float, default=0.8)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--device', default='auto', help='auto / cuda / cpu')
    p.add_argument('--post', default='stretch', choices=['clamp', 'stretch'],
                   help='输出后处理。clamp=硬截断（旧行为）：decoder 无输出约束，'
                        '实测 1-10%% 的像素 out>1，被截成平顶白斑，负值被截成黑；'
                        'stretch=按 p1-p99 拉伸（默认），消除平顶，代价是对比度略变')
    p.add_argument('--suffix', default='', help="输出文件名后缀，做A/B对照时用 _adain")
    p.add_argument('--out', default='outputs')
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)

    try:
        ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    except TypeError:
        ckpt = torch.load(args.ckpt, map_location='cpu')
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    width = ckpt.get('args', {}).get('width', 128)
    net = StyleNet(width=width).to(device)
    net.decoder.load_state_dict(ckpt['decoder'])
    net.eval()
    print(f'设备: {device} | 输出尺寸 {args.size}')

    tf = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.ToTensor(),
    ])
    to_img = transforms.ToPILImage()

    # 风格图走一次编码器，拿到每层的均值方差
    style_img = tf(Image.open(args.style).convert('RGB')).unsqueeze(0).to(device)
    s_feats = net.encoder(normalize_batch(style_img))

    files = [args.content] if os.path.isfile(args.content) else list_images(args.content)
    print(f'待处理 {len(files)} 张，alpha = {args.alpha}')

    for i, f in enumerate(files, 1):
        c = tf(Image.open(f).convert('RGB')).unsqueeze(0).to(device)
        c_feat = net.encoder(normalize_batch(c))[CONTENT_LAYER]

        # 逐层做插值：alpha 越大，越偏向风格
        s_mean, s_std = calc_mean_std(s_feats[CONTENT_LAYER])
        stylized = adain(c_feat, s_mean, s_std)
        mixed_feat = (1 - args.alpha) * c_feat + args.alpha * stylized

        out = net.decoder(mixed_feat)
        if args.post == 'stretch':
            # 按 1%/99% 分位拉伸：消除 out>1 / out<0 被硬截断造成的平顶白斑与黑斑。
            # 这是推理端的止血，不改变模型本身（训练时 out 从未被约束，见 tools/check_overflow.py）。
            flat = out.detach().flatten()
            lo = torch.quantile(flat, 0.01)
            hi = torch.quantile(flat, 0.99)
            if (hi - lo).abs() > 1e-6:
                out = ((out - lo) / (hi - lo)).clamp(0, 1)
            else:
                out = out.clamp(0, 1)
        else:
            out = out.clamp(0, 1)
        stem = os.path.splitext(os.path.basename(f))[0]
        tail = args.suffix or f'_a{args.alpha:.1f}'
        name = f'{stem}{tail}.jpg'
        save_image(out, os.path.join(args.out, name))
        print(f'  [{i}/{len(files)}] {name}')

    print(f'完成，输出在 {args.out}')


if __name__ == '__main__':
    main()
