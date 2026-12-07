# -*- coding: utf-8 -*-
"""
A/B 两组的统一评估

为什么要统一评估：
    A 组（AdaIN）和 B 组（SD+ControlNet）产出的是两种图，
    不能用各自的指标比。必须放到同一把尺子上量。

两个指标都不需要额外训练，都能直接解释：

1) 结构保真度（边缘 IoU）
   把输出图和原图都提 Canny 边缘，算两个二值图的交并比。
   = 1 说明轮廓完全一致；越低说明输出越"跑形"。
   这个指标正好对应 B 组的卖点（ControlNet 锁结构）。

2) 风格相似度（Gram 距离）
   把输出图和参考风格图都过 VGG19，取四层特征算 Gram 矩阵，比较差异。
   越小说明越接近参考风格的纹理统计。

用法：
    python src/compare.py --orig 测试图/ --a outputs/adain --b outputs/sd \
                          --style 风格图.jpg --out runs/compare

目录与命名约定：
    orig/   0001.jpg  0002.jpg ...
    a/      0001_adain.png ...
    b/      0001_sd.png ...
"""
import argparse
import os
import sys
import glob

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import StyleNet, VGGEncoder, STYLE_LAYERS, normalize_batch


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--orig', required=True)
    p.add_argument('--a', required=True)
    p.add_argument('--b', required=True)
    p.add_argument('--style', required=True)
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--device', default='auto', help='auto / cuda / cpu')
    p.add_argument('--gram-norm', default='on', choices=['on', 'off'],
                   help='on=除以参考图 Gram 能量，得到跨参考图可比的相对误差（默认）；'
                        'off=绝对距离，只在同一参考图内部可比')
    p.add_argument('--edge', default='auto', choices=['auto', 'fixed'],
                   help='边缘提取阈值。auto=按中位数自适应（默认，见 edge_mask 注释）；'
                        'fixed=原口径 100/200，会低估低对比度输出')
    p.add_argument('--out', default='runs/compare')
    return p.parse_args()


def find(folder, stem, suffix):
    for ext in ('.png', '.jpg', '.jpeg'):
        p = os.path.join(folder, f'{stem}{suffix}{ext}')
        if os.path.exists(p):
            return p
    return None


def edge_mask(path, size, mode='auto'):
    """Canny 边缘，返回 0/1 的数组。

    默认走自适应阈值（按灰度中位数）。原实现是固定 Canny(100,200)，会有口径问题：
    A 组在 OOD 风格下输出整体提亮、对比度低，边缘像素明显更少，
    而 IoU = 交/并，一侧稀疏就会机械性偏低——那是"淡"，不是"结构错"。
    实测边缘密度：A 组固定阈值 4.06% → 自适应 3.21%，而 B 组基本不变。
    因此改用自适应阈值，并用 grad_corr() 做与对比度无关的交叉验证。
    """
    import cv2
    arr = np.array(Image.open(path).convert('RGB').resize((size, size)))
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if mode == 'fixed':
        e = cv2.Canny(g, 100, 200)
    else:
        med = float(np.median(g))
        lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
        e = cv2.Canny(g, lo, hi)
    return (e > 0)


def grad_corr(path1, path2, size):
    """Sobel 梯度幅值图的 Pearson 相关。与整体对比度无关，用来交叉验证结构保持。"""
    import cv2

    def mag(p):
        arr = np.array(Image.open(p).convert('RGB').resize((size, size)))
        g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        m = np.sqrt(gx ** 2 + gy ** 2).ravel()
        return m - m.mean()

    a, b = mag(path1), mag(path2)
    den = float(np.sqrt((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum() / den) if den else 0.0


def edge_iou(m1, m2):
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return float(inter / union) if union else 0.0


def gram(feat):
    b, c, h, w = feat.shape
    f = feat.view(b, c, h * w)
    g = torch.bmm(f, f.transpose(1, 2)) / (c * h * w)
    return g


@torch.no_grad()
def gram_distance(enc, p1, p2, size, normalize=True):
    """p1 与 p2 的风格统计量距离。

    normalize=True 时除以参考图（p2）的 Gram 能量，得到**无量纲的相对误差**。
    为什么必须归一化：不同参考图的特征能量差异很大（一张 94.6% 纯白线稿 vs 一张高饱和
    扁平插画，Gram 的量级能差一个数量级），绝对距离跨参考图完全不可比。
    归一化后可以横向比较"哪一组贴合得更好"，仍然不能当"好看"的裁判（见报告 5.3.4）。
    """
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    dev = next(enc.parameters()).device

    def feats(p):
        x = tf(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
        return enc(normalize_batch(x))

    f1, f2 = feats(p1), feats(p2)
    d = 0.0
    denom = 0.0
    for l in STYLE_LAYERS:
        g_out, g_ref = gram(f1[l]), gram(f2[l])
        d += torch.mean((g_out - g_ref) ** 2).item()
        denom += torch.mean(g_ref ** 2).item()
    if normalize and denom > 0:
        return d / denom
    return d


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc = VGGEncoder().to(device)
    enc.eval()
    print(f'设备: {device}')

    origs = sorted(glob.glob(os.path.join(args.orig, '*.jpg')) +
                   glob.glob(os.path.join(args.orig, '*.png')))
    rows, lines, grid = [], [], []
    lines.append('| 图片 | A组 边缘IoU | B组 边缘IoU | A组 梯度相关 | B组 梯度相关 '
                '| A组 Gram距离 | B组 Gram距离 |')
    lines.append('|---|---|---|---|---|---|---|')

    for f in origs:
        stem = os.path.splitext(os.path.basename(f))[0]
        pa = find(args.a, stem, '_adain')
        pb = find(args.b, stem, '_sd')
        if not pa or not pb:
            print(f'  跳过 {stem}（缺 {"A" if not pa else "B"} 组结果）')
            continue
        m0 = edge_mask(f, args.size, args.edge)
        ma, mb = edge_mask(pa, args.size, args.edge), edge_mask(pb, args.size, args.edge)
        ia, ib = edge_iou(m0, ma), edge_iou(m0, mb)
        ca_, cb_ = grad_corr(f, pa, args.size), grad_corr(f, pb, args.size)
        gn = args.gram_norm == 'on'
        ga = gram_distance(enc, pa, args.style, args.size, gn)
        gb = gram_distance(enc, pb, args.style, args.size, gn)
        lines.append(f'| {stem} | {ia:.3f} | {ib:.3f} | {ca_:.3f} | {cb_:.3f} | {ga:.5f} | {gb:.5f} |')
        print(f'  {stem}: IoU A={ia:.3f} B={ib:.3f} | 梯度相关 A={ca_:.3f} B={cb_:.3f} '
              f'| Gram A={ga:.5f} B={gb:.5f}')

        tf = transforms.Compose([transforms.Resize((args.size, args.size)), transforms.ToTensor()])
        grid += [tf(Image.open(f).convert('RGB')),
                 tf(Image.open(pa).convert('RGB')),
                 tf(Image.open(pb).convert('RGB'))]

    if grid:
        save_image(torch.stack(grid), os.path.join(args.out, 'grid_ab.jpg'), nrow=3)
        print('已存 grid_ab.jpg（每行：原图 / A组 / B组）')

    with open(os.path.join(args.out, 'compare.md'), 'w', encoding='utf-8') as fp:
        fp.write('\n'.join(lines))
    print('已存 compare.md')


if __name__ == '__main__':
    main()
