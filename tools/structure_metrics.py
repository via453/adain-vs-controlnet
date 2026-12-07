# -*- coding: utf-8 -*-
"""结构保持度：对比三种度量，看结论是否稳健。

背景：compare.py 原来用固定 Canny(100,200) 算 IoU。A 组在 OOD 风格上整体被提亮，
输出边缘稀疏，IoU 会机械性偏低——这可能是指标伪影，不是结构真差。

这里并列三种度量：
  1. IoU(固定阈值)   —— 原口径
  2. IoU(自适应阈值) —— 每张图按灰度中位数定量
  3. 梯度相关         —— Sobel 幅值图的 Pearson 相关，**与整体对比度无关**

三者结论一致 → 差异是真的；只有 1 偏低而 2、3 一致 → 是伪影。
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image


def gray(p, size):
    import cv2
    arr = np.array(Image.open(p).convert('RGB').resize((size, size)))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def edges_fixed(g):
    import cv2
    return cv2.Canny(g, 100, 200) > 0


def edges_auto(g):
    import cv2
    med = float(np.median(g))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    return cv2.Canny(g, lo, hi) > 0


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / den) if den else 0.0


def grad_mag(g):
    import cv2
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--orig', default='测试图')
    p.add_argument('--a', default='outputs/adain_ood_10k')
    p.add_argument('--b', default='outputs/sd_ood')
    p.add_argument('--size', type=int, default=512)
    args = p.parse_args()

    stems = sorted(os.path.splitext(os.path.basename(f))[0]
                   for f in glob.glob(os.path.join(args.orig, '*.jpg')))

    print(f"{'图':>6}{'IoU固定 A':>11}{'IoU固定 B':>11}{'IoU自适应 A':>13}"
          f"{'IoU自适应 B':>13}{'梯度相关 A':>12}{'梯度相关 B':>12}")
    acc = {k: [] for k in ['fa', 'fb', 'aa', 'ab', 'ga', 'gb']}
    for s in stems:
        a = glob.glob(os.path.join(args.a, s + '_adain.*'))
        b = glob.glob(os.path.join(args.b, s + '_sd.*'))
        o = os.path.join(args.orig, s + '.jpg')
        if not a or not b:
            continue
        go, ga_, gb_ = gray(o, args.size), gray(a[0], args.size), gray(b[0], args.size)

        fa, fb = iou(edges_fixed(go), edges_fixed(ga_)), iou(edges_fixed(go), edges_fixed(gb_))
        aa, ab = iou(edges_auto(go), edges_auto(ga_)), iou(edges_auto(go), edges_auto(gb_))

        mo = grad_mag(go).ravel()
        ca = pearson(mo, grad_mag(ga_).ravel())
        cb = pearson(mo, grad_mag(gb_).ravel())

        for k, v in zip(['fa', 'fb', 'aa', 'ab', 'ga', 'gb'], [fa, fb, aa, ab, ca, cb]):
            acc[k].append(v)
        print(f"{s:>6}{fa:>11.3f}{fb:>11.3f}{aa:>13.3f}{ab:>13.3f}{ca:>12.3f}{cb:>12.3f}")

    print()
    m = {k: float(np.mean(v)) for k, v in acc.items()}
    print(f"{'均值':>6}{m['fa']:>11.3f}{m['fb']:>11.3f}{m['aa']:>13.3f}"
          f"{m['ab']:>13.3f}{m['ga']:>12.3f}{m['gb']:>12.3f}")
    print()
    print(f"边缘密度(A)：固定阈值 {np.mean([edges_fixed(gray(glob.glob(os.path.join(args.a, s + '_adain.*'))[0], args.size)).mean() for s in stems])*100:.2f}%"
          f"  → 自适应后 {np.mean([edges_auto(gray(glob.glob(os.path.join(args.a, s + '_adain.*'))[0], args.size)).mean() for s in stems])*100:.2f}%")


if __name__ == '__main__':
    main()
