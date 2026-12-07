"""量化"像不像参考图"的三个低阶统计量：平均饱和度、平均明度、留白比例。

为什么需要它：VGG 的 Gram 距离偏向直接优化统计量的方法（A 组），
IoU 偏向输出锐利的一方（B 组），两个指标都带方法偏袒。
这三个量是**与两组方法都无关**的像素级描述量，用来做第三方旁证。

留白比例 = 三通道同时 > 0.92 的像素占比。参考图的风格是"极淡 + 大面积留白"，
这个量能直接检验两种方法有没有学到"留白"——留白是构图级属性，不是统计量能搬的。

用法：python tools/color_stats.py
"""
import glob
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stats(path):
    a = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    white = (mn > 0.92).mean()
    return float(sat.mean()), float(mx.mean()), float(white)


def avg(d, pat):
    fs = sorted(glob.glob(os.path.join(ROOT, d, pat)))
    if not fs:
        return None, 0
    r = np.array([stats(f) for f in fs]).mean(0)
    return r, len(fs)


def main():
    rows = [
        ('参考图（OOD）', '../风格候选/目光所及/image_006.jpg', None),
        ('原图 10 张', '测试图', '*.jpg'),
        ('A 组 30k OOD', 'outputs/_preview30k_ood', '*.jpg'),
        ('B 组 OOD', 'outputs/sd_ood', '*_sd.png'),
    ]
    print(f"{'来源':18s}{'平均饱和度':>12s}{'平均明度':>12s}{'留白比例':>12s}{'n':>4s}")
    print('-' * 60)
    ref = None
    for name, rel, pat in rows:
        p = os.path.join(ROOT, rel)
        if pat is None:
            s, n = stats(p), 1
        else:
            s, n = avg(rel, pat)
        if s is None:
            print(f'{name:18s} 缺文件')
            continue
        if ref is None:
            ref = s
        print(f'{name:18s}{s[0]:>12.3f}{s[1]:>12.3f}{s[2] * 100:>11.1f}%{n:>4d}')

    print('\n读法：')
    print('  参考图的特征是无彩（饱和 0.017）+ 极高明度（0.99）+ 94.6% 留白，本质是"线稿 + 极淡点缀"。')
    print('  A 组在低阶统计量上确实朝参考图走（饱和 0.343→0.050、明度 0.446→0.873），')
    print('  但留白只有 6.8%——它做到的是"整体提亮发灰"，不是"画出白底"。两者不同。')
    print('  B 组饱和度几乎没降（0.294），说明提示词里的 pale pastel 没被稳定遵循。')


if __name__ == '__main__':
    main()
