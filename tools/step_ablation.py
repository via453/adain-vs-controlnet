# -*- coding: utf-8 -*-
"""步数消融：把 runs/eval_step/*/metrics.md 聚合成"步数 vs content/style"曲线。

为什么需要这张图：它直接回答"训到多少步就够了"。这个问题没有通用答案，
取决于自己的数据与算力，只能自己测。也是本次唯一一个不依赖 A/B 对照的独立结论。

用法：
    python tools/step_ablation.py                 # 汇总已有快照 + 画图
    python tools/step_ablation.py --no-plot       # 只打印表
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体，避免图里出现方块
for f in ['C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simhei.ttf']:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=f).get_name()]
        break
plt.rcParams['axes.unicode_minus'] = False


def read_metrics(path):
    """从 metrics.md 读出每行的 content/style，返回 (均值, {风格: (c, s)})"""
    rows = {}
    for line in open(path, encoding='utf-8'):
        m = re.match(r'\|\s*([^|]+?)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|', line)
        if not m:
            continue
        name = m.group(1).strip()
        if name in ('风格来源', '风格', '---') or set(name) <= set('-: '):
            continue
        rows[name] = (float(m.group(2)), float(m.group(3)))
    if not rows:
        return None, {}
    c = sum(v[0] for v in rows.values()) / len(rows)
    s = sum(v[1] for v in rows.values()) / len(rows)
    return (c, s), rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='runs/eval_step')
    p.add_argument('--out', default='runs/progress/step_ablation.png')
    p.add_argument('--no-plot', action='store_true')
    args = p.parse_args()

    pts = []
    for d in sorted(glob.glob(os.path.join(args.dir, '*'))):
        mf = os.path.join(d, 'metrics.md')
        if not os.path.exists(mf):
            continue
        step = int(os.path.basename(d))
        mean, per = read_metrics(mf)
        if mean:
            pts.append((step, mean[0], mean[1], per))

    if not pts:
        raise SystemExit(f'{args.dir} 下没有可用的 metrics.md')

    pts.sort()
    print(f"{'步数':>8}{'content均值':>14}{'style均值':>12}{'content改善':>14}{'style改善':>12}")
    base_c, base_s = pts[0][1], pts[0][2]
    for step, c, s, _ in pts:
        print(f"{step:>8}{c:>14.3f}{s:>12.3f}"
              f"{(base_c - c) / base_c * 100:>13.1f}%{(base_s - s) / base_s * 100:>11.1f}%")

    # 相邻两点的边际改善，用来看"还有没有必要继续"
    print("\n相邻区间的相对改善：")
    for (s0, c0, st0, _), (s1, c1, st1, _) in zip(pts, pts[1:]):
        print(f"  {s0:>6} → {s1:<6} content {(c0 - c1) / c0 * 100:>5.1f}%   "
              f"style {(st0 - st1) / st0 * 100:>5.1f}%")

    if args.no_plot:
        return

    steps = [x[0] for x in pts]
    cs = [x[1] for x in pts]
    ss = [x[2] for x in pts]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.0), dpi=160)
    ax1.plot(steps, cs, 'o-', color='#c0392b', lw=2, ms=5, label='content 损失')
    ax1.set_xlabel('训练步数（512 分辨率，AMP）')
    ax1.set_ylabel('content 损失（五风格均值）', color='#c0392b')
    ax1.tick_params(axis='y', labelcolor='#c0392b')
    ax1.grid(alpha=0.25, linestyle='--')

    ax2 = ax1.twinx()
    ax2.plot(steps, ss, 's--', color='#2471a3', lw=2, ms=5, label='style 损失')
    ax2.set_ylabel('style 损失（五风格均值）', color='#2471a3')
    ax2.tick_params(axis='y', labelcolor='#2471a3')

    for x, y in zip(steps, cs):
        ax1.annotate(f'{y:.2f}', (x, y), textcoords='offset points',
                     xytext=(0, 9), ha='center', fontsize=8, color='#c0392b')

    # 上下留边距，否则最高点的标注会被裁掉
    for ax in (ax1, ax2):
        lo, hi = ax.get_ylim()
        pad = (hi - lo) * 0.12
        ax.set_ylim(lo - pad, hi + pad * 1.4)

    ax1.set_title('步数消融：固定验证集（10 张）上的损失随训练步数变化', fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out)
    print(f'\n已存 {args.out}')


if __name__ == '__main__':
    main()
