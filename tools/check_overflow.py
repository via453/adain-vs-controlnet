"""诊断 A 组输出的"浮白斑"：是过冲（out>1 被硬 clamp）还是别的原因。

背景：Decoder 的最后一层是裸 Conv2d，没有 tanh/sigmoid，训练时 `out` 从未被约束到 [0,1]。
训练 loss 走的是 `net.encoder(normalize_batch(out))`，对 [0,1] 之外的值同样能算，
所以模型没有任何动力把输出压在范围内。推理时 `stylize.py` 用 `.clamp(0,1)` 硬截，
所有 >1 的像素被压成 1.0 —— 成片的平顶白。

本脚本量化三件事，用来确认或推翻这个诊断：
1. 过冲规模：min / max / 分位数 / >1 占比 / <0 占比
2. 空间形态：>1 的像素是弥散在高光区（过冲），还是呈周期网格（上采样伪影）
3. 分位拉伸能否消掉白斑（能消掉 => 白斑确实来自截断，而不是纹理想画成那样）

用法：python tools/check_overflow.py
"""
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(ROOT)

from model import CONTENT_LAYER, StyleNet, adain, calc_mean_std, normalize_batch  # noqa: E402

CKPT = 'runs/final512/ckpt_40000.pt'
SIZE = 512
IMGS = ['测试图/0001.jpg', '测试图/0005.jpg', '测试图/0008.jpg']
REFS = [('a6', '../风格集/按用途分组/A组参考图/a6_001.jpg'),
        ('kb_001', '../风格集/海岛千本原图/kb_001.jpg')]
OUT = 'runs/_overflow'
os.makedirs(OUT, exist_ok=True)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    net = StyleNet(width=ck.get('args', {}).get('width', 128))
    net.decoder.load_state_dict(ck['decoder'])
    net.to(dev).eval()
    print(f'载入 {CKPT}（第 {ck.get("step")} 步）| 设备 {dev}\n')

    tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor()])

    print(f"{'图/参考':16s}{'min':>8s}{'p99':>7s}{'max':>7s}{'>1 占比':>9s}{'<0 占比':>9s}{'过冲与原图亮部相关':>20s}")
    print('-' * 78)

    panels = []
    for tag, ref in REFS:
        s_img = tf(Image.open(ref).convert('RGB')).unsqueeze(0).to(dev)
        s_feats = net.encoder(normalize_batch(s_img))
        s_mean, s_std = calc_mean_std(s_feats[CONTENT_LAYER])

        for p in IMGS:
            c = tf(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
            with torch.no_grad():
                c_feat = net.encoder(normalize_batch(c))[CONTENT_LAYER]
                mixed = adain(c_feat, s_mean, s_std)      # alpha = 1.0，最坏情况
                out = net.decoder(mixed)                   # 不 clamp，看原始分布
            o = out[0].permute(1, 2, 0).cpu().numpy()
            over = (o > 1.0).mean()
            under = (o < 0.0).mean()
            # 过冲像素是否集中在原图亮部（高光过冲）还是均匀分布
            lum = c[0].mean(0).cpu().numpy()
            hi_mask = o.max(2) > 1.0
            corr = 0.0
            if hi_mask.sum() > 100:
                corr = float(np.corrcoef(lum.ravel(), hi_mask.astype(np.float32).ravel())[0, 1])
            print(f'{os.path.basename(p)[:-4]}/{tag:8s}{o.min():>8.3f}{np.quantile(o,0.99):>7.3f}'
                  f'{o.max():>7.3f}{over*100:>8.2f}%{under*100:>8.2f}%{corr:>20.3f}')

            # 掩码图：>1 标红
            vis = np.clip(o, 0, 1).copy()
            m = o.max(2) > 1.0
            vis[m] = [1, 0, 0]
            panels.append((f'{os.path.basename(p)[:-4]}/{tag}', vis))

            # 分位拉伸
            flat = out.flatten()
            lo = torch.quantile(flat, 0.01)
            hi = torch.quantile(flat, 0.99)
            st = ((out - lo) / (hi - lo)).clamp(0, 1)
            Image.fromarray((np.clip(o, 0, 1) * 255).astype(np.uint8)).save(
                f'{OUT}/hard_{os.path.basename(p)[:-4]}_{tag}.png')
            Image.fromarray((st[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                f'{OUT}/stretch_{os.path.basename(p)[:-4]}_{tag}.png')

    # 过冲掩码三联
    cell = 340
    sheet = Image.new('RGB', (cell * len(panels), cell + 18), 'white')
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    for i, (t, v) in enumerate(panels):
        sheet.paste(Image.fromarray((v * 255).astype(np.uint8)).resize((cell, cell)), (i * cell, 0))
        d.text((i * cell + 4, cell + 3), t + '（红=out>1）', fill='black')
    sheet.save(f'{OUT}/overflow_mask.jpg', quality=92)
    print(f'\n掩码图 -> {OUT}/overflow_mask.jpg')
    print(f'硬截断/拉伸对比 -> {OUT}/hard_*.png  vs  {OUT}/stretch_*.png')


if __name__ == '__main__':
    main()
