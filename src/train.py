# -*- coding: utf-8 -*-
"""
训练 AdaIN 风格迁移

用法（ada512 环境）：
    python src/train.py --steps 200                 # 冒烟测试，几分钟，先看 loss 降不降
    python src/train.py --steps 4000 --out runs/a   # 正式训练

损失：
    L = L_content + style_weight * L_style
    L_content = || Encoder(输出)[relu4_1] - t ||^2      t 是 AdaIN 后的目标特征
    L_style   = Σ_l ( ||μ(Encoder(输出)_l) - μ(风格)_l||^2
                   + ||σ(Encoder(输出)_l) - σ(风格)_l||^2 )

设备：
    有 CUDA 就整条链（编码器/解码器/风格缓存/输入）都在 GPU 上，否则退回 CPU。
    AMP（自动混合精度）在 CUDA 上默认开启：前向用 fp16、损失在 fp32 里算，
    显存约省一半、速度约快一倍。数值不稳时加 --no-amp 关掉。
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import StyleNet, STYLE_LAYERS, CONTENT_LAYER, normalize_batch, calc_mean_std
from data import ContentDataset, list_images, build_style_cache, sample_style

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA = os.path.join(ROOT, '数据', 'coco_val2017', 'val2017')
STYLE_DIRS = [
    os.path.join(ROOT, '风格集', '海岛千本原图'),
    os.path.join(ROOT, '风格集', '浮世绘'),
    os.path.join(ROOT, '风格集', '文章2'),
    os.path.join(ROOT, '风格集', '搜索补充'),
    os.path.join(ROOT, '相册钟爱', 'Camera_1040g0k0321pi77vjms105our7n89gl2sjso4等50项文件'),
    os.path.join(ROOT, '相册钟爱', 'EB85B1213B76E5320BFB3B989F82F165等46项文件'),
]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--size', type=int, default=256, help='训练分辨率；CPU 慢可以降到 128')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--steps', type=int, default=4000, help='总训练步数（不是 epoch）')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--style-weight', type=float, default=10.0, help='λ，越大风格越浓')
    p.add_argument('--overshoot-weight', type=float, default=0.0,
                   help='输出过冲惩罚系数（方案 B）。decoder 无输出约束，实测推理时 1-10%% 的像素 '
                        'out>1、少量 out<0，被 clamp 成平顶白斑/黑斑。给一个惩罚项让模型自己学会收住。'
                        '0 = 关闭（旧行为）。建议 5-10 起步')
    p.add_argument('--width', type=int, default=128, help='解码器宽度，越小越快')
    p.add_argument('--val-n', type=int, default=200, help='留出多少张内容图做验证')
    p.add_argument('--sample-every', type=int, default=200, help='每多少步存一次效果图')
    p.add_argument('--out', type=str, default='runs/adain')
    p.add_argument('--resume', type=str, default='')
    p.add_argument('--device', type=str, default='auto', help='auto / cuda / cpu')
    p.add_argument('--no-amp', action='store_true', help='关掉混合精度（默认 GPU 上开启）')
    p.add_argument('--workers', type=int, default=4, help='DataLoader 进程数，Windows 上 0 也可以')
    return p.parse_args()


def pick_device(arg):
    if arg == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return arg


def style_loss(feats_out, style_stats):
    """风格损失：逐层比较均值与标准差。"""
    loss = 0.0
    for l in STYLE_LAYERS:
        m_out, s_out = calc_mean_std(feats_out[l])
        m_s, s_s = style_stats[l]
        loss = loss + nn.functional.mse_loss(m_out.float(), m_s.float()) \
                    + nn.functional.mse_loss(s_out.float(), s_s.float())
    return loss


@torch.no_grad()
def save_samples(net, content_batch, cache, step, out_dir, n=4):
    """存一张对比图：原图 / 四种风格。"""
    from torchvision.utils import save_image
    net.eval()
    c = content_batch[:n]
    rows = [c]
    total = cache[STYLE_LAYERS[0]][0].shape[0]
    # 关键是"等距取"，不能取前 4 张 —— 前几张往往来自同一个文件夹、同一作者，
    # 出来的四行会几乎一样，看不出风格差异
    picks = [int(total * k / 4) for k in range(4)]
    for j in picks:
        idx = torch.full((c.shape[0],), j, dtype=torch.long, device=c.device)
        st = sample_style(cache, idx)
        out, _ = net(c, st[CONTENT_LAYER][0], st[CONTENT_LAYER][1])
        rows.append(out.clamp(0, 1))
    grid = torch.cat(rows, dim=0)
    save_image(grid, os.path.join(out_dir, f'step_{step:05d}.jpg'), nrow=c.shape[0])
    net.train()


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)

    device = pick_device(args.device)
    use_amp = (device == 'cuda') and not args.no_amp
    if device == 'cuda':
        torch.cuda.manual_seed_all(0)
        print(f'设备: {torch.cuda.get_device_name(0)} '
              f'({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB) '
              f'| AMP: {"on" if use_amp else "off"}')
    else:
        print('设备: CPU（会很慢，只适合冒烟测试）')

    content_files = list_images(DATA)
    style_files = list_images(*STYLE_DIRS)
    print(f'内容图 {len(content_files)} 张 | 风格图 {len(style_files)} 张')
    if not content_files:
        raise SystemExit(f'没找到内容图，检查路径：{DATA}')
    if not style_files:
        raise SystemExit('没找到风格图，检查 风格集/ 目录')

    # 验证集按"原图"划分，绝不能和训练集重叠
    val_files = content_files[:args.val_n]
    train_files = content_files[args.val_n:]

    train_ds = ContentDataset(train_files, args.size, train=True)
    val_ds = ContentDataset(val_files, args.size, train=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          drop_last=True, num_workers=args.workers,
                          pin_memory=(device == 'cuda'),
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=0)

    net = StyleNet(width=args.width).to(device)
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        try:
            ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        except TypeError:          # 老版本 torch 没有 weights_only 参数
            ckpt = torch.load(args.resume, map_location='cpu')
        net.decoder.load_state_dict(ckpt['decoder'])
        start_step = ckpt.get('step', 0)
        print(f'从 {args.resume} 续训，已到第 {start_step} 步')

    # 风格统计量只算一次（放在 device 上，和特征同设备）
    print('正在计算风格统计量（只算一次）...')
    t0 = time.time()
    cache = build_style_cache(net.encoder, style_files, size=args.size, device=device)
    print(f'完成，用时 {time.time() - t0:.1f}s，风格数 {cache[CONTENT_LAYER][0].shape[0]}')

    # 只优化解码器；编码器参数 requires_grad=False
    opt = torch.optim.Adam(net.decoder.parameters(), lr=args.lr)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)   # torch >= 2.3
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    val_iter = iter(val_dl)
    net.train()
    step = start_step
    t_start = time.time()

    while step < args.steps:
        for content in train_dl:
            step += 1
            content = content.to(device, non_blocking=True)
            # 每个样本随机配一张风格图（论文里的 style swap 技巧）
            idx = torch.randint(0, len(style_files), (content.shape[0],), device=device)
            st = sample_style(cache, idx)

            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                out, t = net(content, st[CONTENT_LAYER][0], st[CONTENT_LAYER][1])
                feats_out = net.encoder(normalize_batch(out))

            # 损失统一在 fp32 里算，避免 fp16 下均值方差的精度抖动
            l_content = nn.functional.mse_loss(feats_out[CONTENT_LAYER].float(), t.float())
            l_style = style_loss(feats_out, st)
            loss = l_content + args.style_weight * l_style

            # 方案 B：输出过冲惩罚。前向不加约束，只让"越界"付代价——
            # 比 straight-through clamp 有效（后者反向不传约束，out 会一直外漂），
            # 也比改结构的 tanh 更分离变量（这里只动了 loss，模型结构没变）。
            l_over = torch.zeros((), device=device)
            if args.overshoot_weight > 0:
                of = out.float()
                l_over = (nn.functional.relu(of - 1.0).pow(2).mean()
                          + nn.functional.relu(-of).pow(2).mean())
                loss = loss + args.overshoot_weight * l_over

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            if step % 20 == 0:
                speed = (time.time() - t_start) / max(1, step - start_step)
                left = (args.steps - step) * speed
                msg = (f'step {step:5d} | over {l_over.item():.5f} | content {l_content.item():.4f} '
                       f'| style {l_style.item():.4f} | {speed:.3f}s/step '
                       f'| 剩余 {left/60:.0f} 分钟')
                if device == 'cuda':
                    msg += f' | 显存 {torch.cuda.max_memory_allocated()/1024**3:.1f}G'
                print(msg, flush=True)

            if step % args.sample_every == 0:
                try:
                    vb = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_dl)
                    vb = next(val_iter)
                save_samples(net, vb.to(device), cache, step, args.out)
                torch.save({'decoder': net.decoder.state_dict(), 'step': step,
                            'args': vars(args)},
                           os.path.join(args.out, 'last.pt'))

            if step >= args.steps:
                break

    torch.save({'decoder': net.decoder.state_dict(), 'step': step, 'args': vars(args)},
               os.path.join(args.out, 'last.pt'))
    print(f'训练结束，共 {step} 步，用时 {(time.time()-t_start)/60:.1f} 分钟')
    print(f'权重在 {os.path.join(args.out, "last.pt")}')


if __name__ == '__main__':
    main()
