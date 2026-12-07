# -*- coding: utf-8 -*-
"""B 组参数诊断：同一张图跑几种配置，看结构保持度。

要分开验证的两个变量：
  1) 提示词里有没有**内容锚点**（"a man and an elephant" 这类名词）
     —— 原提示词只有风格词，SD 会自行发明内容，ControlNet 兜不住
  2) Canny 阈值 —— 100/200 在照片上只出稀疏轮廓；自适应阈值（按中位数）出更多边缘

用法：
    python tools/test_sd_config.py --content 测试图/0002.jpg
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import numpy as np
import torch
from PIL import Image, ImageDraw

STYLE = ('minimalist flat-color shoujo webtoon illustration, extremely thin brown lineart, '
         'pale mint cream and teal flat fills, no shading gradients, tiny yellow starbursts, '
         'thin gold light streaks, delicate hand-drawn manga aesthetic, high-key airy')
NEG = ('photo, photorealistic, 3d render, dark, heavy shadows, dense detail, '
       'oversaturated, blurry, low quality, text, watermark')
ANCHOR = 'a photograph of a group of people playing baseball in a park'


def canny_fixed(img, low=100, high=200):
    import cv2
    arr = cv2.Canny(np.array(img.convert('RGB')), low, high)
    return Image.fromarray(arr).convert('RGB')


def canny_auto(img):
    """按中位数自适应阈值，照片上能得到更多边缘。"""
    import cv2
    g = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2GRAY)
    med = float(np.median(g))
    lo = int(max(0, 0.66 * med))
    hi = int(min(255, 1.33 * med))
    arr = cv2.Canny(g, lo, hi)
    return Image.fromarray(arr).convert('RGB')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--content', default='测试图/0002.jpg')
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--steps', type=int, default=25)
    p.add_argument('--out', default='runs/_pick/sd_config_test.jpg')
    args = p.parse_args()

    device = 'cpu'
    dtype = torch.float32
    from diffusers import (StableDiffusionControlNetPipeline, ControlNetModel,
                           UniPCMultistepScheduler)

    controlnet = ControlNetModel.from_pretrained(
        'lllyasviel/control_v11p_sd15_canny', torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        'stable-diffusion-v1-5/stable-diffusion-v1-5', controlnet=controlnet,
        torch_dtype=dtype, safety_checker=None)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)

    img = Image.open(args.content).convert('RGB').resize((args.size, args.size))

    cases = [
        ('基线:无锚点+固定阈值', canny_fixed(img), STYLE, 7.0),
        ('无锚点+自适应阈值', canny_auto(img), STYLE, 7.0),
        ('有锚点+固定阈值', canny_fixed(img), f'{ANCHOR}, {STYLE}', 7.0),
        ('有锚点+自适应阈值', canny_auto(img), f'{ANCHOR}, {STYLE}', 7.0),
    ]

    keep = [Image.open(args.content).convert('RGB').resize((args.size, args.size))]
    labels = ['原图']
    for i, (label, edge, prompt, cfg) in enumerate(cases):
        print(f'[{i+1}/{len(cases)}] {label}', flush=True)
        gen = torch.Generator(device='cpu').manual_seed(0)
        out = pipe(prompt=prompt, negative_prompt=NEG, image=edge,
                   num_inference_steps=args.steps, guidance_scale=cfg,
                   controlnet_conditioning_scale=1.0, generator=gen).images[0]
        keep.append(out)
        labels.append(label)

    cols = len(keep)
    bar = 34
    sheet = Image.new('RGB', (args.size * cols, args.size + bar), 'white')
    d = ImageDraw.Draw(sheet)
    for i, (im, lb) in enumerate(zip(keep, labels)):
        sheet.paste(im.convert('RGB').resize((args.size, args.size)), (i * args.size, 0))
        d.text((i * args.size + 6, args.size + 8), f'{i}: {lb}', fill='black')
    sheet.save(args.out, quality=92)
    print('已存', args.out, sheet.size)


if __name__ == '__main__':
    main()
