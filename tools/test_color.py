"""B 组色彩控制的三组配置对照（只跑一张图，用于定参数）。

背景：CFG 从 7.0 降到 5.0 后结构不再崩坏，但色彩仍偏离参考图（青蓝水彩的参考图却出了橙红撞色）。
怀疑是 SD1.5 对"teal and cobalt blue washes"这类描述遵循不足，需要用负向提示词压制暖色。
本脚本一次加载管线、跑三组配置，省掉重复加载的 30 秒。

用法（训练结束后 GPU 空出时）：
  HF_HUB_OFFLINE=1 python tools/test_color.py --content 测试图/0001.jpg
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STYLE_A = ('soft watercolor illustration, teal and cobalt blue washes, '
           'warm cream paper background, loose expressive brush strokes, '
           'light ink outlines, gently mottled pigment texture')
NEG_BASE = ('photo, photorealistic, 3d render, dark, heavy shadows, '
            'oversaturated, blurry, low quality, text, watermark')
NEG_WARM = (NEG_BASE + ', orange, red, yellow, warm tones, magenta, colorful')

CONFIGS = [
    ('1 默认：只描述青蓝，无颜色抑制', STYLE_A, NEG_BASE),
    ('2 默认描述 + 负向抑制暖色', STYLE_A, NEG_WARM),
    ('3 强约束：only blue and gray tones', 
     'monochrome blue watercolor painting, cyanotype, only blue and gray tones, '
     'soft wash on textured paper, light ink outlines', NEG_WARM),
]


def canny_auto(img):
    import cv2
    g = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2GRAY)
    med = float(np.median(g))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    return Image.fromarray(cv2.Canny(g, lo, hi)).convert('RGB')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--content', default='测试图/0001.jpg')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--cfg', type=float, default=5.0)
    ap.add_argument('--out', default='runs/_pick/color_cfg.jpg')
    args = ap.parse_args()

    os.chdir(ROOT)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    print(f'设备 {device}')

    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    cn = ControlNetModel.from_pretrained('lllyasviel/control_v11p_sd15_canny', torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        'stable-diffusion-v1-5/stable-diffusion-v1-5', controlnet=cn,
        torch_dtype=dtype, safety_checker=None,
        variant='fp16' if dtype == torch.float16 else None)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    img = Image.open(args.content).convert('RGB').resize((args.size, args.size))
    edge = canny_auto(img)

    # 内容描述：与主流程一致，从 _caption.tsv 读
    stem = os.path.splitext(os.path.basename(args.content))[0]
    prompt_head = ''
    tsv = os.path.join(ROOT, '测试图', '_caption.tsv')
    if os.path.exists(tsv):
        for line in open(tsv, encoding='utf-8'):
            k, _, v = line.strip().partition('\t')
            if k.strip() == stem and v.strip():
                prompt_head = v.strip() + ', '
    print(f'内容描述: {prompt_head or "(无)"}')

    outs = []
    for name, style, neg in CONFIGS:
        g = torch.Generator('cpu').manual_seed(0)
        im = pipe(prompt=prompt_head + style, negative_prompt=neg, image=edge,
                  num_inference_steps=args.steps, guidance_scale=args.cfg,
                  controlnet_conditioning_scale=1.0, generator=g).images[0]
        outs.append(im)
        print(f'  完成 {name}')

    cell = args.size
    sheet = Image.new('RGB', (cell * 4, cell + 18), 'white')
    sheet.paste(img, (0, 0))
    for i, im in enumerate(outs, 1):
        sheet.paste(im, (i * cell, 0))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(['原图'] + [c[0] for c in CONFIGS]):
        d.text((i * cell + 6, cell + 3), t, fill='black')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sheet.save(args.out, quality=92)
    print('已存', args.out)


if __name__ == '__main__':
    main()
