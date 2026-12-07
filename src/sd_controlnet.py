# -*- coding: utf-8 -*-
"""
B 组：Stable Diffusion + ControlNet（通用大模型 + 结构控制）

思路：
    照片 --Canny 边缘--> 线稿（锁住轮廓）
                          ↓
                     SD1.5 + ControlNet(canny) + 提示词
                          ↓
                      风格化结果

和 A 组（AdaIN）的关键差别：
    A 组：画法由「你自己训的模型」决定，结构没有显式约束
    B 组：结构由 ControlNet 锁死，画法由「现成大模型 + 提示词」决定

安装（3060 机器上）：
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    pip install diffusers transformers accelerate opencv-python

运行：
    python src/sd_controlnet.py --content 某张照片.jpg --prompt "anime style, flat color, low saturation" --out outputs/sd

国内下载 HuggingFace 模型可能很慢或被墙，脚本已默认走 hf-mirror 镜像。
第一次运行会下载：SD1.5 约 4 GB + ControlNet canny 约 1.4 GB。
"""
import argparse
import os
import sys

# 必须在导入 diffusers 之前设，否则不生效
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--content', required=True, help='一张图或一个文件夹')
    # 主表用的风格是 OOD 的 风格候选/目光所及/image_006.jpg（A 组训练时一张都没见过）。
    # 提示词按该图可直接观察到的特征逐条提炼：
    #   约八成留白      → dominant white negative space
    #   极细棕色描线    → extremely thin brown lineart
    #   平涂无渐变      → flat cel fills, no shading gradients
    #   粉彩薄荷/米白/青绿 → pale mint, cream, teal
    #   金色星芒与细光带 → tiny yellow starbursts, thin gold light streaks
    #   条漫/网络漫画旨趣 → shoujo webtoon illustration
    # 附表用的 in-domain 风格（风格集/海岛千本原图/kb_001.jpg）提示词：
    #   'delicate watercolor shoujo illustration, pale pastel palette, high-key soft lighting,
    #    thin fine ink outlines, blurred watercolor bleeding edges,
    #    scattered vivid red blue yellow blossoms, ethereal airy atmosphere'
    # 不等价之处：A 组拿到完整像素统计，B 组只拿到文字，文字无法表达构图与留白的具体分布。
    # 报告 5.1.1 节成对贴出图与提示词，由读者判断。
    # 默认提示词对应主表参考图 风格集/文章2/a2_001.jpg（青蓝水彩，单色系、满幅上色）。
    # 逐条对应可见特征：青蓝水洗 → teal/cobalt washes；米白纸底 → warm cream paper；
    # 松散笔触 → loose brush strokes；轻墨线 → light ink outlines。
    #
    # 另外两套提示词（做参考图适配性对比时用命令行覆盖，不设默认）：
    #   副表 image_011（金黄+深蓝双色漫画）：
    #     'bold comic illustration, golden yellow and deep navy palette, radial speed lines,
    #      high contrast flat colors, dark ink shadows'
    #   失败案例 image_006（94.6% 纯白的线稿）：
    #     'minimalist flat-color shoujo webtoon illustration, extremely thin brown lineart,
    #      dominant white negative space, pale mint cream and teal flat fills,
    #      tiny yellow starbursts, delicate hand-drawn manga aesthetic, high-key airy'
    p.add_argument('--prompt',
                   default='soft watercolor illustration, teal and cobalt blue washes, '
                           'warm cream paper background, loose expressive brush strokes, '
                           'light ink outlines, gently mottled pigment texture',
                   help='风格提示词，B 组的"风格"靠这个 + ControlNet 决定')
    p.add_argument('--negative',
                   default='photo, photorealistic, 3d render, dark, heavy shadows, '
                           'oversaturated, blurry, low quality, text, watermark')
    p.add_argument('--size', type=int, default=512,
                   help='SD1.5 的原生分辨率是 512。上 768/1024 会出现重复主体、多头多手，'
                        '做 A/B 对照请用 512')
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--cfg', type=float, default=5.0,
                   help='引导强度。ControlNet 官方推荐 4.5-6.0；'
                        '实测 7.0 会让提示词压过 ControlNet，局部结构崩坏、色彩失控')
    p.add_argument('--control', type=float, default=1.0, help='ControlNet 强度，1.0 完全听话')
    p.add_argument('--canny', default='auto', choices=['auto', 'fixed'],
                   help='auto=按中位数自适应阈值（照片上边缘更密，结构更稳）；'
                        'fixed=固定 100/200（老做法，实测照片上会丢结构）')
    p.add_argument('--captions', default='',
                   help='每个内容图一句中性内容描述（TSV: 文件名前缀<TAB>描述）。'
                        '给了就拼成 "<内容描述>, <风格提示词>"。'
                        '原因：A 组直接拿到照片，B 组只有文字这一条内容通道，'
                        '只给风格词 SD 会自行发明内容，ControlNet 兜不住。'
                        '风格部分全程固定，内容描述只描述"有什么"，不描述"什么风格"')
    p.add_argument('--lora', default='', help='可选：某个 LoRA 的路径或 HF 仓库名')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--sd-model', default='stable-diffusion-v1-5/stable-diffusion-v1-5',
                   help='SD1.5 仓库名。旧的 runwayml/stable-diffusion-v1-5 已下架，'
                        '镜像上靠重定向才能用，别依赖它')
    p.add_argument('--control-model', default='lllyasviel/control_v11p_sd15_canny')
    p.add_argument('--slicing', action='store_true', help='显存不够时打开，用时间换显存')
    p.add_argument('--device', default='auto',
                   help='auto / cuda / cpu。auto 有 CUDA 就走 CUDA；'
                        'A 组训练占着显存时用 cpu 跑，别去抢')
    p.add_argument('--out', default='outputs/sd')
    return p.parse_args()


def canny(img: Image.Image, mode: str = 'auto', low=100, high=200) -> Image.Image:
    """用 OpenCV 提边缘，得到 ControlNet 需要的"线稿"。

    mode='fixed'：老做法，固定阈值 100/200。在照片上只出很稀疏的轮廓，
        ControlNet 约束不足，SD 会自己发明内容（实测大象头部会熔成色块）。
    mode='auto'：按灰度中位数自适应阈值，照片上能得到明显更多的边缘。
    """
    import cv2
    if mode == 'fixed':
        arr = cv2.Canny(np.array(img.convert('RGB')), low, high)
        return Image.fromarray(arr).convert('RGB')
    gray = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2GRAY)
    med = float(np.median(gray))
    lo = int(max(0, 0.66 * med))
    hi = int(min(255, 1.33 * med))
    arr = cv2.Canny(gray, lo, hi)
    return Image.fromarray(arr).convert('RGB')


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    print(f'设备: {device} | 尺寸 {args.size} | 步数 {args.steps}')

    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler

    print(f'SD 仓库: {args.sd_model}')
    controlnet = ControlNetModel.from_pretrained(
        args.control_model, torch_dtype=dtype)
    # fp16 变体只下 2 GB 而不是 4 GB；仓库没提供这个变体就退回完整权重
    try:
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            args.sd_model, controlnet=controlnet, torch_dtype=dtype,
            safety_checker=None, variant='fp16' if dtype == torch.float16 else None)
    except Exception as e:
        print(f'  fp16 变体不可用（{type(e).__name__}），改用完整权重')
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            args.sd_model, controlnet=controlnet, torch_dtype=dtype,
            safety_checker=None)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if args.lora:
        print('加载 LoRA:', args.lora)
        pipe.load_lora_weights(args.lora)
        pipe.fuse_lora()

    pipe = pipe.to(device)
    if args.slicing:
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
    # 生成器固定在 CPU 上，保证同一 seed 在不同设备可复现


    files = [args.content] if os.path.isfile(args.content) else sorted(
        os.path.join(args.content, f) for f in os.listdir(args.content)
        if f.lower().endswith(('.jpg', '.jpeg', '.png')))

    # 内容描述表：文件名前缀 -> 一句中性描述
    caps = {}
    if args.captions:
        with open(args.captions, encoding='utf-8') as fh:
            for line in fh:
                if '\t' in line:
                    k, v = line.rstrip('\n').split('\t', 1)
                    caps[k.strip()] = v.strip()
        print(f'载入内容描述 {len(caps)} 条')

    for i, f in enumerate(files, 1):
        side = max(256, args.size // 8 * 8)
        img = Image.open(f).convert('RGB').resize((side, side))
        edge = canny(img, args.canny)

        stem = os.path.splitext(os.path.basename(f))[0]
        cap = caps.get(stem, '')
        prompt = f'{cap}, {args.prompt}' if cap else args.prompt

        gen = torch.Generator(device='cpu').manual_seed(args.seed)
        out = pipe(
            prompt=prompt,
            negative_prompt=args.negative,
            image=edge,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg,
            controlnet_conditioning_scale=args.control,
            generator=gen,
        ).images[0]

        name = stem
        out.save(os.path.join(args.out, f'{name}_sd.png'))
        edge.save(os.path.join(args.out, f'{name}_edge.png'))
        print(f'  [{i}/{len(files)}] {name}_sd.png  | {cap if cap else "(无内容描述)"}')

    print('完成，输出在', args.out)


if __name__ == '__main__':
    main()
