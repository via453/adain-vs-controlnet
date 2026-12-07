"""B 组第三条路线：img2img（以原图为底稿重绘，而不是靠 Canny 轮廓）。

和 ControlNet 路线的区别：
- ControlNet：Canny 只给"稀疏的边缘"，SD 要在边缘之间**猜内容**——所以人脸会崩、猫会换花色、
  人会从正面变背影。结构信息在提取边缘那一步就丢了大半。
- img2img：**原图本身就是底稿**，SD 在潜空间加噪到 `strength` 比例后重绘。
  结构信息是连续的、完整的，理论上"改画风但保住内容"要稳得多。

代价：img2img 对结构的保留是"软"的（靠 denoise 比例），不像 ControlNet 那样能指定"必须沿这条线画"。
denoise 太低（0.3）= 风格没进来；太高（0.6+）= 结构开始漂。所以要先扫 strength。

用法：
  python src/sd_img2img.py --content 测试图 --strength 0.45 --out outputs/sd_i2i
  python src/sd_img2img.py --content 测试图/0001.jpg --strength 0.45 --lora lora_a6_content/checkpoint-300
"""
import argparse
import os
import time

import torch
from PIL import Image


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--content', required=True, help='图片路径或目录')
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--steps', type=int, default=28)
    p.add_argument('--cfg', type=float, default=5.0)
    p.add_argument('--strength', type=float, default=0.45,
                   help='重绘比例。0.3 风格弱、0.45 平衡、0.6+ 结构开始漂')
    p.add_argument('--prompt', default=(
        'a6style, flat color illustration, bold outline, saturated solid background, '
        'flat color fill, poster style, clean shapes'))
    p.add_argument('--negative', default=(
        'photo, realistic, 3d render, blurry, messy lines, oversaturated, '
        'text, watermark, low quality'))
    p.add_argument('--lora', default='', help='LoRA 目录；空=不加')
    p.add_argument('--captions', default='', help='TSV: 文件名前缀<TAB>内容描述')
    p.add_argument('--suffix', default='_i2i')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto')
    p.add_argument('--out', required=True)
    return p.parse_args()


def main():
    args = parse()
    dev = 'cuda' if (args.device in ('auto', 'cuda') and torch.cuda.is_available()) else 'cpu'
    dtype = torch.float16 if dev == 'cuda' else torch.float32

    from diffusers import StableDiffusionImg2ImgPipeline

    print('加载 SD1.5（img2img）...')
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        'stable-diffusion-v1-5/stable-diffusion-v1-5',
        torch_dtype=dtype, safety_checker=None,
        variant='fp16' if dtype == torch.float16 else None)
    pipe.to(dev)
    if dev == 'cuda':
        pipe.enable_attention_slicing()
    if args.lora:
        print('加载 LoRA:', args.lora)
        pipe.load_lora_weights(args.lora)
        pipe.fuse_lora()

    caps = {}
    if args.captions and os.path.exists(args.captions):
        for line in open(args.captions, encoding='utf-8'):
            k, _, v = line.strip().partition('\t')
            if k and v:
                caps[k.strip()] = v.strip()

    files = ([args.content] if os.path.isfile(args.content)
             else sorted(f for f in os.listdir(args.content)
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))))
    if isinstance(files, list) and files and not os.path.isabs(files[0]) and os.path.isdir(args.content):
        files = [os.path.join(args.content, f) for f in files]

    os.makedirs(args.out, exist_ok=True)
    print(f'{len(files)} 张 | strength {args.strength} | cfg {args.cfg} | LoRA {args.lora or "无"}')
    t0 = time.time()

    for i, f in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(f))[0]
        img = Image.open(f).convert('RGB').resize((args.size, args.size))
        prompt = args.prompt
        if stem in caps:
            prompt = f"{args.prompt}, {caps[stem]}"
        g = torch.Generator('cpu').manual_seed(args.seed)
        out = pipe(prompt=prompt, negative_prompt=args.negative, image=img,
                   strength=args.strength, num_inference_steps=args.steps,
                   guidance_scale=args.cfg, generator=g).images[0]
        name = f'{stem}{args.suffix}.png'
        out.save(os.path.join(args.out, name))
        print(f'  [{i}/{len(files)}] {name} | {prompt[:60]}')

    print(f'完成，{time.time() - t0:.0f} 秒，输出在 {args.out}')


if __name__ == '__main__':
    main()
