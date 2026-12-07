# -*- coding: utf-8 -*-
"""B 组管线冒烟测试：只验证「能加载 + 能出图」，用 CPU、64px、1 步，不占显存"""
import os, sys, time
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from PIL import Image
from sd_controlnet import canny

t0 = time.time()
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
print(f'import diffusers 用时 {time.time()-t0:.1f}s', flush=True)

try:
    import diffusers
    print('diffusers', diffusers.__version__)
    import transformers
    print('transformers', transformers.__version__)
except Exception as e:
    print('版本读取失败', e)

t0 = time.time()
cn = ControlNetModel.from_pretrained('lllyasviel/control_v11p_sd15_canny',
                                    torch_dtype=torch.float32)
print(f'ControlNet 加载 {time.time()-t0:.1f}s', flush=True)

t0 = time.time()
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    'stable-diffusion-v1-5/stable-diffusion-v1-5', controlnet=cn,
    torch_dtype=torch.float32, safety_checker=None, variant='fp16')
print(f'SD 加载 {time.time()-t0:.1f}s', flush=True)

pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

img = Image.open(sys.argv[1] if len(sys.argv) > 1 else '../测试图/0001.jpg')
img = img.convert('RGB').resize((64, 64))
edge = canny(img)
print('线稿尺寸', edge.size, flush=True)

t0 = time.time()
out = pipe(prompt='anime illustration, flat color, clean lineart',
           negative_prompt='photo, blurry',
           image=edge, num_inference_steps=1, guidance_scale=7.0,
           controlnet_conditioning_scale=1.0,
           generator=torch.Generator(device='cpu').manual_seed(0)).images[0]
print(f'1 步推理 {time.time()-t0:.1f}s, 输出尺寸 {out.size}', flush=True)
out.save(os.path.join(os.path.dirname(__file__), '..', 'runs', '_pick', 'sd_smoke_64.png'))
print('管线可用')
