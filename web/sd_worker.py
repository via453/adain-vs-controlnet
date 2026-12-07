"""常驻的 B 组推理 worker（在 sdtest 环境运行，pipeline 只加载一次）。

为什么需要它：`sd_controlnet.py` 每次启动都要重新加载 2.66 GB 权重（约 12 秒），
演示时每张图都等 19 秒体验很差。这个 worker 常驻内存，首次 12 秒、之后每张约 4 秒。

通信：从 stdin 读一行 JSON，向 stdout 写一行 JSON。由 `web/server.py` 拉起并持有。
请求：{"content": 绝对路径, "prompt": str, "negative": str, "out": 输出目录, "uid": 文件名前缀,
       "lora": "" 或 "lora_a6_content/checkpoint-300"}
响应：{"ok": true, "path": 输出文件} 或 {"ok": false, "err": "..."}
"""
import json
import os
import sys
import traceback

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

SIZE = 512
_cur_lora = ''


def canny_auto(img):
    import cv2
    g = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2GRAY)
    med = float(np.median(g))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    return Image.fromarray(cv2.Canny(g, lo, hi)).convert('RGB')


def main():
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if dev == 'cuda' else torch.float32
    print(json.dumps({'ready': False, 'msg': 'loading'}), flush=True)

    cn = ControlNetModel.from_pretrained('lllyasviel/control_v11p_sd15_canny', torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        'stable-diffusion-v1-5/stable-diffusion-v1-5', controlnet=cn,
        torch_dtype=dtype, safety_checker=None,
        variant='fp16' if dtype == torch.float16 else None)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(dev)
    if dev == 'cuda':
        pipe.enable_attention_slicing()
    print(json.dumps({'ready': True, 'device': dev}), flush=True)

    global _cur_lora
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            lora = req.get('lora') or ''
            if lora != _cur_lora:
                if _cur_lora:
                    pipe.unload_lora_weights()
                if lora:
                    pipe.load_lora_weights(lora)
                    pipe.fuse_lora()
                _cur_lora = lora

            img = Image.open(req['content']).convert('RGB').resize((SIZE, SIZE))
            edge = canny_auto(img)
            g = torch.Generator('cpu').manual_seed(0)
            out = pipe(prompt=req['prompt'], negative_prompt=req.get('negative', ''),
                       image=edge, num_inference_steps=int(req.get('steps', 28)),
                       guidance_scale=float(req.get('cfg', 5.0)),
                       controlnet_conditioning_scale=1.0, generator=g).images[0]
            path = os.path.join(req['out'], f"{req['uid']}_sd.png")
            os.makedirs(req['out'], exist_ok=True)
            out.save(path)
            print(json.dumps({'ok': True, 'path': path}), flush=True)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({'ok': False, 'err': f'{type(e).__name__}: {e}'}), flush=True)


if __name__ == '__main__':
    main()
