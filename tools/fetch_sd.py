# -*- coding: utf-8 -*-
"""预先下载 B 组权重到本地 HF 缓存（不占显存，可在训练同时进行）"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import snapshot_download

IGNORE = ["*.ckpt", "*.bin", "*.onnx", "*.msgpack", "*.h5", "*.ot",
          "safety_checker/*", "*.png", "*.jpg", "*.jpeg", "*.gif"]

for repo in ["stable-diffusion-v1-5/stable-diffusion-v1-5",
             "lllyasviel/control_v11p_sd15_canny"]:
    print(f"=== {repo} ===", flush=True)
    p = snapshot_download(repo_id=repo, ignore_patterns=IGNORE,
                          max_workers=4, resume_download=True)
    print("已就位:", p, flush=True)
print("全部完成")
