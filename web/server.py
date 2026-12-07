"""风格迁移对照演示服务。

一个页面完成：上传图 → A 组（AdaIN）/ B 组（SD+ControlNet，可选 LoRA）各出一张 → 同时算指标。

为什么要起服务而不是纯静态页：真正的推理要 GPU，只能在本机跑。
本服务在 `ada512` 环境启动（该环境有 torch + VGG，用于算指标），
B 组推理通过 subprocess 调 `sdtest` 环境的 python（那个环境有 diffusers 0.41 + torch 2.6）。

启动：
  cd 结课项目
  C:/ProgramData/Anaconda3/envs/ada512/python.exe web/server.py
然后打开 http://127.0.0.1:8000
"""
import glob
import os
import json
import subprocess
import sys
import threading
import uuid

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from model import STYLE_LAYERS, VGGEncoder, normalize_batch  # noqa: E402
from torchvision import transforms  # noqa: E402

PY_A = 'C:/ProgramData/Anaconda3/envs/ada512/python.exe'
PY_B = 'C:/ProgramData/Anaconda3/envs/sdtest/python.exe'
# A 组可切换的两个权重：原版（无输出约束，1-10% 像素 out>1）与 A2（过冲惩罚 w=500，实测过冲降约 70%）
A_VARIANTS = {
    'orig': ('runs/final512/last.pt', 'A 原版（40k，无输出约束）'),
    'os500': ('runs/os_w500/last.pt', 'A2 续训 22k（w=500）'),
    'os500full': ('runs/final512_os500/last.pt', 'A2-full 从头 40k（w=500）'),
}
CKPT = A_VARIANTS['orig'][0]
SIZE = 512

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
app = Flask(__name__, static_folder=STATIC, static_url_path='')

# 四档参考图：前三档来自报告的三档设计，kb 是"训练见过"的对照
STYLES = {
    'ukiyoe': {
        'name': '浮世绘·赤富士（CC0，可公开）',
        'ref': '../风格集/浮世绘/ukiyoe_065.jpg',
        'thumb': 'ref_ukiyoe.jpg',
        'prompt': ('japanese ukiyo-e woodblock print, deep indigo mountain, '
                   'vermilion red clouds, cream paper sky, flat color planes, '
                   'bold black ink outlines, visible woodgrain texture'),
        'neg': 'photo, realistic, 3d render, blurry, modern, digital art, text, watermark',
        'note': '克利夫兰博物馆开放获取 CC0。A 组在这类局部色彩上会失效，B 组反而更像。',
    },
    'a6': {
        'name': '扁平色块 a6（主表）',
        'ref': '../风格集/按用途分组/A组参考图/a6_001.jpg',
        'thumb': 'ref_a6.jpg',
        'prompt': ('a6style, flat color illustration, bold outline, '
                   'saturated solid background'),
        'neg': 'photo, realistic, 3d render, blurry, messy lines, text, watermark',
        'note': '饱和 0.515、留白 0.2%。两组都能出可用结果，主表用它。',
    },
    'a5': {
        'name': '印象派水彩 a5',
        'ref': '../风格集/按用途分组/A组参考图/a5_003.jpg',
        'thumb': 'ref_a5.jpg',
        'prompt': ('loose watercolor landscape, impressionist brushwork, '
                   'bright green foliage, dappled sunlight, airy and fresh'),
        'neg': 'photo, realistic, 3d render, blurry, messy lines, text, watermark',
        'note': '水彩笔触松散。A 组擅长的类型（低频纹理 + 单峰色系）。',
    },
    'comic': {
        'name': '双色漫画 image_011',
        'ref': '../风格候选/目光所及/image_011.jpg',
        'thumb': 'ref_comic.jpg',
        'prompt': ('bold comic illustration, golden yellow and deep navy palette, '
                   'radial speed lines, high contrast flat colors, dark ink shadows'),
        'neg': 'photo, realistic, 3d render, pastel, washed out, blurry, text, watermark',
        'note': '金黄+深蓝双峰分布。A 组会把它平均成中性色——这是它的失效边界。',
    },
    'kb': {
        'name': '海岛千本 kb_001（训练见过）',
        'ref': '../风格集/海岛千本原图/kb_001.jpg',
        'thumb': 'ref_kb.jpg',
        'prompt': ('delicate watercolor shoujo illustration, pale pastel palette, '
                   'high-key soft lighting, thin fine ink outlines, '
                   'blurred watercolor bleeding edges'),
        'neg': 'photo, realistic, 3d render, dark, heavy shadows, blurry, text, watermark',
        'note': 'A 组训练时见过 102 张这类图。Gram 相对误差 0.312，明显低于 OOD。',
    },
}

_enc = None
_worker = None
_wlock = threading.Lock()


def get_worker():
    """拉起常驻的 B 组 worker（sdtest 环境），pipeline 只加载一次。"""
    global _worker
    with _wlock:
        if _worker is not None and _worker.poll() is None:
            return _worker
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_ENDPOINT='https://hf-mirror.com')
        _worker = subprocess.Popen(
            [PY_B, 'web/sd_worker.py'], cwd=ROOT, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, env=env)
        # 等加载完成（worker 会先打印 ready:false，再打印 ready:true）
        while True:
            line = _worker.stdout.readline()
            if not line:
                raise RuntimeError('B 组 worker 启动失败')
            if json.loads(line).get('ready'):
                break
        return _worker


def run_sd(req):
    w = get_worker()
    w.stdin.write(json.dumps(req) + '\n')
    w.stdin.flush()
    line = w.stdout.readline()
    if not line:
        raise RuntimeError('B 组 worker 无响应')
    return json.loads(line)


def enc():
    global _enc
    if _enc is None:
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        _enc = VGGEncoder().to(dev).eval()
    return _enc


def gram(feat):
    b, c, h, w = feat.shape
    f = feat.view(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


@torch.no_grad()
def gram_stats(p_out, p_ref):
    """返回 (相对误差, 能量比)。相对误差 = Σ‖Gout−Gref‖²/Σ‖Gref‖²"""
    e = enc()
    tf = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor()])
    dev = next(e.parameters()).device

    def feats(p):
        return e(normalize_batch(tf(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)))

    f1, f2 = feats(p_out), feats(p_ref)
    d = e1 = e2 = 0.0
    for l in STYLE_LAYERS:
        g1, g2 = gram(f1[l]), gram(f2[l])
        d += torch.mean((g1 - g2) ** 2).item()
        e1 += torch.mean(g1 ** 2).item()
        e2 += torch.mean(g2 ** 2).item()
    return d / e2, e1 / e2


def edge_mask(path):
    import cv2
    arr = np.array(Image.open(path).convert('RGB').resize((SIZE, SIZE)))
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    med = float(np.median(g))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    return cv2.Canny(g, lo, hi) > 0


def edge_iou(m0, m1):
    inter = np.logical_and(m0, m1).sum()
    union = np.logical_or(m0, m1).sum()
    return float(inter / union) if union else 0.0


def grad_corr(p1, p2):
    import cv2

    def mag(p):
        arr = np.array(Image.open(p).convert('RGB').resize((SIZE, SIZE)))
        g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        m = np.sqrt(gx ** 2 + gy ** 2).ravel()
        return m - m.mean()

    a, b = mag(p1), mag(p2)
    den = float(np.sqrt((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum() / den) if den else 0.0


@app.get('/')
def index():
    return send_from_directory(STATIC, 'index.html')


@app.get('/api/styles')
def api_styles():
    return jsonify([{'id': k, **{kk: v[kk] for kk in ('name', 'thumb', 'note')}}
                    for k, v in STYLES.items()])


@app.post('/api/run')
def api_run():
    if 'image' not in request.files:
        return jsonify({'error': '没有收到图片'}), 400
    f = request.files['image']
    sid = request.form.get('style', 'a6')
    if sid not in STYLES:
        return jsonify({'error': '未知风格'}), 400
    alpha = float(request.form.get('alpha', 0.5))
    use_sd = request.form.get('use_sd', '1') == '1'
    use_lora = request.form.get('use_lora', '0') == '1'
    caption = (request.form.get('caption') or '').strip()
    a_variant = request.form.get('a_variant', 'orig')
    if a_variant not in A_VARIANTS:
        a_variant = 'orig'
    b_method = request.form.get('b_method', 'controlnet')
    if b_method not in ('controlnet', 'img2img'):
        b_method = 'controlnet'
    post = request.form.get('post', 'stretch')
    if post not in ('stretch', 'clamp'):
        post = 'stretch'
    st = STYLES[sid]
    ref = os.path.join(ROOT, st['ref'])

    uid = uuid.uuid4().hex[:10]
    up_dir = os.path.join(STATIC, 'uploads')
    out_dir = os.path.join(STATIC, 'out')
    os.makedirs(up_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    src = os.path.join(up_dir, f'{uid}.jpg')
    Image.open(f.stream).convert('RGB').save(src, quality=95)

    result = {'id': uid, 'style': st['name'], 'alpha': alpha, 'warnings': []}

    # ---- A 组（ada512，直接子进程）----
    r = subprocess.run(
        [PY_A, 'src/stylize.py', '--ckpt', A_VARIANTS[a_variant][0], '--content', src,
         '--style', ref, '--alpha', str(alpha), '--size', str(SIZE),
         '--suffix', '_a', '--device', 'cuda', '--post', post,
         '--out', os.path.join('web', 'static', 'out')],
        cwd=ROOT, capture_output=True, text=True)
    a_path = os.path.join(out_dir, f'{uid}_a.jpg')
    if not os.path.exists(a_path):
        result['warnings'].append('A 组失败：' + (r.stderr or '')[-300:])

    # ---- B 组 ----
    b_path = None
    if use_sd and b_method == 'img2img':
        # img2img 用子进程：worker 里已经驻留了 ControlNet（2.6 GB），再塞一个 pipeline 会 OOM。
        # 代价是每张重新加载权重（约 12 秒），换来的是不需要维护两套常驻模型。
        prompt = st['prompt'] + ((', ' + caption) if caption else '')
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_ENDPOINT='https://hf-mirror.com')
        cmd = [PY_B, 'src/sd_img2img.py', '--content', src, '--size', str(SIZE),
               '--steps', '28', '--cfg', '5.0', '--strength', str(float(request.form.get('strength', 0.45))),
               '--device', 'cuda', '--prompt', prompt, '--negative', st['neg'],
               '--suffix', '_sd', '--out', out_dir]
        if use_lora:
            cmd += ['--lora', 'lora_a6_content/checkpoint-300']
        ri = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
        cand = os.path.join(out_dir, f'{uid}_sd.png')
        if os.path.exists(cand):
            b_path = cand
        else:
            result['warnings'].append('img2img 失败：' + (ri.stderr or '')[-300:])
    elif use_sd:
        prompt = st['prompt'] + ((', ' + caption) if caption else '')
        try:
            resp = run_sd({
                'content': src, 'prompt': prompt, 'negative': st['neg'],
                'out': out_dir, 'uid': uid,
                'lora': 'lora_a6_content/checkpoint-300' if use_lora else '',
                'steps': 28, 'cfg': 5.0,
            })
            if resp.get('ok'):
                b_path = resp['path']
            else:
                result['warnings'].append('B 组失败：' + resp.get('err', '')[-300:])
        except Exception as e:
            result['warnings'].append('B 组失败：' + str(e)[-300:])

    # ---- 指标 ----
    m0 = edge_mask(src)
    metrics = {}
    for tag, p in (('a', a_path if os.path.exists(a_path) else None), ('b', b_path)):
        if not p:
            metrics[tag] = None
            continue
        gr, ge = gram_stats(p, ref)
        metrics[tag] = {
            'iou': round(edge_iou(m0, edge_mask(p)), 3),
            'grad': round(grad_corr(src, p), 3),
            'gram': round(gr, 3),
            'energy': round(ge, 3),
        }
    # baseline：原图直接比参考图
    gr0, ge0 = gram_stats(src, ref)
    metrics['baseline'] = {'gram': round(gr0, 3), 'energy': round(ge0, 3)}

    rel = lambda p: 'out/' + os.path.basename(p) if p and os.path.exists(p) else None
    result.update({
        'orig': 'uploads/' + os.path.basename(src),
        'a': rel(a_path),
        'b': rel(b_path),
        'metrics': metrics,
        'caption': caption,
        'used_lora': use_lora,
        'a_variant': a_variant,
        'a_variant_name': A_VARIANTS[a_variant][1],
        'post': post,
        'b_method': b_method,
    })
    return jsonify(result)


if __name__ == '__main__':
    print('服务启动： http://127.0.0.1:8000')
    app.run(host='127.0.0.1', port=8000, debug=False, threaded=True)
