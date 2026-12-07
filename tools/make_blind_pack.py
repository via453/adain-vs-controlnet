"""生成盲评包：每组 4 张（原图 + 三个匿名方法），评分者只看到随机编号。

为什么必须做：img2img 的观感明显更准（人脸、猫的花色、餐盒格数都对），
但三个指标（IoU / 梯度相关 / Gram）**全线比 ControlNet 更差**。
指标之间、指标与人眼之间都冲突时，唯一能裁决的是人工评分。

设计要点：
- **方法名不进页面**。前端只读 manifest.json（file + 随机 id），
  真实映射写在 keymap.json，放在 static 外面，评分者看不到。
- 原图作为参照放在第一位（不参与匿名，标注"原图"），
  否则评分者不知道"像不像"是相对什么。
- 每组的三个版本顺序随机，避免位置偏差。

用法：python tools/make_blind_pack.py
产出：web/static/blind/（图片 + manifest.json）、runs/blind_keymap.json（真实映射）
"""
import glob
import hashlib
import json
import os
import random
import shutil

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

OUT = 'web/static/blind'
KEYMAP = 'runs/blind_keymap.json'

# 三组方法：文件目录 + 后缀
METHODS = [
    ('A_adain', 'outputs/adain_v2_stretch/{s}_adain.jpg'),
    ('B_controlnet', 'outputs/sd_v2/{s}_sd.png'),
    ('B_img2img', 'outputs/sd_i2i/{s}_i2i.png'),
]


def rid(s):
    return hashlib.md5(s.encode()).hexdigest()[:6]


def main():
    os.makedirs(OUT, exist_ok=True)
    random.seed(20261203)

    groups, keymap = [], {}
    src = sorted(glob.glob('测试图/*.jpg'))

    for gi, f in enumerate(src, 1):
        s = os.path.basename(f)[:-4]
        name = f'g{gi:02d}'
        entry = {'group': name, 'orig': f'{name}_orig.jpg', 'options': []}

        Image.open(f).convert('RGB').resize((512, 512)).save(
            os.path.join(OUT, f'{name}_orig.jpg'), quality=82)

        opts = []
        for method, pat in METHODS:
            p = pat.format(s=s)
            if not os.path.exists(p):
                print(f'  缺 {p}，跳过')
                continue
            key = rid(name + method)
            fn = f'{name}_{key}.jpg'
            Image.open(p).convert('RGB').resize((512, 512)).save(
                os.path.join(OUT, fn), quality=82)
            keymap[key] = {'group': name, 'source': s, 'method': method}
            opts.append({'id': key, 'file': fn})

        random.shuffle(opts)
        entry['options'] = opts
        groups.append(entry)
        print(f'  {name} ({s}) -> {[o["id"] for o in opts]}')

    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as fp:
        json.dump(groups, fp, ensure_ascii=False, indent=1)
    with open(KEYMAP, 'w', encoding='utf-8') as fp:
        json.dump(keymap, fp, ensure_ascii=False, indent=1)

    print(f'\n{len(groups)} 组，{len(keymap)} 张匿名图')
    print(f'页面： http://127.0.0.1:8000/blind.html')
    print(f'真实映射（别给评分者看）：{KEYMAP}')


if __name__ == '__main__':
    main()
