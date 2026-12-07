"""打包答辩材料成一个 zip（不含原始输出与权重，只带"要交的东西"）。

内容取舍：
- 报告 / 提纲 / 运行记录 / 源码 / 工具脚本 —— 全带，是核心
- 答辩 PPT 整个目录（含 assets，12 MB）—— 带，因为要改就得有脚本
- runs/progress 的精选用图（7.5 MB）—— 带，报告和 PPT 都引用它们
- 盲评单文件版（2.1 MB）—— 带，可外发
- web 的三个页面 + 参考图/结果缩略 —— 带，但不含 blind/ 与 uploads/（前者被单文件版覆盖，后者是运行时垃圾）
- 不带：outputs/（71 MB）、runs/ 其余（369 MB）、权重 —— 太大且可用脚本重出

用法：python tools/make_package.py
产出：桌面\结课材料_YYYY-MM-DD.zip
"""
import datetime
import glob
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

STAMP = datetime.date.today().isoformat()
OUT = os.path.join(os.path.expanduser('~'), 'Desktop', f'结课材料_{STAMP}.zip')

FILES = [
    '报告.md', '答辩提纲.md', '运行记录.md', 'README.md',
    '盲评_单文件版.html', '实验设计_AB对照.md',
    '启动网站.bat', '停止网站.bat', '续训_40k.bat',
]
DIRS = [
    ('答辩PPT', None),          # 整个目录
    ('runs/progress', None),    # 精选图
    ('src', '.py'),
    ('tools', '.py'),
]
WEB_FILES = ['index.html', 'demo.html', 'blind.html']


def add(zf, path, arc=None):
    if not os.path.exists(path):
        print(f'  跳过（不存在）: {path}')
        return 0
    zf.write(path, arc or path)
    return os.path.getsize(path)


def main():
    total = 0
    n = 0
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in FILES:
            total += add(zf, f); n += 1

        for d, ext in DIRS:
            pat = os.path.join(d, '**', f'*{ext}') if ext else os.path.join(d, '**', '*')
            for p in sorted(glob.glob(pat, recursive=True)):
                if os.path.isfile(p):
                    total += add(zf, p); n += 1

        # web：只带页面 + 图片，不带 blind/ 与 uploads/、out/
        for f in WEB_FILES:
            total += add(zf, os.path.join('web/static', f)); n += 1
        for p in sorted(glob.glob('web/static/*.jpg') + glob.glob('web/static/*.png')):
            total += add(zf, p); n += 1
        for f in ['server.py', 'sd_worker.py']:
            total += add(zf, os.path.join('web', f)); n += 1
        for p in sorted(glob.glob('web/shots/*.png')):
            total += add(zf, p); n += 1

    size = os.path.getsize(OUT) / 1024 / 1024
    print(f'\n已打包 {n} 个文件 -> {OUT}')
    print(f'原大小 {total / 1024 / 1024:.1f} MB，压缩后 {size:.1f} MB')


if __name__ == '__main__':
    main()
