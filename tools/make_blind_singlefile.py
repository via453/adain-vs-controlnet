"""把盲评页打包成单个 HTML（图片 base64 内嵌），可以直接发给别人在手机上填。

背景：`blind.html` 是纯前端（读 manifest.json + localStorage + 导 CSV），不依赖后端。
但直接双击打开会因为 `file://` 协议无法 fetch 本地 json（CORS）。
所以把 manifest 和全部图片内嵌进同一个文件，变成"双击即用"。

体积控制：图片缩到 420px、质量 76，30 张约 1.2 MB，加上 base64 膨胀约 1.6 MB，微信可发。

用法：python tools/make_blind_singlefile.py
产出：盲评_单文件版.html（在项目根目录）
"""
import base64
import io
import json
import os

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

SRC_HTML = 'web/static/blind.html'
SRC_DIR = 'web/static/blind'
OUT = '盲评_单文件版.html'
MAX_SIDE = 420
QUALITY = 76


def data_uri(path):
    im = Image.open(path).convert('RGB')
    w, h = im.size
    s = min(1.0, MAX_SIDE / max(w, h))
    if s < 1.0:
        im = im.resize((int(w * s), int(h * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=QUALITY, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'data:image/jpeg;base64,{b64}'


def main():
    groups = json.load(open(os.path.join(SRC_DIR, 'manifest.json'), encoding='utf-8'))

    total = 0
    for g in groups:
        g['orig'] = data_uri(os.path.join(SRC_DIR, g['orig']))
        for o in g['options']:
            o['file'] = data_uri(os.path.join(SRC_DIR, o['file']))
            total += 1
    print(f'内嵌 {len(groups)} 组 / {total + len(groups)} 张图')

    html = open(SRC_HTML, encoding='utf-8').read()

    # 1) 把 fetch(manifest) 换成内嵌数据
    old = """fetch('/blind/manifest.json').then(r => r.json()).then(list => {
  DATA = list;
  render();
  updateProg();
});"""
    new = f"""DATA = {json.dumps(groups, ensure_ascii=False)};
render();
updateProg();"""
    assert html.count(old) == 1, '没找到数据加载段，blind.html 可能改过'
    html = html.replace(old, new)

    # 2) 图片路径：内嵌的已是 data URI，去掉前缀
    html = html.replace('src="/blind/${o.file}"', 'src="${o.file}"')
    html = html.replace('src="/blind/${g.orig}"', 'src="${g.orig}"')

    # 3) 导出 CSV 在手机上可能弹不出下载，补一个可复制的文本框
    old2 = """  const blob = new Blob(['\\ufeff' + rows.join('\\n')], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `blind_${rater}.csv`;
  a.click();
};"""
    new2 = """  const csv = rows.join('\\n');
  const blob = new Blob(['\\ufeff' + csv], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `blind_${rater}.csv`;
  a.click();
  // 手机浏览器有时拦下载，同时把内容摊出来让人复制
  let box = document.getElementById('csvbox');
  if (!box) {
    box = document.createElement('textarea');
    box.id = 'csvbox';
    box.style.cssText = 'width:100%;height:120px;margin-top:14px;background:#12151b;color:#98a2b3;' +
      'border:1px solid #272d3a;border-radius:8px;padding:10px;font-size:11px;font-family:monospace';
    document.querySelector('.bar').after(box);
  }
  box.value = csv;
  box.select();
};"""
    assert html.count(old2) == 1, '没找到导出段'
    html = html.replace(old2, new2)

    # 4) 标题注明是单文件版
    html = html.replace('<title>盲评 · 三个版本哪个更准、更好看</title>',
                        '<title>盲评 · 三个版本哪个更准、更好看（单文件版）</title>')

    with open(OUT, 'w', encoding='utf-8') as fp:
        fp.write(html)

    size = os.path.getsize(OUT) / 1024 / 1024
    print(f'已生成 {OUT}  ({size:.2f} MB)')
    print('可以直接微信/邮件发出去，对方双击用浏览器打开就能填。')


if __name__ == '__main__':
    main()
