"""汇总盲评结果：把多份 CSV 解码成"每种方法的保真/好看均分 + 投票数"。

评分者导出的是 `blind_<名字>.csv`，里面的列是匿名 id。本脚本用 `runs/blind_keymap.json`
把 id 还原成方法名，再聚合。

用法：
  # 把评分者导出的 csv 都放进 runs/blind_results/
  python tools/analyze_blind.py
输出：Markdown 表（可直接贴报告）+ runs/blind_summary.csv
"""
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

KEYMAP = 'runs/blind_keymap.json'
RESULTS = 'runs/blind_results/*.csv'

METHOD_NAMES = {
    'A_adain': 'A 组 AdaIN（alpha 0.5 + 拉伸）',
    'B_controlnet': 'B 组 ControlNet canny',
    'B_img2img': 'B 组 img2img（denoise 0.45）',
}


def main():
    if not os.path.exists(KEYMAP):
        print('缺 keymap，先跑 tools/make_blind_pack.py'); return
    keymap = json.load(open(KEYMAP, encoding='utf-8'))

    files = sorted(glob.glob(RESULTS))
    if not files:
        print(f'没找到评分文件。把评分者导出的 csv 放到 runs/blind_results/ 再跑。')
        return

    fid = defaultdict(list)
    bea = defaultdict(list)
    best_fid = defaultdict(int)
    best_bea = defaultdict(int)
    raters = set()
    n_groups = 0

    for fp in files:
        with open(fp, encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                raters.add(row['rater'])
                n_groups += 1
                ids = [row['opt1'], row['opt2'], row['opt3']]
                for i, oid in enumerate(ids, 1):
                    m = keymap.get(oid, {}).get('method')
                    if not m:
                        continue
                    fv = row.get(f'fid{i}', '').strip()
                    bv = row.get(f'bea{i}', '').strip()
                    if fv:
                        fid[m].append(float(fv))
                    if bv:
                        bea[m].append(float(bv))
                mf = keymap.get(row.get('best_fid', ''), {}).get('method')
                mb = keymap.get(row.get('best_beauty', ''), {}).get('method')
                if mf:
                    best_fid[mf] += 1
                if mb:
                    best_bea[mb] += 1

    print(f'\n评分者 {len(raters)} 人（{", ".join(sorted(raters))}），共 {n_groups} 组评分\n')

    print('| 方法 | 保真均分 | 好看均分 | 被判"最像原图" | 被判"最好看" |')
    print('|---|---|---|---|---|')
    order = ['A_adain', 'B_controlnet', 'B_img2img']
    for m in order:
        if not fid[m]:
            continue
        print(f'| {METHOD_NAMES[m]} | **{st.mean(fid[m]):.2f}** | **{st.mean(bea[m]):.2f}** '
              f'| {best_fid[m]} 次 | {best_bea[m]} 次 |')

    # 一致性：评分类内相关系数的简化版 —— 只看极差，判断是否"分歧大"
    print('\n各方法保真的极差（同组内不同评分者差多少）：')
    for m in order:
        if len(fid[m]) > 2:
            print(f'  {METHOD_NAMES[m]}: 均值 {st.mean(fid[m]):.2f}，标准差 {st.pstdev(fid[m]):.2f}')

    out = 'runs/blind_summary.csv'
    with open(out, 'w', encoding='utf-8-sig', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['method', 'n', 'fid_mean', 'bea_mean', 'best_fid_votes', 'best_beauty_votes'])
        for m in order:
            if fid[m]:
                w.writerow([METHOD_NAMES[m], len(fid[m]), f'{st.mean(fid[m]):.3f}',
                            f'{st.mean(bea[m]):.3f}', best_fid[m], best_bea[m]])
    print(f'\n已存 {out}')


if __name__ == '__main__':
    main()
