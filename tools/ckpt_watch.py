# -*- coding: utf-8 -*-
"""训练守护：在指定步数留权重快照。

train.py 每 500 步只覆盖写 runs/final512/last.pt，不留历史节点。
这个脚本轮询 last.pt 里的 step 字段，命中里程碑就复制一份 ckpt_XXXXX.pt，
用来做"步数 vs 质量"的消融，以及在训练后期变差时回退。

用法：后台跑着就行，训练结束（日志出现"训练结束"或 step 不再增长）自动退出。
"""
import os
import shutil
import sys
import time

import torch

RUN = 'runs/final512'
LAST = os.path.join(RUN, 'last.pt')
MILESTONES = [10000, 20000, 30000, 36000]
TARGET = 40000
POLL = 90          # 秒
IDLE_EXIT = 60 * 40  # 连续 40 分钟 step 不动就认为停了


def snapshot(step):
    dst = os.path.join(RUN, f'ckpt_{step:05d}.pt')
    if os.path.exists(dst):
        return
    tmp = dst + '.tmp'
    shutil.copyfile(LAST, tmp)
    os.replace(tmp, dst)
    print(f'[{time.strftime("%H:%M:%S")}] 快照 step {step} -> {dst}', flush=True)


def main():
    done = set()
    last_step = -1
    idle_since = time.time()

    # 启动时先补一版当前状态
    try:
        ck = torch.load(LAST, map_location='cpu', weights_only=False)
        cur = int(ck.get('step', 0))
        snapshot(cur)
        print(f'启动，当前 step {cur}', flush=True)
    except Exception as e:
        print(f'读不到 last.pt（{type(e).__name__}），等待训练写第一份', flush=True)

    while True:
        time.sleep(POLL)
        try:
            ck = torch.load(LAST, map_location='cpu', weights_only=False)
            step = int(ck.get('step', 0))
        except Exception:
            continue

        if step != last_step:
            last_step = step
            idle_since = time.time()

        for m in MILESTONES:
            if step >= m and m not in done:
                snapshot(m)
                done.add(m)

        if step >= TARGET:
            snapshot(TARGET)
            print('到达目标步数，守护退出', flush=True)
            return

        if time.time() - idle_since > IDLE_EXIT:
            print(f'step 停在 {step} 超过 {IDLE_EXIT // 60} 分钟，守护退出', flush=True)
            return


if __name__ == '__main__':
    sys.exit(main())
