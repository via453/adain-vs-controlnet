#!/usr/bin/env bash
# 40,000 步训练完成后的收尾流程（v2：三档参考图）。
# 用法：bash tools/finalize_40k.sh
#   A 组用最终权重 ckpt_40000；B 组用 GPU + CFG 5.0 + 暖色抑制负向词。
#
# 参考图分工（见报告 5.1.1）：
#   主表  文章2/a2_001        青蓝水彩，单色系      → 两组都能出可用结果
#   副表  目光所及/image_011  双色漫画，OOD         → 界定 A 组的适用边界
#   失败  目光所及/image_006  白线稿 94.6% 留白     → 两种方法的共同盲区（旧图保留，不重跑）
set -e

PY="C:/ProgramData/Anaconda3/envs/ada512/python.exe"
PY_SD="C:/ProgramData/Anaconda3/envs/sdtest/python.exe"
CK="runs/final512/ckpt_40000.pt"
REF_WC="../风格集/文章2/a2_001.jpg"          # 水彩，主表
REF_CM="../风格候选/目光所及/image_011.jpg"  # 双色漫画，副表

PROMPT_WC="soft watercolor illustration, teal and cobalt blue washes, warm cream paper background, loose expressive brush strokes, light ink outlines, gently mottled pigment texture"
PROMPT_CM="bold comic illustration, golden yellow and deep navy palette, radial speed lines, high contrast flat colors, dark ink shadows"
NEG_WC="photo, photorealistic, 3d render, dark, heavy shadows, oversaturated, orange, red, yellow, warm tones, magenta, blurry, low quality, text, watermark"
NEG_CM="photo, photorealistic, 3d render, pastel, washed out, pale, low contrast, blurry, low quality, text, watermark"

if [ ! -f "$CK" ]; then
  echo "缺 $CK，训练可能还没到 40,000 步或守护脚本未落盘"; exit 1
fi

echo "[1/9] 30k / 40k 快照评估（消融口径 n-val=10）"
for S in 30000 40000; do
  if [ -d "runs/eval_step/0$S" ]; then echo "  0$S 已评估，跳过"; continue; fi
  "$PY" -u src/eval.py --ckpt "runs/final512/ckpt_$S.pt" --size 512 --n-val 10 \
      --device cuda --out "runs/eval_step/0$S" 2>&1 | tail -2
done

echo "[2/9] A 组 · 主表（青蓝水彩）"
"$PY" -u src/stylize.py --ckpt "$CK" --content 测试图 --style "$REF_WC" \
    --alpha 1.0 --size 512 --suffix _wc --device cuda --out outputs/adain_watercolor_final 2>&1 | tail -2

echo "[3/9] A 组 · 副表（双色漫画）"
"$PY" -u src/stylize.py --ckpt "$CK" --content 测试图 --style "$REF_CM" \
    --alpha 1.0 --size 512 --suffix _cm --device cuda --out outputs/adain_comic_final 2>&1 | tail -2

echo "[4/9] B 组 · 主表（青蓝水彩，CFG 5.0）"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_ENDPOINT=https://hf-mirror.com \
  "$PY_SD" -u src/sd_controlnet.py --content 测试图 --size 512 --steps 25 --cfg 5.0 \
  --device cuda --captions 测试图/_caption.tsv --prompt "$PROMPT_WC" --negative "$NEG_WC" \
  --out outputs/sd_watercolor 2>&1 | tail -3

echo "[5/9] B 组 · 副表（双色漫画，CFG 5.0）"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_ENDPOINT=https://hf-mirror.com \
  "$PY_SD" -u src/sd_controlnet.py --content 测试图 --size 512 --steps 25 --cfg 5.0 \
  --device cuda --captions 测试图/_caption.tsv --prompt "$PROMPT_CM" --negative "$NEG_CM" \
  --out outputs/sd_comic 2>&1 | tail -3

echo "[6/9] 主表对照（青蓝水彩）"
"$PY" -u src/compare.py --orig 测试图 --a outputs/adain_watercolor_final --b outputs/sd_watercolor \
    --style "$REF_WC" --size 512 --device cuda --out runs/compare_watercolor 2>&1 | tail -3

echo "[7/9] 副表对照（双色漫画）"
"$PY" -u src/compare.py --orig 测试图 --a outputs/adain_comic_final --b outputs/sd_comic \
    --style "$REF_CM" --size 512 --device cuda --out runs/compare_comic 2>&1 | tail -3

echo "[8/9] A 组五风格指标（50 张验证图）"
"$PY" -u src/eval.py --ckpt "$CK" --size 512 --n-val 50 --device cuda --out runs/eval_512 2>&1 | tail -8

echo "[9/9] 进度图 + 步数消融曲线"
"$PY" -u tools/progress_grid.py \
    --ckpts runs/final512/ckpt_03000.pt runs/final512/ckpt_04500.pt runs/final512/ckpt_10000.pt \
            runs/final512/ckpt_20000.pt runs/final512/ckpt_30000.pt "$CK" \
    --content 测试图/0001.jpg --style "$REF_WC" --size 512 --device cuda \
    --out runs/progress/progress_512.jpg 2>&1 | tail -2
"$PY" -u tools/step_ablation.py 2>&1 | tail -10

echo
echo "完成。需要更新报告：3.3 表（40k 损失）、5.3 主表与副表、6.1 消融、素材索引。"
