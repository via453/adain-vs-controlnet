# adain-vs-controlnet

> 一张照片，应该改到什么程度？

同一个任务，两条工程路线：

- **A 组**：从零训练一个 **8.17 MB** 的 AdaIN 解码器（可训练参数 214 万）
- **B 组**：SD1.5 + ControlNet / img2img，微调 **0.185%** 的 LoRA（159 万参数）

在同一批测试图上，三个自动指标给出一个排序，两位同学盲评给出**相反的**排序。
这个仓库记录了怎么发现这件事，以及最后的结论。

![浮世绘风格对照](runs/progress/ukiyoe_demo.jpg)

<sub>每行同一张 COCO 照片。左起：原图 / A 组 AdaIN / B 组 ControlNet / B 组 img2img。<br>
参考风格：葛饰北斋《凯风快晴》，克利夫兰艺术博物馆开放获取（CC0）。</sub>

**注意第二列**：结构完好，但颜色几乎没变。这不是参数没调好——AdaIN 只搬全图统计量、
搬不动局部色彩，这条边界在报告 3.5 节有推导。

---

## 结论

### 1. 参考图决定的不是"谁领先"，而是"能不能用"

同一对模型、同一批图、四档参考图：

| 参考图 | A 领先幅度（梯度相关） | 能不能用 |
|---|---|---|
| 训练见过的白底水彩 | t = +1.79，d = 0.57 | A 可用，B 勉强 |
| 高饱和扁平色块 | t = +2.91，d = 0.92 | **两组都能交作业，各有所长** |
| 金黄+深蓝双色漫画 | t = +2.37，d = 0.75 | **A 失效**（被平均成灰） |
| 94.6% 纯白线稿 | t = +2.23，d = 0.71 | **两组都不能用** |

A 在四档上全部显著领先，排名从未变过；变的是幅度和**可用性**。

### 2. 两条路线是互补的偏科

| | A 组 | B 组 |
|---|---|---|
| 保真 | 高（10/10 主体姿态一致） | 低（约 5/10 内容被改写） |
| 质感 | 低（发灰、低饱和） | 高（色块明确、插画感强） |
| 一句话 | **准，但难看** | **好看，但不准** |

A 的"结构领先"来自方法本身的保守性——它只迁移色彩统计、不改几何结构。
结构保真是**必要条件**，不是充分条件；若拿它当质量指标，"输出等于原图"会拿满分。

### 3. 三个自动指标各自偏袒一方

- **边缘 IoU** 偏输出锐度：A 发灰、边缘少，机械性偏低
- **Gram 距离** 偏"搬统计量"的方法：A 的优化目标就是它，等于用自家尺子量自家孩子
- **Gram 在双峰色彩上会反向**：金黄+深蓝被平均成灰后，统计量距离反而更近（0.604 vs 0.639，只差 5%）

### 4. 盲评把指标排序整体打反

| | 指标排名 | 人评"最像原图" |
|---|---|---|
| 第一名 | ControlNet | **img2img（11/20 票）** |
| 最后一名 | img2img | **ControlNet（2/20 票）** |

指标把 ControlNet 排第一、img2img 排最后；2 名评分者把两者正好反过来。
（样本只有 2 人 × 10 组，符号检验 p = 0.125 未达显著，所以只主张方向，不主张显著。）

---

## 本地跑起来

需要一张 NVIDIA 显卡（本项目在 RTX 3060 12 GB 上完成）。两个 conda 环境：
`ada512`（torch + VGG，跑 A 组与指标）、`sdtest`（diffusers 0.41 + torch 2.6，跑 B 组）。

```bash
git clone https://github.com/via453/adain-vs-controlnet.git
cd adain-vs-controlnet

# 起服务
C:/ProgramData/Anaconda3/envs/ada512/python.exe web/server.py
```

浏览器打开 **http://127.0.0.1:8000** —— 拖一张照片进去，选参考风格，直接出三张图和指标。

| 报告页 `/` | 交互演示 `/demo.html` |
|---|---|
| ![报告页](web/shots/home.png) | ![演示页](web/shots/demo.png) |

- `/` 把结论压成六段图文
- `/demo.html` 上传图 → A / B 各自出图 → 同时给三个指标 + baseline 对照
- `/blind.html` 盲评页：三个匿名版本随机排列，用于人工评分

Windows 用户可直接双击 `启动网站.bat`。

## 单张出图（命令行）

```bash
# A 组（A2-full 权重：40k 步 + 过冲惩罚）
python src/stylize.py --ckpt runs/final512_os500/last.pt \
  --content 测试图/0003.jpg --style "../风格集/浮世绘/ukiyoe_065.jpg" \
  --alpha 0.5 --size 512 --device cuda --post clamp --out outputs/demo

# B 组 ControlNet
python src/sd_controlnet.py --content 测试图/0003.jpg --size 512 --steps 28 \
  --cfg 5.0 --control 1.0 --device cuda --out outputs/demo \
  --prompt "japanese ukiyo-e woodblock print, deep indigo, vermilion, flat color planes" \
  --negative "photo, realistic, 3d render, blurry"

# B 组 img2img
python src/sd_img2img.py --content 测试图/0003.jpg --strength 0.45 \
  --device cuda --out outputs/demo \
  --prompt "ukiyo-e woodblock print, flat color planes, bold ink contour"
```

> `风格集/`、`测试图/`、`数据/` 出于版权与体积原因未随仓库分发，
> 需要自备（内容图可用 COCO val2017，风格图可用任意 CC0 素材）。

## 目录

```
src/          训练、推理、评估
  train.py            AdaIN 训练（--overshoot-weight 为过冲惩罚）
  stylize.py          推理（--post clamp|stretch）
  sd_controlnet.py    B 组 ControlNet
  sd_img2img.py       B 组 img2img
  compare.py          三指标对照
  model.py            VGG19 编码器（冻结）+ AdaIN + 解码器（训练）
tools/        诊断与分析
  check_overflow.py       量化输出过冲
  overflow_vs_steps.py    过冲随步数增长
  gram_baseline.py        baseline 与能量比
  make_blind_pack.py      生成盲评包
  analyze_blind.py        汇总盲评结果
  make_package.py         打包交付材料
web/          本地演示站点（Flask + 常驻 SD worker）
报告.md       完整报告（1335 行，0 个待填项）
运行记录.md   所有实验记录与踩坑
公开demo说明.md  演示素材的来源与许可
```

## 一个值得单独说的 bug

Decoder 最后一层是裸 `Conv2d`，没有 `tanh`/`sigmoid`。训练时 `out` 进 VGG 前从未被约束，
loss 照常下降；推理时 `.clamp(0,1)` 把所有 `out>1` 的像素硬截成 1.0——**成片的平顶白斑**。

实测 1–10% 的像素 `out>1`，`min` 到 −1.5（负值被截成纯黑）。
修法是在 loss 里加过冲惩罚，从头训 40k：

| | 过冲占比 | 能量比 | Gram |
|---|---|---|---|
| 原版 | 0.98% | 0.585 | 0.537 |
| 加惩罚 w=500 | **0.21%** | 0.581 | **0.506** |

**Gram 反而改善了 5.8%**（配对 t = +4.97，d = 1.57，10/10 张全改善）——
过冲的极端值会把统计量拉偏，压回去自然更贴。不是"用观感换指标"，是两头都占。

## 许可与素材

| 内容 | 许可 |
|---|---|
| 代码 | MIT |
| 训练权重 `runs/final512_os500/last.pt`（8.17 MB） | 随仓库分发 |
| 示例内容图 | COCO val2017（允许研究与再分发） |
| 示例风格图 | 葛饰北斋《凯风快晴》· 克利夫兰艺术博物馆开放获取 **CC0** |

> `runs/` 下另有一批早期对比图，其中的风格参考图是**第三方插画、来源不明，未随仓库分发**。
> 它们只出现在报告的数字表格里，不计入公开素材。

---

完整实验过程（含三次结论反转、两个被证伪的假设）见 [`报告.md`](报告.md) 与 [`运行记录.md`](运行记录.md)。
