"""生成答辩 PPT（12 页，学术风：蓝白 + 证据图）。

为什么不用 slidep：该环境的 converter 组件加载失败（native binding），
单独测 canvas/skia 都正常，问题在 converter 那层。为了不卡住交付，改用 python-pptx
直接控制坐标与样式——牺牲了模板能力，换来完全可控。

画布 1280×720 px，按 96 dpi 换算成 EMU。
"""
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

ROOT = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(ROOT, 'assets')

# ---- 配色 ----
BLUE = RGBColor(0x1E, 0x4F, 0xA8)
DEEP = RGBColor(0x0E, 0x3F, 0x8C)
MID = RGBColor(0x3D, 0x7B, 0xD9)
PALE = RGBColor(0xE8, 0xEF, 0xF8)
PALE2 = RGBColor(0xF0, 0xF5, 0xFC)
RED = RGBColor(0xD9, 0x53, 0x4F)
YEL = RGBColor(0xFF, 0xC1, 0x07)
TX = RGBColor(0x1A, 0x22, 0x30)
TX2 = RGBColor(0x4A, 0x55, 0x68)
TX3 = RGBColor(0x8B, 0x97, 0xA8)
LINE = RGBColor(0xD6, 0xDC, 0xE5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG2 = RGBColor(0xF7, 0xF9, 0xFC)

FONT = 'Microsoft YaHei'
PX = 9525          # 1px @96dpi


def px(v):
    return Emu(int(v * PX))


def tb(slide, x, y, w, h, text, size=22, bold=False, color=TX, align=PP_ALIGN.LEFT,
       line=1.45, space_after=0):
    box = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    lines = text.split('\n')
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = ln
        # size 传的是设计稿的 px 值，而 Pt() 是磅：1pt = 1.333px（96dpi）。
        # 直接 Pt(size) 会让字号放大 1.33 倍，标题撑出文本框压到副标题上——这就是上一版字体重叠的原因。
        r.font.size = Pt(size * 0.75)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = FONT
    return box


def rect(slide, x, y, w, h, fill=WHITE, line_c=None, lw=1, radius=False):
    from pptx.enum.shapes import MSO_SHAPE
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        px(x), px(y), px(w), px(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line_c is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_c
        shp.line.width = Pt(lw)
    shp.shadow.inherit = False
    if radius:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    return shp


def hline(slide, x, y, w, color=LINE, lw=0.75):
    from pptx.enum.shapes import MSO_CONNECTOR
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x), px(y), px(x + w), px(y))
    ln.line.color.rgb = color
    ln.line.width = Pt(lw)


def pic(slide, path, x, y, w, h, caption=None):
    """按 contain 方式放进 w×h 的框，居中。"""
    im = Image.open(path)
    iw, ih = im.size
    s = min(w / iw, h / ih)
    dw, dh = iw * s, ih * s
    slide.shapes.add_picture(path, px(x + (w - dw) / 2), px(y + (h - dh) / 2), px(dw), px(dh))
    if caption:
        tb(slide, x, y + h + 6, w, 22, caption, 15, color=TX3)


def page(prs, title, sub=None, footer=True, pageno=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    rect(s, 0, 0, 1280, 8, BLUE)                       # A1 顶条
    tb(s, 60, 46, 1160, 46, title, 34, True, DEEP)
    if sub:
        tb(s, 60, 92, 1160, 26, sub, 19, color=TX3)
    hline(s, 60, 124 if sub else 108, 1160)
    if footer:
        tb(s, 60, 672, 600, 22, '图像风格迁移 · 课程设计', 15, color=TX3)
        if pageno is not None:
            tb(s, 1100, 672, 120, 22, str(pageno), 15, color=BLUE, align=PP_ALIGN.RIGHT)
    return s


def card(s, x, y, w, h, head, body, foot=None, accent=BLUE, fill=PALE2):
    rect(s, x, y, w, h, fill, LINE, 0.75, radius=True)
    rect(s, x, y, 4, h, accent)
    tb(s, x + 20, y + 16, w - 36, 30, head, 24, True, DEEP)
    tb(s, x + 20, y + 52, w - 40, h - 96, body, 18, color=TX2, line=1.45)
    if foot:
        tb(s, x + 20, y + h - 34, w - 40, 24, foot, 17, True, accent)


def build():
    prs = Presentation()
    prs.slide_width = px(1280)
    prs.slide_height = px(720)

    # ========== P1 封面 ==========
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = DEEP
    rect(s, 0, 0, 1280, 6, YEL)
    tb(s, 110, 150, 1060, 40, '深度学习 · 课程设计', 20, color=RGBColor(0x9F, 0xBE, 0xE8))
    tb(s, 110, 200, 1060, 168, '图像风格迁移：\n两条工程路线的能力边界', 54, True, WHITE, line=1.28)
    hline(s, 110, 384, 260, YEL, 2.5)
    tb(s, 110, 404, 1000, 66,
       '从零训练一个 8.17 MB 的 AdaIN 解码器，对比在 SD1.5 上微调 0.185% 参数的路线',
       24, color=RGBColor(0xD5, 0xE3, 0xF6), line=1.5)
    tb(s, 110, 560, 520, 80, '汇报人：______\n指导教师：______', 20,
       color=RGBColor(0xB8, 0xCD, 0xEA), line=1.7)
    tb(s, 900, 600, 270, 30, '2026 年 12 月', 20, color=RGBColor(0x9F, 0xBE, 0xE8),
       align=PP_ALIGN.RIGHT)

    # ========== P2 目录 ==========
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    rect(s, 0, 0, 330, 720, DEEP)
    tb(s, 60, 250, 240, 60, '目录', 44, True, WHITE)
    hline(s, 60, 330, 180, YEL, 2.5)
    tb(s, 60, 356, 220, 90, 'CONTENTS', 20, color=RGBColor(0x9F, 0xBE, 0xE8), line=1.6)
    items = [
        ('01', '两条路线与成本', '从零训练 vs 微调 0.185%'),
        ('02', 'A 组的训练与能力边界', '收敛在 30k；注入层决定能搬什么'),
        ('03', '参考图比方法更能决定结论', '只换参考图，结论从打平翻成领先'),
        ('04', '两条路线的互补偏科', '准与好看，各占一头'),
        ('05', '指标为什么不能替人判断', '三种偏袒 + 一个反向信号'),
        ('06', 'B 组 img2img 与结论', '内容终于保住，但指标反而更差'),
    ]
    for i, (n, t, d) in enumerate(items):
        y = 86 + i * 96
        tb(s, 380, y, 70, 40, n, 30, True, PALE if False else BLUE)
        tb(s, 456, y - 2, 760, 34, t, 26, True, TX)
        tb(s, 456, y + 32, 760, 26, d, 18, color=TX3)
        if i < 5:
            hline(s, 380, y + 76, 830)

    # ========== P3 两条路线 ==========
    s = page(prs, '两条路线：一个从零训，一个只调 0.185%', '同一批 10 张测试图、同一套评估脚本', pageno=3)
    card(s, 60, 150, 555, 356, 'A 组 · 自训 AdaIN 解码器',
         '只训练一个轻量解码器，把内容特征与风格图的均值/方差对齐。\n\n'
         '可训练参数 2,140,547，产物 8.17 MB，单张推理 0.1 秒级。\n\n'
         '优点是完全可控、极轻、可离线；代价是能力被架构锁死——\n'
         '它只搬统计量，搬不动笔触。', '40,000 步 / 5.9 小时 / 一张 3060', BLUE)
    card(s, 665, 150, 555, 356, 'B 组 · SD1.5 + ControlNet',
         '不训练底座，只在 8.6 亿参数上微调 1,594,368 个参数（占 0.185%）。\n\n'
         '产物体积 2.66 GB + 6.12 MB 增量，单张推理约 4 秒。\n\n'
         '优点是画质与自由度；代价是需要 GPU、需要提示词、\n'
         '而且它会重绘——内容可能被改写。', '1,200 步 / 43 分钟 / 21 张图', MID)
    rect(s, 60, 528, 1160, 118, PALE, None, radius=True)
    tb(s, 84, 548, 1112, 92,
       '这不是"谁更强"的问题。两条路线的可训练参数差 1.3 倍，但底座规模差 400 倍——\n'
       '它们回答的是两个不同的工程问题：能不能自己训，和要不要借力。', 20, color=TX, line=1.55)

    # ========== P4 训练收敛 ==========
    s = page(prs, 'A 组训到 30k 就到顶了', '固定验证集 10 张，六个快照的消融曲线', pageno=4)
    pic(s, os.path.join(A, 'fig_ablation.png'), 60, 146, 700, 400,
        '横轴训练步数，纵轴为 content / style 损失（越低越好）')
    card(s, 790, 146, 430, 200, '平台在 30,000 步',
         '3k→30k 持续改善；30k→40k 只有 content 0.4%、\nstyle 0.9%。最后一万步花掉 1.5 小时。', None, BLUE)
    card(s, 790, 366, 430, 196, 'batch 损失会骗人',
         'batch loss 在 2,000 步就走平，但验证集上\n4.5k→10k 仍有 9.4% 改善。', None, MID)
    rect(s, 60, 584, 700, 66, PALE2, LINE, 0.75, radius=True)
    tb(s, 80, 600, 660, 40, '判据的局限：没设"每千步边际 <0.1%"，所以没抓住拐点。',
       18, color=TX, line=1.45)

    # ========== P5 能力边界 ==========
    s = page(prs, '能力边界由注入位置决定，不是训练不足', 'AdaIN 只在一层注入统计量，这决定了它能表达什么', pageno=5)
    card(s, 60, 150, 370, 300, '① 笔触搬不动',
         '注入层 relu4_1 的感受野是 68 px，占 512 输入的 13.3%。\n\n'
         '统计量在 13.3% 画幅上平均，只能表达区域级色彩与明暗；\n'
         '笔触是 1% 尺度的高频信息，在聚合时就被抹掉了。', '感受野 68 px = 13.3%', BLUE)
    card(s, 455, 150, 370, 300, '② 双峰色彩被平均',
         '均值+方差只描述"一个主色调 + 一个离散度"。\n\n'
         '参考图是金黄与深蓝各占一半时，两个峰互相抵消，\n'
         '输出落到中间色——实测确实变成中性灰黄。', '实测：image_011 失效', BLUE)
    card(s, 850, 150, 370, 300, '③ 构图不在统计量里',
         '均值方差是空间平均量，不含"哪里该空着"。\n\n'
         '参考图 94.6% 是纯白底时，A 组只能搬到"接近白 + 极低饱和"，\n'
         '于是整体提亮发灰——而不是画出白底。', '实测：留白 6.8% vs 94.6%', BLUE)
    rect(s, 60, 476, 1160, 152, DEEP, None, radius=True)
    tb(s, 88, 500, 1104, 40, '所以 A 组的适用面是：单峰色系 + 中等留白 + 低频纹理。', 26, True, WHITE)
    tb(s, 88, 548, 1104, 64,
       '这不是缺陷清单，是它的定义域。要搬笔触需要 WCT 或多尺度 AdaIN 在浅层同时注入——\n'
       '那是另一次改架构的工作，本次没做，但知道为什么。', 20, color=RGBColor(0xD5, 0xE3, 0xF6), line=1.5)

    # ========== P6 核心结论 ==========
    s = page(prs, '参考图决定的是"能不能用"', '同一对模型、同一测试集、同一脚本，只换参考图', pageno=6)
    pic(s, os.path.join(A, 'fig_main.jpg'), 60, 144, 660, 380,
        '主表：每行左起为原图 / A 组 / B 组，10 行')
    rect(s, 750, 144, 470, 168, PALE, LINE, 0.75, radius=True)
    tb(s, 772, 162, 430, 30, '白线稿（94.6% 留白）', 20, color=TX2)
    tb(s, 772, 196, 430, 40, '一组都不能用', 28, True, RED)
    tb(s, 772, 240, 430, 56, 't = +2.23 · d = 0.71 · 结构 A 赢，输出满幅平涂', 17, color=TX2)
    rect(s, 750, 328, 470, 196, PALE, LINE, 0.75, radius=True)
    tb(s, 772, 346, 430, 30, '扁平色块（饱和 0.515）', 20, color=TX2)
    tb(s, 772, 380, 430, 40, '两组都能交作业', 28, True, BLUE)
    tb(s, 772, 424, 430, 84, 't = +2.91 · d = 0.92 · A 胜 8/10\n四档参考图上 A 全部领先，只是幅度不同',
       17, color=TX2, line=1.5)
    rect(s, 60, 548, 1160, 84, DEEP, None, radius=True)
    tb(s, 88, 562, 1104, 54, '排名从未变过；变的是能不能用。', 25, True, WHITE)

    # ========== P7 互补偏科 ==========
    s = page(prs, '准与好看，两条路线各占一头', '按"保真"与"质感"两个不可通约的维度分别判', pageno=7)
    card(s, 60, 150, 555, 330, 'A 组 · 准，但难看',
         '保真 10/10：主体、姿态、朝向、数量全部与原文一致。\n'
         '质感 1/10：整体发灰、低饱和、皮肤处有粉噪点，观感接近褪色的老照片。\n\n'
         '适合：需要"保留原图"的场合——照片加艺术滤镜。', '准 / 灰', BLUE)
    card(s, 665, 150, 555, 330, 'B 组 · 好看，但不准',
         '保真 5/10：人从正面变背影、羊变蓝色剪影、猫变纯色块、棒球动作变形。\n'
         '质感 8/10：色块明确、边界锐利、插画感强。\n\n'
         '适合：需要"好看插画"的场合——内容可以改。', '好看 / 不准', RED)
    rect(s, 60, 506, 1160, 122, PALE, None, radius=True)
    tb(s, 84, 524, 1112, 88,
       '一处必须限定的说法：A 组的"结构保真领先"（d = 0.84）来自方法本身的保守性——\n'
       '它只迁移色彩统计、不改几何结构。结构保真是必要条件，不是充分条件；\n'
       '若拿它当质量指标，"输出等于原图"的恒等变换会拿满分。', 20, color=TX, line=1.55)

    # ========== P8 指标 ==========
    s = page(prs, '三个指标，三种偏袒', '每个都能单独给出一个预设结论，所以三个一起报', pageno=8)
    rows = [
        ('边缘 IoU', '边缘像素的重合度', '偏输出锐利的一方：A 发灰、边缘密度只 4.06%', RED),
        ('Gram 距离', '与参考图的统计量距离', 'A 的方法就是对齐 Gram，等于用自家尺子量自家孩子', RED),
        ('梯度相关', '与对比度无关的结构相似度', '较可靠，但同样偏爱"没怎么改结构"的保守方法', TX2),
    ]
    y = 150
    for name, what, why, c in rows:
        rect(s, 60, y, 1160, 96, PALE2, LINE, 0.75, radius=True)
        tb(s, 84, y + 16, 190, 34, name, 23, True, DEEP)
        tb(s, 84, y + 54, 280, 26, what, 17, color=TX3)
        tb(s, 380, y + 18, 820, 62, why, 20, color=c, line=1.5)
        y += 112
    rect(s, 60, 490, 1160, 138, DEEP, None, radius=True)
    tb(s, 88, 508, 1104, 34, '最锋利的一条：Gram 对双峰分布会给出反向信号。', 24, True, WHITE)
    tb(s, 88, 550, 1104, 68,
       '金黄+深蓝被平均成中间色后，统计量距离反而不算远（A 0.619 vs B 0.639，只差 3%），\n'
       '但人眼看到的是"灰暗照片"和"金黄漫画"两个完全不同的东西。', 19,
       color=RGBColor(0xD5, 0xE3, 0xF6), line=1.5)

    # ========== P9 img2img ==========
    s = page(prs, 'B 组换一条路：从"猜轮廓"到"在原图上重绘"', 'ControlNet 只给稀疏边缘，img2img 给完整底稿', pageno=9)
    pic(s, os.path.join(A, 'fig_i2i.jpg'), 60, 144, 700, 420,
        '10 组对比：原图 / ControlNet / img2img 0.45 / A 组')
    card(s, 790, 144, 430, 240, '内容终于保住了',
         'ControlNet 把人脸画成色块、猫换花色、人变背影。\n'
         'img2img 10/10 保住主体、姿态、朝向、格数。\n\n'
         'denoise 0.45 是平衡点，0.5 开始崩。', '10/10 保真', BLUE)
    card(s, 790, 396, 430, 180, '但指标全线更差',
         'IoU 0.152 vs 0.202\n梯度 0.411 vs 0.448\nGram 1.175 vs 0.897', '观感好、指标差', RED)
    rect(s, 60, 584, 1160, 60, PALE, None, radius=True)
    tb(s, 84, 598, 1112, 40, '指标奖励的是"边缘分布相似"，不是"内容正确"。所以这一条只能靠盲评裁决。',
       20, color=TX)

    # ========== P10 过冲 ==========
    s = page(prs, '白斑的真相：不是提亮过头，是动态范围被截断', 'Decoder 没有输出约束，越界像素被 clamp 成平顶', pageno=10)
    pic(s, os.path.join(A, 'fig_stretch.jpg'), 60, 146, 380, 360, '硬 clamp（中）vs 分位拉伸（右）')
    pic(s, os.path.join(A, 'fig_os500.jpg'), 470, 146, 380, 360, 'A 原版（中）vs A2 w=500（右）')
    card(s, 880, 146, 340, 212, '过冲的规模',
         '1–10% 的像素 out>1，min 到 −1.5。\n'
         '截断同时把 Gram 能量压低 39%。', None, RED)
    card(s, 880, 374, 340, 166, '拉伸恢复的是什么',
         '不是亮度，是被截断的动态范围。', None, BLUE)
    rect(s, 60, 528, 1160, 118, PALE2, LINE, 0.75, radius=True)
    tb(s, 84, 544, 1112, 92,
       '根治：在 loss 里加过冲惩罚（系数 500），从头训满 40,000 步。\n'
       '过冲 0.98% → 0.21%（−79%），能量比持平（0.581 vs 0.585），Gram 反而改善 5.8%。\n'
       '惩罚压的是越界的少数像素，不是整体纹理能量——所以不是"用观感换指标"。', 18, color=TX, line=1.45)

    # ========== P11 caption ==========
    s = page(prs, '一个负结果：给 caption 补内容描述，反而更糟', '标准做法在 21 张的规模上失效，原因还是反向的', pageno=11)
    pic(s, os.path.join(A, 'fig_caption.jpg'), 60, 144, 720, 400,
        '左起：原图 / 无 LoRA / 旧版（仅风格）/ 新版（风格+内容）/ 新版 + negative')
    card(s, 810, 144, 410, 168, '假设：模型把月亮当风格',
         '21 张里 4 张有月亮，caption 没提内容，\n于是学到"月亮属于 a6style"。', None, MID)
    card(s, 810, 330, 410, 220, '实测：反而更糟',
         '有月亮的 4 张我明确写了 crescent moon，\n反而强化了共现。\n\n'
         '真正有效的是推理时 negative 抑制。', None, RED)
    rect(s, 60, 566, 1160, 74, PALE, None, radius=True)
    tb(s, 84, 582, 1112, 48, '结论要按实测写：根因是"该元素在风格集内的高频共现"，不是"caption 没写内容"。',
       21, color=TX)

    # ========== P12 盲评 ==========
    s = page(prs, '盲评：指标把排序打反了', '2 名评分者 × 10 组，匿名版本随机排列，评分者不知道哪个是自训模型', pageno=12)
    rows = [
        ('A 组 AdaIN（α 0.5 + 拉伸）', '3.90', '3.85', '7/20', '5/20'),
        ('B 组 ControlNet canny', '3.45', '4.10', '2/20', '10/20'),
        ('B 组 img2img（denoise 0.45）', '3.95', '3.75', '11/20', '5/20'),
    ]
    xs = [60, 520, 680, 840, 1000]
    hd = ['方法', '保真均分', '好看均分', '最像原图', '最好看']
    for i, h in enumerate(hd):
        tb(s, xs[i], 138, 160 if i == 0 else 150, 24, h, 17, True, TX3)
    y = 166
    for name, f, b_, vf, vb in rows:
        rect(s, 60, y, 1160, 54, PALE2 if rows.index((name, f, b_, vf, vb)) % 2 == 0 else WHITE,
             LINE, 0.75, radius=True)
        tb(s, xs[0] + 14, y + 15, 450, 28, name, 19, color=TX)
        for i, val in enumerate((f, b_, vf, vb)):
            c = DEEP if (i == 0 and val == '3.95') or (i == 1 and val == '4.10') or (i == 2 and val == '11/20') or (i == 3 and val == '10/20') else TX2
            tb(s, xs[i + 1], y + 15, 150, 28, val, 20, c == DEEP, c, align=PP_ALIGN.LEFT)
        y += 58

    rect(s, 60, 348, 1160, 108, DEEP, None, radius=True)
    tb(s, 88, 364, 1104, 30, '三个指标把 ControlNet 排第一、img2img 排最后；人把 img2img 排第一、ControlNet 排最后。',
       20, True, WHITE)
    tb(s, 88, 400, 1104, 44, '第一名和最后一名正好互换。且 ControlNet 最好看 10/20 票、最像原图只有 2/20——没有一个方法两头都占。',
       17, color=RGBColor(0xD5, 0xE3, 0xF6), line=1.45)

    card(s, 60, 474, 1160, 168, '统计上的诚实边界',
         'ControlNet 保真比另两者均值低 0.47（6 组更低 / 3 组持平 / 1 组更高），符号检验 p = 0.125，未显著。\n'
         'img2img 3.95 vs A 3.90 只差 0.05，远小于标准差 0.77–1.20，不能宣称 img2img 比 A 更准。',
         '2 人 × 10 组只够说明方向', RED)

    # ========== P13 结论 ==========
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = DEEP
    rect(s, 0, 0, 1280, 6, YEL)
    tb(s, 90, 74, 1100, 34, '结论', 22, color=RGBColor(0x9F, 0xBE, 0xE8))
    tb(s, 90, 114, 1100, 156, '没有万能的方法，\n只有适配的参考图。', 40, True, WHITE, line=1.3)
    pts = [
        ('参考图是第一变量', '同一对模型只换参考图，结论从 t=0.13 翻成 t=+2.67'),
        ('两条路线互补而非优劣', 'A 赢在成本与保真，B 赢在观感；结构保真只是保守性的副产品'),
        ('现有指标都不能替人判断', 'IoU 偏锐度、Gram 偏搬统计量、双峰分布上还会反向'),
        ('剩下的问题只能靠盲评', '已备好 5 人盲评工具，覆盖保真与质感两个维度'),
    ]
    for i, (h, d) in enumerate(pts):
        y = 288 + i * 70
        tb(s, 90, y, 34, 28, f'0{i + 1}', 19, True, YEL)
        tb(s, 136, y - 3, 300, 30, h, 21, True, WHITE)
        tb(s, 452, y, 740, 30, d, 17, color=RGBColor(0xC5, 0xD8, 0xF0))
    hline(s, 90, 578, 1100, RGBColor(0x2E, 0x5C, 0xA0), 1)
    tb(s, 90, 594, 1100, 36, '谢谢，请提问', 24, True, WHITE)

    out = os.path.join(ROOT, '答辩PPT.pptx')
    prs.save(out)
    print('已生成', out, f'({len(prs.slides.__iter__.__self__._sldIdLst)} 页)')


def _text_w(t):
    """粗略估计文字宽度（以 em 计）：中文/全角 1.0，英文数字 0.55。"""
    w = 0.0
    for ch in t:
        w += 1.0 if ord(ch) > 0x2E80 else 0.55
    return w


def verify(prs):
    """估算文本需要的高度（含折行），标出可能溢出的。

    python-pptx 拿不到真实渲染高度，所以按"字号 × 1.333 = px 字高"、
    "框宽 / 字宽" 估每行容量，再乘行数。宁可报得严一点，也不要把溢出漏到交付。
    """
    bad = []
    for i, s in enumerate(prs.slides, 1):
        for sh in s.shapes:
            if not sh.has_text_frame:
                continue
            tf = sh.text_frame
            if not tf.text.strip():
                continue
            h_px = sh.height / 9525
            w_px = sh.width / 9525
            need = 0.0
            for para in tf.paragraphs:
                txt = para.text.strip()
                if not txt:
                    need += 6
                    continue
                sz = max((r.font.size.pt if r.font.size else 18) for r in para.runs) if para.runs else 18
                ls = para.line_spacing if para.line_spacing else 1.2
                em_px = sz * 1.333                      # 一个全角字的像素宽
                per_line = max(1.0, w_px / em_px)       # 一行放几个全角字
                lines = max(1, int(_text_w(txt) / per_line) + (1 if _text_w(txt) % per_line > 0.05 else 0))
                need += lines * em_px * ls
            if need > h_px + 8:
                bad.append((i, tf.text.strip().split('\n')[0][:26], round(need), round(h_px)))
    return bad


if __name__ == '__main__':
    build()
    _prs = Presentation(os.path.join(ROOT, '答辩PPT.pptx'))

    # 检查一：文字需要的高度（含折行）是否超过文本框
    bad = verify(_prs)
    if bad:
        print(f'\n可能溢出 {len(bad)} 处：')
        for pg, txt, need, have in bad:
            print(f'  P{pg:02d} 「{txt}」 需要 {need}px / 框高 {have}px')
    else:
        print('文字高度：无溢出')

    # 检查二：文字框之间是否重叠（上一版"标题压副标题"就是这一类）
    def _box(sh):
        return (sh.left / 9525, sh.top / 9525,
                (sh.left + sh.width) / 9525, (sh.top + sh.height) / 9525)
    hits = []
    for i, s in enumerate(_prs.slides, 1):
        tbs = [sh for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        for a in range(len(tbs)):
            for b in range(a + 1, len(tbs)):
                x0, y0, x1, y1 = _box(tbs[a])
                u0, v0, u1, v1 = _box(tbs[b])
                ox = min(x1, u1) - max(x0, u0)
                oy = min(y1, v1) - max(y0, v0)
                if ox > 4 and oy > 4:
                    hits.append((i, tbs[a].text_frame.text.strip()[:18],
                                 tbs[b].text_frame.text.strip()[:18], round(ox), round(oy)))
    if hits:
        print(f'\n文字框重叠 {len(hits)} 处：')
        for pg, t1, t2, ox, oy in hits:
            print(f'  P{pg:02d} 「{t1}」×「{t2}」 {ox}×{oy}px')
    else:
        print('文字重叠：无')
