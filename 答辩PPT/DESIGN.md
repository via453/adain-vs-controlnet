# DESIGN.md · 答辩 PPT

## 全局视觉约定

### ① 画布与安全区
- 1280×720，padding 上下 60 / 左右 60，内容区 1160×600（y 60–660）
- 页眉：A1 模式——深蓝实色顶条（y 0–8，全宽），严肃答辩用
- 页脚：y 670，左「图像风格迁移 · 课程设计」14px #8B97A8，右页码 14px #1E4FA8
- 封面 / 目录 / 章节页 / 结束页豁免页脚

### ② 配色（学术风）
| 槽位 | 值 | 用途 |
|---|---|---|
| 主色 | `#1E4FA8` | 顶条、编号、强调 |
| 深色 | `#0E3F8C` | 关键数字、深底条 |
| 辅色 | `#E8EFF8` / `#F0F5FC` | 卡片底、表头 |
| 中蓝 | `#3D7BD9` | 描边、第二序列 |
| 强调红 | `#D9534F` | 失败/异常（单页 ≤3%） |
| 强调黄 | `#FFC107` | 核心数字（单页 ≤3%） |
| 正文 | `#1A2230` / `#4A5568` / `#8B97A8` | 主/副/辅 |
| 线框 | `#D6DCE5` | 1px 分隔 |
| 背景 | `#FFFFFF` / `#F7F9FC` | C 区只允许这两种 |

### ③ 字体
- 中文：思源黑体（Source Han Sans SC）；西文：Inter
- 阶梯：封面主标 64 / 章节大字 96 / 巨数 84 / 页面主标 34 / 卡片小标 26 / 正文 22 / 注释 15

### ④ 视觉母题
- 每页主标题下方一条 1px 贯通细线（`#D6DCE5`，宽 1160），仅主标题处使用，不下放到卡片
- 页码右下角固定，全篇同位置

### ⑤ 配图清单（全部为真实实验结果，非生成图）
| 文件 | 内容 | 用途 | 使用页 |
|---|---|---|---|
| `fig_main.jpg` | 10 行 3 列：原图 / A 组 / B 组 | L1 证据 | P6 |
| `fig_refs.jpg` | 5 张参考图与留白/饱和参数 | L1 证据 | P6 |
| `fig_ablation.png` | 六点步数消融曲线 | L1 证据 | P4 |
| `fig_i2i.jpg` | ControlNet vs img2img 10 组对比 | L1 证据 | P9 |
| `fig_stretch.jpg` | 硬 clamp vs 分位拉伸 10 组 | L1 证据 | P10 |
| `fig_os500.jpg` | A2(w=500) vs 原版 10 组 | L1 证据 | P10 |
| `fig_caption.jpg` | caption 实验五联 | L1 证据 | P11 |

## 逐页规划

| 页 | title | type | role | rhythm | layout | visual | density | anti_pattern |
|---|---|---|---|---|---|---|---|---|
| 1 | 图像风格迁移：两条工程路线的能力边界 | cover | hero | peak | 中央论文式标题 | 无图 | 字约 40 / 图 0 | 禁党政红金；禁印章 |
| 2 | 目录 | catalog | supporting | valley | 左深蓝栏 + 6 条目 | 无图 | 字约 60 | 禁圆球编号 |
| 3 | 两条路线：一个从零训，一个只调 0.185% | content | supporting | valley | 双栏对照 | 无图 | 字约 200 | 禁等宽四卡 |
| 4 | A 组训到 30k 就到顶了 | content | supporting | valley | 大图配文 | fig_ablation | 字约 180 / 图 1 | 禁把曲线塞进小卡 |
| 5 | 能力边界由注入位置决定 | content | supporting | valley | 三栏并列 | 无图 | 字约 260 | 禁三张深蓝实色卡 |
| 6 | 参考图比方法更能决定结论 | content | hero | peak | 大图 + 数据条 | fig_main + fig_refs | 字约 170 / 图 2 | 禁 50:50 等分 |
| 7 | 准与好看，两条路线各占一头 | content | supporting | valley | 双栏对照 | 无图 | 字约 240 | 禁把两列写成优劣 |
| 8 | 三个指标，三种偏袒 | content | supporting | valley | 表格 + 结论条 | 无图 | 字约 220 | 禁表格加装饰图标 |
| 9 | B 组换成 img2img：内容终于保住了 | content | hero | peak | 大图 + 洞察 | fig_i2i | 字约 190 / 图 1 | 禁把图缩到 40% 以下 |
| 10 | 白斑的真相：动态范围被截断 | content | supporting | valley | 双图对照 | fig_stretch + fig_os500 | 字约 200 / 图 2 | 禁两图不等高 |
| 11 | 一个负结果：改 caption 反而更糟 | content | supporting | valley | 大图 + 结论条 | fig_caption | 字约 180 / 图 1 | 禁把负结果说成方法失败 |
| 12 | 结论：没有万能方法，只有适配的参考图 | ending | hero | peak | 结论条 + 四问 | 无图 | 字约 150 | 禁感谢页套话 |
