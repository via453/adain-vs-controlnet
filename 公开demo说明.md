# 公开 Demo 素材说明

供 GitHub 仓库 README 引用。这一组对比图**可以公开分发**，因为两张来源都允许：

| 素材 | 来源 | 许可 |
|---|---|---|
| 内容图（10 张） | COCO val2017 | COCO 数据集许可（允许研究与再分发） |
| 风格参考图（1 张） | 葛饰北斋《凯风快晴》（赤富士），克利夫兰艺术博物馆开放获取 | **CC0** |

> ⚠️ **需要你核对一次**：这批浮世绘在本地目录里没有附带来源元数据，
> CC0 的说法来自你的转述。公开前建议到克利夫兰博物馆的 Open Access 页面按图名确认一次，
> 并在 README 里写出该馆的 object 链接。如果来源不确定，宁可换成该馆页面上明确标注 CC0 的另一张。

## 文件

| 文件 | 内容 |
|---|---|
| `runs/progress/ukiyoe_demo.jpg` | **8 行** × 4 列总图（去掉大象合影与 STOP 牌两张） |
| `outputs/adain_ukiyoe/` | A 组输出（10 张） |
| `outputs/sd_ukiyoe_cn/` | B 组 ControlNet 输出（10 张） |
| `outputs/sd_ukiyoe_i2i/` | B 组 img2img 输出（10 张） |
| `../风格集/浮世绘/ukiyoe_065.jpg` | 参考图本体 |

## 这一组实际拍到了什么

**A 组在这张参考图上失效了，而且是系统性的。**

看到的现象：A 组输出整体变成米灰、颜色发白，几乎没有浮世绘的深蓝与朱红；
ControlNet 反而把"深红 + 墨蓝"的配色抓得很准，但把内容改写了；
img2img 结构最稳，但风格最弱。

我还试了另外四张浮世绘（红花、海浪、人物、红鹰），**A 组全部变灰**。所以这不是选图问题。

**原因**：浮世绘的色彩是**局部**的——一朵红花、一段山体、一片云；
AdaIN 搬的是**全图**的均值与方差，局部浓色在平均时被纸底的米黄稀释掉了。
这和报告里"94.6% 留白的参考图只能搬到接近白"是同一类失效：**统计量描述不了空间分布**。

**要不要用这张做 demo**：我建议**用**。理由是它比"挑一张好看的"更有信息量——
读者一眼能看出"结构保住了但画风没进来"，而这正是这个项目想讲的事。
README 里可以配一句：

> 注意第二列：结构完好，但颜色几乎没变。这不是参数没调好，
> 而是 AdaIN 只搬全图统计量、搬不动局部色彩——这条边界在报告 3.5 节有推导。

如果一定想要"A 组也好看"的 demo，得换参考图类型（高饱和扁平色块那类），
但那批图的来源不适合公开，需要另找 CC0 素材重做。

## 复现命令

```bash
# A 组（A2-full 权重，alpha 0.5，硬 clamp）
python src/stylize.py --ckpt runs/final512_os500/last.pt \
  --content 测试图 --style "../风格集/浮世绘/ukiyoe_065.jpg" \
  --alpha 0.5 --size 512 --suffix _adain --device cuda --post clamp \
  --out outputs/adain_ukiyoe

# B 组 ControlNet
python src/sd_controlnet.py --content 测试图 --size 512 --steps 28 --cfg 5.0 --control 1.0 \
  --device cuda --captions 测试图/_caption.tsv \
  --prompt "japanese ukiyo-e woodblock print, deep indigo mountain, vermilion red clouds, \
cream paper sky, flat color planes, bold black ink outlines, visible woodgrain texture" \
  --negative "photo, realistic, 3d render, blurry, modern, digital art, text, watermark" \
  --out outputs/sd_ukiyoe_cn

# B 组 img2img
python src/sd_img2img.py --content 测试图 --strength 0.45 --suffix _i2i --device cuda \
  --prompt "ukiyo-e woodblock print, deep indigo and vermilion, flat color planes, bold ink contour" \
  --neg "photo, realistic, 3d render, blurry" --out outputs/sd_ukiyoe_i2i
```

## README 里可以直接用的图

| 用途 | 文件 |
|---|---|
| 首屏主图（浮世绘 demo） | `runs/progress/ukiyoe_demo.jpg` |
| a6 那组（两条路线都能用） | `runs/compare_a6/grid_ab.jpg` ← **注意：这批参考图来源不明，公开前需替换** |
| 双峰失效对照 | `runs/compare_comic/grid_ab.jpg` ← 同上 |
| 过冲修复前后 | `runs/progress/os500_full_vs_a.jpg` ← 同上 |
| 训练曲线 | `runs/progress/step_ablation.png` ← 无版权问题，可直接用 |

**除浮世绘 demo 外，其他对比图里都含"来源不明的第三方插画"（a6 / image_011 / image_006 那几组），
公开前必须替换成 CC0 素材重跑，或者干脆不放图、只放数字。**


---

## 更新（12-07 晚）

- 演示图改为 **8 组**，去掉了 0001（人象合影）与 0005（STOP 牌）——用户要求换掉这两张。
  剩余：棒球、餐盒、餐桌、街道、岩石羊、摩托、鸡肉饭、猫。
- 网站新增「浮世绘·赤富士」风格选项并设为默认（`web/static/ref_ukiyoe.jpg`），
  这样网站截图本身也只用 CC0 素材，可以直接放进 README。
- 截图存于 `web/shots/`：`home.png`（报告页首屏）、`demo.png`（交互页）。
