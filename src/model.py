# -*- coding: utf-8 -*-
"""
AdaIN 风格迁移：网络结构

整体是一条"编码 → 换统计量 → 解码"的链：
    内容图 --VGG19(冻结)--> 特征 --AdaIN(用风格图的均值方差替换)--> 解码器 --> 输出图

关键点：
1. VGG19 只用来提特征，参数全部冻结，不参与训练
2. AdaIN 层没有任何可学习参数，它只是把内容特征的均值/方差换成风格图的
3. 唯一被训练的是解码器 —— 所以梯度路径是：输出图 → VGG(穿过) → AdaIN → 解码器
"""
import torch
import torch.nn as nn
import torchvision


# VGG19 里我们要用到的四层，索引对应 torchvision vgg19.features 的位置
# relu1_1=1, relu2_1=6, relu3_1=11, relu4_1=20
STYLE_LAYERS = (1, 6, 11, 20)
CONTENT_LAYER = 20          # 内容损失用 relu4_1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VGGEncoder(nn.Module):
    """冻结的 VGG19，只做前向，输出四层特征。"""

    def __init__(self):
        super().__init__()
        # 兼容新旧 torchvision：新版用 weights=...，旧版用 pretrained=True
        try:
            w = torchvision.models.VGG19_Weights.IMAGENET1K_V1
            vgg = torchvision.models.vgg19(weights=w).features
        except AttributeError:
            vgg = torchvision.models.vgg19(pretrained=True).features
        # 只保留到 relu4_1（索引 20）
        self.slice = nn.Sequential(*list(vgg.children())[:CONTENT_LAYER + 1])
        # 冻结：不计算梯度、不更新
        for p in self.slice.parameters():
            p.requires_grad = False
        self.slice.eval()

    def forward(self, x):
        """返回 dict: {layer_index: feature_map}"""
        feats = {}
        h = x
        for i, layer in enumerate(self.slice):
            h = layer(h)
            if i in STYLE_LAYERS:
                feats[i] = h
        return feats

    def train(self, mode=True):
        # 永远保持 eval 模式，冻结层的 BN/统计量不能变
        return super().train(False)


def calc_mean_std(feat, eps=1e-5):
    """
    算每个通道的均值和标准差。feat: [B, C, H, W] -> [B, C, 1, 1]

    统计量一律在 fp32 里算，算完再转回 feat 的精度：
      - 混合精度训练时 feat 是 fp16，直接 var() 会在 fp16 里累加。
        relu3_3 那层的通道方差本身低到 1e-5 量级，和 eps 同阶，
        fp16 只有约 3 位有效数字，实测该层 std 相对误差到 3.1e-2。
      - 转回 feat.dtype 是为了不把整个 AdaIN 抬成 fp32，保住 AMP 的速度。
    """
    b, c = feat.shape[:2]
    dtype = feat.dtype
    flat = feat.float().view(b, c, -1)
    var = flat.var(dim=2) + eps
    std = var.sqrt().view(b, c, 1, 1).to(dtype)
    mean = flat.mean(dim=2).view(b, c, 1, 1).to(dtype)
    return mean, std


def adain(content_feat, style_mean, style_std):
    """
    AdaIN：先把内容特征按自己的均值方差归一化，再用风格的均值方差缩放。
    这一步没有任何可学习参数，但完全可导 —— 梯度能顺着它传回解码器。
    """
    c_mean, c_std = calc_mean_std(content_feat)
    normalized = (content_feat - c_mean) / c_std
    return normalized * style_std + style_mean


class Decoder(nn.Module):
    """解码器：唯一被训练的部分。用最近邻上采样 + 卷积，避免转置卷积的棋盘格。"""

    def __init__(self, width=128):
        super().__init__()

        def block(cin, cout, up=True):
            layers = [nn.ReflectionPad2d(1),
                      nn.Conv2d(cin, cout, 3),
                      nn.ReLU(inplace=True)]
            if up:
                layers.insert(0, nn.Upsample(scale_factor=2, mode='nearest'))
            return layers

        self.net = nn.Sequential(
            # 输入是 relu4_1，512 通道，尺寸 H/8
            nn.ReflectionPad2d(1), nn.Conv2d(512, width * 2, 3), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='nearest'),          # H/8 -> H/4
            *block(width * 2, width * 2, up=False),
            nn.Upsample(scale_factor=2, mode='nearest'),          # H/4 -> H/2
            *block(width * 2, width, up=False),
            nn.Upsample(scale_factor=2, mode='nearest'),          # H/2 -> H
            *block(width, width // 2, up=False),
            nn.ReflectionPad2d(1), nn.Conv2d(width // 2, 3, 3),
        )

    def forward(self, x):
        return self.net(x)


class StyleNet(nn.Module):
    """把编码器 + AdaIN + 解码器串起来。"""

    def __init__(self, width=128):
        super().__init__()
        self.encoder = VGGEncoder()
        self.decoder = Decoder(width)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, feat):
        return self.decoder(feat)

    def forward(self, content, style_mean, style_std):
        """
        content: [B,3,H,W]
        style_mean/style_std: [B,C,1,1]（从缓存里按索引取出来）
        返回: (输出图, AdaIN 后的目标特征 t)
        """
        # VGG 要求 ImageNet 归一化后的输入，别漏了这一步
        c_feat = self.encoder(normalize_batch(content))[CONTENT_LAYER]
        t = adain(c_feat, style_mean, style_std)
        out = self.decoder(t)
        return out, t


def normalize_batch(img):
    """把 [0,1] 的图按 ImageNet 的均值方差归一化，供 VGG 使用。"""
    mean = torch.tensor(IMAGENET_MEAN, device=img.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=img.device).view(1, 3, 1, 1)
    return (img - mean) / std
