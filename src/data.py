# -*- coding: utf-8 -*-
"""
数据：内容图（COCO）+ 风格图的统计量缓存

一个重要的提速设计：
    训练时风格图只用来提供"每层特征的均值/方差"。
    这些统计量和内容图无关，可以训练前一次性算好存起来。
    这样每一步就少了一遍 VGG 前向，CPU 上大概省 40% 时间。
"""
import os
import glob
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from model import STYLE_LAYERS, calc_mean_std, normalize_batch

IMG_EXT = ('.jpg', '.jpeg', '.png', '.webp')


def list_images(*folders):
    """递归收集若干文件夹下的所有图片路径。"""
    out = []
    for d in folders:
        if not d or not os.path.isdir(d):
            continue
        for ext in IMG_EXT:
            out += glob.glob(os.path.join(d, '**', '*' + ext), recursive=True)
    return sorted(set(out))


class ContentDataset(Dataset):
    """内容图：随机裁剪成方形，训练时做翻转增强。"""

    def __init__(self, files, size=256, train=True):
        self.files = files
        self.size = size
        if train:
            self.tf = transforms.Compose([
                transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomCrop(size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert('RGB')
        return self.tf(img)


class StyleLoader:
    """把风格图统一缩放到 size，用于一次性算统计量。"""

    def __init__(self, size=256):
        self.tf = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

    def __call__(self, path):
        return self.tf(Image.open(path).convert('RGB'))


@torch.no_grad()
def build_style_cache(encoder, style_files, size=256, batch=8, device='cpu'):
    """
    一次性算出所有风格图在四层的 (mean, std)。
    返回: {layer: (means[N,C,1,1], stds[N,C,1,1])}，张量放在 device 上

    device 必须和编码器一致：缓存留在 CPU 而上层在 GPU 时，
    AdaIN 的 `normalized * style_std` 会因为设备不同直接报错。
    """
    loader = StyleLoader(size)
    acc = {l: ([], []) for l in STYLE_LAYERS}
    for s in range(0, len(style_files), batch):
        chunk = style_files[s:s + batch]
        imgs = torch.stack([loader(p) for p in chunk]).to(device)
        feats = encoder(normalize_batch(imgs))
        for l in STYLE_LAYERS:
            m, sd = calc_mean_std(feats[l])
            acc[l][0].append(m)
            acc[l][1].append(sd)
    cache = {}
    for l in STYLE_LAYERS:
        cache[l] = (torch.cat(acc[l][0]), torch.cat(acc[l][1]))
    return cache


def sample_style(cache, idx):
    """按一批索引取出对应的风格统计量。idx: LongTensor[B]"""
    return {l: (cache[l][0][idx], cache[l][1][idx]) for l in STYLE_LAYERS}
