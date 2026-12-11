"""
Phase 2 (skip connections) - Rerun of 5 failed configs due to premature
early stopping (best_epoch < 20 in the original run).
Only patience was increased from 20 to 35; everything else identical.

Failed configs being rerun:
    - none,    seed 123  (best_epoch=13, iou=0.6087)
    - cbam,    seed 2024 (best_epoch=6,  iou=0.5230)
    - shuffle, seed 123  (best_epoch=13, iou=0.5913)
    - simam,   seed 123  (best_epoch=15, iou=0.6045)
    - simam,   seed 2024 (best_epoch=1,  iou=0.3985)

Usage:
    python phase2_skip_rerun.py

After this finishes, merge phase2_skip_rerun_summary.csv into
phase2_skip_summary.csv by replacing the 5 corresponding rows.
"""

import os
import csv
import time
import random
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from segmentation_models_pytorch.encoders import get_encoder
import albumentations as A
from albumentations.pytorch import ToTensorV2

CONFIG = {
    "base_dir": "/home/mkzadri/hsm/sen1flood11/",
    "train_csv": "/home/mkzadri/hsm/sen1flood11/sen1floods11/v1.1/splits/flood_handlabeled/flood_train_data_corrected.csv",
    "val_csv":   "/home/mkzadri/hsm/sen1flood11/sen1floods11/v1.1/splits/flood_handlabeled/flood_valid_data_corrected.csv",
    "checkpoint_dir": "/home/mkzadri/sar-attention-experiments/checkpoints",
    "results_dir": "/home/mkzadri/sar-attention-experiments/results_skip",

    "encoder": "resnet18",
    "encoder_weights": "imagenet",

    "tversky_alpha": 0.7,
    "tversky_beta": 0.3,
    "lr": 1e-4,
    "batch_size": 8,
    "weight_decay": 1e-4,

    "epochs": 100,
    "early_stopping_patience": 35,   # <- increased from 20
    "early_stopping_min_delta": 0.001,
    "num_workers": 4,
    "grad_clip_norm": 1.0,
    "use_amp": True,

    "ignore_index": -1,
    "sar_min_db": -55.0,
    "sar_max_db": 25.0,
    "in_channels": 2,
    "classes": 1,

    # only the 5 failed (attention, seed) pairs
    "reruns": [
        ("none", 123),
        ("cbam", 2024),
        ("shuffle", 123),
        ("simam", 123),
        ("simam", 2024),
    ],
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False), nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ChannelGate(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.mlp = nn.Sequential(nn.Linear(channels, reduced), nn.ReLU(inplace=True), nn.Linear(reduced, channels))

    def forward(self, x):
        b, c, _, _ = x.size()
        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)
        mx = F.adaptive_max_pool2d(x, 1).view(b, c)
        out = self.mlp(avg) + self.mlp(mx)
        return torch.sigmoid(out).view(b, c, 1, 1)


class SpatialGate(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.max(dim=1, keepdim=True)[0]
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel = ChannelGate(channels, reduction)
        self.spatial = SpatialGate()

    def forward(self, x):
        x = x * self.channel(x)
        x = x * self.spatial(x)
        return x


class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat((x.max(dim=1, keepdim=True)[0], x.mean(dim=1, keepdim=True)), dim=1)


class AttentionGate(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.zpool = ZPool()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        x_compress = self.zpool(x)
        x_out = self.conv(x_compress)
        x_out = self.bn(x_out)
        return x * torch.sigmoid(x_out)


class TripletAttention(nn.Module):
    def __init__(self, channels=None, kernel_size=7):
        super().__init__()
        self.cw = AttentionGate(kernel_size)
        self.hc = AttentionGate(kernel_size)
        self.hw = AttentionGate(kernel_size)

    def forward(self, x):
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.cw(x_perm1).permute(0, 2, 1, 3).contiguous()
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.hc(x_perm2).permute(0, 3, 2, 1).contiguous()
        x_out3 = self.hw(x)
        return (x_out1 + x_out2 + x_out3) / 3.0


class ShuffleAttention(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        while channels % groups != 0:
            groups //= 2
        self.groups = max(groups, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        sub_c = max(channels // (2 * self.groups), 1)
        self.cweight = nn.Parameter(torch.zeros(1, sub_c, 1, 1))
        self.cbias = nn.Parameter(torch.ones(1, sub_c, 1, 1))
        self.sweight = nn.Parameter(torch.zeros(1, sub_c, 1, 1))
        self.sbias = nn.Parameter(torch.ones(1, sub_c, 1, 1))
        self.gn = nn.GroupNorm(sub_c, sub_c)
        self.sigmoid = nn.Sigmoid()

    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape
        x = x.view(b, groups, c // groups, h, w)
        x = x.transpose(1, 2).contiguous()
        return x.view(b, c, h, w)

    def forward(self, x):
        b, c, h, w = x.size()
        x = x.view(b * self.groups, -1, h, w)
        x_0, x_1 = x.chunk(2, dim=1)
        xn = self.avg_pool(x_0)
        xn = self.cweight * xn + self.cbias
        xn = x_0 * self.sigmoid(xn)
        xs = self.gn(x_1)
        xs = self.sweight * xs + self.sbias
        xs = x_1 * self.sigmoid(xs)
        out = torch.cat([xn, xs], dim=1)
        out = out.view(b, -1, h, w)
        return self.channel_shuffle(out, 2)


class SimAM(nn.Module):
    def __init__(self, channels=None, e_lambda=1e-4):
        super().__init__()
        self.activation = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_sq = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_sq / (4 * (x_minus_mu_sq.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * self.activation(y)


def get_attention(name, channels):
    if name == "none":
        return nn.Identity()
    elif name == "se":
        return SEBlock(channels)
    elif name == "cbam":
        return CBAM(channels)
    elif name == "triplet":
        return TripletAttention(channels)
    elif name == "shuffle":
        return ShuffleAttention(channels)
    elif name == "simam":
        return SimAM(channels)
    else:
        raise ValueError(f"Unknown attention: {name}")


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, attention_type="none"):
        super().__init__()
        self.attention = (get_attention(attention_type, skip_channels) if skip_channels > 0 else nn.Identity())
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            skip = self.attention(skip)
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class UNetWithAttention(nn.Module):
    def __init__(self, encoder_name="resnet18", encoder_weights="imagenet",
                 in_channels=2, classes=1, attention_type="none",
                 decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = get_encoder(encoder_name, in_channels=in_channels, depth=5, weights=encoder_weights)
        enc_ch = self.encoder.out_channels
        head_channels = enc_ch[-1]
        in_ch_list = [head_channels] + list(decoder_channels[:-1])
        skip_ch_list = list(enc_ch[1:-1][::-1]) + [0]
        out_ch_list = list(decoder_channels)
        self.blocks = nn.ModuleList([
            DecoderBlock(in_c, skip_c, out_c, attention_type=attention_type)
            for in_c, skip_c, out_c in zip(in_ch_list, skip_ch_list, out_ch_list)])
        self.seg_head = nn.Conv2d(decoder_channels[-1], classes, kernel_size=1)

    def forward(self, x):
        feats = self.encoder(x)[1:][::-1]
        x = feats[0]
        skips = feats[1:] + [None]
        for block, skip in zip(self.blocks, skips):
            x = block(x, skip)
        return self.seg_head(x)


class Sen1Floods11Dataset(Dataset):
    def __init__(self, csv_path, base_dir, transform=None, sar_min=-55.0, sar_max=25.0):
        self.df = pd.read_csv(csv_path, header=None, names=["s1_path", "label_path"])
        self.base_dir = base_dir
        self.transform = transform
        self.sar_min = sar_min
        self.sar_max = sar_max

    def __len__(self):
        return len(self.df)

    def _load_sar(self, path):
        with rasterio.open(path) as src:
            img = src.read().astype(np.float32)
        img = np.nan_to
