#!/usr/bin/env python
"""
Evaluate the EXISTING Phase-2.6 checkpoints (the models behind the Phase-3 table of the manuscript)
on the official test split and on the Bolivia hold-out event. No training.

  checkpoints_phase26_fixed/phase26_{module}_seed{seed}_best.pt   (6 modules x 3 seeds)

Model definition, attention modules and preprocessing are copied from phase26_decoder_fixed.py.
For each checkpoint, writes runs/P26_{module}_s{seed}/metrics.json + per_chip_{split}.json
(same format as train.py, so aggregate.py can be used directly).

Usage (on a GPU node, in the folder that contains train.py):
  python eval_phase26.py
"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import read_split, Sen1Floods11, eval_transform, evaluate, benchmark  # noqa: E402

BASE = os.path.join(os.environ.get("SEN1FLOODS11_BASE", "data"), "")
SPL = os.environ.get("SPLITS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits")) + "/"
CKPT = os.environ.get("PHASE3_CKPT", "checkpoints/phase3")
MODULES = ["none", "se", "cbam", "triplet", "shuffle", "simam"]
SEEDS = [42, 123, 2024]
DEC = [256, 128, 64, 32, 16]


# ---------------- attention modules (verbatim from phase26_decoder_fixed.py) ----------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels, reduced, bias=False), nn.ReLU(inplace=True),
                                nn.Linear(reduced, channels, bias=False), nn.Sigmoid())
    def forward(self, x):
        b, c, _, _ = x.size()
        return x * self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)

class ChannelGate(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.mlp = nn.Sequential(nn.Linear(channels, reduced), nn.ReLU(inplace=True), nn.Linear(reduced, channels))
    def forward(self, x):
        b, c, _, _ = x.size()
        avg = F.adaptive_avg_pool2d(x, 1).view(b, c); mx = F.adaptive_max_pool2d(x, 1).view(b, c)
        return torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1, 1)

class SpatialGate(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
    def forward(self, x):
        return torch.sigmoid(self.conv(torch.cat([x.mean(dim=1, keepdim=True), x.max(dim=1, keepdim=True)[0]], dim=1)))

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel = ChannelGate(channels, reduction); self.spatial = SpatialGate()
    def forward(self, x):
        x = x * self.channel(x)
        return x * self.spatial(x)

class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat((x.max(dim=1, keepdim=True)[0], x.mean(dim=1, keepdim=True)), dim=1)

class AttentionGate(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.zpool = ZPool(); self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)
    def forward(self, x):
        return x * torch.sigmoid(self.bn(self.conv(self.zpool(x))))

class TripletAttention(nn.Module):
    def __init__(self, channels=None, kernel_size=7):
        super().__init__()
        self.cw = AttentionGate(kernel_size); self.hc = AttentionGate(kernel_size); self.hw = AttentionGate(kernel_size)
    def forward(self, x):
        x1 = self.cw(x.permute(0, 2, 1, 3).contiguous()).permute(0, 2, 1, 3).contiguous()
        x2 = self.hc(x.permute(0, 3, 2, 1).contiguous()).permute(0, 3, 2, 1).contiguous()
        return (x1 + x2 + self.hw(x)) / 3.0

class ShuffleAttention(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        while channels % groups != 0:
            groups //= 2
        self.groups = max(groups, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        sub_c = max(channels // (2 * self.groups), 1)
        self.cweight = nn.Parameter(torch.zeros(1, sub_c, 1, 1)); self.cbias = nn.Parameter(torch.ones(1, sub_c, 1, 1))
        self.sweight = nn.Parameter(torch.zeros(1, sub_c, 1, 1)); self.sbias = nn.Parameter(torch.ones(1, sub_c, 1, 1))
        self.gn = nn.GroupNorm(sub_c, sub_c); self.sigmoid = nn.Sigmoid()
    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape
        return x.view(b, groups, c // groups, h, w).transpose(1, 2).contiguous().view(b, c, h, w)
    def forward(self, x):   # identical to the TRAINING code (phase26_decoder_fixed.py)
        b, c, h, w = x.size()
        x = x.view(b * self.groups, -1, h, w)
        x_0, x_1 = x.chunk(2, dim=1)
        xn = x_0 * self.sigmoid(self.cweight * self.avg_pool(x_0) + self.cbias)
        xs = x_1 * self.sigmoid(self.sweight * self.gn(x_1) + self.sbias)
        out = torch.cat([xn, xs], dim=1).view(b, -1, h, w)
        return self.channel_shuffle(out, 2)

class SimAM(nn.Module):
    def __init__(self, channels=None, e_lambda=1e-4):
        super().__init__()
        self.activation = nn.Sigmoid(); self.e_lambda = e_lambda
    def forward(self, x):
        b, c, h, w = x.size(); n = w * h - 1
        d = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        return x * self.activation(d / (4 * (d.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5)

def make_attention(name, c):
    return {"se": SEBlock, "cbam": CBAM, "triplet": TripletAttention,
            "shuffle": ShuffleAttention, "simam": SimAM}[name](c)

class UNetWithAttention(nn.Module):
    def __init__(self, attention_name):
        super().__init__()
        self.unet = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=2, classes=1)
        if attention_name != "none":
            self.decoder_attentions = nn.ModuleList([make_attention(attention_name, c) for c in DEC])
            for i, block in enumerate(self.unet.decoder.blocks):
                def make_fwd(orig, a):
                    def fwd(*args, **kwargs):
                        return a(orig(*args, **kwargs))
                    return fwd
                block.forward = make_fwd(block.forward, self.decoder_attentions[i])
        else:
            self.decoder_attentions = None
    def forward(self, x):
        return self.unet(x)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = SimpleNamespace(base_dir=BASE, hand_dir=BASE + "sen1floods11/v1.1/data/flood_events/HandLabeled",
                           norm="minmax", clip_min=-55.0, clip_max=25.0)
    splits = {"val": "flood_valid_data_corrected.csv", "test": "flood_test_data_corrected.csv",
              "bolivia": "flood_bolivia_data.csv"}
    loaders = {k: DataLoader(Sen1Floods11(read_split(args, SPL + v), args, eval_transform()),
                             batch_size=8, shuffle=False, num_workers=4) for k, v in splits.items()}
    print({k: len(dl.dataset) for k, dl in loaders.items()})
    rows = []
    for mod in MODULES:
        for seed in SEEDS:
            path = os.path.join(CKPT, f"phase26_{mod}_seed{seed}_best.pt")
            ck = torch.load(path, map_location=device)
            model = UNetWithAttention(mod).to(device)
            model.load_state_dict(ck["model_state_dict"], strict=True)   # fails loudly on any mismatch
            out = f"runs/P26_{mod}_s{seed}"; os.makedirs(out, exist_ok=True)
            res = dict(config=dict(module=mod, seed=seed, checkpoint=path), best_epoch=ck.get("epoch"),
                       train_minutes=0.0, saved_val_iou=ck.get("val_iou"))
            for k, dl in loaders.items():
                m, pc = evaluate(model, dl, device, amp=True)
                res[k] = m
                json.dump(pc, open(os.path.join(out, f"per_chip_{k}.json"), "w"))
            res["efficiency"] = benchmark(model, device)
            json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=2)
            chk = abs(res["val"]["iou"] - ck.get("val_iou", res["val"]["iou"]))
            print(f"{mod:8s} s{seed:<5d} val {res['val']['iou']:.4f} (saved {ck.get('val_iou', float('nan')):.4f}, diff {chk:.4f}) "
                  f"| test {res['test']['iou']:.4f} | bolivia {res['bolivia']['iou']:.4f}", flush=True)
    print("done -> python aggregate.py runs")


if __name__ == "__main__":
    main()
