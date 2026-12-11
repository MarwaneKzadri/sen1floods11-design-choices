"""
Phase 2.6 - Per-image visualization (correct, explicit attention).

For each selected test image it creates a folder:
    viz_phase26/img_{idx:03d}/
        sar_vv.png
        ground_truth.png
        pred_none_iou{...}.png
        pred_se_iou{...}.png
        ... (one per module)
and at the end a recap grid:
    viz_phase26/grid_all_modules.png   (rows = images, cols = SAR/GT/modules)

Uses phase26 checkpoints and EXPLICIT decoder attention (no hooks), so the
predictions are the real, reproducible ones.

Edit N_IMAGES / IMAGE_INDICES to choose which test images to render.

Usage:
    python viz_phase26.py
"""

import os
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.cuda.amp import autocast

# ============================================================
# CONFIG
# ============================================================
BASE_DIR  = "/home/mkzadri/hsm/sen1flood11"
TEST_CSV  = f"{BASE_DIR}/sen1floods11/v1.1/splits/flood_handlabeled/flood_test_data_corrected.csv"
CKPT_DIR  = "/home/mkzadri/sar-attention-experiments/checkpoints_phase26_fixed"
OUT_DIR   = "/home/mkzadri/sar-attention-experiments/results/viz_phase26"
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAR_MIN, SAR_MAX = -55.0, 25.0
IGNORE_IDX = -1
DECODER_OUT_CHANNELS = [256, 128, 64, 32, 16]
DPI = 300

# Best seed per module (from phase26_fixed_summary.csv)
BEST_SEEDS = {"none":2024, "se":2024, "cbam":42, "triplet":2024, "shuffle":123, "simam":42}
MODULES = ["none", "se", "cbam", "triplet", "shuffle", "simam"]
LABELS  = {"none":"Baseline","se":"SE","cbam":"CBAM","triplet":"Triplet","shuffle":"Shuffle","simam":"SimAM"}

# WHICH IMAGES: either set explicit indices, or N_IMAGES auto-selected by IoU spread
IMAGE_INDICES = None          # e.g. [0, 5, 12, 30]; None = auto
N_IMAGES = 6                  # used only if IMAGE_INDICES is None

# flood colormap: 0 non-flood (dark), 1 flood (blue)
FLOOD_CMAP = ListedColormap(["#15191f", "#2b7bba"])

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# ATTENTION MODULES + MODEL (explicit, no hooks) - same as phase26
# ============================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels, reduced, bias=False), nn.ReLU(inplace=True),
                                nn.Linear(reduced, channels, bias=False), nn.Sigmoid())
    def forward(self, x):
        b, c, _, _ = x.size(); y = self.avg_pool(x).view(b, c)
        return x * self.fc(y).view(b, c, 1, 1)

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
        avg = x.mean(dim=1, keepdim=True); mx = x.max(dim=1, keepdim=True)[0]
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__(); self.channel = ChannelGate(channels, reduction); self.spatial = SpatialGate()
    def forward(self, x):
        x = x * self.channel(x); x = x * self.spatial(x); return x

class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat((x.max(dim=1, keepdim=True)[0], x.mean(dim=1, keepdim=True)), dim=1)

class AttentionGate(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__(); self.zpool = ZPool()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False); self.bn = nn.BatchNorm2d(1)
    def forward(self, x):
        return x * torch.sigmoid(self.bn(self.conv(self.zpool(x))))

class TripletAttention(nn.Module):
    def __init__(self, channels=None, kernel_size=7):
        super().__init__()
        self.cw = AttentionGate(kernel_size); self.hc = AttentionGate(kernel_size); self.hw = AttentionGate(kernel_size)
    def forward(self, x):
        x1 = self.cw(x.permute(0,2,1,3).contiguous()).permute(0,2,1,3).contiguous()
        x2 = self.hc(x.permute(0,3,2,1).contiguous()).permute(0,3,2,1).contiguous()
        x3 = self.hw(x)
        return (x1 + x2 + x3) / 3.0

class ShuffleAttention(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        while channels % groups != 0: groups //= 2
        self.groups = max(groups, 1); self.avg_pool = nn.AdaptiveAvgPool2d(1)
        sub_c = max(channels // (2 * self.groups), 1)
        self.cweight = nn.Parameter(torch.zeros(1, sub_c, 1, 1)); self.cbias = nn.Parameter(torch.ones(1, sub_c, 1, 1))
        self.sweight = nn.Parameter(torch.zeros(1, sub_c, 1, 1)); self.sbias = nn.Parameter(torch.ones(1, sub_c, 1, 1))
        self.gn = nn.GroupNorm(sub_c, sub_c); self.sigmoid = nn.Sigmoid()
    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape; x = x.view(b, groups, c // groups, h, w)
        return x.transpose(1, 2).contiguous().view(b, c, h, w)
    def forward(self, x):
        b, c, h, w = x.size(); x = x.view(b * self.groups, -1, h, w); x0, x1 = x.chunk(2, dim=1)
        xn = self.avg_pool(x0); xn = x0 * self.sigmoid(self.cweight * xn + self.cbias)
        xs = self.gn(x1); xs = x1 * self.sigmoid(self.sweight * xs + self.sbias)
        out = torch.cat([xn, xs], dim=1).view(b, -1, h, w)
        return self.channel_shuffle(out, 2)

class SimAM(nn.Module):
    def __init__(self, channels=None, e_lambda=1e-4):
        super().__init__(); self.activation = nn.Sigmoid(); self.e_lambda = e_lambda
    def forward(self, x):
        b, c, h, w = x.size(); n = w * h - 1
        d = (x - x.mean(dim=[2,3], keepdim=True)).pow(2)
        y = d / (4*(d.sum(dim=[2,3], keepdim=True)/n + self.e_lambda)) + 0.5
        return x * self.activation(y)

def make_attention(name, channels):
    return {"none":nn.Identity(), "se":SEBlock, "cbam":CBAM, "triplet":TripletAttention,
            "shuffle":ShuffleAttention, "simam":SimAM}[name](channels) if name!="none" else nn.Identity()

class UNetWithAttention(nn.Module):
    def __init__(self, attention_name="none"):
        super().__init__()
        self.unet = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=2, classes=1)
        if attention_name != "none":
            self.decoder_attentions = nn.ModuleList([make_attention(attention_name, c) for c in DECODER_OUT_CHANNELS])
            for i, block in enumerate(self.unet.decoder.blocks):
                a = self.decoder_attentions[i]; orig = block.forward
                def mk(o, att):
                    def fwd(*args, **kw): return att(o(*args, **kw))
                    return fwd
                block.forward = mk(orig, a)
    def forward(self, x):
        return self.unet(x)

# ============================================================
# HELPERS
# ============================================================
def load_sar(path):
    with rasterio.open(path) as src:
        img = src.read().astype(np.float32)
    img = np.nan_to_num(img, nan=SAR_MIN, posinf=SAR_MAX, neginf=SAR_MIN)
    img = np.clip(img, SAR_MIN, SAR_MAX)
    return (img - SAR_MIN) / (SAR_MAX - SAR_MIN)

def load_mask(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.int64)

def load_model(name):
    seed = BEST_SEEDS[name]
    path = os.path.join(CKPT_DIR, f"phase26_{name}_seed{seed}_best.pt")
    model = UNetWithAttention(attention_name=name).to(DEVICE)
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model

def predict(model, image_raw):
    t = A.Compose([ToTensorV2()])
    img = np.transpose(image_raw, (1, 2, 0))
    aug = t(image=img, mask=np.zeros(img.shape[:2], dtype=np.int64))
    x = aug["image"].float().unsqueeze(0).to(DEVICE)
    with torch.no_grad(), autocast():
        logit = model(x)
    return (torch.sigmoid(logit.squeeze()) > 0.5).cpu().numpy().astype(np.uint8)

def compute_iou(pred, mask):
    valid = mask != IGNORE_IDX
    tp = ((pred==1)&(mask==1)&valid).sum()
    fp = ((pred==1)&(mask==0)&valid).sum()
    fn = ((pred==0)&(mask==1)&valid).sum()
    return float(tp / (tp + fp + fn + 1e-7))

def save_single(arr, path, is_mask=True):
    fig, ax = plt.subplots(figsize=(4,4))
    if is_mask:
        ax.imshow(arr, cmap=FLOOD_CMAP, vmin=0, vmax=1)
    else:
        ax.imshow(arr, cmap="gray")
    ax.axis("off"); plt.subplots_adjust(0,0,1,1)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0); plt.close()

# ============================================================
# MAIN
# ============================================================
def main():
    df = pd.read_csv(TEST_CSV, header=None)
    print(f"Test set: {len(df)} images")

    print("Loading models...")
    models = {m: load_model(m) for m in MODULES}
    print("  done.")

    # choose images
    if IMAGE_INDICES is not None:
        indices = IMAGE_INDICES
    else:
        # auto: spread by SE IoU (easy -> hard)
        scored = []
        for idx in range(len(df)):
            img = load_sar(os.path.join(BASE_DIR, df.iloc[idx,0]))
            msk = load_mask(os.path.join(BASE_DIR, df.iloc[idx,1]))
            valid = msk != IGNORE_IDX
            if valid.sum()==0 or (msk[valid]==1).mean() < 0.05:
                continue
            iou = compute_iou(predict(models["se"], img), msk)
            scored.append((idx, iou))
        scored.sort(key=lambda x: x[1])
        if len(scored)==0:
            indices = list(range(min(N_IMAGES, len(df))))
        else:
            picks = np.linspace(0, len(scored)-1, N_IMAGES).astype(int)
            indices = [scored[p][0] for p in picks]
    print(f"Selected images: {indices}")

    # per-image folders + collect for grid
    grid_rows = []
    for idx in indices:
        img = load_sar(os.path.join(BASE_DIR, df.iloc[idx,0]))
        msk = load_mask(os.path.join(BASE_DIR, df.iloc[idx,1]))
        valid = msk != IGNORE_IDX
        d = os.path.join(OUT_DIR, f"img_{idx:03d}")
        os.makedirs(d, exist_ok=True)

        save_single(img[0], os.path.join(d, "sar_vv.png"), is_mask=False)
        save_single(np.where(valid, msk, 0).astype(float), os.path.join(d, "ground_truth.png"))

        preds = {}
        for m in MODULES:
            p = predict(models[m], img)
            iou = compute_iou(p, msk)
            preds[m] = (np.where(valid, p, 0).astype(float), iou)
            save_single(preds[m][0], os.path.join(d, f"pred_{m}_iou{iou:.3f}.png"))
        grid_rows.append((idx, img[0], np.where(valid, msk, 0).astype(float), preds))
        print(f"  img {idx:03d} -> {d}")

    # recap grid: cols = SAR, GT, modules
    ncol = 2 + len(MODULES)
    nrow = len(grid_rows)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol*2.0, nrow*2.0))
    if nrow == 1:
        axes = axes[None, :]
    col_titles = ["SAR (VV)", "Ground Truth"] + [LABELS[m] for m in MODULES]
    for r,(idx, sar, gt, preds) in enumerate(grid_rows):
        axes[r,0].imshow(sar, cmap="gray"); axes[r,0].axis("off")
        axes[r,1].imshow(gt, cmap=FLOOD_CMAP, vmin=0, vmax=1); axes[r,1].axis("off")
        for c,m in enumerate(MODULES):
            pm, iou = preds[m]
            axes[r,2+c].imshow(pm, cmap=FLOOD_CMAP, vmin=0, vmax=1); axes[r,2+c].axis("off")
            axes[r,2+c].set_title(f"IoU={iou:.3f}", fontsize=8)
    for c,t in enumerate(col_titles):
        axes[0,c].set_title(f"{t}\n", fontsize=10, fontweight="bold")
    plt.tight_layout()
    grid_path = os.path.join(OUT_DIR, "grid_all_modules.png")
    plt.savefig(grid_path, dpi=DPI, bbox_inches="tight"); plt.close()
    print(f"\nGrid saved: {grid_path}")
    print(f"Per-image folders in: {OUT_DIR}")

if __name__ == "__main__":
    main()
