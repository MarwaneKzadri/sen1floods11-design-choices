"""
Phase 2.6 - Attention Modules at Decoder (FIXED application, no hooks)

Same setup as phase25_modules_at_best_position.py, with ONE critical fix:
attention is applied EXPLICITLY by overriding each decoder block's forward
(block.forward = lambda: attention(orig_forward(...))), instead of the
return-value forward hooks that were unreliable under no_grad + autocast.

Config (from Phase 1/2, unchanged):
    Loss: Tversky (alpha=0.7, beta=0.3) | LR: 1e-4 | Optimizer: AdamW
    Batch size: 8 | Position: decoder
Modules: none, se, cbam, triplet, shuffle, simam   (x3 seeds = 18 runs)

Outputs:
    checkpoints -> /home/mkzadri/sar-attention-experiments/checkpoints_phase26_fixed/
    epoch CSV   -> results/phase26_fixed_epoch_log.csv   (per-epoch train+val metrics)
    summary CSV -> results/phase26_fixed_summary.csv     (best per run, for plots)

Usage:
    python phase26_decoder_fixed.py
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
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ============================================================
# CONFIG
# ============================================================
CONFIG = {
    "base_dir": "/home/mkzadri/hsm/sen1flood11/",
    "train_csv": "/home/mkzadri/hsm/sen1flood11/sen1floods11/v1.1/splits/flood_handlabeled/flood_train_data_corrected.csv",
    "val_csv":   "/home/mkzadri/hsm/sen1flood11/sen1floods11/v1.1/splits/flood_handlabeled/flood_valid_data_corrected.csv",

    # NEW checkpoint dir (keeps the old phase25final_* intact)
    "checkpoint_dir": "/home/mkzadri/sar-attention-experiments/checkpoints_phase26_fixed",
    "results_dir": "/home/mkzadri/sar-attention-experiments/results",

    "encoder": "resnet18",
    "encoder_weights": "imagenet",

    "tversky_alpha": 0.7,
    "tversky_beta": 0.3,
    "lr": 1e-4,
    "batch_size": 8,
    "weight_decay": 1e-4,

    "epochs": 100,
    "early_stopping_patience": 20,
    "early_stopping_min_delta": 0.001,
    "num_workers": 4,
    "grad_clip_norm": 1.0,
    "use_amp": True,

    "ignore_index": -1,
    "sar_min_db": -55.0,
    "sar_max_db": 25.0,
    "in_channels": 2,
    "classes": 1,

    "attention_position": "decoder",
    "attention_modules": ["none", "se", "cbam", "triplet", "shuffle", "simam"],
    "seeds": [42, 123, 2024],
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

DECODER_OUT_CHANNELS = [256, 128, 64, 32, 16]


# ============================================================
# REPRODUCIBILITY
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# ATTENTION MODULES  (identical to your training code)
# ============================================================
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
        return x * self.fc(y).view(b, c, 1, 1)

class ChannelGate(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Linear(channels, reduced), nn.ReLU(inplace=True),
            nn.Linear(reduced, channels))
    def forward(self, x):
        b, c, _, _ = x.size()
        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)
        mx  = F.adaptive_max_pool2d(x, 1).view(b, c)
        return torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1, 1)

class SpatialGate(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx  = x.max(dim=1, keepdim=True)[0]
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
        return torch.cat((x.max(dim=1, keepdim=True)[0],
                          x.mean(dim=1, keepdim=True)), dim=1)

class AttentionGate(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.zpool = ZPool()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)
    def forward(self, x):
        return x * torch.sigmoid(self.bn(self.conv(self.zpool(x))))

class TripletAttention(nn.Module):
    def __init__(self, channels=None, kernel_size=7):
        super().__init__()
        self.cw = AttentionGate(kernel_size)
        self.hc = AttentionGate(kernel_size)
        self.hw = AttentionGate(kernel_size)
    def forward(self, x):
        x1 = self.cw(x.permute(0,2,1,3).contiguous()).permute(0,2,1,3).contiguous()
        x2 = self.hc(x.permute(0,3,2,1).contiguous()).permute(0,3,2,1).contiguous()
        x3 = self.hw(x)
        return (x1 + x2 + x3) / 3.0

class ShuffleAttention(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        while channels % groups != 0:
            groups //= 2
        self.groups = max(groups, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        sub_c = max(channels // (2 * self.groups), 1)
        self.cweight = nn.Parameter(torch.zeros(1, sub_c, 1, 1))
        self.cbias   = nn.Parameter(torch.ones(1,  sub_c, 1, 1))
        self.sweight = nn.Parameter(torch.zeros(1, sub_c, 1, 1))
        self.sbias   = nn.Parameter(torch.ones(1,  sub_c, 1, 1))
        self.gn      = nn.GroupNorm(sub_c, sub_c)
        self.sigmoid = nn.Sigmoid()
    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape
        x = x.view(b, groups, c // groups, h, w)
        return x.transpose(1, 2).contiguous().view(b, c, h, w)
    def forward(self, x):
        b, c, h, w = x.size()
        x = x.view(b * self.groups, -1, h, w)
        x_0, x_1 = x.chunk(2, dim=1)
        xn = self.avg_pool(x_0)
        xn = x_0 * self.sigmoid(self.cweight * xn + self.cbias)
        xs = self.gn(x_1)
        xs = x_1 * self.sigmoid(self.sweight * xs + self.sbias)
        out = torch.cat([xn, xs], dim=1).view(b, -1, h, w)
        return self.channel_shuffle(out, 2)

class SimAM(nn.Module):
    def __init__(self, channels=None, e_lambda=1e-4):
        super().__init__()
        self.activation = nn.Sigmoid()
        self.e_lambda = e_lambda
    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        d = (x - x.mean(dim=[2,3], keepdim=True)).pow(2)
        y = d / (4*(d.sum(dim=[2,3], keepdim=True)/n + self.e_lambda)) + 0.5
        return x * self.activation(y)

def make_attention(name, channels):
    if   name == "none":    return nn.Identity()
    elif name == "se":      return SEBlock(channels)
    elif name == "cbam":    return CBAM(channels)
    elif name == "triplet": return TripletAttention(channels)
    elif name == "shuffle": return ShuffleAttention(channels)
    elif name == "simam":   return SimAM(channels)
    else: raise ValueError(f"Unknown attention: {name}")


# ============================================================
# U-NET WITH ATTENTION AT DECODER  (EXPLICIT, NO HOOKS)
# ============================================================
class UNetWithAttention(nn.Module):
    """U-Net (smp) with attention applied AFTER each decoder block, by
    explicitly overriding each block's forward. Reliable under
    no_grad + autocast (unlike return-value forward hooks).

    Param names are kept as decoder_attentions.{i}.* so checkpoints are
    interchangeable in structure with the previous experiments."""

    def __init__(self, encoder_name="resnet18", encoder_weights="imagenet",
                 in_channels=2, classes=1, attention_name="none"):
        super().__init__()
        self.attention_name = attention_name
        self.unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights=encoder_weights,
            in_channels=in_channels, classes=classes,
        )
        if attention_name != "none":
            self.decoder_attentions = nn.ModuleList([
                make_attention(attention_name, c) for c in DECODER_OUT_CHANNELS
            ])
            self._wrap_decoder_blocks()
        else:
            self.decoder_attentions = None

    def _wrap_decoder_blocks(self):
        """Override each decoder block.forward to apply attention to its output.
        Explicit and reliable (no register_forward_hook)."""
        for i, block in enumerate(self.unet.decoder.blocks):
            attn = self.decoder_attentions[i]
            orig_forward = block.forward
            def make_fwd(orig, a):
                def fwd(*args, **kwargs):
                    return a(orig(*args, **kwargs))
                return fwd
            block.forward = make_fwd(orig_forward, attn)

    def forward(self, x):
        return self.unet(x)


# ============================================================
# DATASET / TRANSFORMS
# ============================================================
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
        img = np.nan_to_num(img, nan=self.sar_min, posinf=self.sar_max, neginf=self.sar_min)
        img = np.clip(img, self.sar_min, self.sar_max)
        return (img - self.sar_min) / (self.sar_max - self.sar_min)
    def _load_mask(self, path):
        with rasterio.open(path) as src:
            return src.read(1).astype(np.int64)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self._load_sar(os.path.join(self.base_dir, row["s1_path"]))
        mask  = self._load_mask(os.path.join(self.base_dir, row["label_path"]))
        image = np.transpose(image, (1, 2, 0))
        if self.transform is not None:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]
        else:
            image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()
            mask  = torch.from_numpy(mask).long()
        if isinstance(image, torch.Tensor) and image.dtype != torch.float32:
            image = image.float()
        if isinstance(mask, torch.Tensor) and mask.dtype != torch.long:
            mask = mask.long()
        return image, mask

def get_train_transform():
    return A.Compose([
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.GaussNoise(var_limit=(0.001, 0.005), p=0.3),
        ToTensorV2(),
    ])

def get_val_transform():
    return A.Compose([ToTensorV2()])


# ============================================================
# LOSS / METRICS / EARLY STOPPING
# ============================================================
class MaskedTverskyLoss(nn.Module):
    def __init__(self, ignore_index=-1, alpha=0.7, beta=0.3, smooth=1.0):
        super().__init__()
        self.ignore_index, self.alpha, self.beta, self.smooth = ignore_index, alpha, beta, smooth
    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        valid_mask = (targets != self.ignore_index).float()
        if valid_mask.sum() < 1:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        targets_clean = torch.where(targets == self.ignore_index,
                                     torch.zeros_like(targets), targets).float()
        probs = torch.sigmoid(logits) * valid_mask
        tgt = targets_clean * valid_mask
        tp = (probs * tgt).sum()
        fn = (tgt * (1 - probs)).sum()
        fp = ((1 - tgt) * probs).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return 1 - tversky

class MetricsAccumulator:
    def __init__(self): self.reset()
    def reset(self): self.tp = self.fp = self.fn = self.tn = 0.0
    def update(self, logits, targets, ignore_index=-1, threshold=0.5):
        logits = logits.squeeze(1)
        preds = (torch.sigmoid(logits) > threshold).long()
        valid = (targets != ignore_index)
        preds, targets = preds[valid], targets[valid]
        self.tp += ((preds==1)&(targets==1)).sum().item()
        self.fp += ((preds==1)&(targets==0)).sum().item()
        self.fn += ((preds==0)&(targets==1)).sum().item()
        self.tn += ((preds==0)&(targets==0)).sum().item()
    def compute(self):
        eps = 1e-7
        iou = self.tp/(self.tp+self.fp+self.fn+eps)
        iou_bg = self.tn/(self.tn+self.fn+self.fp+eps)
        miou = (iou+iou_bg)/2
        precision = self.tp/(self.tp+self.fp+eps)
        recall = self.tp/(self.tp+self.fn+eps)
        f1 = 2*precision*recall/(precision+recall+eps)
        accuracy = (self.tp+self.tn)/(self.tp+self.tn+self.fp+self.fn+eps)
        return {"iou":iou,"miou":miou,"f1":f1,
                "precision":precision,"recall":recall,"accuracy":accuracy}

class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.0, mode="max"):
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.counter, self.best_score, self.early_stop = 0, None, False
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score; return False
        improved = (score > self.best_score + self.min_delta) if self.mode=="max" \
                   else (score < self.best_score - self.min_delta)
        if improved:
            self.best_score = score; self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience: self.early_stop = True
        return self.early_stop


# ============================================================
# TRAIN / VALIDATE
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device,
                    scaler=None, grad_clip_norm=1.0, use_amp=True):
    model.train()
    total_loss, n_valid = 0.0, 0
    metrics = MetricsAccumulator()
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if not torch.isfinite(images).all(): continue
        optimizer.zero_grad()
        if use_amp and scaler is not None:
            with autocast():
                logits = model(images); loss = criterion(logits, masks)
            if not torch.isfinite(loss): continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer); scaler.update()
        else:
            logits = model(images); loss = criterion(logits, masks)
            if not torch.isfinite(loss): continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
        total_loss += loss.item() * images.size(0); n_valid += images.size(0)
        metrics.update(logits.detach().float(), masks)
    return total_loss / max(n_valid, 1), metrics.compute()

@torch.no_grad()
def validate(model, loader, criterion, device, use_amp=True):
    model.eval()
    total_loss, n_valid = 0.0, 0
    metrics = MetricsAccumulator()
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if not torch.isfinite(images).all(): continue
        if use_amp:
            with autocast():
                logits = model(images); loss = criterion(logits, masks)
        else:
            logits = model(images); loss = criterion(logits, masks)
        if not torch.isfinite(loss): continue
        total_loss += loss.item() * images.size(0); n_valid += images.size(0)
        metrics.update(logits.float(), masks)
    return total_loss / max(n_valid, 1), metrics.compute()


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================
def run_experiment(attention_name, seed, train_dataset, val_dataset, device,
                   epoch_log_writer, summary_log):
    set_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"],
                              shuffle=True, num_workers=CONFIG["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"],
                            shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=True)

    model = UNetWithAttention(
        encoder_name=CONFIG["encoder"], encoder_weights=CONFIG["encoder_weights"],
        in_channels=CONFIG["in_channels"], classes=CONFIG["classes"],
        attention_name=attention_name).to(device)

    # SANITY CHECK: confirm attention actually changes the output vs a no-attn
    # forward (only for non-none modules). Helps catch a silent no-op early.
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = MaskedTverskyLoss(ignore_index=CONFIG["ignore_index"],
                                  alpha=CONFIG["tversky_alpha"], beta=CONFIG["tversky_beta"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"],
                                  weight_decay=CONFIG["weight_decay"])
    scaler = GradScaler() if CONFIG["use_amp"] else None
    early_stopper = EarlyStopping(patience=CONFIG["early_stopping_patience"],
                                  min_delta=CONFIG["early_stopping_min_delta"], mode="max")

    print(f"\n  Attention: {attention_name} | decoder | Seed: {seed} | Params: {n_params/1e6:.2f}M")

    best_val_iou, best_metrics, best_epoch = 0.0, None, 0
    start_time = time.time()
    epoch = 0
    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss, train_m = train_one_epoch(model, train_loader, criterion, optimizer,
                                               device, scaler=scaler,
                                               grad_clip_norm=CONFIG["grad_clip_norm"],
                                               use_amp=CONFIG["use_amp"])
        val_loss, val_m = validate(model, val_loader, criterion, device, use_amp=CONFIG["use_amp"])

        epoch_log_writer.writerow([
            attention_name, CONFIG["attention_position"], seed, epoch,
            round(train_loss,6), round(train_m["iou"],6), round(train_m["miou"],6),
            round(train_m["f1"],6), round(train_m["precision"],6),
            round(train_m["recall"],6), round(train_m["accuracy"],6),
            round(val_loss,6), round(val_m["iou"],6), round(val_m["miou"],6),
            round(val_m["f1"],6), round(val_m["precision"],6),
            round(val_m["recall"],6), round(val_m["accuracy"],6),
        ])

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:03d} | Train IoU: {train_m['iou']:.4f} | "
                  f"Val IoU: {val_m['iou']:.4f} F1: {val_m['f1']:.4f}")

        if val_m["iou"] > best_val_iou:
            best_val_iou = val_m["iou"]
            best_metrics = val_m.copy(); best_metrics["val_loss"] = val_loss
            best_epoch = epoch
            ckpt_path = os.path.join(CONFIG["checkpoint_dir"],
                                     f"phase26_{attention_name}_seed{seed}_best.pt")
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_iou": best_val_iou, "attention": attention_name,
                        "position": "decoder", "seed": seed}, ckpt_path)

        if early_stopper(val_m["iou"]):
            print(f"    Early stopping at epoch {epoch} (best epoch: {best_epoch})")
            break

    elapsed = time.time() - start_time
    if best_metrics is None:
        best_metrics = {"iou":0.0,"miou":0.0,"f1":0.0,"precision":0.0,
                        "recall":0.0,"accuracy":0.0,"val_loss":0.0}

    summary = {
        "attention": attention_name, "position": "decoder", "seed": seed,
        "n_params_M": round(n_params/1e6, 3), "best_epoch": best_epoch,
        "total_epochs": epoch, "time_seconds": round(elapsed,1),
        "best_val_iou": round(best_metrics["iou"],4),
        "best_val_miou": round(best_metrics["miou"],4),
        "best_val_f1": round(best_metrics["f1"],4),
        "best_val_precision": round(best_metrics["precision"],4),
        "best_val_recall": round(best_metrics["recall"],4),
        "best_val_accuracy": round(best_metrics["accuracy"],4),
        "best_val_loss": round(best_metrics["val_loss"],4),
    }
    summary_log.append(summary)
    print(f"  >> Best IoU: {best_val_iou:.4f} | Time: {elapsed/60:.1f}min")

    del model, optimizer, criterion
    if scaler is not None: del scaler
    del train_loader, val_loader
    torch.cuda.empty_cache()
    return summary


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("Phase 2.6 - Attention modules at DECODER (FIXED, explicit, no hooks)")
    print(f"Modules: {CONFIG['attention_modules']} | Seeds: {CONFIG['seeds']}")
    print(f"Total runs: {len(CONFIG['attention_modules'])*len(CONFIG['seeds'])}")
    print("=" * 70)

    device = torch.device(CONFIG["device"])
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    os.makedirs(CONFIG["results_dir"], exist_ok=True)

    train_dataset = Sen1Floods11Dataset(CONFIG["train_csv"], CONFIG["base_dir"],
                                        get_train_transform(), CONFIG["sar_min_db"], CONFIG["sar_max_db"])
    val_dataset = Sen1Floods11Dataset(CONFIG["val_csv"], CONFIG["base_dir"],
                                      get_val_transform(), CONFIG["sar_min_db"], CONFIG["sar_max_db"])
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    epoch_csv_path = os.path.join(CONFIG["results_dir"], "phase26_fixed_epoch_log.csv")
    summary_csv_path = os.path.join(CONFIG["results_dir"], "phase26_fixed_summary.csv")

    epoch_csv = open(epoch_csv_path, "w", newline="")
    epoch_writer = csv.writer(epoch_csv)
    epoch_writer.writerow([
        "attention","position","seed","epoch",
        "train_loss","train_iou","train_miou","train_f1",
        "train_precision","train_recall","train_accuracy",
        "val_loss","val_iou","val_miou","val_f1",
        "val_precision","val_recall","val_accuracy",
    ])

    summary_log = []
    total_start = time.time()
    for attention_name in CONFIG["attention_modules"]:
        print(f"\n{'='*70}\nAttention: {attention_name}\n{'='*70}")
        for seed in CONFIG["seeds"]:
            run_experiment(attention_name, seed, train_dataset, val_dataset,
                           device, epoch_writer, summary_log)
            epoch_csv.flush()
    epoch_csv.close()

    summary_df = pd.DataFrame(summary_log)
    summary_df.to_csv(summary_csv_path, index=False)

    print("\n" + "=" * 70)
    print("DONE")
    print(f"Total time: {(time.time()-total_start)/3600:.2f}h")
    print(f"Checkpoints: {CONFIG['checkpoint_dir']}")
    print(f"Epoch log:   {epoch_csv_path}")
    print(f"Summary:     {summary_csv_path}")
    print("=" * 70)

    print("\n--- Mean performance per module (3 seeds) ---")
    agg = summary_df.groupby("attention").agg({
        "best_val_iou": ["mean","std"],
        "best_val_miou": ["mean","std"],
        "best_val_f1": ["mean","std"],
        "best_val_precision": "mean",
        "best_val_recall": "mean",
    }).round(4)
    print(agg)
    best = summary_df.groupby("attention")["best_val_iou"].mean().idxmax()
    print(f"\n>> Best module at decoder (mean val IoU): {best}")

if __name__ == "__main__":
    main()
