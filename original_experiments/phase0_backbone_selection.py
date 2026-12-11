"""
Phase 0 - Backbone Selection
Compare 4 lightweight backbones on Sen1Floods11 hand-labeled.
Results saved to CSV (no W&B).
Uses Mixed Precision (AMP) and adapted batch sizes per backbone.

Usage:
    python phase0_backbone_selection.py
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
    # Paths
    "base_dir": "/home/mkzadri/hsm/sen1flood11/",
    "train_csv": "/home/mkzadri/hsm/sen1flood11/sen1floods11/v1.1/splits/flood_handlabeled/flood_train_data_corrected.csv",
    "val_csv":   "/home/mkzadri/hsm/sen1flood11/sen1floods11/v1.1/splits/flood_handlabeled/flood_valid_data_corrected.csv",
    "test_csv":  "/home/mkzadri/hsm/sen1flood11/sen1floods11/v1.1/splits/flood_handlabeled/flood_test_data_corrected.csv",
    "checkpoint_dir": "/home/mkzadri/sar-attention-experiments/checkpoints",
    "results_dir": "/home/mkzadri/sar-attention-experiments/results",
    
    # Training
    "epochs": 100,
    "early_stopping_patience": 20,
    "early_stopping_min_delta": 0.001,
    "num_workers": 4,
    
    # Optimization
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "grad_clip_norm": 1.0,
    
    # Mixed precision (AMP) - reduce VRAM usage
    "use_amp": True,
    
    # Data
    "ignore_index": -1,
    "sar_min_db": -55.0,
    "sar_max_db": 25.0,
    "in_channels": 2,
    "classes": 1,
    
    # Backbones with adapted batch sizes for 11GB VRAM
    "backbones_config": [
        {"name": "mobilenet_v2",     "batch_size": 8},
        {"name": "efficientnet-b0",  "batch_size": 8},
        {"name": "efficientnet-b4",  "batch_size": 4},   # heavier
        {"name": "resnet18",         "batch_size": 8},
    ],
    
    # Multiple seeds for stability
    "seeds": [42, 123, 2024],
    
    # Misc
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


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
# DATASET
# ============================================================
class Sen1Floods11Dataset(Dataset):
    def __init__(self, csv_path, base_dir, transform=None,
                 sar_min=-55.0, sar_max=25.0):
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
        img = np.nan_to_num(img, nan=self.sar_min,
                            posinf=self.sar_max, neginf=self.sar_min)
        img = np.clip(img, self.sar_min, self.sar_max)
        img = (img - self.sar_min) / (self.sar_max - self.sar_min)
        return img
    
    def _load_mask(self, path):
        with rasterio.open(path) as src:
            mask = src.read(1).astype(np.int64)
        return mask
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        s1_path = os.path.join(self.base_dir, row["s1_path"])
        label_path = os.path.join(self.base_dir, row["label_path"])
        
        image = self._load_sar(s1_path)
        mask = self._load_mask(label_path)
        image = np.transpose(image, (1, 2, 0))
        
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
        else:
            image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()
            mask = torch.from_numpy(mask).long()
        
        if isinstance(image, torch.Tensor) and image.dtype != torch.float32:
            image = image.float()
        if isinstance(mask, torch.Tensor) and mask.dtype != torch.long:
            mask = mask.long()
        
        return image, mask


def get_train_transform():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.GaussNoise(var_limit=(0.001, 0.005), p=0.3),
        ToTensorV2(),
    ])


def get_val_transform():
    return A.Compose([ToTensorV2()])


# ============================================================
# LOSS
# ============================================================
class MaskedDiceBCELoss(nn.Module):
    def __init__(self, ignore_index=-1, dice_weight=0.5, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth
    
    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        valid_mask = (targets != self.ignore_index).float()
        
        if valid_mask.sum() < 1:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        targets_clean = torch.where(
            targets == self.ignore_index,
            torch.zeros_like(targets), targets
        ).float()
        
        bce = F.binary_cross_entropy_with_logits(logits, targets_clean, reduction='none')
        bce = (bce * valid_mask).sum() / (valid_mask.sum() + 1e-7)
        
        probs = torch.sigmoid(logits) * valid_mask
        targets_masked = targets_clean * valid_mask
        intersection = (probs * targets_masked).sum()
        union = probs.sum() + targets_masked.sum()
        dice = 1 - (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return self.dice_weight * dice + self.bce_weight * bce


# ============================================================
# METRICS
# ============================================================
class MetricsAccumulator:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0
    
    def update(self, logits, targets, ignore_index=-1, threshold=0.5):
        logits = logits.squeeze(1)
        preds = (torch.sigmoid(logits) > threshold).long()
        valid = (targets != ignore_index)
        preds = preds[valid]
        targets = targets[valid]
        self.tp += ((preds == 1) & (targets == 1)).sum().item()
        self.fp += ((preds == 1) & (targets == 0)).sum().item()
        self.fn += ((preds == 0) & (targets == 1)).sum().item()
        self.tn += ((preds == 0) & (targets == 0)).sum().item()
    
    def compute(self):
        eps = 1e-7
        # IoU per class
        iou_water = self.tp / (self.tp + self.fp + self.fn + eps)
        iou_nonwater = self.tn / (self.tn + self.fn + self.fp + eps)
        miou = (iou_water + iou_nonwater) / 2
        
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        accuracy = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        
        return {
            "iou": iou_water,
            "miou": miou,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "accuracy": accuracy,
        }


# ============================================================
# EARLY STOPPING
# ============================================================
class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.0, mode="max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, current_score):
        if self.best_score is None:
            self.best_score = current_score
            return False
        
        if self.mode == "max":
            improved = current_score > self.best_score + self.min_delta
        else:
            improved = current_score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


# ============================================================
# TRAIN / VALIDATE
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device,
                    scaler=None, grad_clip_norm=1.0, use_amp=True):
    model.train()
    total_loss = 0.0
    n_valid = 0
    metrics = MetricsAccumulator()
    
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        if not torch.isfinite(images).all():
            continue
        
        optimizer.zero_grad()
        
        if use_amp and scaler is not None:
            with autocast():
                logits = model(images)
                loss = criterion(logits, masks)
            
            if not torch.isfinite(loss):
                continue
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            
            if not torch.isfinite(loss):
                continue
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        n_valid += images.size(0)
        metrics.update(logits.detach().float(), masks)
    
    avg_loss = total_loss / max(n_valid, 1)
    return avg_loss, metrics.compute()


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp=True):
    model.eval()
    total_loss = 0.0
    n_valid = 0
    metrics = MetricsAccumulator()
    
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        if not torch.isfinite(images).all():
            continue
        
        if use_amp:
            with autocast():
                logits = model(images)
                loss = criterion(logits, masks)
        else:
            logits = model(images)
            loss = criterion(logits, masks)
        
        if not torch.isfinite(loss):
            continue
        
        total_loss += loss.item() * images.size(0)
        n_valid += images.size(0)
        metrics.update(logits.float(), masks)
    
    avg_loss = total_loss / max(n_valid, 1)
    return avg_loss, metrics.compute()


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================
def run_experiment(backbone_name, batch_size, seed, train_dataset, val_dataset,
                   device, epoch_log_writer, summary_log):
    """Train one (backbone, seed) configuration and return final metrics."""
    
    set_seed(seed)
    
    # Create dataloaders with backbone-specific batch size
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=CONFIG["num_workers"],
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=CONFIG["num_workers"],
        pin_memory=True
    )
    
    # Model
    model = smp.Unet(
        encoder_name=backbone_name,
        encoder_weights="imagenet",
        in_channels=CONFIG["in_channels"],
        classes=CONFIG["classes"],
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Loss + optimizer
    criterion = MaskedDiceBCELoss(ignore_index=CONFIG["ignore_index"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"]
    )
    
    # AMP scaler
    scaler = GradScaler() if CONFIG["use_amp"] else None
    
    early_stopper = EarlyStopping(
        patience=CONFIG["early_stopping_patience"],
        min_delta=CONFIG["early_stopping_min_delta"],
        mode="max"
    )
    
    print(f"\n  Backbone: {backbone_name} | BS: {batch_size} | Seed: {seed} | Params: {n_params/1e6:.2f}M")
    
    best_val_iou = 0.0
    best_metrics = None
    best_epoch = 0
    
    start_time = time.time()
    
    epoch = 0
    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss, train_m = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler,
            grad_clip_norm=CONFIG["grad_clip_norm"],
            use_amp=CONFIG["use_amp"]
        )
        val_loss, val_m = validate(
            model, val_loader, criterion, device,
            use_amp=CONFIG["use_amp"]
        )
        
        # Log epoch to CSV
        epoch_log_writer.writerow([
            backbone_name, seed, epoch,
            round(train_loss, 6), round(train_m["iou"], 6), round(train_m["miou"], 6),
            round(train_m["f1"], 6), round(train_m["precision"], 6),
            round(train_m["recall"], 6), round(train_m["accuracy"], 6),
            round(val_loss, 6), round(val_m["iou"], 6), round(val_m["miou"], 6),
            round(val_m["f1"], 6), round(val_m["precision"], 6),
            round(val_m["recall"], 6), round(val_m["accuracy"], 6),
        ])
        
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"    Epoch {epoch:03d} | "
                f"Train IoU: {train_m['iou']:.4f} | "
                f"Val IoU: {val_m['iou']:.4f} F1: {val_m['f1']:.4f}"
            )
        
        # Track best
        if val_m["iou"] > best_val_iou:
            best_val_iou = val_m["iou"]
            best_metrics = val_m.copy()
            best_metrics["val_loss"] = val_loss
            best_epoch = epoch
            
            ckpt_path = os.path.join(
                CONFIG["checkpoint_dir"],
                f"phase0_{backbone_name}_seed{seed}_best.pt"
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_iou": best_val_iou,
                "backbone": backbone_name,
                "seed": seed,
            }, ckpt_path)
        
        # Early stopping
        if early_stopper(val_m["iou"]):
            print(f"    Early stopping at epoch {epoch} (best epoch: {best_epoch})")
            break
    
    elapsed = time.time() - start_time
    
    # Handle case where no improvement happened
    if best_metrics is None:
        best_metrics = {
            "iou": 0.0, "miou": 0.0, "f1": 0.0,
            "precision": 0.0, "recall": 0.0, "accuracy": 0.0,
            "val_loss": 0.0,
        }
    
    summary = {
        "backbone": backbone_name,
        "seed": seed,
        "batch_size": batch_size,
        "n_params_M": round(n_params / 1e6, 3),
        "best_epoch": best_epoch,
        "total_epochs": epoch,
        "time_seconds": round(elapsed, 1),
        "best_val_iou": round(best_metrics["iou"], 4),
        "best_val_miou": round(best_metrics["miou"], 4),
        "best_val_f1": round(best_metrics["f1"], 4),
        "best_val_precision": round(best_metrics["precision"], 4),
        "best_val_recall": round(best_metrics["recall"], 4),
        "best_val_accuracy": round(best_metrics["accuracy"], 4),
        "best_val_loss": round(best_metrics["val_loss"], 4),
    }
    summary_log.append(summary)
    
    print(f"  >> Best IoU: {best_val_iou:.4f} | Time: {elapsed/60:.1f}min")
    
    # Free memory
    del model, optimizer, criterion
    if scaler is not None:
        del scaler
    del train_loader, val_loader
    torch.cuda.empty_cache()
    
    return summary


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("Phase 0: Backbone Selection")
    print(f"Backbones: {[b['name'] for b in CONFIG['backbones_config']]}")
    print(f"Seeds: {CONFIG['seeds']}")
    print(f"Total runs: {len(CONFIG['backbones_config']) * len(CONFIG['seeds'])}")
    print(f"Mixed Precision: {CONFIG['use_amp']}")
    print("=" * 70)
    
    device = torch.device(CONFIG["device"])
    print(f"\nDevice: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    os.makedirs(CONFIG["results_dir"], exist_ok=True)
    
    # Datasets (created ONCE, reused for all experiments)
    print("\nLoading datasets...")
    train_dataset = Sen1Floods11Dataset(
        csv_path=CONFIG["train_csv"],
        base_dir=CONFIG["base_dir"],
        transform=get_train_transform(),
        sar_min=CONFIG["sar_min_db"],
        sar_max=CONFIG["sar_max_db"],
    )
    val_dataset = Sen1Floods11Dataset(
        csv_path=CONFIG["val_csv"],
        base_dir=CONFIG["base_dir"],
        transform=get_val_transform(),
        sar_min=CONFIG["sar_min_db"],
        sar_max=CONFIG["sar_max_db"],
    )
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    
    # CSV files
    epoch_csv_path = os.path.join(CONFIG["results_dir"], "phase0_epoch_log.csv")
    summary_csv_path = os.path.join(CONFIG["results_dir"], "phase0_summary.csv")
    
    epoch_csv = open(epoch_csv_path, "w", newline="")
    epoch_writer = csv.writer(epoch_csv)
    epoch_writer.writerow([
        "backbone", "seed", "epoch",
        "train_loss", "train_iou", "train_miou", "train_f1",
        "train_precision", "train_recall", "train_accuracy",
        "val_loss", "val_iou", "val_miou", "val_f1",
        "val_precision", "val_recall", "val_accuracy",
    ])
    
    summary_log = []
    
    # Run experiments
    total_start = time.time()
    
    for backbone_cfg in CONFIG["backbones_config"]:
        backbone_name = backbone_cfg["name"]
        batch_size = backbone_cfg["batch_size"]
        
        print(f"\n{'='*70}")
        print(f"Backbone: {backbone_name} (batch_size={batch_size})")
        print(f"{'='*70}")
        
        for seed in CONFIG["seeds"]:
            run_experiment(
                backbone_name=backbone_name,
                batch_size=batch_size,
                seed=seed,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                device=device,
                epoch_log_writer=epoch_writer,
                summary_log=summary_log,
            )
            epoch_csv.flush()  # write to disk after each run
    
    epoch_csv.close()
    
    # Save summary CSV
    summary_df = pd.DataFrame(summary_log)
    summary_df.to_csv(summary_csv_path, index=False)
    
    total_elapsed = time.time() - total_start
    
    # Print final summary
    print("\n" + "=" * 70)
    print("PHASE 0 COMPLETE")
    print("=" * 70)
    print(f"Total time: {total_elapsed/3600:.2f}h")
    print(f"\nResults saved to:")
    print(f"  - {epoch_csv_path}")
    print(f"  - {summary_csv_path}")
    
    # Aggregate by backbone
    print("\n--- Average performance per backbone (3 seeds) ---")
    agg = summary_df.groupby("backbone").agg({
        "best_val_iou": ["mean", "std"],
        "best_val_f1": ["mean", "std"],
        "n_params_M": "mean",
        "time_seconds": "mean",
    }).round(4)
    print(agg)
    
    # Best backbone
    best_backbone = summary_df.groupby("backbone")["best_val_iou"].mean().idxmax()
    best_iou = summary_df.groupby("backbone")["best_val_iou"].mean().max()
    print(f"\n>> BEST BACKBONE: {best_backbone} (mean val IoU: {best_iou:.4f})")


if __name__ == "__main__":
    main()