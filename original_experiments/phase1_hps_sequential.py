"""
Phase 1 - Sequential Hyperparameter Search
Tunes one hyperparameter at a time, keeping others at default values.

Steps:
    1. Loss function (5 candidates)
    2. Learning rate (3 candidates)
    3. Optimizer (3 candidates)
    4. Batch size (3 candidates)
    5. LR Scheduler (3 candidates)

Total: 17 runs on U-Net + ResNet-18 (single seed=42)

Usage:
    python phase1_hps_sequential.py
"""

import os
import csv
import time
import json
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
    "checkpoint_dir": "/home/mkzadri/sar-attention-experiments/checkpoints",
    "results_dir": "/home/mkzadri/sar-attention-experiments/results",
    
    # Backbone (selected from Phase 0)
    "encoder": "resnet18",
    "encoder_weights": "imagenet",
    
    # Training
    "epochs": 100,
    "early_stopping_patience": 20,
    "early_stopping_min_delta": 0.001,
    "num_workers": 4,
    
    # Default hyperparameters (will be overridden during search)
    "default_loss": "bce_dice",
    "default_lr": 1e-4,
    "default_optimizer": "adamw",
    "default_batch_size": 8,
    "default_scheduler": "none",
    "default_weight_decay": 1e-4,
    
    "grad_clip_norm": 1.0,
    "use_amp": True,
    
    # Data
    "ignore_index": -1,
    "sar_min_db": -55.0,
    "sar_max_db": 25.0,
    "in_channels": 2,
    "classes": 1,
    
    # Sequential HPS configuration
    "search_space": {
        "loss": ["bce", "dice", "bce_dice", "focal", "tversky"],
        "lr": [1e-3, 5e-4, 1e-4],
        "optimizer": ["adamw", "adam", "sgd"],
        "batch_size": [4, 8, 16],
        "scheduler": ["none", "cosine", "plateau"],
    },
    
    # Single seed for HPS
    "seed": 42,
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
# DATASET (same as Phase 0)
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
# LOSS FUNCTIONS
# ============================================================
class MaskedBCELoss(nn.Module):
    def __init__(self, ignore_index=-1):
        super().__init__()
        self.ignore_index = ignore_index
    
    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        valid_mask = (targets != self.ignore_index).float()
        if valid_mask.sum() < 1:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        targets_clean = torch.where(targets == self.ignore_index,
                                     torch.zeros_like(targets), targets).float()
        bce = F.binary_cross_entropy_with_logits(logits, targets_clean, reduction='none')
        bce = (bce * valid_mask).sum() / (valid_mask.sum() + 1e-7)
        return bce


class MaskedDiceLoss(nn.Module):
    def __init__(self, ignore_index=-1, smooth=1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth
    
    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        valid_mask = (targets != self.ignore_index).float()
        if valid_mask.sum() < 1:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        targets_clean = torch.where(targets == self.ignore_index,
                                     torch.zeros_like(targets), targets).float()
        probs = torch.sigmoid(logits) * valid_mask
        targets_masked = targets_clean * valid_mask
        intersection = (probs * targets_masked).sum()
        union = probs.sum() + targets_masked.sum()
        dice = 1 - (2.0 * intersection + self.smooth) / (union + self.smooth)
        return dice


class MaskedDiceBCELoss(nn.Module):
    def __init__(self, ignore_index=-1, dice_weight=0.5, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.bce = MaskedBCELoss(ignore_index)
        self.dice = MaskedDiceLoss(ignore_index, smooth)
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
    
    def forward(self, logits, targets):
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * self.dice(logits, targets)


class MaskedFocalLoss(nn.Module):
    def __init__(self, ignore_index=-1, alpha=0.25, gamma=2.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        valid_mask = (targets != self.ignore_index).float()
        if valid_mask.sum() < 1:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        targets_clean = torch.where(targets == self.ignore_index,
                                     torch.zeros_like(targets), targets).float()
        bce = F.binary_cross_entropy_with_logits(logits, targets_clean, reduction='none')
        p_t = torch.exp(-bce)
        focal = self.alpha * (1 - p_t) ** self.gamma * bce
        focal = (focal * valid_mask).sum() / (valid_mask.sum() + 1e-7)
        return focal


class MaskedTverskyLoss(nn.Module):
    def __init__(self, ignore_index=-1, alpha=0.7, beta=0.3, smooth=1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.alpha = alpha  # FN weight
        self.beta = beta    # FP weight
        self.smooth = smooth
    
    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        valid_mask = (targets != self.ignore_index).float()
        if valid_mask.sum() < 1:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        targets_clean = torch.where(targets == self.ignore_index,
                                     torch.zeros_like(targets), targets).float()
        probs = torch.sigmoid(logits) * valid_mask
        targets_masked = targets_clean * valid_mask
        tp = (probs * targets_masked).sum()
        fn = (targets_masked * (1 - probs)).sum()
        fp = ((1 - targets_masked) * probs).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return 1 - tversky


def get_loss(name, ignore_index=-1):
    if name == "bce":
        return MaskedBCELoss(ignore_index)
    elif name == "dice":
        return MaskedDiceLoss(ignore_index)
    elif name == "bce_dice":
        return MaskedDiceBCELoss(ignore_index)
    elif name == "focal":
        return MaskedFocalLoss(ignore_index)
    elif name == "tversky":
        return MaskedTverskyLoss(ignore_index)
    else:
        raise ValueError(f"Unknown loss: {name}")


# ============================================================
# OPTIMIZER FACTORY
# ============================================================
def get_optimizer(name, params, lr, weight_decay):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    elif name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    elif name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


# ============================================================
# SCHEDULER FACTORY
# ============================================================
def get_scheduler(name, optimizer, total_epochs):
    if name == "none":
        return None
    elif name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)
    elif name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    else:
        raise ValueError(f"Unknown scheduler: {name}")


# ============================================================
# METRICS / EARLY STOPPING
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
        iou_water = self.tp / (self.tp + self.fp + self.fn + eps)
        iou_nonwater = self.tn / (self.tn + self.fn + self.fp + eps)
        miou = (iou_water + iou_nonwater) / 2
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        accuracy = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        return {
            "iou": iou_water, "miou": miou, "f1": f1,
            "precision": precision, "recall": recall, "accuracy": accuracy,
        }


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
def run_experiment(stage, hp_name, hp_value, config, train_dataset, val_dataset,
                   device, epoch_log_writer, summary_log):
    """
    Run one experiment with given hyperparameter configuration.
    config = dict with keys: loss, lr, optimizer, batch_size, scheduler
    """
    set_seed(CONFIG["seed"])
    
    train_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"],
        shuffle=True, num_workers=CONFIG["num_workers"], pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["batch_size"],
        shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=True
    )
    
    model = smp.Unet(
        encoder_name=CONFIG["encoder"],
        encoder_weights=CONFIG["encoder_weights"],
        in_channels=CONFIG["in_channels"],
        classes=CONFIG["classes"],
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    criterion = get_loss(config["loss"], CONFIG["ignore_index"])
    optimizer = get_optimizer(
        config["optimizer"], model.parameters(),
        lr=config["lr"], weight_decay=CONFIG["default_weight_decay"]
    )
    scheduler = get_scheduler(config["scheduler"], optimizer, CONFIG["epochs"])
    scaler = GradScaler() if CONFIG["use_amp"] else None
    early_stopper = EarlyStopping(
        patience=CONFIG["early_stopping_patience"],
        min_delta=CONFIG["early_stopping_min_delta"],
        mode="max"
    )
    
    print(f"\n  [{stage}] Testing {hp_name}={hp_value} | Config: {config}")
    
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
        val_loss, val_m = validate(model, val_loader, criterion, device, use_amp=CONFIG["use_amp"])
        
        # Step scheduler
        if scheduler is not None:
            if config["scheduler"] == "plateau":
                scheduler.step(val_m["iou"])
            else:
                scheduler.step()
        
        epoch_log_writer.writerow([
            stage, hp_name, hp_value,
            config["loss"], config["lr"], config["optimizer"],
            config["batch_size"], config["scheduler"],
            CONFIG["seed"], epoch,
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
        
        if val_m["iou"] > best_val_iou:
            best_val_iou = val_m["iou"]
            best_metrics = val_m.copy()
            best_metrics["val_loss"] = val_loss
            best_epoch = epoch
        
        if early_stopper(val_m["iou"]):
            print(f"    Early stopping at epoch {epoch} (best epoch: {best_epoch})")
            break
    
    elapsed = time.time() - start_time
    
    if best_metrics is None:
        best_metrics = {"iou": 0.0, "miou": 0.0, "f1": 0.0,
                       "precision": 0.0, "recall": 0.0, "accuracy": 0.0,
                       "val_loss": 0.0}
    
    summary = {
        "stage": stage,
        "hp_tested": hp_name,
        "hp_value": str(hp_value),
        "loss": config["loss"],
        "lr": config["lr"],
        "optimizer": config["optimizer"],
        "batch_size": config["batch_size"],
        "scheduler": config["scheduler"],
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
    
    print(f"  >> {hp_name}={hp_value}: Best IoU = {best_val_iou:.4f} | Time: {elapsed/60:.1f}min")
    
    del model, optimizer, criterion
    if scaler is not None:
        del scaler
    if scheduler is not None:
        del scheduler
    del train_loader, val_loader
    torch.cuda.empty_cache()
    return summary


# ============================================================
# SEQUENTIAL HPS
# ============================================================
def sequential_hps(train_dataset, val_dataset, device, epoch_log_writer, summary_log):
    """
    Sequential hyperparameter search.
    Returns the best configuration found.
    """
    # Start with default config
    best_config = {
        "loss": CONFIG["default_loss"],
        "lr": CONFIG["default_lr"],
        "optimizer": CONFIG["default_optimizer"],
        "batch_size": CONFIG["default_batch_size"],
        "scheduler": CONFIG["default_scheduler"],
    }
    
    search_order = ["loss", "lr", "optimizer", "batch_size", "scheduler"]
    
    for stage_idx, hp_name in enumerate(search_order, 1):
        stage = f"Stage{stage_idx}_{hp_name}"
        print(f"\n{'='*70}")
        print(f"STAGE {stage_idx}: Tuning {hp_name.upper()}")
        print(f"Current best config: {best_config}")
        print(f"{'='*70}")
        
        candidates = CONFIG["search_space"][hp_name]
        stage_results = []
        
        for value in candidates:
            test_config = best_config.copy()
            test_config[hp_name] = value
            
            summary = run_experiment(
                stage=stage,
                hp_name=hp_name,
                hp_value=value,
                config=test_config,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                device=device,
                epoch_log_writer=epoch_log_writer,
                summary_log=summary_log,
            )
            stage_results.append((value, summary["best_val_iou"]))
        
        # Pick best value for this hyperparameter
        best_value, best_iou = max(stage_results, key=lambda x: x[1])
        best_config[hp_name] = best_value
        
        print(f"\n  >> Best {hp_name}: {best_value} (IoU: {best_iou:.4f})")
        print(f"  >> Updated config: {best_config}")
    
    return best_config


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("Phase 1: Sequential Hyperparameter Search")
    print(f"Backbone: U-Net + {CONFIG['encoder']}")
    print(f"Search space: {CONFIG['search_space']}")
    print(f"Seed: {CONFIG['seed']}")
    
    total_runs = sum(len(v) for v in CONFIG['search_space'].values())
    print(f"Total runs: {total_runs}")
    print("=" * 70)
    
    device = torch.device(CONFIG["device"])
    print(f"\nDevice: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    os.makedirs(CONFIG["results_dir"], exist_ok=True)
    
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
    
    epoch_csv_path = os.path.join(CONFIG["results_dir"], "phase1_epoch_log.csv")
    summary_csv_path = os.path.join(CONFIG["results_dir"], "phase1_summary.csv")
    best_config_path = os.path.join(CONFIG["results_dir"], "phase1_best_config.json")
    
    epoch_csv = open(epoch_csv_path, "w", newline="")
    epoch_writer = csv.writer(epoch_csv)
    epoch_writer.writerow([
        "stage", "hp_tested", "hp_value",
        "loss", "lr", "optimizer", "batch_size", "scheduler",
        "seed", "epoch",
        "train_loss", "train_iou", "train_miou", "train_f1",
        "train_precision", "train_recall", "train_accuracy",
        "val_loss", "val_iou", "val_miou", "val_f1",
        "val_precision", "val_recall", "val_accuracy",
    ])
    
    summary_log = []
    total_start = time.time()
    
    best_config = sequential_hps(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device=device,
        epoch_log_writer=epoch_writer,
        summary_log=summary_log,
    )
    
    epoch_csv.close()
    
    summary_df = pd.DataFrame(summary_log)
    summary_df.to_csv(summary_csv_path, index=False)
    
    # Save best config
    with open(best_config_path, "w") as f:
        json.dump(best_config, f, indent=2)
    
    total_elapsed = time.time() - total_start
    
    print("\n" + "=" * 70)
    print("PHASE 1 COMPLETE")
    print("=" * 70)
    print(f"Total time: {total_elapsed/3600:.2f}h")
    print(f"\nResults saved to:")
    print(f"  - {epoch_csv_path}")
    print(f"  - {summary_csv_path}")
    print(f"  - {best_config_path}")
    
    print(f"\n>> BEST CONFIGURATION FOUND:")
    for k, v in best_config.items():
        print(f"   {k}: {v}")
    
    print("\n--- Stage-by-stage results ---")
    for stage in summary_df["stage"].unique():
        stage_df = summary_df[summary_df["stage"] == stage]
        print(f"\n{stage}:")
        print(stage_df[["hp_tested", "hp_value", "best_val_iou", "best_val_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
