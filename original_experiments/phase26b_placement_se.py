"""
Phase 2.6b - Placement study for the best module (SE), explicit attention.

Trains SE at 4 positions within the U-Net (resnet18), 3 seeds each = 12 runs.
Attention is applied EXPLICITLY (no return-value hooks), consistent with
phase26_decoder_fixed.py.

Positions:
    skip       : attention on each encoder skip feature before concatenation
    bottleneck : attention on the deepest encoder feature (before decoder)
    decoder    : attention on the output of each decoder block
    preoutput  : attention on the last decoder feature, before the seg head

Config (Phase 1/2): Tversky(0.7,0.3) | AdamW | lr 1e-4 | bs 8

Outputs:
    checkpoints -> checkpoints_phase26b_placement/phase26b_se_{pos}_seed{seed}_best.pt
    epoch CSV   -> results/phase26b_placement_epoch_log.csv
    summary CSV -> results/phase26b_placement_summary.csv

Usage:
    python phase26b_placement_se.py
"""

import os, csv, time, random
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
    "checkpoint_dir": "/home/mkzadri/sar-attention-experiments/checkpoints_phase26b_placement",
    "results_dir": "/home/mkzadri/sar-attention-experiments/results",
    "encoder": "resnet18", "encoder_weights": "imagenet",
    "tversky_alpha": 0.7, "tversky_beta": 0.3,
    "lr": 1e-4, "batch_size": 8, "weight_decay": 1e-4,
    "epochs": 100, "early_stopping_patience": 20, "early_stopping_min_delta": 0.001,
    "num_workers": 4, "grad_clip_norm": 1.0, "use_amp": True,
    "ignore_index": -1, "sar_min_db": -55.0, "sar_max_db": 25.0,
    "in_channels": 2, "classes": 1,
    "module": "se",                                   # best module from phase26
    "positions": ["skip", "bottleneck", "decoder", "preoutput"],
    "seeds": [42, 123, 2024],
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# encoder feature channels for resnet18 in smp: (2, 64, 64, 128, 256, 512)
ENCODER_OUT_CHANNELS = [2, 64, 64, 128, 256, 512]
DECODER_OUT_CHANNELS = [256, 128, 64, 32, 16]

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================================
# SE MODULE (only the best one is needed here)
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

# ============================================================
# MODEL with attention at a chosen POSITION (explicit, no hooks)
# ============================================================
class UNetSEPlacement(nn.Module):
    def __init__(self, position, encoder_name="resnet18", encoder_weights="imagenet",
                 in_channels=2, classes=1):
        super().__init__()
        self.position = position
        self.unet = smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights,
                             in_channels=in_channels, classes=classes)

        if position == "skip":
            # attention on each encoder feature (except input) via encoder wrapper
            enc = self.unet.encoder
            self.skip_attn = nn.ModuleList(
                [nn.Identity()] + [SEBlock(c) for c in ENCODER_OUT_CHANNELS[1:]])
            orig_enc_forward = enc.forward
            def enc_fwd(x):
                feats = orig_enc_forward(x)
                return [self.skip_attn[i](f) for i, f in enumerate(feats)]
            enc.forward = enc_fwd

        elif position == "bottleneck":
            # attention only on the deepest encoder feature
            enc = self.unet.encoder
            self.bottleneck_attn = SEBlock(ENCODER_OUT_CHANNELS[-1])
            orig_enc_forward = enc.forward
            def enc_fwd(x):
                feats = list(orig_enc_forward(x))
                feats[-1] = self.bottleneck_attn(feats[-1])
                return feats
            enc.forward = enc_fwd

        elif position == "decoder":
            # attention on the output of each decoder block
            self.decoder_attentions = nn.ModuleList(
                [SEBlock(c) for c in DECODER_OUT_CHANNELS])
            for i, block in enumerate(self.unet.decoder.blocks):
                a = self.decoder_attentions[i]
                orig = block.forward
                def make_fwd(o, att):
                    def fwd(*args, **kwargs): return att(o(*args, **kwargs))
                    return fwd
                block.forward = make_fwd(orig, a)

        elif position == "preoutput":
            # attention on the last decoder feature, before the seg head
            self.preoutput_attn = SEBlock(DECODER_OUT_CHANNELS[-1])
            last = self.unet.decoder.blocks[-1]
            orig = last.forward
            def make_fwd(o, att):
                def fwd(*args, **kwargs): return att(o(*args, **kwargs))
                return fwd
            last.forward = make_fwd(orig, self.preoutput_attn)
        else:
            raise ValueError(f"Unknown position: {position}")

    def forward(self, x):
        return self.unet(x)

# ============================================================
# DATASET / LOSS / METRICS / EARLY STOPPING  (same as phase26)
# ============================================================
class Sen1Floods11Dataset(Dataset):
    def __init__(self, csv_path, base_dir, transform=None, sar_min=-55.0, sar_max=25.0):
        self.df = pd.read_csv(csv_path, header=None, names=["s1_path","label_path"])
        self.base_dir, self.transform = base_dir, transform
        self.sar_min, self.sar_max = sar_min, sar_max
    def __len__(self): return len(self.df)
    def _load_sar(self, path):
        with rasterio.open(path) as src:
            img = src.read().astype(np.float32)
        img = np.nan_to_num(img, nan=self.sar_min, posinf=self.sar_max, neginf=self.sar_min)
        img = np.clip(img, self.sar_min, self.sar_max)
        return (img - self.sar_min)/(self.sar_max - self.sar_min)
    def _load_mask(self, path):
        with rasterio.open(path) as src:
            return src.read(1).astype(np.int64)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self._load_sar(os.path.join(self.base_dir, row["s1_path"]))
        mask  = self._load_mask(os.path.join(self.base_dir, row["label_path"]))
        image = np.transpose(image, (1,2,0))
        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]
        else:
            image = torch.from_numpy(np.transpose(image,(2,0,1))).float()
            mask  = torch.from_numpy(mask).long()
        return image.float(), mask.long()

def get_train_transform():
    return A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
                      A.RandomRotate90(p=0.5),
                      A.GaussNoise(var_limit=(0.001,0.005), p=0.3), ToTensorV2()])
def get_val_transform():
    return A.Compose([ToTensorV2()])

class MaskedTverskyLoss(nn.Module):
    def __init__(self, ignore_index=-1, alpha=0.7, beta=0.3, smooth=1.0):
        super().__init__()
        self.ignore_index, self.alpha, self.beta, self.smooth = ignore_index, alpha, beta, smooth
    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        valid = (targets != self.ignore_index).float()
        if valid.sum() < 1:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        tgt = torch.where(targets==self.ignore_index, torch.zeros_like(targets), targets).float()
        probs = torch.sigmoid(logits)*valid
        tgt = tgt*valid
        tp=(probs*tgt).sum(); fn=(tgt*(1-probs)).sum(); fp=((1-tgt)*probs).sum()
        tv=(tp+self.smooth)/(tp+self.alpha*fn+self.beta*fp+self.smooth)
        return 1-tv

class MetricsAccumulator:
    def __init__(self): self.reset()
    def reset(self): self.tp=self.fp=self.fn=self.tn=0.0
    def update(self, logits, targets, ignore_index=-1, threshold=0.5):
        logits=logits.squeeze(1)
        preds=(torch.sigmoid(logits)>threshold).long()
        valid=(targets!=ignore_index)
        preds,targets=preds[valid],targets[valid]
        self.tp+=((preds==1)&(targets==1)).sum().item()
        self.fp+=((preds==1)&(targets==0)).sum().item()
        self.fn+=((preds==0)&(targets==1)).sum().item()
        self.tn+=((preds==0)&(targets==0)).sum().item()
    def compute(self):
        e=1e-7
        iou=self.tp/(self.tp+self.fp+self.fn+e)
        iou_bg=self.tn/(self.tn+self.fn+self.fp+e)
        prec=self.tp/(self.tp+self.fp+e); rec=self.tp/(self.tp+self.fn+e)
        return {"iou":iou,"miou":(iou+iou_bg)/2,
                "f1":2*prec*rec/(prec+rec+e),"precision":prec,"recall":rec,
                "accuracy":(self.tp+self.tn)/(self.tp+self.tn+self.fp+self.fn+e)}

class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.0, mode="max"):
        self.patience,self.min_delta,self.mode=patience,min_delta,mode
        self.counter,self.best_score,self.early_stop=0,None,False
    def __call__(self, score):
        if self.best_score is None: self.best_score=score; return False
        improved=(score>self.best_score+self.min_delta) if self.mode=="max" else (score<self.best_score-self.min_delta)
        if improved: self.best_score=score; self.counter=0
        else:
            self.counter+=1
            if self.counter>=self.patience: self.early_stop=True
        return self.early_stop

def train_one_epoch(model, loader, criterion, optimizer, device, scaler, grad_clip, use_amp):
    model.train(); tot=0.0; n=0; m=MetricsAccumulator()
    for images,masks in loader:
        images=images.to(device,non_blocking=True); masks=masks.to(device,non_blocking=True)
        if not torch.isfinite(images).all(): continue
        optimizer.zero_grad()
        if use_amp and scaler is not None:
            with autocast():
                logits=model(images); loss=criterion(logits,masks)
            if not torch.isfinite(loss): continue
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer); scaler.update()
        else:
            logits=model(images); loss=criterion(logits,masks)
            if not torch.isfinite(loss): continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip); optimizer.step()
        tot+=loss.item()*images.size(0); n+=images.size(0)
        m.update(logits.detach().float(), masks)
    return tot/max(n,1), m.compute()

@torch.no_grad()
def validate(model, loader, criterion, device, use_amp):
    model.eval(); tot=0.0; n=0; m=MetricsAccumulator()
    for images,masks in loader:
        images=images.to(device,non_blocking=True); masks=masks.to(device,non_blocking=True)
        if not torch.isfinite(images).all(): continue
        if use_amp:
            with autocast():
                logits=model(images); loss=criterion(logits,masks)
        else:
            logits=model(images); loss=criterion(logits,masks)
        if not torch.isfinite(loss): continue
        tot+=loss.item()*images.size(0); n+=images.size(0)
        m.update(logits.float(), masks)
    return tot/max(n,1), m.compute()

def run_experiment(position, seed, train_ds, val_ds, device, ew, summary):
    set_seed(seed)
    tl=DataLoader(train_ds,batch_size=CONFIG["batch_size"],shuffle=True,num_workers=CONFIG["num_workers"],pin_memory=True)
    vl=DataLoader(val_ds,batch_size=CONFIG["batch_size"],shuffle=False,num_workers=CONFIG["num_workers"],pin_memory=True)
    model=UNetSEPlacement(position=position, encoder_name=CONFIG["encoder"],
                          encoder_weights=CONFIG["encoder_weights"],
                          in_channels=CONFIG["in_channels"], classes=CONFIG["classes"]).to(device)
    n_params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion=MaskedTverskyLoss(CONFIG["ignore_index"],CONFIG["tversky_alpha"],CONFIG["tversky_beta"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG["lr"],weight_decay=CONFIG["weight_decay"])
    scaler=GradScaler() if CONFIG["use_amp"] else None
    es=EarlyStopping(CONFIG["early_stopping_patience"],CONFIG["early_stopping_min_delta"],"max")
    print(f"\n  SE | pos={position} | seed={seed} | params={n_params/1e6:.2f}M")
    best=0.0; bestm=None; beste=0; t0=time.time(); epoch=0
    for epoch in range(1, CONFIG["epochs"]+1):
        trl,trm=train_one_epoch(model,tl,criterion,optimizer,device,scaler,CONFIG["grad_clip_norm"],CONFIG["use_amp"])
        vll,vlm=validate(model,vl,criterion,device,CONFIG["use_amp"])
        ew.writerow([CONFIG["module"],position,seed,epoch,
                     round(trl,6),round(trm["iou"],6),round(trm["miou"],6),round(trm["f1"],6),
                     round(trm["precision"],6),round(trm["recall"],6),round(trm["accuracy"],6),
                     round(vll,6),round(vlm["iou"],6),round(vlm["miou"],6),round(vlm["f1"],6),
                     round(vlm["precision"],6),round(vlm["recall"],6),round(vlm["accuracy"],6)])
        if epoch%10==0 or epoch==1:
            print(f"    Epoch {epoch:03d} | Val IoU: {vlm['iou']:.4f}")
        if vlm["iou"]>best:
            best=vlm["iou"]; bestm=vlm.copy(); bestm["val_loss"]=vll; beste=epoch
            cp=os.path.join(CONFIG["checkpoint_dir"], f"phase26b_se_{position}_seed{seed}_best.pt")
            torch.save({"epoch":epoch,"model_state_dict":model.state_dict(),
                        "val_iou":best,"module":"se","position":position,"seed":seed}, cp)
        if es(vlm["iou"]):
            print(f"    Early stop epoch {epoch} (best {beste})"); break
    el=time.time()-t0
    if bestm is None: bestm={"iou":0,"miou":0,"f1":0,"precision":0,"recall":0,"accuracy":0,"val_loss":0}
    summary.append({"module":"se","position":position,"seed":seed,
                    "n_params_M":round(n_params/1e6,3),"best_epoch":beste,"total_epochs":epoch,
                    "time_seconds":round(el,1),"best_val_iou":round(bestm["iou"],4),
                    "best_val_miou":round(bestm["miou"],4),"best_val_f1":round(bestm["f1"],4),
                    "best_val_precision":round(bestm["precision"],4),"best_val_recall":round(bestm["recall"],4),
                    "best_val_accuracy":round(bestm["accuracy"],4),"best_val_loss":round(bestm["val_loss"],4)})
    print(f"  >> Best IoU: {best:.4f} | {el/60:.1f}min")
    del model,optimizer,criterion
    if scaler is not None: del scaler
    del tl,vl; torch.cuda.empty_cache()

def main():
    print("="*70)
    print("Phase 2.6b - SE placement study (explicit attention, no hooks)")
    print(f"Positions: {CONFIG['positions']} | Seeds: {CONFIG['seeds']}")
    print(f"Total runs: {len(CONFIG['positions'])*len(CONFIG['seeds'])}")
    print("="*70)
    device=torch.device(CONFIG["device"])
    os.makedirs(CONFIG["checkpoint_dir"],exist_ok=True)
    os.makedirs(CONFIG["results_dir"],exist_ok=True)
    train_ds=Sen1Floods11Dataset(CONFIG["train_csv"],CONFIG["base_dir"],get_train_transform(),CONFIG["sar_min_db"],CONFIG["sar_max_db"])
    val_ds=Sen1Floods11Dataset(CONFIG["val_csv"],CONFIG["base_dir"],get_val_transform(),CONFIG["sar_min_db"],CONFIG["sar_max_db"])
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    ep=os.path.join(CONFIG["results_dir"],"phase26b_placement_epoch_log.csv")
    sm=os.path.join(CONFIG["results_dir"],"phase26b_placement_summary.csv")
    f=open(ep,"w",newline=""); ew=csv.writer(f)
    ew.writerow(["module","position","seed","epoch","train_loss","train_iou","train_miou","train_f1",
                 "train_precision","train_recall","train_accuracy","val_loss","val_iou","val_miou",
                 "val_f1","val_precision","val_recall","val_accuracy"])
    summary=[]
    for pos in CONFIG["positions"]:
        print(f"\n{'='*70}\nPosition: {pos}\n{'='*70}")
        for seed in CONFIG["seeds"]:
            run_experiment(pos,seed,train_ds,val_ds,device,ew,summary); f.flush()
    f.close()
    df=pd.DataFrame(summary); df.to_csv(sm,index=False)
    print("\n--- Mean per position (3 seeds) ---")
    print(df.groupby("position")[["best_val_iou","best_val_f1"]].agg(["mean","std"]).round(4))
    best=df.groupby("position")["best_val_iou"].mean().idxmax()
    print(f"\n>> Best position for SE: {best}")
    print(f"Saved: {sm}")

if __name__=="__main__":
    main()
