#!/usr/bin/env python
"""
Sen1Floods11 SAR flood segmentation - training / evaluation for the GeoHazards
revision (geohazards-4719893). Aligned on the original experiment code
(phase25_modules_at_best_position.py):

  smp.Unet(resnet18, imagenet), in_channels=2, classes=1
  SAR: nan_to_num, clip [-55, 25] dB, min-max scaling to [0, 1]   (--norm minmax)
  aug (albumentations): HorizontalFlip .5, VerticalFlip .5, RandomRotate90 .5,
                        GaussNoise(std_range=(0.2, 0.44), p=.3)  [albumentations 2.0.8 default, used in all experiments]
  Tversky: TP / (TP + 0.7 FN + 0.3 FP), smooth 1, ignore -1
  AdamW(lr 1e-4, weight_decay 1e-4), batch 8, AMP, grad clip 1.0
  100 epochs, early stopping patience 20 with min_delta 0.001 (best ckpt = max val IoU)
  SE (reduction 16, min 4 hidden, no bias) after each decoder block (explicit forward override,
  as in phase26_decoder_fixed.py) -> 14.336M parameters with ResNet18
  metrics: flood class, micro-averaged over valid pixels, threshold 0.5

Split files: CSV with two columns (s1_path, label_path), no header.
  - paths containing '/' are joined to --base_dir (as in the original code)
  - bare file names (official Sen1Floods11 CSVs) are looked up in --hand_dir/S1Hand, LabelHand
"""
import argparse, json, os, random, time
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def resolve(args, p, kind):
    p = p.strip()
    if "/" in p:
        return os.path.join(args.base_dir, p)
    return os.path.join(args.hand_dir, kind, p)


def read_split(args, csv_path):
    df = pd.read_csv(csv_path, header=None, names=["s1", "label"])
    return [(resolve(args, r.s1, "S1Hand"), resolve(args, r.label, "LabelHand")) for r in df.itertuples()]


DATA_BASE = os.environ.get("SEN1FLOODS11_BASE", "data/")   # folder that contains sen1floods11/v1.1/
JRC_DIRS = [d for d in os.environ.get("JRC_DIR", "").split(":") if d] + [
    os.path.join(DATA_BASE, "sen1floods11/v1.1/data/flood_events/HandLabeled/JRCWaterHand")]
_JRC_INDEX = None
JRC_MISSING = []


def _chip_key(fname):
    # "Bolivia_103757_S1Hand.tif" -> "Bolivia_103757"
    parts = os.path.basename(fname).split("_")
    return "_".join(parts[:2])


def jrc_path(s1_path):
    global _JRC_INDEX
    if _JRC_INDEX is None:
        _JRC_INDEX = {}
        for d in JRC_DIRS:
            if os.path.isdir(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(".tif"):
                        _JRC_INDEX.setdefault(_chip_key(f), os.path.join(d, f))
        print(f"[JRC] {len(_JRC_INDEX)} permanent-water files indexed from {[d for d in JRC_DIRS if os.path.isdir(d)]}")
    p = _JRC_INDEX.get(_chip_key(s1_path))
    if p is None:
        JRC_MISSING.append(_chip_key(s1_path))
    return p


class Sen1Floods11(Dataset):
    def __init__(self, items, args, transform, mean=None, std=None):
        self.items, self.args, self.transform = items, args, transform
        self.mean, self.std = mean, std

    def __len__(self):
        return len(self.items)

    def load_sar(self, p):
        a = self.args
        with rasterio.open(p) as src:
            img = src.read().astype(np.float32)
        img = np.nan_to_num(img, nan=a.clip_min, posinf=a.clip_max, neginf=a.clip_min)
        img = np.clip(img, a.clip_min, a.clip_max)
        if a.norm == "minmax":
            img = (img - a.clip_min) / (a.clip_max - a.clip_min)
        else:
            img = (img - np.asarray(self.mean, np.float32)[:, None, None]) / np.asarray(self.std, np.float32)[:, None, None]
        return img

    def __getitem__(self, i):
        s1, lab = self.items[i]
        img = self.load_sar(s1)
        with rasterio.open(lab) as src:
            mask = src.read(1).astype(np.int64)
        jp = jrc_path(s1)
        if jp is not None:
            with rasterio.open(jp) as src:
                jrc = (src.read(1) == 1).astype(np.int64)
        else:
            jrc = np.zeros_like(mask)
        out = self.transform(image=np.transpose(img, (1, 2, 0)), masks=[mask, jrc])
        image, (mask, jrc) = out["image"], out["masks"]
        to_t = lambda m: m.long() if torch.is_tensor(m) else torch.from_numpy(np.ascontiguousarray(m)).long()
        mask, jrc = to_t(mask), to_t(jrc)
        return image.float(), mask, jrc, os.path.basename(s1).replace("_S1Hand.tif", "")


def train_transform(args):
    return A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                      A.GaussNoise(std_range=(args.noise_std_min, args.noise_std_max), p=0.3),
                      ToTensorV2()])


def eval_transform():
    return A.Compose([ToTensorV2()])


def train_stats(args, items):
    """Only used with --norm standardize: per-channel mean/std on the training chips."""
    s = np.zeros(2); ss = np.zeros(2); n = 0
    for s1, _ in items:
        with rasterio.open(s1) as src:
            x = src.read().astype(np.float64)
        x = np.clip(np.nan_to_num(x, nan=args.clip_min), args.clip_min, args.clip_max).reshape(2, -1)
        s += x.sum(1); ss += (x ** 2).sum(1); n += x.shape[1]
    m = s / n
    return m.tolist(), np.sqrt(ss / n - m ** 2).tolist()


# ----------------------------------------------------------------------------
# Model (identical SE block and hook mechanism to the original code)
# ----------------------------------------------------------------------------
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


class UNetWithAttention(nn.Module):
    """Identical to phase26_decoder_fixed.py: attention applied AFTER each decoder block by
    explicitly overriding block.forward (no hooks). Param names: decoder_attentions.{i}.*"""
    def __init__(self, encoder, attention, se_bottleneck=0):
        super().__init__()
        self.unet = smp.Unet(encoder_name=encoder, encoder_weights="imagenet", in_channels=2, classes=1)
        if attention == "se":
            self.decoder_attentions = nn.ModuleList([SEBlock(c) for c in [256, 128, 64, 32, 16]])
            for i, block in enumerate(self.unet.decoder.blocks):
                orig, a = block.forward, self.decoder_attentions[i]
                def make_fwd(orig, a):
                    def fwd(*args, **kwargs):
                        return a(orig(*args, **kwargs))
                    return fwd
                block.forward = make_fwd(orig, a)
            if se_bottleneck:   # optional variant, NOT used in the manuscript
                self.bottleneck_attention = SEBlock(self.unet.encoder.out_channels[-1])
                c_orig, b = self.unet.decoder.center.forward, self.bottleneck_attention
                self.unet.decoder.center.forward = lambda *a_, **k_: b(c_orig(*a_, **k_))
        else:
            self.decoder_attentions = None

    def forward(self, x):
        return self.unet(x)


# ----------------------------------------------------------------------------
# Losses (ignore -1)
# ----------------------------------------------------------------------------
class MaskedLoss(nn.Module):
    def __init__(self, name, args):
        super().__init__()
        self.name, self.a = name, args

    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        valid = (targets != -1).float()
        if valid.sum() < 1:
            return logits.sum() * 0
        t = torch.where(targets == -1, torch.zeros_like(targets), targets).float()
        p = torch.sigmoid(logits) * valid
        t = t * valid
        tp = (p * t).sum(); fn = (t * (1 - p)).sum(); fp = ((1 - t) * p).sum()
        bce = lambda: (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * valid).sum() / valid.sum()
        dice = lambda: 1 - (2 * tp + 1.0) / (2 * tp + fp + fn + 1.0)
        if self.name == "tversky":
            return 1 - (tp + 1.0) / (tp + self.a.tv_fn * fn + self.a.tv_fp * fp + 1.0)
        if self.name == "dice":
            return dice()
        if self.name == "bce":
            return bce()
        if self.name == "dicebce":
            return 0.5 * dice() + 0.5 * bce()
        if self.name == "focal":
            ce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
            pt = torch.exp(-ce)
            w = self.a.focal_alpha * t + (1 - self.a.focal_alpha) * (1 - t)
            return (w * (1 - pt) ** self.a.focal_gamma * ce * valid).sum() / valid.sum()
        raise ValueError(self.name)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    a = dict(tp=0, fp=0, fn=0, tn=0, nf_tp=0, nf_fp=0, nf_fn=0, pw_water=0, pw_tp=0)
    per_chip = []
    for x, y, jrc, cid in loader:
        x, y, jrc = x.to(device), y.to(device), jrc.to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        pred = torch.sigmoid(logits.float().squeeze(1)) > 0.5
        valid = y != -1; gt = y == 1; perm = (jrc == 1) & valid
        for b in range(x.shape[0]):
            v, g, p, pm = valid[b], gt[b], pred[b], perm[b]
            tp = int((p & g & v).sum()); fp = int((p & ~g & v).sum())
            fn = int((~p & g & v).sum()); tn = int((~p & ~g & v).sum())
            a["tp"] += tp; a["fp"] += fp; a["fn"] += fn; a["tn"] += tn
            nv = v & ~pm
            a["nf_tp"] += int((p & g & nv).sum()); a["nf_fp"] += int((p & ~g & nv).sum())
            a["nf_fn"] += int((~p & g & nv).sum())
            a["pw_water"] += int((g & pm).sum()); a["pw_tp"] += int((p & g & pm).sum())
            per_chip.append(dict(chip=cid[b], tp=tp, fp=fp, fn=fn, tn=tn))
    return summarize(a), per_chip


def summarize(a):
    d = lambda n, m: float(n) / m if m > 0 else float("nan")
    tp, fp, fn, tn = a["tp"], a["fp"], a["fn"], a["tn"]
    iou = d(tp, tp + fp + fn); iou_bg = d(tn, tn + fp + fn)
    return dict(iou=iou, f1=d(2 * tp, 2 * tp + fp + fn), precision=d(tp, tp + fp), recall=d(tp, tp + fn),
                miou=(iou + iou_bg) / 2, accuracy=d(tp + tn, tp + tn + fp + fn),
                iou_excl_permanent=d(a["nf_tp"], a["nf_tp"] + a["nf_fp"] + a["nf_fn"]),
                recall_excl_permanent=d(a["nf_tp"], a["nf_tp"] + a["nf_fn"]),
                recall_permanent_water=d(a["pw_tp"], a["pw_water"]),
                n_permanent_water_px=a["pw_water"], tp=tp, fp=fp, fn=fn, tn=tn)


@torch.no_grad()
def benchmark(model, device, n=100, warmup=10, size=512):
    """FP32, batch 1, 512x512: params, GFLOPs (fvcore: 1 multiply-add = 1 FLOP), ms/chip, peak memory."""
    model.eval()
    x = torch.randn(1, 2, size, size, device=device)
    res = dict(params_M=sum(p.numel() for p in model.parameters()) / 1e6)
    try:
        from fvcore.nn import FlopCountAnalysis
        fl = FlopCountAnalysis(model, x); fl.unsupported_ops_warnings(False); fl.uncalled_modules_warnings(False)
        res["GFLOPs"] = fl.total() / 1e9
    except Exception as e:
        res["GFLOPs"] = None; res["flops_error"] = str(e)[:200]
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        model(x)
    if cuda:
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    if cuda:
        torch.cuda.synchronize()
    res["ms_per_chip"] = (time.perf_counter() - t) / n * 1000
    if cuda:
        res["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
    return res


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=DATA_BASE)
    ap.add_argument("--hand_dir", default=None,
                    help="default: <base_dir>/sen1floods11/v1.1/data/flood_events/HandLabeled")
    ap.add_argument("--train_csv", required=True); ap.add_argument("--val_csv", required=True)
    ap.add_argument("--test_csv", default=None); ap.add_argument("--bolivia_csv", default=None)
    ap.add_argument("--encoder", default="resnet18")
    ap.add_argument("--attention", choices=["none", "se"], default="none")
    ap.add_argument("--se_bottleneck", type=int, default=0, help="0 = as in the manuscript (decoder blocks only)")
    ap.add_argument("--loss", default="tversky", choices=["bce", "dice", "dicebce", "focal", "tversky"])
    ap.add_argument("--tv_fn", type=float, default=0.7); ap.add_argument("--tv_fp", type=float, default=0.3)
    ap.add_argument("--focal_alpha", type=float, default=0.25); ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "adam", "sgd"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min_delta", type=float, default=0.001)
    ap.add_argument("--norm", choices=["minmax", "standardize"], default="minmax")
    ap.add_argument("--noise_std_min", type=float, default=0.2)
    ap.add_argument("--noise_std_max", type=float, default=0.44)
    ap.add_argument("--clip_min", type=float, default=-55.0); ap.add_argument("--clip_max", type=float, default=25.0)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.hand_dir is None:
        args.hand_dir = os.path.join(args.base_dir, "sen1floods11/v1.1/data/flood_events/HandLabeled")
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and args.epochs > 1:
        raise SystemExit("ERROR: no GPU visible - refusing to train on CPU")
    amp = bool(args.amp) and device.type == "cuda"

    splits = {"train": read_split(args, args.train_csv), "val": read_split(args, args.val_csv)}
    for k in ["test", "bolivia"]:
        p = getattr(args, f"{k}_csv")
        if p:
            splits[k] = read_split(args, p)
    print({k: len(v) for k, v in splits.items()}, flush=True)
    missing = [s for v in splits.values() for s, l in v if not os.path.exists(s)]
    if missing:
        raise SystemExit(f"{len(missing)} missing SAR files, e.g. {missing[0]}")

    mean = std = None
    if args.norm == "standardize":
        mean, std = train_stats(args, splits["train"])
    train_dl = DataLoader(Sen1Floods11(splits["train"], args, train_transform(args), mean, std),
                          batch_size=args.bs, shuffle=True, num_workers=args.workers, pin_memory=True)
    eval_dl = {k: DataLoader(Sen1Floods11(v, args, eval_transform(), mean, std), batch_size=8,
                             shuffle=False, num_workers=args.workers, pin_memory=True)
               for k, v in splits.items() if k != "train"}

    model = UNetWithAttention(args.encoder, args.attention, args.se_bottleneck).to(device)
    loss_fn = MaskedLoss(args.loss, args)
    if args.opt == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    elif args.opt == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    best, best_ep, es_best, wait, log = 0.0, 0, None, 0, []
    ckpt = os.path.join(args.out, "best.pt")
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0.0; n = 0
        for x, y, _, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tl += loss.item() * x.size(0); n += x.size(0)
        val, _ = evaluate(model, eval_dl["val"], device, amp)
        log.append(dict(epoch=ep, train_loss=tl / max(n, 1), val_iou=val["iou"]))
        if ep == 1 or ep % 10 == 0:
            print(f"ep {ep:3d} loss {tl / max(n, 1):.4f} val_iou {val['iou']:.4f}", flush=True)
        if val["iou"] > best:
            best, best_ep = val["iou"], ep
            torch.save(model.state_dict(), ckpt)
        # early stopping identical to the original EarlyStopping(min_delta=0.001)
        if es_best is None or val["iou"] > es_best + args.min_delta:
            es_best, wait = val["iou"], 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"early stop at epoch {ep} (best epoch {best_ep})"); break

    results = dict(config=vars(args), best_epoch=best_ep, total_epochs=ep,
                   train_minutes=(time.time() - t0) / 60, n_chips={k: len(v) for k, v in splits.items()})
    model.load_state_dict(torch.load(ckpt, map_location=device))
    for k, dl in eval_dl.items():
        m, pc = evaluate(model, dl, device, amp)
        results[k] = m
        json.dump(pc, open(os.path.join(args.out, f"per_chip_{k}.json"), "w"))
    results["efficiency"] = benchmark(model, device)
    json.dump(results, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    json.dump(log, open(os.path.join(args.out, "log.json"), "w"))
    print(json.dumps({k: round(results[k]["iou"], 4) for k in eval_dl}), f"| {results['train_minutes']:.1f} min")


if __name__ == "__main__":
    main()
