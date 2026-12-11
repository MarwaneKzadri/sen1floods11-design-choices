#!/usr/bin/env python
"""
R2-6: computational efficiency of all backbones (Table 4) and attention modules at the
decoder position (Table 5). Efficiency does not depend on the trained weights, so randomly
initialised models are used. FP32, batch 1, 512x512, 2 channels, on one GPU.

Usage (GPU node, same folder as train.py and eval_phase26.py):
  python bench_efficiency.py            -> efficiency.csv
"""
import csv, os, sys
import torch
import segmentation_models_pytorch as smp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import benchmark                       # noqa: E402
from eval_phase26 import UNetWithAttention        # noqa: E402  (ResNet18 + module at decoder)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
rows = []
for enc in ["mobilenet_v2", "efficientnet-b0", "efficientnet-b4", "resnet18"]:
    m = smp.Unet(encoder_name=enc, encoder_weights=None, in_channels=2, classes=1).to(device)
    r = benchmark(m, device); r.update(table="backbone", name=enc); rows.append(r); print(r)
    del m; torch.cuda.empty_cache()
for mod in ["none", "se", "cbam", "triplet", "shuffle", "simam"]:
    m = UNetWithAttention(mod).to(device)
    r = benchmark(m, device); r.update(table="attention_decoder", name=mod); rows.append(r); print(r)
    del m; torch.cuda.empty_cache()

keys = ["table", "name", "params_M", "GFLOPs", "ms_per_chip", "peak_mem_MB"]
with open("efficiency.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
print("-> efficiency.csv")
