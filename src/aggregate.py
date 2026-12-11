#!/usr/bin/env python
"""
Collect runs/*/metrics.json into summary tables for the revision.
  python aggregate.py runs
Outputs (in runs/):
  all_runs.csv        one line per run
  summary.csv         grouped over seeds: mean, std, 95% CI (t, n-1 dof)
  paired_tests.txt    per-chip Wilcoxon signed-rank tests between key configurations
"""
import json, os, re, sys, csv, glob
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}   # t_{0.975, dof}

rows = []
for p in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
    m = json.load(open(p))
    name = os.path.basename(os.path.dirname(p))
    group = re.sub(r"_s\d+$", "", name)
    r = dict(run=name, group=group, seed=m["config"]["seed"], best_epoch=m["best_epoch"],
             train_min=round(m["train_minutes"], 1))
    for split in ["val", "test", "bolivia"]:
        if split in m:
            for k in ["iou", "f1", "precision", "recall", "miou",
                      "iou_excl_permanent", "recall_permanent_water"]:
                r[f"{split}_{k}"] = m[split][k]
    for k, v in m.get("efficiency", {}).items():
        r[f"eff_{k}"] = v
    rows.append(r)

if not rows:
    sys.exit("no metrics.json found")

keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ["run", "group", "seed"], k))
with open(os.path.join(root, "all_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

metric_keys = [k for k in keys if re.match(r"(val|test|bolivia)_", k)] + ["eff_ms_per_chip", "eff_GFLOPs", "eff_peak_mem_MB", "eff_params_M"]
out = []
for g in sorted({r["group"] for r in rows}):
    rs = [r for r in rows if r["group"] == g]
    s = dict(group=g, n_seeds=len(rs))
    for k in metric_keys:
        v = np.array([r[k] for r in rs if r.get(k) is not None and not (isinstance(r[k], float) and np.isnan(r[k]))], float)
        if len(v) == 0:
            continue
        s[f"{k}_mean"] = round(v.mean(), 4)
        if len(v) > 1:
            sd = v.std(ddof=1)
            s[f"{k}_std"] = round(sd, 4)
            s[f"{k}_ci95"] = round(T95.get(len(v) - 1, 1.96) * sd / np.sqrt(len(v)), 4)
    out.append(s)
fk = sorted({k for s in out for k in s}, key=lambda k: (k not in ["group", "n_seeds"], k))
with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fk); w.writeheader(); w.writerows(out)


# ---- paired per-chip tests (IoU per chip, averaged over seeds) ----------------
def chip_iou(group, split):
    acc = {}
    for d in sorted(set(glob.glob(os.path.join(root, group + "_s*")) + glob.glob(os.path.join(root, group)))):
        p = os.path.join(d, f"per_chip_{split}.json")
        if not os.path.exists(p):
            continue
        for c in json.load(open(p)):
            den = c["tp"] + c["fp"] + c["fn"]
            if den > 0:                     # chips with no water and no prediction are skipped
                acc.setdefault(c["chip"], []).append(c["tp"] / den)
    return {k: np.mean(v) for k, v in acc.items()}


def test(a, b, split):
    A, B = chip_iou(a, split), chip_iou(b, split)
    common = sorted(set(A) & set(B))
    if len(common) < 5:
        return f"{a} vs {b} [{split}]: not enough chips"
    x = np.array([A[c] for c in common]); y = np.array([B[c] for c in common])
    try:
        from scipy.stats import wilcoxon
        p = wilcoxon(x, y).pvalue
    except Exception as e:
        p = float("nan")
    return (f"{a} vs {b} [{split}]: n={len(common)} chips, mean per-chip IoU "
            f"{x.mean():.4f} vs {y.mean():.4f}, Wilcoxon p={p:.4g}")


pairs = [("P26_none", "P26_se", "test"), ("P26_none", "P26_se", "bolivia"), ("P26_none", "P26_cbam", "test"),
         ("R24_tversky", "R24_dice", "val"), ("R24_tversky", "R24_dicebce", "val"),
         ("R24_dicebce", "R24_tversky", "bolivia")]
with open(os.path.join(root, "paired_tests.txt"), "w") as f:
    for a, b, s in pairs:
        line = test(a, b, s); print(line); f.write(line + "\n")
print(f"\n{len(rows)} runs -> {root}/all_runs.csv, {root}/summary.csv, {root}/paired_tests.txt")
