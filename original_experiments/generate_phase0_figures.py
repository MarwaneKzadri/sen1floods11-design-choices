"""
Generate publication-quality figures from Phase 0 results.

Outputs:
    - fig1_iou_curves.png     : Val IoU evolution per backbone (mean ± std)
    - fig2_loss_curves.png    : Val loss evolution per backbone (mean ± std)
    - fig3_comparison_bar.png : Final IoU comparison bar chart
    - fig4_params_vs_iou.png  : Params vs Performance scatter
    - table_phase0.csv        : Aggregated table (mean ± std) for paper
    - table_phase0_latex.txt  : LaTeX-formatted table

Usage:
    python generate_phase0_figures.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


# ============================================================
# CONFIG
# ============================================================
RESULTS_DIR = "/home/mkzadri/sar-attention-experiments/results"
FIGURES_DIR = "/home/mkzadri/sar-attention-experiments/results/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

EPOCH_LOG = os.path.join(RESULTS_DIR, "phase0_epoch_log.csv")
SUMMARY = os.path.join(RESULTS_DIR, "phase0_summary.csv")

# Publication-quality matplotlib settings
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colors per backbone (consistent across all figures)
COLORS = {
    "mobilenet_v2":     "#1f77b4",  # blue
    "efficientnet-b0":  "#2ca02c",  # green
    "efficientnet-b4":  "#d62728",  # red
    "resnet18":         "#ff7f0e",  # orange
}

# Display names
DISPLAY_NAMES = {
    "mobilenet_v2":    "MobileNetV2",
    "efficientnet-b0": "EfficientNet-B0",
    "efficientnet-b4": "EfficientNet-B4",
    "resnet18":        "ResNet-18",
}


# ============================================================
# LOAD DATA
# ============================================================
print("Loading data...")
df_epoch = pd.read_csv(EPOCH_LOG)
df_summary = pd.read_csv(SUMMARY)

print(f"Epoch log: {len(df_epoch)} rows")
print(f"Summary: {len(df_summary)} rows")
print(f"Backbones: {df_epoch['backbone'].unique().tolist()}")


# ============================================================
# FIGURE 1: Val IoU curves per backbone (mean ± std)
# ============================================================
print("\n[1/4] Generating IoU curves...")
fig, ax = plt.subplots(figsize=(8, 5))

for backbone in df_epoch["backbone"].unique():
    subset = df_epoch[df_epoch["backbone"] == backbone]
    
    # Pivot: rows=epoch, columns=seeds, values=val_iou
    pivot = subset.pivot_table(
        index="epoch", columns="seed", values="val_iou"
    )
    
    mean = pivot.mean(axis=1)
    std = pivot.std(axis=1)
    
    color = COLORS[backbone]
    label = DISPLAY_NAMES[backbone]
    
    ax.plot(mean.index, mean.values, color=color, label=label, linewidth=2)
    ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.15)

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation IoU")
ax.set_title("Validation IoU Evolution per Backbone (mean ± std over 3 seeds)")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 0.75)

plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig1_iou_curves.png"))
fig.savefig(os.path.join(FIGURES_DIR, "fig1_iou_curves.pdf"))
plt.close(fig)
print("  Saved: fig1_iou_curves.png/pdf")


# ============================================================
# FIGURE 2: Val Loss curves per backbone (mean ± std)
# ============================================================
print("\n[2/4] Generating loss curves...")
fig, ax = plt.subplots(figsize=(8, 5))

for backbone in df_epoch["backbone"].unique():
    subset = df_epoch[df_epoch["backbone"] == backbone]
    
    pivot = subset.pivot_table(
        index="epoch", columns="seed", values="val_loss"
    )
    
    mean = pivot.mean(axis=1)
    std = pivot.std(axis=1)
    
    color = COLORS[backbone]
    label = DISPLAY_NAMES[backbone]
    
    ax.plot(mean.index, mean.values, color=color, label=label, linewidth=2)
    ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.15)

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Loss")
ax.set_title("Validation Loss Evolution per Backbone (mean ± std over 3 seeds)")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig2_loss_curves.png"))
fig.savefig(os.path.join(FIGURES_DIR, "fig2_loss_curves.pdf"))
plt.close(fig)
print("  Saved: fig2_loss_curves.png/pdf")


# ============================================================
# FIGURE 3: Bar chart comparison (final metrics)
# ============================================================
print("\n[3/4] Generating comparison bar chart...")

# Aggregate per backbone
agg = df_summary.groupby("backbone").agg(
    iou_mean=("best_val_iou", "mean"),
    iou_std=("best_val_iou", "std"),
    f1_mean=("best_val_f1", "mean"),
    f1_std=("best_val_f1", "std"),
    miou_mean=("best_val_miou", "mean"),
    miou_std=("best_val_miou", "std"),
).reindex(["mobilenet_v2", "efficientnet-b0", "efficientnet-b4", "resnet18"])

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(agg))
width = 0.25

bars1 = ax.bar(x - width, agg["iou_mean"], width, yerr=agg["iou_std"],
                label="IoU", color="#1f77b4", capsize=4, edgecolor="black", linewidth=0.5)
bars2 = ax.bar(x, agg["miou_mean"], width, yerr=agg["miou_std"],
                label="mIoU", color="#2ca02c", capsize=4, edgecolor="black", linewidth=0.5)
bars3 = ax.bar(x + width, agg["f1_mean"], width, yerr=agg["f1_std"],
                label="F1", color="#ff7f0e", capsize=4, edgecolor="black", linewidth=0.5)

# Add values on top of bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                f'{h:.3f}', ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels([DISPLAY_NAMES[b] for b in agg.index], rotation=15)
ax.set_ylabel("Score")
ax.set_title("Backbone Comparison on Sen1Floods11 Validation Set (mean ± std)")
ax.legend(loc="lower right")
ax.set_ylim(0.55, 0.85)
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig3_comparison_bar.png"))
fig.savefig(os.path.join(FIGURES_DIR, "fig3_comparison_bar.pdf"))
plt.close(fig)
print("  Saved: fig3_comparison_bar.png/pdf")


# ============================================================
# FIGURE 4: Params vs IoU scatter
# ============================================================
print("\n[4/4] Generating params vs IoU scatter...")

fig, ax = plt.subplots(figsize=(8, 5))

for backbone in df_summary["backbone"].unique():
    subset = df_summary[df_summary["backbone"] == backbone]
    color = COLORS[backbone]
    label = DISPLAY_NAMES[backbone]
    
    ax.scatter(
        subset["n_params_M"], subset["best_val_iou"],
        color=color, s=120, label=label,
        edgecolors="black", linewidth=1, alpha=0.8, zorder=3
    )
    
    # Mean point (bigger marker)
    mean_params = subset["n_params_M"].mean()
    mean_iou = subset["best_val_iou"].mean()
    ax.scatter(
        mean_params, mean_iou,
        color=color, marker="*", s=400,
        edgecolors="black", linewidth=1.5, zorder=4
    )

ax.set_xlabel("Trainable parameters (M)")
ax.set_ylabel("Validation IoU")
ax.set_title("Model Size vs Performance (3 seeds per backbone, ★ = mean)")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig4_params_vs_iou.png"))
fig.savefig(os.path.join(FIGURES_DIR, "fig4_params_vs_iou.pdf"))
plt.close(fig)
print("  Saved: fig4_params_vs_iou.png/pdf")


# ============================================================
# TABLE: Aggregated stats
# ============================================================
print("\n[Bonus] Generating result tables...")

table = df_summary.groupby("backbone").agg(
    params_M=("n_params_M", "mean"),
    iou_mean=("best_val_iou", "mean"),
    iou_std=("best_val_iou", "std"),
    miou_mean=("best_val_miou", "mean"),
    miou_std=("best_val_miou", "std"),
    f1_mean=("best_val_f1", "mean"),
    f1_std=("best_val_f1", "std"),
    precision_mean=("best_val_precision", "mean"),
    precision_std=("best_val_precision", "std"),
    recall_mean=("best_val_recall", "mean"),
    recall_std=("best_val_recall", "std"),
    accuracy_mean=("best_val_accuracy", "mean"),
    accuracy_std=("best_val_accuracy", "std"),
    best_epoch=("best_epoch", "mean"),
    time_seconds=("time_seconds", "mean"),
).round(4).reindex(
    ["mobilenet_v2", "efficientnet-b0", "efficientnet-b4", "resnet18"]
)

# Save CSV
csv_path = os.path.join(RESULTS_DIR, "table_phase0.csv")
table.to_csv(csv_path)
print(f"  Saved: {csv_path}")

# Generate LaTeX table for paper
latex_path = os.path.join(RESULTS_DIR, "table_phase0_latex.txt")
with open(latex_path, "w") as f:
    f.write("% Phase 0 Backbone Selection Results\n")
    f.write("\\begin{table}[t]\n")
    f.write("\\centering\n")
    f.write("\\caption{Backbone selection results on Sen1Floods11 hand-labeled validation set. Mean $\\pm$ std over 3 seeds.}\n")
    f.write("\\label{tab:phase0_backbones}\n")
    f.write("\\begin{tabular}{lcccccc}\n")
    f.write("\\hline\n")
    f.write("Backbone & Params (M) & IoU & mIoU & F1 & Precision & Recall \\\\\n")
    f.write("\\hline\n")
    for backbone in table.index:
        row = table.loc[backbone]
        f.write(
            f"{DISPLAY_NAMES[backbone]} & "
            f"{row['params_M']:.1f} & "
            f"{row['iou_mean']:.3f} $\\pm$ {row['iou_std']:.3f} & "
            f"{row['miou_mean']:.3f} $\\pm$ {row['miou_std']:.3f} & "
            f"{row['f1_mean']:.3f} $\\pm$ {row['f1_std']:.3f} & "
            f"{row['precision_mean']:.3f} $\\pm$ {row['precision_std']:.3f} & "
            f"{row['recall_mean']:.3f} $\\pm$ {row['recall_std']:.3f} \\\\\n"
        )
    f.write("\\hline\n")
    f.write("\\end{tabular}\n")
    f.write("\\end{table}\n")
print(f"  Saved: {latex_path}")


# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("FIGURES GENERATED")
print("=" * 60)
print(f"\nAll figures saved to: {FIGURES_DIR}")
print(f"Tables saved to: {RESULTS_DIR}")
print("\nFinal ranking (by mean val IoU):")
ranking = table.sort_values("iou_mean", ascending=False)
for i, (backbone, row) in enumerate(ranking.iterrows(), 1):
    print(f"  {i}. {DISPLAY_NAMES[backbone]:20s} IoU = {row['iou_mean']:.4f} ± {row['iou_std']:.4f}")

print(f"\n>>> SELECTED BACKBONE FOR PHASE 2: {DISPLAY_NAMES[ranking.index[0]]}")
