#!/bin/bash
# Copies the split lists, the per-run results and the original experiment scripts into this
# repository. Run it once, from the repository root, on the machine where the experiments ran.
#   bash tools/collect_results.sh <revision_code_dir> <splits_dir> <original_scripts_dir>
# Example (Grid'5000):
#   bash tools/collect_results.sh ~/sar-attention-experiments/revision_code \
#        ~/hsm/sen1flood11/sen1floods11/v1.1/splits/flood_handlabeled \
#        ~/sar-attention-experiments
set -eu
RC=$1; SP=$2; OR=$3
mkdir -p splits results original_experiments
# 1) split lists (official Sen1Floods11 partition + Bolivia hold-out event)
for f in flood_train_data_corrected.csv flood_valid_data_corrected.csv flood_test_data_corrected.csv flood_bolivia_data.csv; do
  cp "$SP/$f" splits/
done
# 2) aggregated results and efficiency measurements
cp "$RC"/runs/summary.csv "$RC"/runs/all_runs.csv "$RC"/runs/paired_tests.txt results/
[ -f "$RC/efficiency.csv" ] && cp "$RC/efficiency.csv" results/efficiency_gpu.csv
[ -f "$RC/efficiency_cpu.csv" ] && cp "$RC/efficiency_cpu.csv" results/efficiency_cpu.csv
# 3) per-run metrics (metrics.json and per-chip files; no checkpoints)
for d in "$RC"/runs/*/; do
  n=$(basename "$d"); mkdir -p "results/runs/$n"
  cp "$d"/metrics.json "results/runs/$n/" 2>/dev/null || true
  cp "$d"/per_chip_*.json "results/runs/$n/" 2>/dev/null || true
done
# 4) original experiment scripts (Phases 1-4)
cp "$OR"/*.py original_experiments/ 2>/dev/null || true
echo "Done. Check original_experiments/ and remove any file that should not be public."
du -sh splits results original_experiments
