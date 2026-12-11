#!/bin/bash
# Complementary experiments of the paper (loss seeds, optimizer-specific learning rates, cross-combination).
# Usage (from the repository root):  bash scripts/run_experiments.sh
# Re-running the script skips runs that already have metrics.json.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
BASE=${SEN1FLOODS11_BASE:-$HERE/data/}
SPL=${SPLITS_DIR:-$HERE/splits}

# Official Sen1Floods11 split (252/89/90) = the "_corrected" CSVs used in the original experiments,
# + the Bolivia hold-out event (15 chips) for independent evaluation (R2-1)
ORIG="--train_csv $SPL/flood_train_data_corrected.csv --val_csv $SPL/flood_valid_data_corrected.csv --test_csv $SPL/flood_test_data_corrected.csv --bolivia_csv $SPL/flood_bolivia_data.csv"

PY="python $HERE/src/train.py --base_dir $BASE"
ALL=()

# ---- R2-1 : no retraining needed. The existing Phase-2.6 checkpoints are evaluated on the
#      test split and on Bolivia with eval_phase26.py. All runs below are also evaluated on Bolivia.

# ---- R2-4 : losses with 3 seeds (original split, no attention) ---------------
for s in 42 123 2024; do
  for l in tversky dice dicebce; do
    ALL+=("$PY $ORIG --loss $l --attention none --seed $s --out runs/R24_${l}_s$s")
  done
done

# ---- R2-2 : optimizer-specific learning rates (original split, seed 42) ------
for lr in 3e-4 1e-4 3e-5; do
  ALL+=("$PY $ORIG --loss tversky --opt adam --lr $lr --seed 42 --out runs/R22_adam_lr$lr")
done
for lr in 1e-1 1e-2 1e-3; do
  ALL+=("$PY $ORIG --loss tversky --opt sgd --momentum 0.9 --lr $lr --seed 42 --out runs/R22_sgd_lr$lr")
done

# ---- R2-3 : backbone x loss x attention (original split, seed 42) ------------
# (resnet18 / none / tversky|dicebce / s42 are already covered by R2-4)
for enc in resnet18 efficientnet-b0; do
  for l in tversky dicebce; do
    for a in none se; do
      if [ "$enc" = "resnet18" ] && [ "$a" = "none" ]; then continue; fi
      ALL+=("$PY $ORIG --encoder $enc --loss $l --attention $a --seed 42 --out runs/R23_${enc}_${l}_${a}")
    done
  done
done

# ---- extra seeds (123, 2024) for R2-2 and R2-3 -> groups of 3 seeds with the seed-42 runs ----
for s in 123 2024; do
  for lr in 3e-4 1e-4 3e-5; do
    ALL+=("$PY $ORIG --loss tversky --opt adam --lr $lr --seed $s --out runs/R22_adam_lr${lr}_s$s")
  done
  for lr in 1e-1 1e-2 1e-3; do
    ALL+=("$PY $ORIG --loss tversky --opt sgd --momentum 0.9 --lr $lr --seed $s --out runs/R22_sgd_lr${lr}_s$s")
  done
  for enc in resnet18 efficientnet-b0; do
    for l in tversky dicebce; do
      for a in none se; do
        if [ "$enc" = "resnet18" ] && [ "$a" = "none" ]; then continue; fi
        ALL+=("$PY $ORIG --encoder $enc --loss $l --attention $a --seed $s --out runs/R23_${enc}_${l}_${a}_s$s")
      done
    done
  done
done

# NOSE=1 bash run_experiments.sh  -> launch only the runs without SE attention
if [ "${NOSE:-0}" = "1" ]; then
  KEEP=(); for c in "${ALL[@]}"; do [[ "$c" == *"--attention se"* ]] || KEEP+=("$c"); done; ALL=("${KEEP[@]}")
fi

# ---- split over several OAR jobs:  PART=1/3 bash run_experiments.sh  (runs 1st third) ----
if [ -n "${PART:-}" ]; then
  P=${PART%/*}; N=${PART#*/}; KEEP=()
  for i in "${!ALL[@]}"; do [ $((i % N)) -eq $((P - 1)) ] && KEEP+=("${ALL[$i]}"); done; ALL=("${KEEP[@]}")
fi

# ---- LIST=1 bash run_experiments.sh  -> write one line per run to jobs/revision.txt (OAR array job) ----
if [ "${LIST:-0}" = "1" ]; then
  mkdir -p jobs; : > jobs/revision.txt
  for c in "${ALL[@]}"; do
    out=$(echo "$c" | sed -E 's/.*--out ([^ ]+).*/\1/')
    [ -f "$out/metrics.json" ] && continue
    echo "${c#python $HERE/src/train.py }" >> jobs/revision.txt
  done
  echo "$(wc -l < jobs/revision.txt) runs -> jobs/revision.txt"; exit 0
fi

# ---- distribute over all GPUs of the node (1, 2, 4 ...) ----
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$NGPU" -lt 1 ]; then echo "ERROR: no GPU visible (run on a GPU node)"; exit 1; fi

run_queue () {  # $1 = gpu id, rest = commands
  local gpu=$1; shift
  for cmd in "$@"; do
    out=$(echo "$cmd" | sed -E 's/.*--out ([^ ]+).*/\1/')
    if [ -f "$out/metrics.json" ]; then echo "[skip] $out"; continue; fi
    mkdir -p "$out"
    echo "[GPU $gpu] $(date +%H:%M) $out"
    CUDA_VISIBLE_DEVICES=$gpu $cmd > "$out/stdout.txt" 2>&1
  done
}

# JOBS_PER_GPU=3 bash run_experiments.sh  -> several runs at the same time on each GPU
K=${JOBS_PER_GPU:-1}
NSLOT=$((NGPU * K))
echo "Total: ${#ALL[@]} runs on $NGPU GPU(s), $K run(s) per GPU at a time"
for slot in $(seq 0 $((NSLOT - 1))); do
  Q=(); for i in "${!ALL[@]}"; do [ $((i % NSLOT)) -eq $slot ] && Q+=("${ALL[$i]}"); done
  [ ${#Q[@]} -gt 0 ] && run_queue $((slot % NGPU)) "${Q[@]}" &
done
wait
echo "All runs finished."
