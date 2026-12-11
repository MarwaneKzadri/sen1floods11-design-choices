#!/bin/bash
#OAR -l gpu=1,walltime=1:00:00
#OAR -t exotic
#OAR -O oar_logs/%jobid%.out
#OAR -E oar_logs/%jobid%.err
# One training run per OAR job (Grid'5000). The arguments come from one line of jobs/revision.txt,
# written by:  LIST=1 bash scripts/run_experiments.sh
# Submit from the repository root:
#   mkdir -p oar_logs
#   oarsub -S --array-param-file jobs/revision.txt ./scripts/oar/run_one.sh
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
cd "${REPO_DIR:-$OAR_WORKDIR}"
out=$(echo "$*" | sed -E 's/.*--out ([^ ]+).*/\1/')
if [ -f "$out/metrics.json" ]; then echo "[skip] $out"; exit 0; fi
mkdir -p "$out"
echo "$(hostname) $(date +%H:%M) GPU=$CUDA_VISIBLE_DEVICES -> $out"
nvidia-smi -L
python src/train.py "$@" > "$out/stdout.txt" 2>&1
echo "exit code $? at $(date +%H:%M)"
