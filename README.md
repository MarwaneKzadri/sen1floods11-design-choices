# Controlled comparison of design choices for SAR flood segmentation on Sen1Floods11

Code, data splits, and per-run results for the article:

> M. Kzadri, A. Begdouri, K. El Fazazy, H. Tairi, J. Riffi.
> *Controlled Comparison of Encoder Backbones, Training Configurations, and Attention Mechanisms
> for SAR-Based Flood Segmentation Using the Sentinel-1 Sen1Floods11 Dataset.* GeoHazards (under review).

The study compares, with a U-Net and Sentinel-1 VV/VH input, four encoder backbones, five training
hyperparameters, five attention modules (SE, CBAM, Triplet Attention, Shuffle Attention, SimAM), and
four attention placements, on the hand-labeled Sen1Floods11 data with its official split
(252/89/90 chips) and the Bolivia hold-out event (15 chips).

## Repository layout

| Path | Content |
|---|---|
| `src/train.py` | Training and evaluation of one configuration (U-Net, attention after each decoder block, Tversky/Dice/BCE+Dice/Focal losses, AdamW/Adam/SGD). Writes `metrics.json` and per-chip results. |
| `src/eval_phase26.py` | Re-evaluation of the Phase 3 checkpoints (6 configurations x 3 seeds) on the validation, test and Bolivia subsets. |
| `src/aggregate.py` | Mean, standard deviation and 95% confidence interval over seeds; paired Wilcoxon tests on per-chip IoU. |
| `src/bench_efficiency.py` | Parameters, GFLOPs (fvcore), inference time and peak GPU memory per 512 x 512 chip. |
| `src/download_jrc.py` | Downloads the JRC permanent-water layer of the hand-labeled chips (used to separate permanent water from newly flooded areas). |
| `scripts/run_experiments.sh` | All complementary experiments of the paper (losses, optimizer-specific learning rates, backbone x loss x attention), three seeds each. |
| `scripts/oar/run_one.sh` | Runs one experiment per OAR job (Grid'5000 array jobs). |
| `splits/` | Chip lists of the official Sen1Floods11 partition used in all experiments and of the Bolivia event. |
| `results/` | `summary.csv` (mean, std, 95% CI per configuration), `all_runs.csv` (one row per run), `paired_tests.txt`, efficiency measurements, and per-run metrics. |
| `original_experiments/` | Original scripts of Phases 1-4. |

## Installation

```bash
python -m venv env && source env/bin/activate
pip install -r requirements.txt          # exact versions: requirements-lock.txt
```

## Data

Download the Sen1Floods11 dataset (Bonafilia et al., 2020; https://github.com/cloudtostreet/Sen1Floods11)
so that the folder `data/sen1floods11/v1.1/` exists, for example:

```bash
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled data/sen1floods11/v1.1/data/flood_events/HandLabeled
python src/download_jrc.py               # JRC permanent-water layer, if not already present
```

Another location can be used with `export SEN1FLOODS11_BASE=/path/to/folder/containing/sen1floods11/`.

## Reproducing the experiments

```bash
# one configuration
python src/train.py --encoder resnet18 --attention se --loss tversky --seed 42 \
    --train_csv splits/flood_train_data_corrected.csv --val_csv splits/flood_valid_data_corrected.csv \
    --test_csv splits/flood_test_data_corrected.csv --bolivia_csv splits/flood_bolivia_data.csv \
    --out runs/example

# all complementary experiments on one GPU node (several runs per GPU)
JOBS_PER_GPU=3 bash scripts/run_experiments.sh

# or as Grid'5000 array jobs (one GPU per run)
LIST=1 bash scripts/run_experiments.sh && mkdir -p oar_logs
oarsub -S --array-param-file jobs/revision.txt ./scripts/oar/run_one.sh

# aggregation, statistics and efficiency
python src/aggregate.py runs
python src/bench_efficiency.py
```

Runs that already have a `metrics.json` are skipped, so interrupted campaigns can be resumed.
GPU operations are not fully deterministic: re-running a configuration with the same seed gives
validation IoUs that differ by about 0.5 to 1.5 points, as reported in the paper.

## Main settings

U-Net (`segmentation_models_pytorch`), ImageNet-pretrained encoder, 2 input channels (VV, VH);
backscatter clipped to [-55, 25] dB and rescaled to [0, 1]; flips and 90-degree rotations (p = 0.5 each)
and additive Gaussian noise (p = 0.3, standard deviation drawn in [0.2, 0.44], the default of albumentations 2.0.8); AdamW (learning rate 1e-4, weight decay 1e-4), batch size 8, mixed precision,
gradient clipping 1.0; up to 100 epochs with early stopping (patience 20) on validation IoU;
threshold 0.5; metrics on the flood class over all valid pixels.

## Citation

See `CITATION.cff`. Please also cite the Sen1Floods11 dataset (Bonafilia et al., CVPR Workshops 2020).

## License

MIT (code). The Sen1Floods11 data are distributed by their authors under their own license.
