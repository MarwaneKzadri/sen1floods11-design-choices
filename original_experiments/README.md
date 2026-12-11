# Original experiment scripts (Phases 1-4)

| Script | Phase | Results in the paper |
|---|---|---|
| `phase0_backbone_selection.py` | Phase 1 - encoder backbones (3 seeds) | Table 5 |
| `phase1_hps_sequential.py`, `continuter_phase2.py` | Phase 2 - sequential hyperparameter search (1 seed) | Table 6 |
| `phase26_decoder_fixed.py` | Phase 3 - attention modules after each decoder block (3 seeds) | Tables 9 and 12 |
| `phase26b_placement_se.py` | Phase 4 - SE placement (3 seeds) | Table 10 |
| `generate_phase0_figures.py`, `viz_phase26.py` | Figures | - |

These scripts contain the absolute paths of the computing environment used for the study
(Grid'5000) and are provided for transparency. The scripts in `src/` reproduce the same settings
with configurable paths and were used for the complementary experiments and the re-evaluation.
