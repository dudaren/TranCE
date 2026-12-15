# TranCE

Implementation of *Transportable Causal Effect Estimation across Networks under Interference*, AAAI 2027.

TranCE estimates direct, spillover and total effects in a target network using an intervention in a source network and observations from the target. The main estimator is `gnn_crossfit_transport` in [src/crossfit_gnn.py](src/crossfit_gnn.py).

## Setup

Run the commands below from the repository root using Python 3.10. Use a CUDA-enabled PyTorch build for the full graph experiments.

```bash
python -m pip install -r requirements.txt
python checks/smoke_cpu.py
```

The CPU check imports the modules and runs two-fold estimation on a synthetic 24-node graph. It checks for finite estimates with both weighting configurations and prints `"status": "PASS"` on success. It requires no external datasets.

## Data

Follow [data/DATA.md](data/DATA.md) for the data sources and file layout. Obtain each dataset from its provider. The repository contains no raw participant or network data.

| Dataset | Directory | Use |
| --- | --- | --- |
| Twitch-Explicit | `data/twitch_raw/twitch/<REGION>/` | Transport between language regions |
| Facebook-100 | `data/fb100/` | Transport between universities |
| Cai et al. insurance experiment | `scripts/data/cai_insurance/` | Leave-one-region-out validation |

## Experiments

Set the import path once in the shell where you run the scripts.

```bash
export PYTHONPATH=.
```

For example, run the rotating-source experiment and then summarize its output.

```bash
python scripts/rotating_twohead.py
AGG=1 python scripts/rotating_twohead.py
```

| Analysis | Command |
| --- | --- |
| Rotating sources (Table 1) | `python scripts/rotating_twohead.py` |
| Component ablations (Table 2) | `MODE=adjset python scripts/ablations_twohead.py` |
| Misspecification grid (Table 3) | `python scripts/dr_grid_twitch.py` |
| Estimator variants | `python scripts/dr_grid_variants.py` |
| Hidden confounding | `Z0_SHIFT=0 OUTDIR=results/hidden_clean python scripts/hidden_twohead.py` |
| Field experiment (Table 4) | `python scripts/cai_casestudy.py` |

For the other ablations set `MODE=nocf`, `MODE=bins2 N_EXP_LEVELS=2` or `MODE=bins5 N_EXP_LEVELS=5`. To split a graph experiment across workers, set `NSHARD` to the number of workers and give each worker a unique `SHARD` from zero to `NSHARD - 1`. Run the same driver with `AGG=1` after all shards finish. The field experiment runs separately on CPU.

### Structural gap and transport bias (Figure 2)

```bash
MODE=dg python scripts/fb100_heatmap.py
MODE=dg python scripts/twitch_heatmap.py
BETA_CURV=0 OUTDIR=results/heatmap_curv0 python scripts/heatmap_twohead.py
python scripts/multisource_panel.py
```

The combined panel is written to `results/figures/multisource_heatmaps.pdf`.

## License

The code is released under the [MIT License](LICENSE).
