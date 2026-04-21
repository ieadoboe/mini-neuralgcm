# mini-NeuralGCM: A Hybrid Physics-ML Model for Atmospheric Column Forecasting

A 1D atmospheric-column forecasting model implementing the core methodology of [NeuralGCM](https://www.nature.com/articles/s41586-024-07744-y) (Kochkov et al., 2024): a differentiable physics module combined with a learned parameterization, trained end-to-end on ERA5 reanalysis.

## Project layout

```
src/
  config.py         # physical constants, pressure levels, TrainConfig
  common.py         # shared matplotlib styling (LaTeX serif)
  data.py           # ERA5 loaders, pair + sequence datasets, norm stats
  physics.py        # vertical diffusion, Newtonian cooling, solar heating, RK4
  models.py         # Persistence, PhysicsOnly, MLPBaseline, LSTMBaseline, HybridModel
  losses.py         # composite loss (MSE + energy conservation + physics penalty)
  rollout.py        # autoregressive K-step rollout helper
  train.py          # one-step and multi-step rollout training loops
  evaluate.py       # single-step + multi-lead-time metrics, per-location
  plots.py          # PDF figures via common.mpl_apply, shared legends

scripts/
  run_prototype.py     # one-step prototype driver (sanity check)
  run_rollout.py       # K-step rollout experiment + lead-time plots
  run_ablation.py      # data-ablation experiment at {100%, 25%, 10%, 5%}
  regenerate_plots.py  # rebuild PDFs from existing JSON (no retraining)

datasets/
  README.md                        # full ERA5 download + extraction pipeline
  era5_column_{St_Johns,Toronto,Vancouver}.nc
  scripts/
    download_pressure.py           # CDS API pressure-level pulls (2015–2023)
    download_surface.py            # CDS API surface-level pulls
    combine_grib.py                # merge yearly GRIBs into unified NetCDF
    extract_columns.py             # nearest-neighbour column extraction

outputs/
  RESULTS.md                       # detailed tables + discussion
  prototype_results.json
  rollout/{metrics,histories}.json, *.pdf, paper/*.pdf
  ablation/metrics.json, *.pdf, paper/*.pdf

report/                            # TMLR LaTeX paper (main.tex, main.pdf, refs)
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Requires a working LaTeX installation (for the serif + `text.usetex` rendering used by `src/common.py`).

## Data

The three ERA5 column files under `datasets/` are already extracted and committed (~1 MB each). To regenerate them from scratch, see [datasets/README.md](datasets/README.md) — it documents the full pipeline: year-by-year CDS pulls of pressure-level (`t`, `q` at 1000/975/850/700/500/300 hPa) and surface (`t2m`, `d2m`, `sp`) data over Canada (2015–2023, 6-hourly), GRIB merging, and nearest-neighbour column extraction at St. John's, Toronto, and Vancouver.

## Reproduce results

```bash
# Prototype: 1-step (6h) forecast — all five models
.venv/bin/python scripts/run_prototype.py --epochs 15

# Rollout: 8-step (48h) forecast with K-curriculum training
.venv/bin/python scripts/run_rollout.py --epochs 12 --K-max 8 --K-eval 8 --K-warmup-epochs 4

# Data ablation: train at {100%, 25%, 10%, 5%}
.venv/bin/python scripts/run_ablation.py --epochs 12 --K-max 8 --K-eval 8 --fracs 1.0 0.25 0.1 0.05

# Regenerate PDFs from existing JSON (no retraining)
.venv/bin/python scripts/regenerate_plots.py
```

## Key results

### 48h rollout (pooled across 3 Canadian cities, 6-hourly ERA5 2015–2023)

| Model        | T RMSE @ 6h | T RMSE @ 24h | T RMSE @ 48h | q RMSE @ 48h (g/kg) |
|--------------|------------:|-------------:|-------------:|---------------------:|
| Persistence  |       1.999 |        4.146 |        5.381 |                1.823 |
| Physics-only |       1.952 |        3.969 |        5.012 |                1.797 |
| MLP          |       1.816 |        2.844 |        3.144 |                0.977 |
| LSTM         |       1.834 |        2.875 |        3.188 |                0.984 |
| **Hybrid**   |       1.845 |        2.871 |        3.169 |                0.978 |

Learned models all plateau at ~3.15 K by 48h, while both baselines degrade linearly. Full per-lead-time and per-location tables are in [outputs/RESULTS.md](outputs/RESULTS.md).

### Data-ablation (T RMSE @ 24h, K)

| Model        |  5% |  10% |  25% | 100% |
|--------------|----:|-----:|-----:|-----:|
| MLP          | 3.376 | 3.110 | 2.967 | 2.842 |
| LSTM         | 3.790 | 3.475 | 3.102 | 2.869 |
| **Hybrid**   | **3.244** | **3.070** | 2.977 | 2.870 |

The hybrid's physics prior produces a **monotonically widening advantage over pure-ML baselines as training data shrinks** — the central empirical claim of the project.

## Figures

- [outputs/rollout/rmse_vs_lead.pdf](outputs/rollout/rmse_vs_lead.pdf) — T and q RMSE vs lead time
- [outputs/rollout/per_location_rmse.pdf](outputs/rollout/per_location_rmse.pdf) — per-city T RMSE curves
- [outputs/rollout/training_curves.pdf](outputs/rollout/training_curves.pdf) — train loss + val T RMSE
- [outputs/ablation/ablation_rmse_at_24h.pdf](outputs/ablation/ablation_rmse_at_24h.pdf) — T and q RMSE @ 24h vs training-data fraction
- [outputs/ablation/ablation_rmse_at_48h.pdf](outputs/ablation/ablation_rmse_at_48h.pdf) — same at 48h

Paper-sized variants of the same figures live under `outputs/rollout/paper/` and `outputs/ablation/paper/`, and are included directly by the TMLR write-up in [report/main.tex](report/main.tex) ([compiled PDF](report/main.pdf)).

## Method notes

- **State**: temperature (6 levels) and specific humidity (6 levels) on fixed pressure levels (1000, 975, 850, 700, 500, 300 hPa).
- **Forcings**: surface pressure, 2 m temperature, 2 m dewpoint, analytically computed TOA insolation, sin/cos day-of-year and hour-of-day, one-hot location.
- **Physics module** (`src/physics.py`): explicit vertical diffusion on T and q (finite differences in pressure, zero-flux boundaries), Newtonian cooling toward a training-mean reference profile, and a crude vertical solar absorption profile. Time-stepped with classical RK4.
- **Learned module**: MLP with bounded outputs — convective heating (tanh cap), convective moistening (tanh cap), and non-negative surface sensible and latent fluxes (softplus). Final linear layer is zero-initialized so an untrained hybrid model collapses to physics-only.
- **Composite loss**: MSE in normalized space + energy-conservation penalty (column moist static enthalpy) + physics penalty (non-negative humidity, bounded T).
- **Rollout training**: autoregressive K-step rollout with a linear K curriculum (1 → K_max over a few epochs), backpropagating through both physics and learned parameterizations.
