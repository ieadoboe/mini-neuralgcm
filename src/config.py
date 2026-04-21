"""Shared constants and config for mini-NeuralGCM."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Physical constants (SI)
G = 9.80665                 # gravity [m/s^2]
R_D = 287.05                # dry air gas constant [J/(kg K)]
C_P = 1004.64               # specific heat of dry air [J/(kg K)]
L_V = 2.5e6                 # latent heat of vaporization [J/kg]
SIGMA = 5.670374419e-8      # Stefan-Boltzmann [W/m^2/K^4]
S0 = 1361.0                 # solar constant [W/m^2]

# Pressure levels in hPa (surface -> top), matching the ERA5 extraction
PRESSURE_LEVELS_HPA = np.array([1000.0, 975.0, 850.0, 700.0, 500.0, 300.0], 
                               dtype=np.float32)
PRESSURE_LEVELS_PA = PRESSURE_LEVELS_HPA * 100.0
N_LEVELS = len(PRESSURE_LEVELS_HPA)

# Time step of the dataset (ERA5 6-hourly).
# The prototype forecast horizon is one step.
DT_SECONDS = 6 * 3600.0

# Location metadata (lat, lon). Used for solar forcing.
LOCATIONS = {
    "St_Johns":  (47.6, -52.7),
    "Toronto":   (43.7, -79.4),
    "Vancouver": (49.3, -123.1),
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "datasets"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass
class TrainConfig:
    batch_size: int = 256
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-5
    lambda_energy: float = 0.01
    lambda_physics: float = 1.0   # penalty on negative q, unrealistic T
    hidden_dim: int = 128
    mlp_layers: int = 3
    lstm_hidden: int = 64
    lstm_seq_len: int = 8         # history window for LSTM baseline (= 48h)
    num_workers: int = 0
    seed: int = 42
    val_frac: float = 0.15
    test_frac: float = 0.15
    device: str = "cpu"
    save_dir: Path = field(default_factory=lambda: OUTPUT_DIR)
