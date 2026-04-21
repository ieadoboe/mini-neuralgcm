"""Data loading, chronological splits, normalization, and PyTorch Datasets.

State vector per time step:
    T(6), q(6) -> 12 dims
Forcings (not part of predicted state, but conditioning the dynamics):
    sp, t2m, d2m, solar_toa, sin(day_of_year), cos(day_of_year), sin(hour), cos(hour)
Location-aware: a one-hot location index is appended so one model can train on all 3.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

from . import config as C


# ----------------------------- loading ----------------------------------------

def load_columns(data_dir=C.DATA_DIR) -> Dict[str, xr.Dataset]:
    out = {}
    for name in C.LOCATIONS:
        path = data_dir / f"era5_column_{name}.nc"
        out[name] = xr.open_dataset(path)
    return out


def _toa_insolation(time_np: np.ndarray, lat_deg: float) -> np.ndarray:
    """Top-of-atmosphere downward solar flux [W/m^2] at a column.
    Simple daily-cycle model: S0 * cos(solar_zenith)+, zeroed at night.
    """
    t = np.asarray(time_np, dtype="datetime64[s]").astype("int64")
    seconds = t.astype(np.float64)
    day_of_year = ((seconds / 86400.0) % 365.25)
    # declination angle (approximate)
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (day_of_year - 80.0) / 365.25)
    # hour angle: fraction of UTC day; this ignores longitude phase on purpose
    # locations are encoded separately, we just want a realistic diurnal shape.
    hour_utc = (seconds % 86400.0) / 3600.0
    H = np.deg2rad(15.0 * (hour_utc - 12.0))
    phi = np.deg2rad(lat_deg)
    cos_z = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(H)
    return (C.S0 * np.clip(cos_z, 0.0, None)).astype(np.float32)


def _time_features(time_np: np.ndarray) -> np.ndarray:
    """Return (N, 4): sin/cos day-of-year, sin/cos hour-of-day."""
    t = np.asarray(time_np, 
                   dtype="datetime64[s]").astype("int64").astype(np.float64)
    doy = (t / 86400.0) % 365.25
    hod = (t % 86400.0) / 3600.0
    return np.stack([
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.sin(2 * np.pi * hod / 24.0),
        np.cos(2 * np.pi * hod / 24.0),
    ], axis=-1).astype(np.float32)


# ----------------------------- arrays -----------------------------------------

@dataclass
class ColumnArrays:
    """Dense arrays ready for tensorization. All aligned on the time axis."""
    T: np.ndarray          # (N, L)
    q: np.ndarray          # (N, L)
    sp: np.ndarray         # (N,)
    t2m: np.ndarray        # (N,)
    d2m: np.ndarray        # (N,)
    solar: np.ndarray      # (N,)
    time_feat: np.ndarray  # (N, 4)
    loc_idx: np.ndarray    # (N,) integer 0..len(LOCATIONS)-1
    location: str


def dataset_to_arrays(ds: xr.Dataset, location: str, loc_idx: int) -> ColumnArrays:
    """ERA5 pressure-levels were stored surface->top (1000,975,...,300).
    Keep that ordering — level 0 = surface, level L-1 = top."""
    T = ds.t.values.astype(np.float32)             # (N, L)
    q = ds.q.values.astype(np.float32)             # (N, L)
    sp = ds.sp.values.astype(np.float32)           # (N,)
    t2m = ds.t2m.values.astype(np.float32)
    d2m = ds.d2m.values.astype(np.float32)
    time = ds.time.values
    lat = float(ds.latitude.values)
    solar = _toa_insolation(time, lat)
    tf = _time_features(time)
    N = T.shape[0]
    return ColumnArrays(
        T=T, q=q, sp=sp, t2m=t2m, d2m=d2m, solar=solar, time_feat=tf,
        loc_idx=np.full((N,), loc_idx, dtype=np.int64), location=location,
    )


# ----------------------------- split ------------------------------------------

def chronological_split(N: int, val_frac: float, test_frac: float) -> Tuple[slice, slice, slice]:
    n_test = int(round(N * test_frac))
    n_val = int(round(N * val_frac))
    n_train = N - n_val - n_test
    return slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, N)


# ----------------------------- normalization ----------------------------------

@dataclass
class NormStats:
    """Per-variable mean/std computed from the training split across all locations.
    T and q are normalized per level (vector stats)."""
    T_mean: np.ndarray     # (L,)
    T_std: np.ndarray      # (L,)
    q_mean: np.ndarray     # (L,)
    q_std: np.ndarray      # (L,)
    sp_mean: float
    sp_std: float
    t2m_mean: float
    t2m_std: float
    d2m_mean: float
    d2m_std: float
    solar_mean: float
    solar_std: float

    def to_torch(self, device="cpu"):
        def t(x): return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
        return _TorchStats(
            T_mean=t(self.T_mean), T_std=t(self.T_std),
            q_mean=t(self.q_mean), q_std=t(self.q_std),
            sp_mean=t(self.sp_mean), sp_std=t(self.sp_std),
            t2m_mean=t(self.t2m_mean), t2m_std=t(self.t2m_std),
            d2m_mean=t(self.d2m_mean), d2m_std=t(self.d2m_std),
            solar_mean=t(self.solar_mean), solar_std=t(self.solar_std),
        )


@dataclass
class _TorchStats:
    T_mean: torch.Tensor; T_std: torch.Tensor
    q_mean: torch.Tensor; q_std: torch.Tensor
    sp_mean: torch.Tensor; sp_std: torch.Tensor
    t2m_mean: torch.Tensor; t2m_std: torch.Tensor
    d2m_mean: torch.Tensor; d2m_std: torch.Tensor
    solar_mean: torch.Tensor; solar_std: torch.Tensor


def compute_norm_stats(arrays: List[ColumnArrays], train_slice: slice) -> NormStats:
    """Pool the training slice across all supplied locations to compute stats."""
    T = np.concatenate([a.T[train_slice] for a in arrays], axis=0)
    q = np.concatenate([a.q[train_slice] for a in arrays], axis=0)
    sp = np.concatenate([a.sp[train_slice] for a in arrays], axis=0)
    t2m = np.concatenate([a.t2m[train_slice] for a in arrays], axis=0)
    d2m = np.concatenate([a.d2m[train_slice] for a in arrays], axis=0)
    solar = np.concatenate([a.solar[train_slice] for a in arrays], axis=0)
    return NormStats(
        T_mean=T.mean(0), T_std=T.std(0) + 1e-6,
        q_mean=q.mean(0), q_std=q.std(0) + 1e-8,
        sp_mean=float(sp.mean()), sp_std=float(sp.std() + 1e-6),
        t2m_mean=float(t2m.mean()), t2m_std=float(t2m.std() + 1e-6),
        d2m_mean=float(d2m.mean()), d2m_std=float(d2m.std() + 1e-6),
        solar_mean=float(solar.mean()), solar_std=float(solar.std() + 1e-6),
    )


# ----------------------------- dataset ----------------------------------------

class ColumnPairDataset(Dataset):
    """Pairs of (state_t, state_{t+1}) plus forcings at time t.

    Each sample:
        x_phys:   (2L,) = [T(t), q(t)] in physical units (for physics module)
        forcing:  dict of scalar forcings at time t (physical units)
        y_phys:   (2L,) = [T(t+1), q(t+1)] in physical units (target)
        loc_idx:  int (0..len(LOCATIONS)-1)

    Normalization is applied downstream inside models/loss; we keep data in
    physical units so the physics module can operate directly on them.
    """

    def __init__(self, arrays: List[ColumnArrays], split: slice):
        # Precompute contiguous arrays per location restricted to split; then
        # concatenate. We must drop the last index per location (no t+1 pair).
        pieces = []
        for a in arrays:
            s = split
            T = a.T[s]; q = a.q[s]; sp = a.sp[s]; t2m = a.t2m[s]; d2m = a.d2m[s]
            solar = a.solar[s]; tf = a.time_feat[s]; loc = a.loc_idx[s]
            # Need (t, t+1) both in split: keep indices [0, N-2]
            pieces.append(dict(
                T0=T[:-1], q0=q[:-1], sp0=sp[:-1], t2m0=t2m[:-1], d2m0=d2m[:-1],
                solar0=solar[:-1], tf0=tf[:-1], loc=loc[:-1],
                T1=T[1:],  q1=q[1:],
            ))
        self.data = {k: np.concatenate([p[k] for p in pieces], axis=0) for k in pieces[0]}
        self.n = self.data["T0"].shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        d = self.data
        return {
            "T0":     torch.from_numpy(d["T0"][idx]),
            "q0":     torch.from_numpy(d["q0"][idx]),
            "sp0":    torch.tensor(d["sp0"][idx]),
            "t2m0":   torch.tensor(d["t2m0"][idx]),
            "d2m0":   torch.tensor(d["d2m0"][idx]),
            "solar0": torch.tensor(d["solar0"][idx]),
            "tf0":    torch.from_numpy(d["tf0"][idx]),
            "loc":    torch.tensor(int(d["loc"][idx]), dtype=torch.long),
            "T1":     torch.from_numpy(d["T1"][idx]),
            "q1":     torch.from_numpy(d["q1"][idx]),
        }


class ColumnSequenceDataset(Dataset):
    """K-step windows for rollout training and multi-lead-time evaluation.

    Each sample:
        T0, q0:                    (L,)  initial state (t)
        sp_seq:    (K,)            pressure forcings at steps 0..K-1 (t, t+1, ...)
        t2m_seq:   (K,)            same for t2m
        d2m_seq:   (K,)            same for d2m
        solar_seq: (K,)            TOA insolation at each step
        tf_seq:    (K, 4)          time features at each step
        loc:       int             location index
        T_tgt:     (K, L)          true T at steps 1..K
        q_tgt:     (K, L)          true q at steps 1..K
    """

    def __init__(self, arrays: List[ColumnArrays], split: slice, K: int):
        self.K = K
        pieces = []
        for a in arrays:
            s = split
            T = a.T[s]; q = a.q[s]; sp = a.sp[s]
            t2m = a.t2m[s]; d2m = a.d2m[s]; solar = a.solar[s]
            tf = a.time_feat[s]; loc = a.loc_idx[s]
            N = T.shape[0]
            # Need indices [i, i+1, ..., i+K] all in split -> i in [0, N-K-1]
            usable = N - K
            if usable <= 0:
                continue
            # Pre-assemble arrays of shape (usable, K, ...) via strided views.
            idx0 = np.arange(usable)                      # (usable,)
            k_idx = np.arange(K)                          # (K,)
            step_idx = idx0[:, None] + k_idx[None, :]     # (usable, K) -> forcings at step 0..K-1
            tgt_idx = idx0[:, None] + k_idx[None, :] + 1  # (usable, K) -> targets at step 1..K

            pieces.append(dict(
                T0=T[idx0],
                q0=q[idx0],
                sp_seq=sp[step_idx],
                t2m_seq=t2m[step_idx],
                d2m_seq=d2m[step_idx],
                solar_seq=solar[step_idx],
                tf_seq=tf[step_idx],
                loc=loc[idx0],
                T_tgt=T[tgt_idx],
                q_tgt=q[tgt_idx],
            ))
        self.data = {k: np.concatenate([p[k] for p in pieces], axis=0)
                     for k in pieces[0]}
        self.n = self.data["T0"].shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        d = self.data
        return {
            "T0":        torch.from_numpy(d["T0"][idx]),
            "q0":        torch.from_numpy(d["q0"][idx]),
            "sp_seq":    torch.from_numpy(d["sp_seq"][idx]),
            "t2m_seq":   torch.from_numpy(d["t2m_seq"][idx]),
            "d2m_seq":   torch.from_numpy(d["d2m_seq"][idx]),
            "solar_seq": torch.from_numpy(d["solar_seq"][idx]),
            "tf_seq":    torch.from_numpy(d["tf_seq"][idx]),
            "loc":       torch.tensor(int(d["loc"][idx]), dtype=torch.long),
            "T_tgt":     torch.from_numpy(d["T_tgt"][idx]),
            "q_tgt":     torch.from_numpy(d["q_tgt"][idx]),
        }


def build_splits(val_frac: float, test_frac: float):
    """Return (train_ds, val_ds, test_ds, norm_stats, arrays_by_loc)."""
    dsets = load_columns()
    arrays: List[ColumnArrays] = []
    for i, (name, ds) in enumerate(dsets.items()):
        arrays.append(dataset_to_arrays(ds, name, i))
    # Use the shortest location to define the split size (they are all equal here).
    N = min(a.T.shape[0] for a in arrays)
    train, val, test = chronological_split(N, val_frac, test_frac)
    stats = compute_norm_stats(arrays, train)
    return (
        ColumnPairDataset(arrays, train),
        ColumnPairDataset(arrays, val),
        ColumnPairDataset(arrays, test),
        stats,
        arrays,
    )


def build_sequence_splits(val_frac: float, test_frac: float, K: int):
    """Same as build_splits but returns K-step sequence datasets."""
    dsets = load_columns()
    arrays: List[ColumnArrays] = []
    for i, (name, ds) in enumerate(dsets.items()):
        arrays.append(dataset_to_arrays(ds, name, i))
    N = min(a.T.shape[0] for a in arrays)
    train, val, test = chronological_split(N, val_frac, test_frac)
    stats = compute_norm_stats(arrays, train)
    return (
        ColumnSequenceDataset(arrays, train, K),
        ColumnSequenceDataset(arrays, val, K),
        ColumnSequenceDataset(arrays, test, K),
        stats,
        arrays,
    )
