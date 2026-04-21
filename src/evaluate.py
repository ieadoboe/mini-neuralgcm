"""Evaluation metrics for mini-NeuralGCM models."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C
from . import physics as P
from .rollout import rollout_model


@torch.no_grad()
def evaluate_model(model, loader: DataLoader, device: str = "cpu") -> Dict[str, float]:
    model.eval()
    T_sq_err, q_sq_err = 0.0, 0.0
    T_abs_err, q_abs_err = 0.0, 0.0
    per_level_sq = np.zeros((C.N_LEVELS,), dtype=np.float64)
    per_level_q_sq = np.zeros((C.N_LEVELS,), dtype=np.float64)
    n_samples = 0
    neg_q_count = 0
    energy_abs_err = 0.0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model(batch)
        T_pred, q_pred = pred["T_pred"], pred["q_pred"]
        T_tgt, q_tgt = batch["T1"], batch["q1"]

        T_err = (T_pred - T_tgt)
        q_err = (q_pred - q_tgt)
        T_sq_err += float((T_err ** 2).sum().item())
        q_sq_err += float((q_err ** 2).sum().item())
        T_abs_err += float(T_err.abs().sum().item())
        q_abs_err += float(q_err.abs().sum().item())
        per_level_sq += (T_err ** 2).sum(dim=0).cpu().numpy()
        per_level_q_sq += (q_err ** 2).sum(dim=0).cpu().numpy()
        neg_q_count += int((q_pred < 0).sum().item())

        H_pred = P.column_energy(T_pred, q_pred)
        H_tgt  = P.column_energy(T_tgt, q_tgt)
        energy_abs_err += float((H_pred - H_tgt).abs().sum().item())

        n_samples += T_pred.shape[0]

    n_elt_T = n_samples * C.N_LEVELS
    n_elt_q = n_samples * C.N_LEVELS
    return {
        "T_rmse": float(np.sqrt(T_sq_err / n_elt_T)),
        "q_rmse": float(np.sqrt(q_sq_err / n_elt_q)),
        "T_mae":  float(T_abs_err / n_elt_T),
        "q_mae":  float(q_abs_err / n_elt_q),
        "T_rmse_per_level": np.sqrt(per_level_sq / n_samples).tolist(),
        "q_rmse_per_level": np.sqrt(per_level_q_sq / n_samples).tolist(),
        "neg_q_frac": neg_q_count / max(1, n_samples * C.N_LEVELS),
        "energy_mae": energy_abs_err / max(1, n_samples),
        "n_samples": n_samples,
    }


@torch.no_grad()
def evaluate_lead_times(model, seq_loader: DataLoader, K: int,
                        device: str = "cpu") -> Dict:
    """Roll out K steps and return RMSE/MAE as arrays indexed by lead time.

    Output arrays are length K (step k -> lead time (k+1) * 6h).
    """
    model.eval()
    T_sq = np.zeros(K, dtype=np.float64)
    q_sq = np.zeros(K, dtype=np.float64)
    T_abs = np.zeros(K, dtype=np.float64)
    q_abs = np.zeros(K, dtype=np.float64)
    energy_abs = np.zeros(K, dtype=np.float64)
    neg_q = np.zeros(K, dtype=np.int64)
    n_elt_T = 0
    n_elt_q = 0
    n_samples = 0

    # Per-location accumulators. Assumes location indices 0..N-1 from dataset.
    n_loc = len(C.LOCATIONS)
    T_sq_by_loc = np.zeros((n_loc, K), dtype=np.float64)
    q_sq_by_loc = np.zeros((n_loc, K), dtype=np.float64)
    n_elt_by_loc = np.zeros(n_loc, dtype=np.int64)

    for batch in seq_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        T_pred, q_pred = rollout_model(model, batch, K)  # (B, K, L)
        T_tgt = batch["T_tgt"]
        q_tgt = batch["q_tgt"]
        T_err = T_pred - T_tgt
        q_err = q_pred - q_tgt

        # Accumulate per lead time
        T_sq += (T_err ** 2).sum(dim=(0, 2)).cpu().numpy()
        q_sq += (q_err ** 2).sum(dim=(0, 2)).cpu().numpy()
        T_abs += T_err.abs().sum(dim=(0, 2)).cpu().numpy()
        q_abs += q_err.abs().sum(dim=(0, 2)).cpu().numpy()
        neg_q += (q_pred < 0).sum(dim=(0, 2)).cpu().numpy()

        # Energy error per step
        for k in range(K):
            H_pred = P.column_energy(T_pred[:, k], q_pred[:, k])
            H_tgt = P.column_energy(T_tgt[:, k], q_tgt[:, k])
            energy_abs[k] += float((H_pred - H_tgt).abs().sum().item())

        # Per-location
        loc = batch["loc"].cpu().numpy()
        T_err_np = (T_err ** 2).sum(dim=2).cpu().numpy()   # (B, K)
        q_err_np = (q_err ** 2).sum(dim=2).cpu().numpy()
        for li in range(n_loc):
            mask = (loc == li)
            if mask.any():
                T_sq_by_loc[li] += T_err_np[mask].sum(axis=0)
                q_sq_by_loc[li] += q_err_np[mask].sum(axis=0)
                n_elt_by_loc[li] += int(mask.sum()) * C.N_LEVELS

        B = T_pred.shape[0]
        n_samples += B
        n_elt_T += B * C.N_LEVELS
        n_elt_q += B * C.N_LEVELS

    lead_hours = (np.arange(K) + 1) * int(C.DT_SECONDS // 3600)
    T_rmse_per_loc = np.sqrt(T_sq_by_loc / np.maximum(1, n_elt_by_loc)[:, None])
    q_rmse_per_loc = np.sqrt(q_sq_by_loc / np.maximum(1, n_elt_by_loc)[:, None])
    return {
        "lead_hours": lead_hours.tolist(),
        "T_rmse": np.sqrt(T_sq / max(1, n_elt_T)).tolist(),
        "q_rmse": np.sqrt(q_sq / max(1, n_elt_q)).tolist(),
        "T_mae":  (T_abs / max(1, n_elt_T)).tolist(),
        "q_mae":  (q_abs / max(1, n_elt_q)).tolist(),
        "energy_mae": (energy_abs / max(1, n_samples)).tolist(),
        "neg_q_frac": (neg_q / max(1, n_samples * C.N_LEVELS)).tolist(),
        "T_rmse_per_location": {
            name: T_rmse_per_loc[i].tolist()
            for i, name in enumerate(C.LOCATIONS.keys())
        },
        "q_rmse_per_location": {
            name: q_rmse_per_loc[i].tolist()
            for i, name in enumerate(C.LOCATIONS.keys())
        },
        "n_samples": n_samples,
    }
