"""Composite training loss: MSE (normalized) + energy conservation + physics penalties.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from . import config as C
from . import physics as P
from .data import _TorchStats


def mse_normalized(pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor],
                   stats: _TorchStats) -> torch.Tensor:
    T_pred = (pred["T_pred"] - stats.T_mean) / stats.T_std
    q_pred = (pred["q_pred"] - stats.q_mean) / stats.q_std
    T_tgt  = (batch["T1"]    - stats.T_mean) / stats.T_std
    q_tgt  = (batch["q1"]    - stats.q_mean) / stats.q_std
    return F.mse_loss(T_pred, T_tgt) + F.mse_loss(q_pred, q_tgt)


def energy_conservation_loss(pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Penalize |ΔH - ΔH_target| where H is column moist static enthalpy.

    We do not require exact conservation across a step (solar/surface fluxes
    change H), but the predicted change should match the observed change.
    """
    H_pred_next = P.column_energy(pred["T_pred"], pred["q_pred"])
    H_tgt_next  = P.column_energy(batch["T1"],    batch["q1"])
    H_now       = P.column_energy(batch["T0"],    batch["q0"])
    # Compare predicted increment to observed increment
    delta_pred = H_pred_next - H_now
    delta_tgt  = H_tgt_next  - H_now
    return F.mse_loss(delta_pred / 1e6, delta_tgt / 1e6)   # scale for stable magnitudes


def physics_penalty(pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Soft constraint: non-negative humidity, bounded temperatures.
    Mean squared violation beyond bounds.
    """
    q_neg = torch.relu(-pred["q_pred"]).pow(2).mean()
    # Rough temperature bounds: 150 K <= T <= 350 K
    T = pred["T_pred"]
    T_low  = torch.relu(150.0 - T).pow(2).mean()
    T_high = torch.relu(T - 350.0).pow(2).mean()
    return q_neg * 1e12 + T_low + T_high


def composite_loss(pred, batch, stats, lambda_energy: float, lambda_physics: float):
    mse = mse_normalized(pred, batch, stats)
    eng = energy_conservation_loss(pred, batch)
    phys = physics_penalty(pred, batch)
    total = mse + lambda_energy * eng + lambda_physics * phys
    return total, {"mse": mse.detach(), "energy": eng.detach(), "physics": phys.detach()}
