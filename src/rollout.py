"""Autoregressive rollout helpers shared across all models.

Given a `batch` produced by `ColumnSequenceDataset`, `rollout_model` steps the
model forward K times, at each step packaging the state + forcings-at-that-step
into a one-step batch compatible with the existing `model.forward` interface.
This lets us reuse the same HybridModel / MLPBaseline / etc. unchanged.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from . import config as C
from .data import _TorchStats


def _step_batch(T, q, seq_batch, k: int) -> Dict[str, torch.Tensor]:
    """Build a one-step batch from the sequence batch at step k."""
    return {
        "T0":     T,
        "q0":     q,
        "sp0":    seq_batch["sp_seq"][:, k],
        "t2m0":   seq_batch["t2m_seq"][:, k],
        "d2m0":   seq_batch["d2m_seq"][:, k],
        "solar0": seq_batch["solar_seq"][:, k],
        "tf0":    seq_batch["tf_seq"][:, k],
        "loc":    seq_batch["loc"],
    }


def rollout_model(model, seq_batch: Dict[str, torch.Tensor], K: int
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run `model` autoregressively for K steps starting from (T0, q0).

    Returns:
        T_seq: (B, K, L)  predicted temperatures at steps 1..K
        q_seq: (B, K, L)  predicted humidities  at steps 1..K
    """
    T = seq_batch["T0"]
    q = seq_batch["q0"]
    T_preds, q_preds = [], []
    for k in range(K):
        one = _step_batch(T, q, seq_batch, k)
        out = model(one)
        T = out["T_pred"]
        q = out["q_pred"]
        T_preds.append(T)
        q_preds.append(q)
    return torch.stack(T_preds, dim=1), torch.stack(q_preds, dim=1)


def rollout_loss(T_pred: torch.Tensor, q_pred: torch.Tensor,
                 T_tgt: torch.Tensor, q_tgt: torch.Tensor,
                 stats: _TorchStats) -> torch.Tensor:
    """MSE in normalized space, averaged over all K steps."""
    Tn_pred = (T_pred - stats.T_mean) / stats.T_std
    qn_pred = (q_pred - stats.q_mean) / stats.q_std
    Tn_tgt = (T_tgt - stats.T_mean) / stats.T_std
    qn_tgt = (q_tgt - stats.q_mean) / stats.q_std
    return F.mse_loss(Tn_pred, Tn_tgt) + F.mse_loss(qn_pred, qn_tgt)


def rollout_physics_penalty(q_pred: torch.Tensor, T_pred: torch.Tensor) -> torch.Tensor:
    q_neg = torch.relu(-q_pred).pow(2).mean() * 1e12
    T_low = torch.relu(150.0 - T_pred).pow(2).mean()
    T_high = torch.relu(T_pred - 350.0).pow(2).mean()
    return q_neg + T_low + T_high
