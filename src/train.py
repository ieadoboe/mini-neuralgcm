"""Training loop for mini-NeuralGCM models."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config as C
from .losses import composite_loss
from .evaluate import evaluate_model
from .rollout import rollout_model, rollout_loss, rollout_physics_penalty


def train_model(
    model,
    train_ds,
    val_ds,
    stats,
    cfg: C.TrainConfig,
    label: str,
    use_composite: bool = True,
    log_fn: Optional[callable] = None,
) -> Dict:
    """Train `model` on `train_ds` and return a history dict.

    If `use_composite` is False, fall back to plain MSE (for the physics-only
    baseline we don't train, and for MLP/LSTM baselines plain MSE is fine).
    """
    device = cfg.device
    model = model.to(device)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg.epochs)
    history = {"train_loss": [], "val_T_rmse": [], "val_q_rmse": []}

    for epoch in range(cfg.epochs):
        model.train()
        pbar = tqdm(loader, desc=f"[{label}] ep {epoch+1}/{cfg.epochs}", leave=False)
        ep_loss = 0.0
        n = 0
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            pred = model(batch)
            if use_composite:
                loss, parts = composite_loss(pred, batch, stats,
                                             cfg.lambda_energy, cfg.lambda_physics)
            else:
                from .losses import mse_normalized
                loss = mse_normalized(pred, batch, stats); parts = {}
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            bs = batch["T0"].shape[0]
            ep_loss += float(loss.item()) * bs
            n += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        sched.step()
        avg_loss = ep_loss / max(1, n)
        metrics = evaluate_model(model, val_loader, device=device)
        history["train_loss"].append(avg_loss)
        history["val_T_rmse"].append(metrics["T_rmse"])
        history["val_q_rmse"].append(metrics["q_rmse"])
        msg = (f"[{label}] ep {epoch+1:02d} | loss {avg_loss:.4f} | "
               f"val T_rmse {metrics['T_rmse']:.3f} K | "
               f"val q_rmse {metrics['q_rmse']*1e3:.3f} g/kg")
        (log_fn or print)(msg)
    return history


def train_model_rollout(
    model,
    train_seq_ds,
    val_seq_ds,
    stats,
    cfg: C.TrainConfig,
    label: str,
    K_max: int,
    K_warmup_epochs: int = 3,
    lambda_physics: float = 1.0,
    log_fn=None,
):
    """Multi-step autoregressive rollout training with a curriculum on K.

    Curriculum: K_eff ramps linearly from 1 at epoch 0 to K_max by
    `K_warmup_epochs`, then stays at K_max.

    Loss: MSE in normalized space averaged over all rolled-out steps,
    plus a physics penalty on negative q and unphysical T.

    Validation uses the *full* K_max rollout RMSE so we track the quantity
    we ultimately care about.
    """
    device = cfg.device
    model = model.to(device)
    loader = DataLoader(train_seq_ds, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers, drop_last=True)
    val_loader = DataLoader(val_seq_ds, batch_size=cfg.batch_size,
                            shuffle=False, num_workers=cfg.num_workers)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                              weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg.epochs)
    history = {"train_loss": [], "val_T_rmse_final": [], "K_eff": []}

    for epoch in range(cfg.epochs):
        model.train()
        # Curriculum on K
        frac = min(1.0, (epoch + 1) / max(1, K_warmup_epochs))
        K_eff = max(1, int(round(1 + frac * (K_max - 1))))
        pbar = tqdm(loader, desc=f"[{label}] ep {epoch+1}/{cfg.epochs} K={K_eff}",
                    leave=False)
        ep_loss = 0.0
        n = 0
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            # Slice target sequences to K_eff steps for the curriculum
            tb = {**batch,
                  "T_tgt": batch["T_tgt"][:, :K_eff],
                  "q_tgt": batch["q_tgt"][:, :K_eff]}
            T_pred, q_pred = rollout_model(model, tb, K_eff)
            mse = rollout_loss(T_pred, q_pred,
                               tb["T_tgt"], tb["q_tgt"], stats)
            phys = rollout_physics_penalty(q_pred, T_pred)
            loss = mse + lambda_physics * phys
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            bs = batch["T0"].shape[0]
            ep_loss += float(loss.item()) * bs
            n += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        sched.step()
        avg_loss = ep_loss / max(1, n)

        # Validation: full K_max rollout, final-step RMSE
        val_T_rmse, val_q_rmse = _rollout_rmse(model, val_loader, K_max, device)
        history["train_loss"].append(avg_loss)
        history["val_T_rmse_final"].append(val_T_rmse)
        history["K_eff"].append(K_eff)
        msg = (f"[{label}] ep {epoch+1:02d} K={K_eff} | loss {avg_loss:.4f} | "
               f"val T_rmse@{K_max*6}h {val_T_rmse:.3f} K | "
               f"val q_rmse@{K_max*6}h {val_q_rmse*1e3:.3f} g/kg")
        (log_fn or print)(msg)
    return history


@torch.no_grad()
def _rollout_rmse(model, val_loader: DataLoader, K: int, device: str):
    """Final-step RMSE over the whole val set after a K-step rollout."""
    model.eval()
    T_sq = 0.0
    q_sq = 0.0
    n_elt = 0
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        T_pred, q_pred = rollout_model(model, batch, K)
        T_final = T_pred[:, -1]
        q_final = q_pred[:, -1]
        T_tgt_f = batch["T_tgt"][:, K - 1]
        q_tgt_f = batch["q_tgt"][:, K - 1]
        T_sq += float(((T_final - T_tgt_f) ** 2).sum().item())
        q_sq += float(((q_final - q_tgt_f) ** 2).sum().item())
        n_elt += T_final.numel()
    import math
    return math.sqrt(T_sq / max(1, n_elt)), math.sqrt(q_sq / max(1, n_elt))
