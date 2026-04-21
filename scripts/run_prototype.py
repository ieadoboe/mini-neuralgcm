"""End-to-end prototype driver.

Trains and evaluates four models on all three ERA5 columns:
    1. Persistence (no training)
    2. Physics-only (no training)
    3. MLP (pure ML baseline)
    4. Hybrid physics+ML  (proposed)

Writes a JSON summary of metrics to outputs/prototype_results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Allow running as `python scripts/run_prototype.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src.data import build_splits
from src.models import HybridModel, PhysicsOnly, Persistence, MLPBaseline, LSTMBaseline
from src.train import train_model
from src.evaluate import evaluate_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-lstm", action="store_true",
                    help="Skip LSTM baseline for faster iteration.")
    args = ap.parse_args()

    torch.manual_seed(42); np.random.seed(42)

    cfg = C.TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=args.device,
    )

    print("Loading data...")
    train_ds, val_ds, test_ds, stats, arrays = build_splits(
        val_frac=cfg.val_frac, test_frac=cfg.test_frac,
    )
    n_loc = len(C.LOCATIONS)
    print(f"  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)} (pooled across {n_loc} locations)")

    # Reference T profile for physics module = training mean
    T_ref = torch.as_tensor(stats.T_mean, dtype=torch.float32)
    stats_t = stats.to_torch(device=cfg.device)

    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    results = {}

    # --------------------------- persistence -------------------------------
    print("\n=== Persistence baseline ===")
    m = Persistence().to(cfg.device)
    results["persistence"] = evaluate_model(m, test_loader, device=cfg.device)
    _report("persistence", results["persistence"])

    # --------------------------- physics-only ------------------------------
    print("\n=== Physics-only baseline (no training) ===")
    m = PhysicsOnly(T_ref=T_ref).to(cfg.device)
    results["physics_only"] = evaluate_model(m, test_loader, device=cfg.device)
    _report("physics_only", results["physics_only"])

    # --------------------------- MLP-only ----------------------------------
    print("\n=== MLP baseline ===")
    m = MLPBaseline(stats_t, n_locations=n_loc,
                    hidden=cfg.hidden_dim, layers=cfg.mlp_layers)
    train_model(m, train_ds, val_ds, stats_t, cfg, label="mlp", use_composite=False)
    results["mlp"] = evaluate_model(m, test_loader, device=cfg.device)
    _report("mlp", results["mlp"])

    # --------------------------- LSTM (optional) ---------------------------
    if not args.skip_lstm:
        print("\n=== LSTM baseline ===")
        m = LSTMBaseline(stats_t, n_locations=n_loc, hidden=cfg.lstm_hidden)
        train_model(m, train_ds, val_ds, stats_t, cfg, label="lstm", use_composite=False)
        results["lstm"] = evaluate_model(m, test_loader, device=cfg.device)
        _report("lstm", results["lstm"])

    # --------------------------- Hybrid ------------------------------------
    print("\n=== Hybrid physics + ML (proposed) ===")
    m = HybridModel(stats_t, T_ref=T_ref, n_locations=n_loc,
                    hidden=cfg.hidden_dim, layers=cfg.mlp_layers)
    train_model(m, train_ds, val_ds, stats_t, cfg, label="hybrid", use_composite=True)
    results["hybrid"] = evaluate_model(m, test_loader, device=cfg.device)
    _report("hybrid", results["hybrid"])

    # --------------------------- save --------------------------------------
    out_path = C.OUTPUT_DIR / "prototype_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    print("\n=== Summary (test set) ===")
    header = f"{'model':15s}  {'T_rmse (K)':>12s}  {'q_rmse (g/kg)':>14s}  {'|ΔH| (MJ/m^2)':>14s}"
    print(header); print("-" * len(header))
    for name, m in results.items():
        print(f"{name:15s}  {m['T_rmse']:12.3f}  {m['q_rmse']*1e3:14.3f}  {m['energy_mae']/1e6:14.3f}")


def _report(name, m):
    print(f"  {name}: T_rmse={m['T_rmse']:.3f} K, q_rmse={m['q_rmse']*1e3:.3f} g/kg, "
          f"|ΔH|={m['energy_mae']/1e6:.3f} MJ/m^2, neg_q_frac={m['neg_q_frac']:.4f}")


if __name__ == "__main__":
    main()
