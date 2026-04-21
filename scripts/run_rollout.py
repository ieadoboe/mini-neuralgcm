"""Rollout experiment.

- Trains MLP, LSTM, and Hybrid with K-step autoregressive rollout and a K
  curriculum (K = 1..K_max).
- Evaluates all four baselines + hybrid at every lead time up to K_max.
- Writes metrics JSON + PNG plots to outputs/rollout/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src.data import build_sequence_splits
from src.models import HybridModel, PhysicsOnly, Persistence, MLPBaseline, LSTMBaseline
from src.train import train_model_rollout
from src.evaluate import evaluate_lead_times
from src.plots import plot_rmse_vs_lead, plot_training_curves, plot_per_location


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--K-max", type=int, default=8, help="Max rollout steps (8 = 48h)")
    ap.add_argument("--K-eval", type=int, default=8, help="Eval horizon in steps")
    ap.add_argument("--K-warmup-epochs", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-lstm", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(42); np.random.seed(42)

    K = max(args.K_max, args.K_eval)
    cfg = C.TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        device=args.device,
    )

    print(f"Loading sequence data (K={K})...")
    train_ds, val_ds, test_ds, stats, arrays = build_sequence_splits(
        val_frac=cfg.val_frac, test_frac=cfg.test_frac, K=K,
    )
    n_loc = len(C.LOCATIONS)
    print(f"  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}"
          f"  (pooled across {n_loc} locations)")

    T_ref = torch.as_tensor(stats.T_mean, dtype=torch.float32)
    stats_t = stats.to_torch(device=cfg.device)

    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    histories = {}
    results = {}

    # ---------------- no-train baselines ----------------
    print("\n=== Persistence ===")
    m = Persistence().to(cfg.device)
    results["persistence"] = evaluate_lead_times(m, test_loader, args.K_eval,
                                                 device=cfg.device)
    _report("persistence", results["persistence"])

    print("\n=== Physics-only ===")
    m = PhysicsOnly(T_ref=T_ref).to(cfg.device)
    results["physics_only"] = evaluate_lead_times(m, test_loader, args.K_eval,
                                                  device=cfg.device)
    _report("physics_only", results["physics_only"])

    # ---------------- trained models ----------------
    print("\n=== MLP (rollout) ===")
    m = MLPBaseline(stats_t, n_locations=n_loc,
                    hidden=cfg.hidden_dim, layers=cfg.mlp_layers)
    histories["mlp"] = train_model_rollout(
        m, train_ds, val_ds, stats_t, cfg,
        label="mlp", K_max=args.K_max,
        K_warmup_epochs=args.K_warmup_epochs,
        lambda_physics=0.0,
    )
    results["mlp"] = evaluate_lead_times(m, test_loader, args.K_eval,
                                         device=cfg.device)
    _report("mlp", results["mlp"])

    if not args.skip_lstm:
        print("\n=== LSTM (rollout) ===")
        m = LSTMBaseline(stats_t, n_locations=n_loc, hidden=cfg.lstm_hidden)
        histories["lstm"] = train_model_rollout(
            m, train_ds, val_ds, stats_t, cfg,
            label="lstm", K_max=args.K_max,
            K_warmup_epochs=args.K_warmup_epochs,
            lambda_physics=0.0,
        )
        results["lstm"] = evaluate_lead_times(m, test_loader, args.K_eval,
                                              device=cfg.device)
        _report("lstm", results["lstm"])

    print("\n=== Hybrid (rollout) ===")
    m = HybridModel(stats_t, T_ref=T_ref, n_locations=n_loc,
                    hidden=cfg.hidden_dim, layers=cfg.mlp_layers)
    histories["hybrid"] = train_model_rollout(
        m, train_ds, val_ds, stats_t, cfg,
        label="hybrid", K_max=args.K_max,
        K_warmup_epochs=args.K_warmup_epochs,
        lambda_physics=cfg.lambda_physics,
    )
    results["hybrid"] = evaluate_lead_times(m, test_loader, args.K_eval,
                                            device=cfg.device)
    _report("hybrid", results["hybrid"])

    # ---------------- save ----------------
    out_dir = C.OUTPUT_DIR / "rollout"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(out_dir / "histories.json", "w") as f:
        json.dump(histories, f, indent=2)

    plot_rmse_vs_lead(results, out_dir / "rmse_vs_lead.pdf")
    plot_training_curves(histories, out_dir / "training_curves.pdf")
    plot_per_location(results, out_dir / "per_location_rmse.pdf")
    print(f"\nSaved metrics + plots to {out_dir}")

    _summary(results, args.K_eval)


def _report(name, r):
    final = -1
    print(f"  {name}: "
          f"T_rmse@{r['lead_hours'][0]}h={r['T_rmse'][0]:.3f} K -> "
          f"@{r['lead_hours'][final]}h={r['T_rmse'][final]:.3f} K | "
          f"q_rmse@{r['lead_hours'][0]}h={r['q_rmse'][0]*1e3:.3f} g/kg -> "
          f"@{r['lead_hours'][final]}h={r['q_rmse'][final]*1e3:.3f} g/kg")


def _summary(results, K):
    print("\n=== Summary — T RMSE (K) by lead time ===")
    any_r = next(iter(results.values()))
    lead = any_r["lead_hours"]
    hdr = "model".ljust(14) + "  " + "  ".join(f"{h:>5d}h" for h in lead)
    print(hdr); print("-" * len(hdr))
    for name, r in results.items():
        row = name.ljust(14) + "  " + "  ".join(f"{v:6.3f}" for v in r["T_rmse"])
        print(row)
    print("\n=== Summary — q RMSE (g/kg) by lead time ===")
    hdr = "model".ljust(14) + "  " + "  ".join(f"{h:>5d}h" for h in lead)
    print(hdr); print("-" * len(hdr))
    for name, r in results.items():
        row = name.ljust(14) + "  " + "  ".join(f"{v*1e3:6.3f}" for v in r["q_rmse"])
        print(row)


if __name__ == "__main__":
    main()
