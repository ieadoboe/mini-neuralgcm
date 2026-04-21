"""Data-ablation experiment.

Trains MLP, LSTM, and Hybrid with rollout at several training-data fractions
(100%, 25%, 10%, 5%), evaluates each on the *full* test set, and plots RMSE
vs training fraction. Tests the hypothesis that hybrid's physics prior beats
pure ML when data is scarce.

Persistence and physics-only are data-independent and evaluated once.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src.data import build_sequence_splits
from src.models import (
    HybridModel, PhysicsOnly, Persistence, MLPBaseline, LSTMBaseline,
)
from src.train import train_model_rollout
from src.evaluate import evaluate_lead_times
from src.plots import plot_ablation


def subsample(dataset, frac: float, seed: int):
    """Random subsample of `dataset` to `frac` of its size."""
    n = len(dataset)
    k = max(1, int(round(n * frac)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=k, replace=False)
    return Subset(dataset, idx.tolist())


def build_model(kind: str, stats_t, T_ref, n_loc, cfg):
    if kind == "mlp":
        return MLPBaseline(stats_t, n_locations=n_loc,
                           hidden=cfg.hidden_dim, layers=cfg.mlp_layers)
    if kind == "lstm":
        return LSTMBaseline(stats_t, n_locations=n_loc, hidden=cfg.lstm_hidden)
    if kind == "hybrid":
        return HybridModel(stats_t, T_ref=T_ref, n_locations=n_loc,
                           hidden=cfg.hidden_dim, layers=cfg.mlp_layers)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--K-max", type=int, default=8)
    ap.add_argument("--K-eval", type=int, default=8)
    ap.add_argument("--K-warmup-epochs", type=int, default=4)
    ap.add_argument("--lead-hours-plot", type=int, default=24)
    ap.add_argument("--fracs", type=float, nargs="+",
                    default=[1.0, 0.25, 0.1, 0.05])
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
    train_ds, val_ds, test_ds, stats, _ = build_sequence_splits(
        val_frac=cfg.val_frac, test_frac=cfg.test_frac, K=K,
    )
    n_loc = len(C.LOCATIONS)
    T_ref = torch.as_tensor(stats.T_mean, dtype=torch.float32)
    stats_t = stats.to_torch(device=cfg.device)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    # -------- data-independent baselines (one eval each) --------
    baseline_results = {}
    print("\n=== Persistence (data-independent) ===")
    m = Persistence().to(cfg.device)
    baseline_results["persistence"] = evaluate_lead_times(
        m, test_loader, args.K_eval, device=cfg.device)
    print("\n=== Physics-only (data-independent) ===")
    m = PhysicsOnly(T_ref=T_ref).to(cfg.device)
    baseline_results["physics_only"] = evaluate_lead_times(
        m, test_loader, args.K_eval, device=cfg.device)

    # -------- ablation: trained models at each fraction --------
    learned_kinds = ["mlp", "hybrid"] if args.skip_lstm else ["mlp", "lstm", "hybrid"]
    ablation: dict = {}  # frac -> model -> eval_result

    for frac in args.fracs:
        print(f"\n========== TRAIN FRACTION = {frac:.0%} ==========")
        sub_train = subsample(train_ds, frac, seed=42)
        print(f"  train subset size: {len(sub_train)}")
        ablation[frac] = {}
        # Include data-independent baselines at every frac for plotting
        ablation[frac]["persistence"] = baseline_results["persistence"]
        ablation[frac]["physics_only"] = baseline_results["physics_only"]

        for kind in learned_kinds:
            print(f"\n--- [{kind} @ {frac:.0%}] ---")
            torch.manual_seed(42)  # same init across fractions
            model = build_model(kind, stats_t, T_ref, n_loc, cfg)
            train_model_rollout(
                model, sub_train, val_ds, stats_t, cfg,
                label=f"{kind}-{frac:.2f}", K_max=args.K_max,
                K_warmup_epochs=args.K_warmup_epochs,
                lambda_physics=(cfg.lambda_physics if kind == "hybrid" else 0.0),
            )
            ablation[frac][kind] = evaluate_lead_times(
                model, test_loader, args.K_eval, device=cfg.device,
            )
            r = ablation[frac][kind]
            print(f"  -> T_rmse@24h={_pick(r, 24, 'T_rmse'):.3f} K, "
                  f"q_rmse@24h={_pick(r, 24, 'q_rmse')*1e3:.3f} g/kg, "
                  f"T_rmse@48h={r['T_rmse'][-1]:.3f} K")

    # -------- save + plot --------
    out_dir = C.OUTPUT_DIR / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Convert float keys to strings for JSON
    serializable = {f"{k:.4f}": v for k, v in ablation.items()}
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(serializable, f, indent=2)

    plot_ablation(ablation, args.lead_hours_plot,
                  out_dir / f"ablation_rmse_at_{args.lead_hours_plot}h.pdf")
    plot_ablation(ablation, args.K_eval * int(C.DT_SECONDS // 3600),
                  out_dir / f"ablation_rmse_at_{args.K_eval*6}h.pdf")
    print(f"\nSaved metrics + plots to {out_dir}")

    _summary_table(ablation, args.lead_hours_plot)


def _pick(result: dict, lead_h: int, key: str) -> float:
    try:
        idx = result["lead_hours"].index(lead_h)
    except ValueError:
        idx = -1
    return result[key][idx]


def _summary_table(ablation, lead_h):
    print(f"\n=== T RMSE (K) @ {lead_h}h — rows: model, cols: train fraction ===")
    fracs = sorted(ablation.keys())
    model_names = list(next(iter(ablation.values())).keys())
    hdr = "model".ljust(14) + "  " + "  ".join(f"{f*100:>5.0f}%" for f in fracs)
    print(hdr); print("-" * len(hdr))
    for name in model_names:
        row = [_pick(ablation[f][name], lead_h, "T_rmse") for f in fracs]
        print(name.ljust(14) + "  " +
              "  ".join(f"{v:6.3f}" for v in row))

    print(f"\n=== q RMSE (g/kg) @ {lead_h}h ===")
    print(hdr); print("-" * len(hdr))
    for name in model_names:
        row = [_pick(ablation[f][name], lead_h, "q_rmse") * 1e3 for f in fracs]
        print(name.ljust(14) + "  " +
              "  ".join(f"{v:6.3f}" for v in row))


if __name__ == "__main__":
    main()
