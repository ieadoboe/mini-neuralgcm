"""Regenerate all PDF figures from existing outputs/*/*.json.

By default produces TWO sets:
  outputs/<exp>/*.pdf        — standalone figures with figure-level titles
                               (for slides, README previews, etc.)
  outputs/<exp>/paper/*.pdf  — journal-paper variants with NO figure-level
                               titles (title content goes in the caption).

Pass --no-paper to skip the paper/ variants, or --only-paper to skip the
standalone ones. Run after changing anything in `src.common` or `src.plots`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src.plots import (
    plot_rmse_vs_lead,
    plot_training_curves,
    plot_per_location,
    plot_ablation,
)


def regenerate_rollout(with_title: bool, subdir: str = ""):
    out_dir = C.OUTPUT_DIR / "rollout"
    metrics_path = out_dir / "metrics.json"
    hist_path = out_dir / "histories.json"
    if not metrics_path.exists():
        print(f"skip rollout — {metrics_path} missing")
        return
    target = out_dir / subdir if subdir else out_dir
    target.mkdir(parents=True, exist_ok=True)
    with open(metrics_path) as f:
        results = json.load(f)
    with open(hist_path) as f:
        histories = json.load(f)
    plot_rmse_vs_lead(results, target / "rmse_vs_lead.pdf",
                      with_title=with_title)
    plot_training_curves(histories, target / "training_curves.pdf",
                         with_title=with_title)
    plot_per_location(results, target / "per_location_rmse.pdf",
                      with_title=with_title)
    print(f"rollout plots (with_title={with_title}) -> {target}")


def regenerate_ablation(with_title: bool, subdir: str = ""):
    out_dir = C.OUTPUT_DIR / "ablation"
    metrics_path = out_dir / "metrics.json"
    if not metrics_path.exists():
        print(f"skip ablation — {metrics_path} missing")
        return
    target = out_dir / subdir if subdir else out_dir
    target.mkdir(parents=True, exist_ok=True)
    with open(metrics_path) as f:
        raw = json.load(f)
    ablation = {float(k): v for k, v in raw.items()}
    any_model = next(iter(next(iter(ablation.values())).values()))
    final_lead = any_model["lead_hours"][-1]
    plot_ablation(ablation, 24, target / "ablation_rmse_at_24h.pdf",
                  with_title=with_title)
    plot_ablation(ablation, final_lead,
                  target / f"ablation_rmse_at_{final_lead}h.pdf",
                  with_title=with_title)
    print(f"ablation plots (with_title={with_title}) -> {target}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-paper", action="store_true",
                    help="Skip paper/ variants (no-title figures).")
    ap.add_argument("--only-paper", action="store_true",
                    help="Only produce paper/ variants.")
    args = ap.parse_args()

    if not args.only_paper:
        regenerate_rollout(with_title=True)
        regenerate_ablation(with_title=True)
    if not args.no_paper:
        regenerate_rollout(with_title=False, subdir="paper")
        regenerate_ablation(with_title=False, subdir="paper")


if __name__ == "__main__":
    main()
