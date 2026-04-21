"""Matplotlib plots for mini-NeuralGCM results.

Produces PDF figures styled via `src.common.mpl_apply`, with a single shared
horizontal legend placed above each multi-panel figure.

Figures
-------
- rmse_vs_lead.pdf        T and q RMSE vs lead time, one curve per model
- training_curves.pdf     train loss + val final-step RMSE vs epoch
- per_location_rmse.pdf   T RMSE vs lead time broken out by location
- ablation_rmse_at_*h.pdf RMSE @ lead time vs training-data fraction
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import mpl_apply


mpl_apply()


# Model ordering + display labels. Using raw strings so LaTeX-mode Matplotlib
# does not try to interpret underscores as math subscripts.
MODEL_ORDER = ["persistence", "physics_only", "mlp", "lstm", "hybrid"]
MODEL_DISPLAY = {
    "persistence":  "Persistence",
    "physics_only": "Physics-only",
    "mlp":          "MLP",
    "lstm":         "LSTM",
    "hybrid":       "Hybrid",
}
MODEL_COLORS = {
    "persistence":  "#7f7f7f",
    "physics_only": "#2ca02c",
    "mlp":          "#1f77b4",
    "lstm":         "#ff7f0e",
    "hybrid":       "#d62728",
}


def _sorted_models(results: Dict[str, Dict]) -> List[str]:
    known = [m for m in MODEL_ORDER if m in results]
    unknown = [m for m in results if m not in MODEL_ORDER]
    return known + sorted(unknown)


def _title_and_legend(fig, axes, suptitle, ncol=None):
    """Place a shared horizontal legend above the panels; optionally also
    draw a bold figure-level title above the legend.

    Pass ``suptitle=None`` (or the empty string) to disable the title — this
    is the convention for figures intended for a journal paper, where the
    title content belongs in the caption.
    """
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
    if suptitle:
        fig.suptitle(suptitle, y=0.995, fontweight="bold", fontsize=13)
    if handles:
        fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.93 if suptitle else 1.02),
            ncol=ncol or len(labels),
            frameon=False,
        )


def _top_margin(with_title: bool, default_with: float, default_without: float) -> float:
    """Pick a reasonable `subplots_adjust(top=...)` value depending on
    whether a figure-level title is present."""
    return default_with if with_title else default_without


def plot_rmse_vs_lead(results_by_model: Dict[str, Dict], out_path: Path,
                      with_title: bool = True):
    models = _sorted_models(results_by_model)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in models:
        r = results_by_model[name]
        axes[0].plot(r["lead_hours"], r["T_rmse"], marker="o",
                     label=MODEL_DISPLAY.get(name, name),
                     color=MODEL_COLORS.get(name))
        axes[1].plot(r["lead_hours"], np.asarray(r["q_rmse"]) * 1e3,
                     marker="o", label=MODEL_DISPLAY.get(name, name),
                     color=MODEL_COLORS.get(name))
    axes[0].set_xlabel("Lead time (h)")
    axes[0].set_ylabel("T RMSE (K)")
    axes[0].set_title("Temperature")
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Lead time (h)")
    axes[1].set_ylabel("q RMSE (g/kg)")
    axes[1].set_title("Specific humidity")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.subplots_adjust(top=_top_margin(with_title, 0.78, 0.88))
    _title_and_legend(
        fig, axes,
        suptitle=("Forecast skill vs lead time (pooled across cities)"
                  if with_title else None),
        ncol=len(models),
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_curves(histories: Dict[str, Dict], out_path: Path,
                         with_title: bool = True):
    models = _sorted_models(histories)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in models:
        h = histories[name]
        axes[0].plot(h["train_loss"],
                     label=MODEL_DISPLAY.get(name, name),
                     color=MODEL_COLORS.get(name))
        ykey = "val_T_rmse_final" if "val_T_rmse_final" in h else "val_T_rmse"
        if ykey in h:
            axes[1].plot(h[ykey],
                         label=MODEL_DISPLAY.get(name, name),
                         color=MODEL_COLORS.get(name))
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train loss")
    axes[0].set_title("Training loss")
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val T RMSE (K)")
    axes[1].set_title("Validation T RMSE (final-step rollout)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.subplots_adjust(top=_top_margin(with_title, 0.78, 0.88))
    _title_and_legend(
        fig, axes,
        suptitle=("Training diagnostics" if with_title else None),
        ncol=len(models),
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_per_location(results_by_model: Dict[str, Dict], out_path: Path,
                      with_title: bool = True):
    locs: List[str] = list(
        next(iter(results_by_model.values()))["T_rmse_per_location"].keys()
    )
    n_loc = len(locs)
    fig, axes = plt.subplots(1, n_loc, figsize=(4.2 * n_loc, 4), sharey=True)
    if n_loc == 1:
        axes = [axes]
    models = _sorted_models(results_by_model)
    for ax, loc in zip(axes, locs):
        for name in models:
            r = results_by_model[name]
            ax.plot(r["lead_hours"], r["T_rmse_per_location"][loc],
                    marker="o", label=MODEL_DISPLAY.get(name, name),
                    color=MODEL_COLORS.get(name))
        ax.set_title(loc.replace("_", " "))
        ax.set_xlabel("Lead time (h)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("T RMSE (K)")
    fig.tight_layout()
    fig.subplots_adjust(top=_top_margin(with_title, 0.76, 0.86))
    _title_and_legend(
        fig, axes,
        suptitle=("Temperature RMSE vs lead time, by location"
                  if with_title else None),
        ncol=len(models),
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_ablation(
    ablation_results: Dict[float, Dict[str, Dict]],
    lead_hours: int,
    out_path: Path,
    with_title: bool = True,
):
    """RMSE at a given lead time vs training-data fraction."""
    fracs = sorted(ablation_results.keys())
    any_result = next(iter(ablation_results.values()))
    any_model = next(iter(any_result.values()))
    try:
        idx = any_model["lead_hours"].index(lead_hours)
    except ValueError:
        idx = -1
        lead_hours = any_model["lead_hours"][-1]

    models_present = {m for r in ablation_results.values() for m in r}
    model_names = [m for m in MODEL_ORDER if m in models_present]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in model_names:
        T = [ablation_results[f][name]["T_rmse"][idx] for f in fracs]
        q = [ablation_results[f][name]["q_rmse"][idx] * 1e3 for f in fracs]
        axes[0].plot(fracs, T, marker="o",
                     label=MODEL_DISPLAY.get(name, name),
                     color=MODEL_COLORS.get(name))
        axes[1].plot(fracs, q, marker="o",
                     label=MODEL_DISPLAY.get(name, name),
                     color=MODEL_COLORS.get(name))
    for ax, ylabel, title in [
        (axes[0], f"T RMSE @ {lead_hours}h (K)", "Temperature"),
        (axes[1], f"q RMSE @ {lead_hours}h (g/kg)", "Specific humidity"),
    ]:
        ax.set_xscale("log")
        ax.set_xlabel("Training-data fraction")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.subplots_adjust(top=_top_margin(with_title, 0.78, 0.88))
    _title_and_legend(
        fig, axes,
        suptitle=(
            f"Data ablation: forecast RMSE at {lead_hours}h "
            f"vs training-data fraction"
        ) if with_title else None,
        ncol=len(model_names),
    )
    fig.savefig(out_path)
    plt.close(fig)
