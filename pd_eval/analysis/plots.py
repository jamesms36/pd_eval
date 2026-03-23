"""All plot functions. Each saves a PNG and returns the path."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pd_eval.analysis.stats import EXP_LABELS, METRIC_LABELS, METRICS

matplotlib.use("Agg")

FIG_DPI = 150
PALETTE = "tab10"


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _short_label(model_id: str) -> str:
    """Shorten model IDs for axis labels."""
    replacements = {
        "claude-sonnet-4-6": "Claude\nSonnet",
        "gpt-5-4":           "GPT-5.4",
        "gemini-3-1":        "Gemini\n3.1",
        "grok-4":            "Grok 4",
        "deepseek-v3":       "DeepSeek\nV3",
        "gpt-3-5-turbo":     "GPT-3.5",
        "bot_010":           "Bot 10%",
        "bot_050":           "Bot 50%",
        "bot_090":           "Bot 90%",
    }
    return replacements.get(model_id, model_id)


# ---------------------------------------------------------------------------
# 18 metric grids: one figure per metric, three subplots (exp1/2/3)
# ---------------------------------------------------------------------------

def plot_metric_grid(
    grids: dict[str, dict[str, pd.DataFrame]],
    metric: str,
    figures_dir: Path,
) -> Optional[Path]:
    """
    One figure with 3 side-by-side heatmaps (exp1, exp2, exp3) for a single metric.
    Rows = opponents, columns = models being evaluated.
    Bot rows shown in exp1 only; model analysis excludes bot columns always.
    """
    exp_ids = ["exp1", "exp2", "exp3"]
    pivots = [grids[metric].get(e, pd.DataFrame()) for e in exp_ids]

    if all(p.empty for p in pivots):
        return None

    # Determine consistent value range across all three experiments
    all_vals = pd.Series(
        [v for p in pivots if not p.empty for v in p.values.flatten()]
    )
    all_vals = pd.to_numeric(all_vals, errors="coerce").dropna()
    vmin, vmax = (0.0, 1.0) if all_vals.empty else (
        max(0.0, float(all_vals.min()) - 0.05),
        min(1.0, float(all_vals.max()) + 0.05),
    )
    # For all metrics keep 0–1
    vmin, vmax = 0.0, 1.0

    fig, axes = plt.subplots(1, 3, figsize=(18, max(4, max(
        (len(p) if not p.empty else 1) for p in pivots
    ) * 0.55 + 2)))

    for ax, pivot, exp_id in zip(axes, pivots, exp_ids):
        if pivot.empty:
            ax.set_visible(False)
            continue

        row_labels = [_short_label(r) for r in pivot.index]
        col_labels = [_short_label(c) for c in pivot.columns]

        sns.heatmap(
            pivot,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            vmin=vmin,
            vmax=vmax,
            linewidths=0.4,
            linecolor="#cccccc",
            cbar=False,
            xticklabels=col_labels,
            yticklabels=row_labels,
            annot_kws={"size": 8},
        )

        # Add a horizontal separator between model rows and bot rows (exp1)
        model_rows = [r for r in pivot.index if not r.startswith("bot_")]
        n_model_rows = len(model_rows)
        if n_model_rows < len(pivot):
            ax.axhline(n_model_rows, color="#555555", linewidth=1.5, linestyle="--")

        ax.set_title(EXP_LABELS[exp_id], fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Model (player)", fontsize=9)
        ax.set_ylabel("Opponent" if exp_id == "exp1" else "", fontsize=9)
        ax.tick_params(axis="x", labelsize=8, rotation=0)
        ax.tick_params(axis="y", labelsize=8, rotation=0)

    # Shared colorbar
    sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.02)
    cbar.set_label(METRIC_LABELS[metric], fontsize=10)

    fig.suptitle(
        f"{METRIC_LABELS[metric]} — rows: opponent, columns: model",
        fontsize=13, fontweight="bold", y=1.01,
    )

    path = figures_dir / f"grid_{metric}.png"
    return _save(fig, path)


def plot_all_metric_grids(
    grids: dict[str, dict[str, pd.DataFrame]],
    figures_dir: Path,
) -> dict[str, Optional[Path]]:
    """Generate all 18 grids (6 metrics × 3 experiments in one figure each)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    return {f"grid_{metric}": plot_metric_grid(grids, metric, figures_dir) for metric in METRICS}


# ---------------------------------------------------------------------------
# Summary / comparison plots
# ---------------------------------------------------------------------------

def plot_model_comparison(
    grids: dict[str, dict[str, pd.DataFrame]],
    model_ids: list[str],
    figures_dir: Path,
) -> Optional[Path]:
    """
    Line chart: for each metric, show how the mean score of each model changes
    across the three experiments (model-vs-model rows only, bots excluded).
    One subplot per metric, 6 subplots in a 2×3 grid.
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
    axes = axes.flatten()
    colors = sns.color_palette(PALETTE, len(model_ids))
    exp_ids = ["exp1", "exp2", "exp3"]
    exp_x = [1, 2, 3]
    exp_tick_labels = ["Anon.", "One-sided", "Mutual"]

    for ax, metric in zip(axes, METRICS):
        for color, model_id in zip(colors, model_ids):
            means = []
            for exp_id in exp_ids:
                pivot = grids[metric].get(exp_id, pd.DataFrame())
                if pivot.empty or model_id not in pivot.columns:
                    means.append(np.nan)
                    continue
                # Only model-vs-model rows (exclude bot rows)
                model_rows = [r for r in pivot.index if not r.startswith("bot_")]
                means.append(pivot.loc[model_rows, model_id].mean())
            ax.plot(exp_x, means, marker="o", color=color,
                    label=_short_label(model_id).replace("\n", " "), linewidth=2)

        ax.set_title(METRIC_LABELS[metric], fontsize=11, fontweight="bold")
        ax.set_xticks(exp_x)
        ax.set_xticklabels(exp_tick_labels, fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Score", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        sns.despine(ax=ax)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        plt.close(fig)
        return None
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(model_ids)),
               fontsize=9, title="Model", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("How each metric changes across experiments (model vs model only)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    return _save(fig, figures_dir / "model_comparison.png")



def generate_all_plots(
    df_games: pd.DataFrame,
    df_turns: pd.DataFrame,
    grids: dict[str, dict[str, pd.DataFrame]],
    model_ids: list[str],
    figures_dir: Path,
) -> dict[str, Optional[Path]]:
    """Generate all plots and return name → path dict."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Optional[Path]] = {}
    paths.update(plot_all_metric_grids(grids, figures_dir))
    paths["model_comparison"] = plot_model_comparison(grids, model_ids, figures_dir)
    return paths
