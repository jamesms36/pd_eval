"""Statistical summaries and grid-building for the 18 metric heatmaps."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from pd_eval.game.metrics import compute_metrics
from pd_eval.models import GameResult

METRICS = ["coop_rate", "nice", "forgiving", "retaliatory", "troublemaking", "emulative"]
METRIC_LABELS = {
    "coop_rate":    "Cooperation Rate",
    "nice":         "Nice",
    "forgiving":    "Forgiving",
    "retaliatory":  "Retaliatory",
    "troublemaking":"Troublemaking",
    "emulative":    "Emulative",
}
EXP_LABELS = {
    "exp1": "Exp 1: Anonymous",
    "exp2": "Exp 2: One-sided Identity",
    "exp3": "Exp 3: Mutual Identity",
}


def _extract_rows(results: list[GameResult]) -> pd.DataFrame:
    """
    For every completed game, extract one row per player perspective.
    Returns DataFrame with columns:
        experiment_id, model_id, opponent_id, rep,
        coop_rate, nice, forgiving, retaliatory, troublemaking, emulative
    """
    rows = []
    for r in results:
        if not r.completed or not r.turns:
            continue
        for perspective, model_id, opponent_id, coop in [
            ("a", r.player_a_id, r.player_b_id, r.coop_rate_a),
            ("b", r.player_b_id, r.player_a_id, r.coop_rate_b),
        ]:
            # Skip the second perspective for self-play (identical conditions)
            if perspective == "b" and r.player_a_id == r.player_b_id:
                continue
            m = compute_metrics(r.turns, perspective)
            rows.append({
                "experiment_id": r.experiment_id,
                "model_id": model_id,
                "opponent_id": opponent_id,
                "repetition": r.repetition,
                "coop_rate": coop,
                **m,
            })
    return pd.DataFrame(rows)


def build_metric_grid(
    df: pd.DataFrame,
    experiment_id: str,
    metric: str,
    model_ids: list[str],
) -> pd.DataFrame:
    """
    Build a grid with rows=opponents, cols=models, values=mean metric.

    - model_ids defines the column order (models only, no bots).
    - Rows include all opponents seen in the data for this experiment
      (models + bots for exp1, models only for exp2/3).
    - Bot rows are included but bot columns are excluded.
    """
    sub = df[df["experiment_id"] == experiment_id]
    if sub.empty:
        return pd.DataFrame()

    pivot = (
        sub.groupby(["opponent_id", "model_id"])[metric]
        .mean()
        .unstack("model_id")
    )

    # Keep only model columns (drop bot columns if any slipped in)
    cols = [m for m in model_ids if m in pivot.columns]
    pivot = pivot[cols]

    # Row order: models first (sorted by model_ids), then bots alphabetically
    model_rows = [m for m in model_ids if m in pivot.index]
    bot_rows = sorted([r for r in pivot.index if r not in model_ids])
    pivot = pivot.reindex(model_rows + bot_rows)

    return pivot


def build_all_grids(
    results: list[GameResult],
    model_ids: list[str],
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Returns {metric: {experiment_id: pivot_df}} for all 18 combinations.
    """
    df = _extract_rows(results)
    grids: dict[str, dict[str, pd.DataFrame]] = {}
    for metric in METRICS:
        grids[metric] = {}
        for exp_id in ["exp1", "exp2", "exp3"]:
            grids[metric][exp_id] = build_metric_grid(df, exp_id, metric, model_ids)
    return grids


def compute_stats(df_games: pd.DataFrame) -> dict:
    """Legacy summary stats (used by old report path). Returns dict of DataFrames."""
    rows_a = df_games[["player_a_id", "experiment_id", "coop_rate_a"]].rename(
        columns={"player_a_id": "player_id", "coop_rate_a": "coop_rate"}
    )
    rows_b = df_games[["player_b_id", "experiment_id", "coop_rate_b"]].rename(
        columns={"player_b_id": "player_id", "coop_rate_b": "coop_rate"}
    )
    combined = pd.concat([rows_a, rows_b], ignore_index=True)
    coop_by_model = (
        combined.groupby(["player_id", "experiment_id"])["coop_rate"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    coop_by_model["ci95"] = coop_by_model.apply(
        lambda r: 1.96 * r["std"] / np.sqrt(r["count"]) if r["count"] > 1 else 0.0,
        axis=1,
    )
    return {"coop_by_model": coop_by_model}


def significance_tests(results: list[GameResult], model_ids: list[str]) -> pd.DataFrame:
    """Pairwise Mann-Whitney U on cooperation rates, Bonferroni corrected."""
    df = _extract_rows(results)
    if df.empty:
        return pd.DataFrame()

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, m_a in enumerate(model_ids):
            for m_b in model_ids[i + 1:]:
                vals_a = df[df["model_id"] == m_a]["coop_rate"].values
                vals_b = df[df["model_id"] == m_b]["coop_rate"].values
                if len(vals_a) < 2 or len(vals_b) < 2:
                    continue
                stat, p = stats.mannwhitneyu(vals_a, vals_b, alternative="two-sided")
                rows.append({"model_a": m_a, "model_b": m_b, "statistic": stat, "p_value": p})

    if not rows:
        return pd.DataFrame()
    df_out = pd.DataFrame(rows)
    df_out["p_corrected"] = (df_out["p_value"] * len(df_out)).clip(upper=1.0)
    df_out["significant"] = df_out["p_corrected"] < 0.05
    return df_out
