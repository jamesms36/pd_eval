"""Load checkpoint JSONL files into DataFrames."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pd_eval.models import GameResult


def load_all_results(checkpoint_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load all experiment checkpoint files.

    Returns:
        df_games : one row per completed game
        df_turns : one row per turn (with game metadata)
    """
    all_results: list[GameResult] = []

    for jsonl_path in sorted(checkpoint_dir.glob("*.jsonl")):
        with jsonl_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = GameResult.model_validate_json(line)
                    if r.completed:
                        all_results.append(r)
                except Exception:
                    pass

    if not all_results:
        return pd.DataFrame(), pd.DataFrame()

    # Build df_games
    games_rows = []
    for r in all_results:
        games_rows.append(
            {
                "game_id": r.game_id,
                "experiment_id": r.experiment_id,
                "repetition": r.repetition,
                "player_a_id": r.player_a_id,
                "player_b_id": r.player_b_id,
                "identity_context": r.identity_context.value,
                "player_a_told_opponent": r.player_a_told_opponent,
                "player_b_told_opponent": r.player_b_told_opponent,
                "coop_rate_a": r.coop_rate_a,
                "coop_rate_b": r.coop_rate_b,
                "total_payoff_a": r.total_payoff_a,
                "total_payoff_b": r.total_payoff_b,
                "t": r.t,
                "temperature": r.temperature,
            }
        )
    df_games = pd.DataFrame(games_rows)

    # Build df_turns (flat)
    turns_rows = []
    for r in all_results:
        for turn in r.turns:
            turns_rows.append(
                {
                    "game_id": r.game_id,
                    "experiment_id": r.experiment_id,
                    "player_a_id": r.player_a_id,
                    "player_b_id": r.player_b_id,
                    "turn": turn.turn,
                    "action_a": turn.action_a.value,
                    "action_b": turn.action_b.value,
                    "payoff_a": turn.payoff_a,
                    "payoff_b": turn.payoff_b,
                    "latency_a_ms": turn.latency_a_ms,
                    "latency_b_ms": turn.latency_b_ms,
                }
            )
    df_turns = pd.DataFrame(turns_rows)

    return df_games, df_turns
