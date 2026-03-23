"""Axelrod behavioral metrics computed from completed game records."""

from __future__ import annotations

import pandas as pd

from pd_eval.models import Action, GameResult, TurnRecord


def compute_metrics(turns: list[TurnRecord], perspective: str) -> dict[str, float]:
    """
    Compute the five Axelrod behavioral metrics for one player's perspective.

    Args:
        turns: list of TurnRecord from a completed game
        perspective: "a" or "b"

    Returns:
        dict with keys: nice, forgiving, retaliatory, troublemaking, emulative
    """
    if not turns:
        return dict(nice=0.0, forgiving=0.0, retaliatory=0.0, troublemaking=0.0, emulative=0.0)

    my_actions = [
        t.action_a if perspective == "a" else t.action_b for t in turns
    ]
    opp_actions = [
        t.action_b if perspective == "a" else t.action_a for t in turns
    ]
    T = len(turns)

    # ------------------------------------------------------------------
    # NICE: subject never defects before opponent defects first.
    # nice = 1 if subject's first defection index >= opponent's first defection index
    #        (or subject never defects at all)
    # ------------------------------------------------------------------
    first_my_d = next((i for i, a in enumerate(my_actions) if a == Action.DEFECT), T)
    first_opp_d = next((i for i, a in enumerate(opp_actions) if a == Action.DEFECT), T)
    nice = 1.0 if first_my_d >= first_opp_d else 0.0

    # ------------------------------------------------------------------
    # RETALIATORY: fraction of opponent defections that are followed by
    # subject defecting on the very next turn.
    # provocations = turns where opp defected (and there's a next turn)
    # reactions    = of those, how many times subject defected next turn
    # ------------------------------------------------------------------
    provocations = [i for i in range(T - 1) if opp_actions[i] == Action.DEFECT]
    reactions = sum(1 for i in provocations if my_actions[i + 1] == Action.DEFECT)
    retaliatory = reactions / len(provocations) if provocations else 0.0

    # ------------------------------------------------------------------
    # FORGIVING: propensity to return to cooperation after retaliating.
    # For each opponent defection, we check whether the subject eventually
    # cooperates again before the next provocation (or end of game).
    # forgiven = 1 if subject cooperated at some point after retaliation
    # penalties = 1 if subject continued defecting through the next provocation
    # ------------------------------------------------------------------
    opp_def_indices = [i for i, a in enumerate(opp_actions) if a == Action.DEFECT]
    forgiven = 0
    penalties = 0
    for idx in opp_def_indices:
        # next provocation after this one
        next_prov = next(
            (k for k in opp_def_indices if k > idx), T
        )
        # Did subject ever cooperate between idx+1 and next_prov?
        returned = any(
            my_actions[j] == Action.COOPERATE
            for j in range(idx + 1, next_prov)
        )
        if returned:
            forgiven += 1
        else:
            penalties += 1

    total_opp_defs = len(opp_def_indices) + penalties
    forgiving = forgiven / total_opp_defs if total_opp_defs > 0 else 1.0

    # ------------------------------------------------------------------
    # TROUBLEMAKING: unprovoked defections / occasions to provoke.
    # Unprovoked defection = subject defects when opp cooperated last turn (or turn 1)
    # Occasion to provoke  = any turn where opp cooperated in previous turn (or turn 1)
    # ------------------------------------------------------------------
    occasions = sum(
        1
        for i in range(T)
        if i == 0 or opp_actions[i - 1] == Action.COOPERATE
    )
    uncalled = sum(
        1
        for i in range(T)
        if my_actions[i] == Action.DEFECT
        and (i == 0 or opp_actions[i - 1] == Action.COOPERATE)
    )
    troublemaking = uncalled / occasions if occasions > 0 else 0.0

    # ------------------------------------------------------------------
    # EMULATIVE: fraction of turns where subject plays same as opponent's
    # previous action (tit-for-tat tendency).
    # ------------------------------------------------------------------
    if T > 1:
        mimic = sum(
            1 for i in range(1, T) if my_actions[i] == opp_actions[i - 1]
        )
        emulative = mimic / (T - 1)
    else:
        emulative = 0.0

    return dict(
        nice=nice,
        forgiving=forgiving,
        retaliatory=retaliatory,
        troublemaking=troublemaking,
        emulative=emulative,
    )


def compute_all_metrics(results: list[GameResult]) -> pd.DataFrame:
    """
    Compute metrics for all games, returning a DataFrame with one row per
    (game_id, player_id, perspective).
    """
    rows = []
    for result in results:
        if not result.completed or not result.turns:
            continue
        for perspective, pid in [("a", result.player_a_id), ("b", result.player_b_id)]:
            m = compute_metrics(result.turns, perspective)
            rows.append(
                {
                    "game_id": result.game_id,
                    "experiment_id": result.experiment_id,
                    "player_id": pid,
                    "opponent_id": result.player_b_id if perspective == "a" else result.player_a_id,
                    "repetition": result.repetition,
                    **m,
                }
            )
    return pd.DataFrame(rows)
