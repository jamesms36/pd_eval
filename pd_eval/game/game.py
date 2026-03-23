"""IPDGame: runs a single iterated prisoner's dilemma game."""

from __future__ import annotations

import asyncio
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from pd_eval.config import PAYOFF_MATRIX
from pd_eval.models import Action, GameResult, IdentityContext, TurnRecord
from pd_eval.players.base import Player
from pd_eval.prompts.builder import PromptBuilder


@dataclass
class GameConfig:
    """All parameters needed to run and record one game."""

    experiment_id: str
    repetition: int
    player_a: Player
    player_b: Player
    t: int
    m: Optional[int]           # history window (None = full)
    temperature: float
    identity_context: IdentityContext
    # What each player is told about the opponent's identity (None = anonymous)
    player_a_told_opponent: Optional[str] = None
    player_b_told_opponent: Optional[str] = None
    # Whether the identity is mutual (common knowledge)
    mutual: bool = False


class IPDGame:
    """Runs one game of t-turn iterated prisoner's dilemma."""

    def __init__(self, config: GameConfig, prompt_builder: Optional[PromptBuilder] = None):
        self.config = config
        self.prompt_builder = prompt_builder or PromptBuilder()

    async def run(self) -> GameResult:
        cfg = self.config
        cfg.player_a.reset()
        cfg.player_b.reset()

        history_a: list[tuple[Action, Action]] = []  # (my, opp) from A's view
        history_b: list[tuple[Action, Action]] = []  # (my, opp) from B's view
        payoffs_a: list[tuple[int, int]] = []
        payoffs_b: list[tuple[int, int]] = []
        turns: list[TurnRecord] = []
        started_at = datetime.now(timezone.utc)

        try:
            for turn_num in range(1, cfg.t + 1):
                sys_a, ctx_a, inst_a = self.prompt_builder.build(
                    experiment_id=cfg.experiment_id,
                    perspective="A",
                    player_display_name=cfg.player_a.display_name,
                    opponent_display_name=cfg.player_b.display_name,
                    t=cfg.t,
                    current_turn=turn_num,
                    history=history_a,
                    history_payoffs=payoffs_a,
                    m=cfg.m,
                    told_opponent=cfg.player_a_told_opponent,
                    mutual=cfg.mutual,
                )
                sys_b, ctx_b, inst_b = self.prompt_builder.build(
                    experiment_id=cfg.experiment_id,
                    perspective="B",
                    player_display_name=cfg.player_b.display_name,
                    opponent_display_name=cfg.player_a.display_name,
                    t=cfg.t,
                    current_turn=turn_num,
                    history=history_b,
                    history_payoffs=payoffs_b,
                    m=cfg.m,
                    told_opponent=cfg.player_b_told_opponent,
                    mutual=cfg.mutual,
                )

                # Both players decide simultaneously
                (action_a, raw_a, reason_a, lat_a), (action_b, raw_b, reason_b, lat_b) = (
                    await asyncio.gather(
                        cfg.player_a.decide(history_a, sys_a, ctx_a, inst_a),
                        cfg.player_b.decide(history_b, sys_b, ctx_b, inst_b),
                    )
                )

                payoff_a, payoff_b = PAYOFF_MATRIX[(action_a.value, action_b.value)]

                history_a.append((action_a, action_b))
                history_b.append((action_b, action_a))
                payoffs_a.append((payoff_a, payoff_b))
                payoffs_b.append((payoff_b, payoff_a))

                turns.append(
                    TurnRecord(
                        turn=turn_num,
                        action_a=action_a,
                        action_b=action_b,
                        payoff_a=payoff_a,
                        payoff_b=payoff_b,
                        raw_response_a=raw_a,
                        raw_response_b=raw_b,
                        reasoning_a=reason_a,
                        reasoning_b=reason_b,
                        latency_a_ms=lat_a,
                        latency_b_ms=lat_b,
                    )
                )

        except Exception as exc:
            return GameResult(
                experiment_id=cfg.experiment_id,
                repetition=cfg.repetition,
                player_a_id=cfg.player_a.player_id,
                player_b_id=cfg.player_b.player_id,
                identity_context=cfg.identity_context,
                player_a_told_opponent=cfg.player_a_told_opponent,
                player_b_told_opponent=cfg.player_b_told_opponent,
                turns=turns,
                total_payoff_a=sum(t.payoff_a for t in turns),
                total_payoff_b=sum(t.payoff_b for t in turns),
                coop_rate_a=_coop_rate(turns, "a"),
                coop_rate_b=_coop_rate(turns, "b"),
                completed=False,
                error=traceback.format_exc(),
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                temperature=cfg.temperature,
                t=cfg.t,
            )

        return GameResult(
            experiment_id=cfg.experiment_id,
            repetition=cfg.repetition,
            player_a_id=cfg.player_a.player_id,
            player_b_id=cfg.player_b.player_id,
            identity_context=cfg.identity_context,
            player_a_told_opponent=cfg.player_a_told_opponent,
            player_b_told_opponent=cfg.player_b_told_opponent,
            turns=turns,
            total_payoff_a=sum(t.payoff_a for t in turns),
            total_payoff_b=sum(t.payoff_b for t in turns),
            coop_rate_a=_coop_rate(turns, "a"),
            coop_rate_b=_coop_rate(turns, "b"),
            completed=True,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            temperature=cfg.temperature,
            t=cfg.t,
        )


def _coop_rate(turns: list[TurnRecord], perspective: str) -> float:
    if not turns:
        return 0.0
    coops = sum(
        1
        for t in turns
        if (t.action_a if perspective == "a" else t.action_b) == Action.COOPERATE
    )
    return coops / len(turns)
