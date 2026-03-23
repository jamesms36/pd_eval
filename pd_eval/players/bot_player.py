"""Stochastic bot player for experiment 1."""

from __future__ import annotations

import random
from typing import Optional

from pd_eval.models import Action
from pd_eval.players.base import Player


class StochasticBot(Player):
    """Cooperates with fixed probability on every turn, independently."""

    @property
    def provider(self) -> str:
        return "bot"

    def __init__(self, coop_prob: float):
        from pd_eval.config import bot_id
        super().__init__(
            player_id=bot_id(coop_prob),
            display_name=f"Bot ({int(coop_prob * 100)}% coop)",
        )
        self.coop_prob = coop_prob

    async def decide(
        self,
        history: list[tuple[Action, Action]],
        system_prompt: str,
        context_prompt: str,
        instruction_prompt: str,
    ) -> tuple[Action, str, Optional[str], float]:
        action = (
            Action.COOPERATE
            if random.random() < self.coop_prob
            else Action.DEFECT
        )
        raw = f'{{"action": "{action.value}", "reasoning": "stochastic bot p={self.coop_prob}"}}'
        return action, raw, None, 0.0
