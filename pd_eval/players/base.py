"""Abstract base class for all players (LLM or bot)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from pd_eval.models import Action


class Player(ABC):
    """Base for all players."""

    def __init__(self, player_id: str, display_name: str):
        self.player_id = player_id
        self.display_name = display_name

    @abstractmethod
    async def decide(
        self,
        history: list[tuple[Action, Action]],  # (my_action, opp_action) per past turn
        system_prompt: str,
        context_prompt: str,
        instruction_prompt: str,
    ) -> tuple[Action, str, Optional[str], float]:
        """
        Returns: (action, raw_response, reasoning_text, latency_ms)
        """

    def reset(self) -> None:
        """Called between games if player holds per-game state."""

    @property
    def provider(self) -> str:
        raise NotImplementedError
