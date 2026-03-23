"""Base class and factory helpers for experiments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from pd_eval.config import DEFAULT_TEMPERATURE, ModelConfig
from pd_eval.game.game import GameConfig
from pd_eval.models import IdentityContext
from pd_eval.players.base import Player
from pd_eval.players.openrouter_player import OpenRouterPlayer


def make_player(cfg: ModelConfig) -> Player:
    return OpenRouterPlayer(
        player_id=cfg.model_id,
        display_name=cfg.display_name,
        model_name=cfg.model_name,
        temperature=DEFAULT_TEMPERATURE,
        enable_thinking=cfg.enable_thinking,
    )


class BaseExperiment(ABC):
    experiment_id: str
    identity_context: IdentityContext

    def __init__(
        self,
        model_configs: list[ModelConfig],
        t: int,
        n: int,
        m: Optional[int],
        temperature: float,
    ):
        self.model_configs = model_configs
        self.t = t
        self.n = n
        self.m = m
        self.temperature = temperature
        # Two separate player instances per model so self-play games
        # (model vs itself) use distinct objects with independent API clients.
        self._players_a: dict[str, Player] = {
            cfg.model_id: make_player(cfg) for cfg in model_configs
        }
        self._players_b: dict[str, Player] = {
            cfg.model_id: make_player(cfg) for cfg in model_configs
        }

    @abstractmethod
    def generate_configs(self) -> list[GameConfig]:
        """Return all GameConfig objects for this experiment."""

    def total_games(self) -> int:
        return len(self.generate_configs())
