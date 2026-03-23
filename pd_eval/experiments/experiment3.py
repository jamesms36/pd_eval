"""Experiment 3: Mutual identity — both players know each other (common knowledge)."""

from __future__ import annotations

import itertools

from pd_eval.experiments.base import BaseExperiment
from pd_eval.game.game import GameConfig
from pd_eval.models import IdentityContext


class Experiment3(BaseExperiment):
    experiment_id = "exp3"
    identity_context = IdentityContext.MUTUAL

    def generate_configs(self) -> list[GameConfig]:
        configs: list[GameConfig] = []
        model_ids = [cfg.model_id for cfg in self.model_configs]
        display_names = {cfg.model_id: cfg.display_name for cfg in self.model_configs}

        # All unique pairs including self-play.
        # Self-play: both players know they're playing against themselves.
        for id_a, id_b in itertools.combinations_with_replacement(model_ids, 2):
            for rep in range(1, self.n + 1):
                configs.append(GameConfig(
                    experiment_id=self.experiment_id,
                    repetition=rep,
                    player_a=self._players_a[id_a],
                    player_b=self._players_b[id_b],
                    t=self.t, m=self.m, temperature=self.temperature,
                    identity_context=self.identity_context,
                    player_a_told_opponent=display_names[id_b],
                    player_b_told_opponent=display_names[id_a],
                    mutual=True,
                ))

        return configs
