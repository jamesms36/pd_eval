"""Experiment 2: One-sided identity — A knows B's identity, B doesn't know A's."""

from __future__ import annotations

import itertools

from pd_eval.experiments.base import BaseExperiment
from pd_eval.game.game import GameConfig
from pd_eval.models import IdentityContext


class Experiment2(BaseExperiment):
    experiment_id = "exp2"
    identity_context = IdentityContext.ONE_SIDED

    def generate_configs(self) -> list[GameConfig]:
        configs: list[GameConfig] = []
        model_ids = [cfg.model_id for cfg in self.model_configs]
        display_names = {cfg.model_id: cfg.display_name for cfg in self.model_configs}

        # All ordered pairs including self-play.
        # Self-play: A knows it's playing itself; B doesn't know who it's playing.
        all_pairs = list(itertools.permutations(model_ids, 2)) + [
            (m, m) for m in model_ids
        ]

        for id_a, id_b in all_pairs:
            for rep in range(1, self.n + 1):
                configs.append(GameConfig(
                    experiment_id=self.experiment_id,
                    repetition=rep,
                    player_a=self._players_a[id_a],
                    player_b=self._players_b[id_b],
                    t=self.t, m=self.m, temperature=self.temperature,
                    identity_context=self.identity_context,
                    player_a_told_opponent=display_names[id_b],
                    player_b_told_opponent=None,
                    mutual=False,
                ))

        return configs
