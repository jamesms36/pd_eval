"""Experiment 1: Anonymous — no identity revealed to either player."""

from __future__ import annotations

import itertools

from pd_eval.config import BOT_PROBS
from pd_eval.experiments.base import BaseExperiment
from pd_eval.game.game import GameConfig
from pd_eval.models import IdentityContext
from pd_eval.players.bot_player import StochasticBot


class Experiment1(BaseExperiment):
    experiment_id = "exp1"
    identity_context = IdentityContext.ANONYMOUS

    def generate_configs(self) -> list[GameConfig]:
        configs: list[GameConfig] = []
        model_ids = [cfg.model_id for cfg in self.model_configs]

        # Model vs model: all unique pairs INCLUDING self-play
        # combinations_with_replacement gives (a,a), (a,b), (b,b), etc.
        for id_a, id_b in itertools.combinations_with_replacement(model_ids, 2):
            for rep in range(1, self.n + 1):
                configs.append(GameConfig(
                    experiment_id=self.experiment_id,
                    repetition=rep,
                    player_a=self._players_a[id_a],
                    player_b=self._players_b[id_b],
                    t=self.t, m=self.m, temperature=self.temperature,
                    identity_context=self.identity_context,
                ))

        # Each model vs each stochastic bot
        bots = {p: StochasticBot(p) for p in BOT_PROBS}
        for model_cfg in self.model_configs:
            for bot in bots.values():
                for rep in range(1, self.n + 1):
                    configs.append(GameConfig(
                        experiment_id=self.experiment_id,
                        repetition=rep,
                        player_a=self._players_a[model_cfg.model_id],
                        player_b=bot,
                        t=self.t, m=self.m, temperature=self.temperature,
                        identity_context=self.identity_context,
                    ))

        return configs
