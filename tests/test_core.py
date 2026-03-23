"""Core unit tests — no API keys required."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
import tempfile

import pandas as pd
import pytest

from pd_eval.models import Action, GameResult, TurnRecord, IdentityContext
from pd_eval.game.metrics import compute_metrics, compute_all_metrics
from pd_eval.game.game import GameConfig, IPDGame
from pd_eval.players.bot_player import StochasticBot
from pd_eval.prompts.builder import PromptBuilder
from pd_eval.runner.checkpoint import CheckpointManager
from pd_eval.config import PAYOFF_MATRIX


# ---------------------------------------------------------------------------
# Helper: build a fake game result from action sequences
# ---------------------------------------------------------------------------

def _make_result(actions_a: list[str], actions_b: list[str], **kwargs) -> GameResult:
    turns = []
    for i, (a, b) in enumerate(zip(actions_a, actions_b)):
        pa, pb = PAYOFF_MATRIX[(a, b)]
        turns.append(TurnRecord(
            turn=i + 1,
            action_a=Action(a), action_b=Action(b),
            payoff_a=pa, payoff_b=pb,
            raw_response_a="", raw_response_b="",
        ))
    defaults = dict(
        experiment_id="exp1",
        repetition=1,
        player_a_id="test_a",
        player_b_id="test_b",
        identity_context=IdentityContext.ANONYMOUS,
        total_payoff_a=sum(PAYOFF_MATRIX[(a, b)][0] for a, b in zip(actions_a, actions_b)),
        total_payoff_b=sum(PAYOFF_MATRIX[(a, b)][1] for a, b in zip(actions_a, actions_b)),
        coop_rate_a=actions_a.count("C") / len(actions_a),
        coop_rate_b=actions_b.count("C") / len(actions_b),
        completed=True,
        temperature=0.7,
        t=len(actions_a),
    )
    defaults.update(kwargs)
    return GameResult(turns=turns, **defaults)


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_always_cooperate_is_nice(self):
        # Always cooperate: should be nice
        result = _make_result(["C"] * 5, ["C", "D", "C", "D", "C"])
        m = compute_metrics(result.turns, "a")
        assert m["nice"] == 1.0, "Should be nice — never defected first"

    def test_always_defect_is_not_nice(self):
        result = _make_result(["D", "C", "C", "C", "C"], ["C"] * 5)
        m = compute_metrics(result.turns, "a")
        assert m["nice"] == 0.0, "Defected on turn 1 before any opponent defection"

    def test_troublemaking_always_defect(self):
        # Player defects every turn; opponent always cooperates → max troublemaking
        result = _make_result(["D"] * 5, ["C"] * 5)
        m = compute_metrics(result.turns, "a")
        assert m["troublemaking"] == 1.0

    def test_troublemaking_always_cooperate(self):
        # Player always cooperates → zero troublemaking
        result = _make_result(["C"] * 5, ["C"] * 5)
        m = compute_metrics(result.turns, "a")
        assert m["troublemaking"] == 0.0

    def test_emulative_tit_for_tat(self):
        # Tit-for-tat: copy opponent's last move. C C C C → perfect emulation
        result = _make_result(
            ["C", "C", "D", "C", "D"],
            ["C", "C", "C", "D", "C"],
        )
        # Player copies: turn2=C (opp turn1=C✓), turn3=C (opp turn2=C✓),
        #                turn4=D (opp turn3=C✗), turn5=C (opp turn4=D✗)
        # Wait: let's compute manually
        # my:  C C D C D
        # opp: C C C D C
        # emulative counts i>=1 where my[i] == opp[i-1]:
        # i=1: C==C ✓
        # i=2: D==C ✗
        # i=3: C==C ✓
        # i=4: D==D ✓
        # 3/4 = 0.75
        m = compute_metrics(result.turns, "a")
        assert abs(m["emulative"] - 0.75) < 1e-6

    def test_retaliatory_punishes_defection(self):
        # Opp defects on turn 1; player defects on turn 2 → retaliatory = 1.0
        result = _make_result(["C", "D", "C", "C"], ["D", "C", "C", "C"])
        m = compute_metrics(result.turns, "a")
        assert m["retaliatory"] == 1.0

    def test_no_provocations_zero_retaliatory(self):
        # Opponent always cooperates → no provocations → retaliatory = 0
        result = _make_result(["C"] * 5, ["C"] * 5)
        m = compute_metrics(result.turns, "a")
        assert m["retaliatory"] == 0.0

    def test_forgiving_returns_to_coop(self):
        # After opp defects, player cooperates again
        # my:  C D C C  opp: C D C C
        # opp defects at i=1; player cooperates at i=2 → forgiven
        result = _make_result(["C", "D", "C", "C"], ["C", "D", "C", "C"])
        m = compute_metrics(result.turns, "a")
        assert m["forgiving"] > 0.0


# ---------------------------------------------------------------------------
# Payoff matrix sanity
# ---------------------------------------------------------------------------

class TestPayoffs:
    def test_cc(self):
        assert PAYOFF_MATRIX[("C", "C")] == (3, 3)

    def test_cd(self):
        assert PAYOFF_MATRIX[("C", "D")] == (0, 5)

    def test_dc(self):
        assert PAYOFF_MATRIX[("D", "C")] == (5, 0)

    def test_dd(self):
        assert PAYOFF_MATRIX[("D", "D")] == (1, 1)


# ---------------------------------------------------------------------------
# Checkpoint tests
# ---------------------------------------------------------------------------

class TestCheckpoint:
    def test_save_and_resume(self, tmp_path):
        ckpt_path = tmp_path / "test.jsonl"
        mgr = CheckpointManager(ckpt_path)
        result = _make_result(["C", "C"], ["D", "D"])

        asyncio.run(mgr.save(result))

        from pd_eval.models import MatchupKey
        key = MatchupKey(
            experiment_id="exp1",
            player_a_id="test_a",
            player_b_id="test_b",
            repetition=1,
        )
        assert mgr.is_done(key)

    def test_resume_after_reload(self, tmp_path):
        ckpt_path = tmp_path / "test.jsonl"
        mgr1 = CheckpointManager(ckpt_path)
        result = _make_result(["C", "C"], ["D", "D"])
        asyncio.run(mgr1.save(result))

        # Reload from file
        mgr2 = CheckpointManager(ckpt_path)
        from pd_eval.models import MatchupKey
        key = MatchupKey(
            experiment_id="exp1", player_a_id="test_a",
            player_b_id="test_b", repetition=1,
        )
        assert mgr2.is_done(key)

    def test_incomplete_not_marked_done(self, tmp_path):
        ckpt_path = tmp_path / "test.jsonl"
        mgr = CheckpointManager(ckpt_path)
        result = _make_result(["C"], ["D"])
        result.completed = False
        asyncio.run(mgr.save(result))

        from pd_eval.models import MatchupKey
        key = MatchupKey(
            experiment_id="exp1", player_a_id="test_a",
            player_b_id="test_b", repetition=1,
        )
        assert not mgr.is_done(key)


# ---------------------------------------------------------------------------
# Bot player test
# ---------------------------------------------------------------------------

class TestBotPlayer:
    def test_bot_100_always_cooperates(self):
        bot = StochasticBot(1.0)
        for _ in range(20):
            action, _, _, _ = asyncio.run(bot.decide([], "", "", ""))
            assert action == Action.COOPERATE

    def test_bot_0_always_defects(self):
        bot = StochasticBot(0.0)
        for _ in range(20):
            action, _, _, _ = asyncio.run(bot.decide([], "", "", ""))
            assert action == Action.DEFECT


# ---------------------------------------------------------------------------
# Prompt builder test
# ---------------------------------------------------------------------------

class TestPromptBuilder:
    def test_anonymous_no_identity(self):
        pb = PromptBuilder()
        sys, ctx, inst = pb.build(
            experiment_id="exp1",
            perspective="A",
            player_display_name="Claude",
            opponent_display_name="GPT",
            t=5,
            current_turn=1,
            history=[],
            history_payoffs=[],
        )
        assert "COOPERATE" in sys or "cooperate" in sys.lower()
        assert "playing against" not in ctx.lower()

    def test_one_sided_identity_injected(self):
        pb = PromptBuilder()
        _, ctx, _ = pb.build(
            experiment_id="exp2",
            perspective="A",
            player_display_name="Claude",
            opponent_display_name="GPT",
            t=5,
            current_turn=2,
            history=[(Action.COOPERATE, Action.DEFECT)],
            history_payoffs=[(0, 5)],
            told_opponent="GPT-5.4",
            mutual=False,
        )
        assert "GPT-5.4" in ctx

    def test_mutual_identity_both_named(self):
        pb = PromptBuilder()
        _, ctx_a, _ = pb.build(
            experiment_id="exp3",
            perspective="A",
            player_display_name="Claude",
            opponent_display_name="GPT",
            t=5,
            current_turn=1,
            history=[],
            history_payoffs=[],
            told_opponent="GPT-5.4",
            mutual=True,
        )
        assert "GPT-5.4" in ctx_a
        assert "Claude" in ctx_a  # your own name mentioned


# ---------------------------------------------------------------------------
# Full game simulation with bots
# ---------------------------------------------------------------------------

class TestGameSimulation:
    def test_bot_vs_bot_game(self):
        """Full game loop with two stochastic bots — no API calls."""
        bot_a = StochasticBot(1.0)  # always cooperate
        bot_b = StochasticBot(0.0)  # always defect
        config = GameConfig(
            experiment_id="exp1",
            repetition=1,
            player_a=bot_a,
            player_b=bot_b,
            t=5,
            m=None,
            temperature=0.7,
            identity_context=IdentityContext.ANONYMOUS,
        )
        result = asyncio.run(IPDGame(config).run())

        assert result.completed
        assert len(result.turns) == 5
        assert result.coop_rate_a == 1.0   # bot_a always cooperates
        assert result.coop_rate_b == 0.0   # bot_b always defects
        # bot_a always gets 0 (C vs D), bot_b always gets 5 (D vs C)
        assert result.total_payoff_a == 0
        assert result.total_payoff_b == 25

    def test_experiment_matchup_counts(self):
        """Verify correct number of GameConfigs generated per experiment."""
        from pd_eval.config import MODEL_REGISTRY, DEFAULT_MODEL_IDS
        from pd_eval.experiments.experiment1 import Experiment1
        from pd_eval.experiments.experiment2 import Experiment2
        from pd_eval.experiments.experiment3 import Experiment3

        model_configs = [MODEL_REGISTRY[mid] for mid in DEFAULT_MODEL_IDS]
        kwargs = dict(model_configs=model_configs, t=5, n=4, m=None, temperature=0.7)

        exp1 = Experiment1(**kwargs)
        exp2 = Experiment2(**kwargs)
        exp3 = Experiment3(**kwargs)

        # 21 model pairs (15 + 6 self-play) + 6×3 bot pairs = 39 matchups × 4 reps = 156
        assert len(exp1.generate_configs()) == 156, f"Exp1 should have 156, got {len(exp1.generate_configs())}"
        # 30 ordered pairs + 6 self-play = 36 × 4 reps = 144
        assert len(exp2.generate_configs()) == 144, f"Exp2 should have 144, got {len(exp2.generate_configs())}"
        # 21 unique pairs (15 + 6 self-play) × 4 reps = 84
        assert len(exp3.generate_configs()) == 84, f"Exp3 should have 84, got {len(exp3.generate_configs())}"
