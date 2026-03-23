"""Parallel experiment runner using asyncio."""

from __future__ import annotations

import asyncio
from typing import Callable, Optional

from rich.progress import Progress, TaskID

from pd_eval.game.game import GameConfig, IPDGame
from pd_eval.models import GameResult, MatchupKey
from pd_eval.prompts.builder import PromptBuilder
from pd_eval.runner.checkpoint import CheckpointManager
from pd_eval.runner.rate_limiter import RateLimiter


async def _run_single_game(
    config: GameConfig,
    rate_limiter: RateLimiter,
    checkpoint: CheckpointManager,
    progress: Optional[Progress],
    task_id: Optional[TaskID],
    on_complete: Optional[Callable[[GameResult], None]],
) -> GameResult:
    """Run one game, guarded by per-provider semaphores, then checkpoint."""

    sem = rate_limiter.get(config.player_a.provider)

    async with sem:
        game = IPDGame(config, PromptBuilder())
        result = await game.run()

    await checkpoint.save(result)

    if progress is not None and task_id is not None:
        progress.advance(task_id)

    if on_complete is not None:
        on_complete(result)

    return result


async def run_experiment(
    configs: list[GameConfig],
    rate_limiter: RateLimiter,
    checkpoint: CheckpointManager,
    progress: Optional[Progress] = None,
    task_id: Optional[TaskID] = None,
    on_complete: Optional[Callable[[GameResult], None]] = None,
) -> list[GameResult]:
    """
    Run all pending games in this experiment concurrently.
    Already-completed matchups are skipped via checkpoint lookup.
    """
    pending = [
        c
        for c in configs
        if not checkpoint.is_done(
            MatchupKey(
                experiment_id=c.experiment_id,
                player_a_id=c.player_a.player_id,
                player_b_id=c.player_b.player_id,
                repetition=c.repetition,
            )
        )
    ]

    if not pending:
        return []

    # Build a semaphore per provider to cap total concurrent games
    # (we use a shared semaphore per provider across all tasks)
    tasks = [
        _run_single_game(cfg, rate_limiter, checkpoint, progress, task_id, on_complete)
        for cfg in pending
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    final: list[GameResult] = []
    for r in results:
        if isinstance(r, Exception):
            # Unexpected error outside the game run (e.g., checkpoint write failure)
            pass
        else:
            final.append(r)

    return final
