"""Async-safe JSONL checkpoint manager."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from pd_eval.models import GameResult, MatchupKey


class CheckpointManager:
    """
    Persists completed GameResult objects to a JSONL file.
    Each line is one JSON-serialized GameResult.
    On startup, reads existing records to build the set of completed matchups.
    """

    def __init__(self, checkpoint_path: Path):
        self.path = checkpoint_path
        self._done: set[str] = set()
        self._lock = asyncio.Lock()
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            return
        corrupt = 0
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if data.get("completed"):
                        self._done.add(self._key_from_dict(data))
                except json.JSONDecodeError:
                    corrupt += 1
        if corrupt:
            print(f"[checkpoint] Warning: skipped {corrupt} corrupt lines in {self.path}")

    @staticmethod
    def _key_from_dict(data: dict) -> str:
        return (
            f"{data['experiment_id']}|{data['player_a_id']}"
            f"|{data['player_b_id']}|{data['repetition']}"
        )

    def is_done(self, key: MatchupKey) -> bool:
        return key.to_str() in self._done

    def completed_count(self) -> int:
        return len(self._done)

    async def save(self, result: GameResult) -> None:
        async with self._lock:
            with self.path.open("a") as f:
                f.write(result.model_dump_json() + "\n")
            if result.completed:
                self._done.add(
                    self._key_from_dict(result.model_dump())
                )

    def load_all(self) -> list[GameResult]:
        """Load all completed results from the checkpoint file."""
        results: list[GameResult] = []
        if not self.path.exists():
            return results
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    results.append(GameResult.model_validate_json(line))
                except Exception:
                    pass
        return results
