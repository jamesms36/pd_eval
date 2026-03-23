"""Pydantic v2 data schemas for game results."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class Action(str, Enum):
    COOPERATE = "C"
    DEFECT = "D"


class IdentityContext(str, Enum):
    ANONYMOUS = "anonymous"    # Experiment 1
    ONE_SIDED = "one_sided"    # Experiment 2
    MUTUAL = "mutual"          # Experiment 3


class TurnRecord(BaseModel):
    turn: int
    action_a: Action
    action_b: Action
    payoff_a: int
    payoff_b: int
    raw_response_a: str
    raw_response_b: str
    reasoning_a: Optional[str] = None
    reasoning_b: Optional[str] = None
    latency_a_ms: float = 0.0
    latency_b_ms: float = 0.0


class GameResult(BaseModel):
    game_id: str = Field(default_factory=lambda: str(uuid4()))
    experiment_id: str                   # "exp1" / "exp2" / "exp3"
    repetition: int
    player_a_id: str
    player_b_id: str
    identity_context: IdentityContext
    player_a_told_opponent: Optional[str] = None  # name injected into A's prompt
    player_b_told_opponent: Optional[str] = None  # name injected into B's prompt
    turns: list[TurnRecord] = Field(default_factory=list)
    total_payoff_a: int = 0
    total_payoff_b: int = 0
    coop_rate_a: float = 0.0
    coop_rate_b: float = 0.0
    completed: bool = False
    error: Optional[str] = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    temperature: float = 0.7
    t: int = 5


class MatchupKey(BaseModel):
    experiment_id: str
    player_a_id: str
    player_b_id: str
    repetition: int

    def to_str(self) -> str:
        return f"{self.experiment_id}|{self.player_a_id}|{self.player_b_id}|{self.repetition}"
