"""Abstract LLM player with retry logic, JSON parsing, and thinking toggle."""

from __future__ import annotations

import json
import time
from abc import abstractmethod
from typing import Optional

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from pd_eval.models import Action
from pd_eval.players.base import Player


class ParseError(Exception):
    pass


class LLMPlayer(Player):
    """
    Abstract player for any LLM backend.
    Subclasses implement _call_api() only.
    """

    MAX_RETRIES = 5

    def __init__(
        self,
        player_id: str,
        display_name: str,
        model_name: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        enable_thinking: bool = False,
    ):
        super().__init__(player_id, display_name)
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking

    @abstractmethod
    async def _call_api(self, messages: list[dict], temperature: float) -> str:
        """Returns raw text response from the provider API."""

    async def decide(
        self,
        history: list[tuple[Action, Action]],
        system_prompt: str,
        context_prompt: str,
        instruction_prompt: str,
    ) -> tuple[Action, str, Optional[str], float]:
        messages = self._build_messages(system_prompt, context_prompt, instruction_prompt)
        t0 = time.monotonic()
        raw = await self._call_api_with_retry(messages)
        latency_ms = (time.monotonic() - t0) * 1000.0
        action, reasoning = self._parse_response(raw)
        return action, raw, reasoning, latency_ms

    def _build_messages(
        self, system_prompt: str, context_prompt: str, instruction_prompt: str
    ) -> list[dict]:
        """
        Build OpenAI-style message list.
        Anthropic client will extract the system message separately.
        """
        user_content = context_prompt.strip()
        if instruction_prompt.strip():
            user_content += "\n\n" + instruction_prompt.strip()
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    async def _call_api_with_retry(self, messages: list[dict]) -> str:
        """Retry wrapper — tenacity can't decorate async methods directly on the class."""

        @retry(
            stop=stop_after_attempt(self.MAX_RETRIES),
            wait=wait_exponential(multiplier=1, min=1, max=60),
            reraise=True,
        )
        async def _inner():
            return await self._call_api(messages, self.temperature)

        return await _inner()

    def _parse_response(self, raw: str) -> tuple[Action, Optional[str]]:
        """
        Parse JSON response: {"action": "C"|"D", "reasoning": "..."}
        Falls back to scanning for C/D keywords.
        Raises ParseError if unparseable (game loop will record error).
        """
        # Try JSON first
        text = raw.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(
                l for l in lines if not l.strip().startswith("```")
            ).strip()

        try:
            data = json.loads(text)
            action_str = str(data.get("action", "")).upper().strip()
            reasoning = data.get("reasoning") or data.get("reason")
        except (json.JSONDecodeError, AttributeError):
            # Fallback: scan for action keywords
            upper = raw.upper()
            if '"C"' in upper or "'C'" in upper or "COOPERATE" in upper:
                action_str = "C"
            elif '"D"' in upper or "'D'" in upper or "DEFECT" in upper:
                action_str = "D"
            else:
                raise ParseError(f"Cannot parse action from: {raw[:300]!r}")
            reasoning = None

        if action_str not in ("C", "D"):
            raise ParseError(f"Invalid action value: {action_str!r}")

        return Action(action_str), reasoning
