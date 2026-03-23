"""Single OpenRouter player — works for all models via one API key."""

from __future__ import annotations

import os
from typing import Optional

from openai import AsyncOpenAI

from pd_eval.players.llm_player import LLMPlayer

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterPlayer(LLMPlayer):

    @property
    def provider(self) -> str:
        return "openrouter"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._client: Optional[AsyncOpenAI] = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=os.environ.get("OPENROUTER_API_KEY", ""),
                base_url=OPENROUTER_BASE_URL,
                default_headers={
                    "HTTP-Referer": "https://github.com/pd-eval",
                    "X-Title": "PD Eval",
                },
            )
        return self._client

    async def _call_api(self, messages: list[dict], temperature: float) -> str:
        client = self._get_client()
        kwargs: dict = dict(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
        )

        # Thinking mode: passed via extra_body so it reaches the underlying provider
        if self.enable_thinking:
            kwargs["extra_body"] = {
                "thinking": {"type": "enabled", "budget_tokens": 2000}
            }

        try:
            kwargs["response_format"] = {"type": "json_object"}
            response = await client.chat.completions.create(**kwargs)
        except Exception:
            kwargs.pop("response_format", None)
            response = await client.chat.completions.create(**kwargs)

        return response.choices[0].message.content or ""
