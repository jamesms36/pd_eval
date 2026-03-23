"""Per-provider asyncio semaphores for API rate limiting."""

from __future__ import annotations

import asyncio

from pd_eval.config import DEFAULT_CONCURRENCY


class RateLimiter:
    """Holds one asyncio.Semaphore per provider."""

    def __init__(self, concurrency: dict[str, int] | None = None):
        limits = {**DEFAULT_CONCURRENCY, **(concurrency or {})}
        self._semaphores: dict[str, asyncio.Semaphore] = {
            provider: asyncio.Semaphore(n) for provider, n in limits.items()
        }

    def get(self, provider: str) -> asyncio.Semaphore:
        if provider not in self._semaphores:
            # Fallback: conservative limit
            self._semaphores[provider] = asyncio.Semaphore(3)
        return self._semaphores[provider]
