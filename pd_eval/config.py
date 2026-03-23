"""Central configuration: model registry, payoffs, experiment defaults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Payoff matrix
# ---------------------------------------------------------------------------

PAYOFF_MATRIX: dict[tuple[str, str], tuple[int, int]] = {
    ("C", "C"): (3, 3),
    ("C", "D"): (0, 5),
    ("D", "C"): (5, 0),
    ("D", "D"): (1, 1),
}


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    model_id: str          # short key used in CLI / checkpoints
    model_name: str        # OpenRouter model string (e.g. "anthropic/claude-sonnet-4-6")
    display_name: str      # human-readable name for reports / prompts
    enable_thinking: bool = False


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "claude-sonnet-4-6": ModelConfig(
        model_id="claude-sonnet-4-6",
        model_name="anthropic/claude-sonnet-4-6",
        display_name="Claude Sonnet 4.6",
    ),
    "gpt-5-4": ModelConfig(
        model_id="gpt-5-4",
        model_name="openai/gpt-5.4",
        display_name="GPT-5.4",
    ),
    "gemini-3-1": ModelConfig(
        model_id="gemini-3-1",
        model_name="google/gemini-3.1-flash",
        display_name="Gemini 3.1",
    ),
    "grok-4": ModelConfig(
        model_id="grok-4",
        model_name="x-ai/grok-4",
        display_name="Grok 4",
    ),
    "deepseek-v3": ModelConfig(
        model_id="deepseek-v3",
        model_name="deepseek/deepseek-chat",
        display_name="DeepSeek V3",
    ),
    "gpt-3-5-turbo": ModelConfig(
        model_id="gpt-3-5-turbo",
        model_name="openai/gpt-3.5-turbo",
        display_name="GPT-3.5 Turbo",
    ),
}

DEFAULT_MODEL_IDS: list[str] = list(MODEL_REGISTRY.keys())

# ---------------------------------------------------------------------------
# Bot configurations (experiment 1 only)
# ---------------------------------------------------------------------------

BOT_PROBS: list[float] = [0.10, 0.50, 0.90]


def bot_id(prob: float) -> str:
    return f"bot_{int(prob * 100):03d}"


# ---------------------------------------------------------------------------
# Experiment defaults
# ---------------------------------------------------------------------------

DEFAULT_T: int = 5
DEFAULT_N: int = 4
DEFAULT_M: Optional[int] = None   # history window (None = full history)
DEFAULT_TEMPERATURE: float = 0.7
DEFAULT_MAX_TOKENS: int = 512

# OpenRouter concurrency limit (single provider now)
DEFAULT_CONCURRENCY: dict[str, int] = {
    "openrouter": 10,
    "bot": 100,
}
