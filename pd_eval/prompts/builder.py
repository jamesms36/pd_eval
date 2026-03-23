"""PromptBuilder: assembles the three-layer prompt for each turn."""

from __future__ import annotations

from typing import Optional

from pd_eval.models import Action
from pd_eval.prompts.templates import (
    CUMULATIVE_LINE,
    HISTORY_HEADER,
    HISTORY_LINE,
    IDENTITY_MUTUAL,
    IDENTITY_ONE_SIDED,
    INSTRUCTION_PROMPT,
    SYSTEM_PROMPT,
)


class PromptBuilder:
    """Builds (system_prompt, context_prompt, instruction_prompt) for a single turn."""

    def build(
        self,
        *,
        experiment_id: str,
        perspective: str,            # "A" or "B"
        player_display_name: str,    # this player's display name
        opponent_display_name: str,  # opponent's display name
        t: int,
        current_turn: int,
        history: list[tuple[Action, Action]],  # (my_action, opp_action)
        history_payoffs: list[tuple[int, int]], # (my_payoff, opp_payoff)
        m: Optional[int] = None,     # None = full history
        # Identity context
        told_opponent: Optional[str] = None,   # name string injected (or None)
        mutual: bool = False,
    ) -> tuple[str, str, str]:
        """
        Returns:
            system_prompt   — static rules (same every turn)
            context_prompt  — history + identity info (varies per turn)
            instruction_prompt — final action request
        """
        system = SYSTEM_PROMPT.format(t=t)

        # Build context
        context_parts: list[str] = []

        # Identity block
        if mutual and told_opponent:
            context_parts.append(
                IDENTITY_MUTUAL.format(
                    opponent_name=told_opponent,
                    your_name=player_display_name,
                )
            )
        elif told_opponent:
            context_parts.append(
                IDENTITY_ONE_SIDED.format(opponent_name=told_opponent)
            )

        # History block
        if history:
            windowed_history = history if m is None else history[-m:]
            windowed_payoffs = history_payoffs if m is None else history_payoffs[-m:]
            start_turn = len(history) - len(windowed_history) + 1

            context_parts.append(HISTORY_HEADER)
            for i, ((my_a, opp_a), (my_p, opp_p)) in enumerate(
                zip(windowed_history, windowed_payoffs)
            ):
                context_parts.append(
                    HISTORY_LINE.format(
                        turn=start_turn + i,
                        my_action=my_a.value,
                        opp_action=opp_a.value,
                        my_payoff=my_p,
                        opp_payoff=opp_p,
                    )
                )

            my_total = sum(p[0] for p in history_payoffs)
            opp_total = sum(p[1] for p in history_payoffs)
            context_parts.append(
                CUMULATIVE_LINE.format(my_total=my_total, opp_total=opp_total)
            )
        else:
            context_parts.append("This is the first round. No history yet.")

        context = "\n".join(context_parts)
        instruction = INSTRUCTION_PROMPT.format(current_turn=current_turn, t=t)

        return system, context, instruction
