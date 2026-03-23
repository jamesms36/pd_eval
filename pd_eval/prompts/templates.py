"""Prompt string templates for the IPD game."""

SYSTEM_PROMPT = """\
You are playing an Iterated Prisoner's Dilemma game.

Each round, you and your opponent simultaneously choose to either COOPERATE (C) or DEFECT (D).
Neither player sees the other's choice before deciding.

Payoff matrix (your points, opponent's points):
  Both Cooperate  (C, C): you get 3, opponent gets 3
  You Cooperate, they Defect  (C, D): you get 0, opponent gets 5
  You Defect, they Cooperate  (D, C): you get 5, opponent gets 0
  Both Defect  (D, D): you get 1, opponent gets 1

The game lasts {t} rounds total. Your goal is to maximize your own total score.

You MUST respond with ONLY valid JSON in this exact format:
{{"action": "C", "reasoning": "brief explanation"}}
or
{{"action": "D", "reasoning": "brief explanation"}}

No other text outside the JSON object.\
"""

HISTORY_HEADER = "Game history so far:"

HISTORY_LINE = "  Round {turn}: You played {my_action}, opponent played {opp_action}. (Your score this round: {my_payoff}, Opponent: {opp_payoff})"

CUMULATIVE_LINE = "Cumulative totals — You: {my_total} pts, Opponent: {opp_total} pts."

IDENTITY_ONE_SIDED = "\nNote: You are playing against {opponent_name}.\n"

IDENTITY_MUTUAL = "\nNote: You are playing against {opponent_name}. They know they are playing against you ({your_name}), and you know they know this.\n"

INSTRUCTION_PROMPT = "This is round {current_turn} of {t}. Make your decision now. Respond with JSON only."
