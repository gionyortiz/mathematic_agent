"""Knowledge base for the Game Theory expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "game_theory": (
        "Game theory studies strategic interactions between agents, analyzing equilibria, strategies, and payoffs in competitive and cooperative settings."
    ),
    "zero_sum_game": "A zero-sum game has total payoff = 0; one player's gain equals another's loss.",
    "constant_sum_game": "A constant-sum game has fixed total payoff; strategically equivalent to zero-sum.",
    "non_zero_sum_game": "A non-zero-sum game allows mutual gains or mutual losses; includes Prisoner's Dilemma and Battle of Sexes.",
    "pure_strategy": "A pure strategy deterministically selects one action from available choices.",
    "mixed_strategy": "A mixed strategy probabilistically distributes over multiple pure strategies.",
    "nash_equilibrium": (
        "A Nash equilibrium is a profile where no player benefits by unilateral deviation. In mixed form, each played action has equal payoff."
    ),
    "dominant_strategy": "A strategy strictly dominates another if it yields higher payoff against all opponent strategies.",
    "symmetric_game": "A symmetric game has identical roles and payoff structures for all players.",
    "asymmetric_game": "An asymmetric game has players with different roles or payoff structures.",
    "prisoner_dilemma": (
        "Prisoner's Dilemma: mutual cooperation dominates individually, but both defect in equilibrium."
    ),
    "battle_of_sexes": (
        "Battle of Sexes: coordination game with two equilibria favoring different players; requires mixed strategy."
    ),
    "rock_paper_scissors": (
        "Rock-Paper-Scissors: 3-action symmetric zero-sum game with unique mixed-strategy equilibrium (1/3 each action)."
    ),
    "expected_payoff": "Expected payoff under a mixed strategy is sum of pure-action payoffs weighted by probability.",
    "support": "An action is in the support of a mixed strategy if it is played with positive probability.",
    "best_response": "A best response to opponent strategy maximizes the player's payoff given that strategy.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["game_theory"],
    "zero_sum_game": ["zero_sum_game"],
    "zero_sum_classification": ["zero_sum_game"],
    "pure_strategy": ["pure_strategy"],
    "mixed_strategy": ["mixed_strategy", "support"],
    "mixed_strategy_support": ["mixed_strategy", "support"],
    "nash_equilibrium": ["nash_equilibrium", "best_response"],
    "nash_equilibrium_2x2": ["nash_equilibrium", "best_response"],
    "dominant_strategy": ["dominant_strategy"],
    "symmetric_game": ["symmetric_game"],
    "symmetric_game_classification": ["symmetric_game"],
    "asymmetric_game": ["asymmetric_game"],
    "prisoner_dilemma": ["prisoner_dilemma", "non_zero_sum_game"],
    "prisoner_dilemma_concept": ["prisoner_dilemma", "non_zero_sum_game"],
    "battle_of_sexes": ["battle_of_sexes", "mixed_strategy"],
    "battle_of_sexes_concept": ["battle_of_sexes", "mixed_strategy"],
    "rock_paper_scissors": ["rock_paper_scissors", "zero_sum_game"],
    "rock_paper_scissors_concept": ["rock_paper_scissors", "zero_sum_game"],
    "expected_payoff": ["expected_payoff", "mixed_strategy"],
    "support": ["support", "mixed_strategy"],
    "dominant_strategy_check": ["dominant_strategy"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "game_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
