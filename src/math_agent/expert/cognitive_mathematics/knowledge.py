"""Knowledge base for the Cognitive Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "cognitive_mathematics": (
        "Cognitive mathematics models reasoning, memory, attention, and decisions "
        "with explicit quantitative structures."
    ),
    "cognitive_load": (
        "Cognitive load models mental effort using intrinsic, extraneous, and germane components."
    ),
    "working_memory": (
        "Working memory capacity is limited and can be represented through chunk-based approximations."
    ),
    "attention_weighting": (
        "Attention weighting distributes finite processing resources across competing stimuli."
    ),
    "decision_probability": (
        "Softmax maps utility-like scores to probabilistic choices using a temperature parameter."
    ),
    "utility_theory": (
        "Utility models preferences and supports expected-value decision rules under uncertainty."
    ),
    "bayesian_belief_update": (
        "Bayesian update combines prior belief and evidence likelihood into posterior belief."
    ),
    "similarity_metrics": (
        "Cosine similarity compares vector representations by angle rather than magnitude."
    ),
    "forgetting_curve": (
        "A basic forgetting curve uses exponential retention decay over time."
    ),
    "human_ai_cognitive_modeling": (
        "Human/AI cognitive modeling links interpretable cognitive variables with computational systems."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["cognitive_mathematics", "human_ai_cognitive_modeling"],
    "cognitive_load_score": ["cognitive_load"],
    "working_memory_capacity": ["working_memory"],
    "attention_weighting": ["attention_weighting", "decision_probability"],
    "softmax_decision_probabilities": ["decision_probability", "utility_theory"],
    "utility_choice": ["utility_theory"],
    "expected_utility": ["utility_theory"],
    "bayesian_belief_update": ["bayesian_belief_update"],
    "cosine_similarity": ["similarity_metrics"],
    "forgetting_retention": ["forgetting_curve", "working_memory"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "cognitive_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
