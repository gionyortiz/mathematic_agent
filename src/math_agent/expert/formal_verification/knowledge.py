"""Knowledge base for the Formal Verification expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "formal_verification": (
        "Formal verification proves or refutes system properties using mathematically precise models, "
        "logical proof obligations, and algorithmic decision procedures."
    ),
    "implication": "Logical implication P -> Q is false only when P is true and Q is false.",
    "equivalence": "Logical equivalence P <-> Q holds exactly when both propositions have equal truth value.",
    "invariant": "An invariant must hold in initial states and be preserved by all transitions.",
    "induction": "Standard induction requires base-case validity and preservation from n to n+1.",
    "k_induction": "k-induction extends induction to windows of k states and often needs strengthening lemmas.",
    "ltl": "Linear Temporal Logic over finite traces approximates temporal behavior with sequence-based semantics.",
    "ltl_eventually": "LTL eventually F p holds when p is true at least once in the trace.",
    "ltl_globally": "LTL globally G p holds when p remains true for every trace position.",
    "ltl_until": "p U q holds when q eventually becomes true and p holds at every earlier step.",
    "ctl": "Computation Tree Logic reasons over branching paths using path quantifiers (A/E).",
    "state_space": "Reachable-state counts must not exceed total modeled states.",
    "proof_obligations": "Verification workflows generate obligations that must all be discharged for completion.",
    "counterexample": "Counterexamples witness property failure and can be constrained by search depth bounds.",
    "bmc": "Bounded Model Checking searches bounded execution prefixes for violations.",
    "ranking_function": "Ranking functions prove termination by strict descent in a well-founded domain.",
    "deadlock": "Deadlock states have no outgoing transitions under the modeled transition relation.",
    "transition_totality": "Total transition relations define at least one successor for every state-input pair.",
    "determinism": "Determinism requires at most one successor per state-input pair.",
    "bisimulation": "Bisimulation pairs systems with symmetric step-matching behavior.",
    "assume_guarantee": "Assume-guarantee reasoning composes component proofs via environment assumptions.",
    "hoare_logic": "Hoare logic uses assertions around programs and rules like consequence, sequencing, and loop invariants.",
    "safety": "Safety properties assert that bad states are never reached.",
    "liveness": "Liveness properties assert that good events eventually occur.",
    "fairness": "Fairness constraints avoid unrealistic starvation by requiring recurring enabled actions to progress.",
    "simulation_relation": "Simulation relations establish forward behavioral inclusion between transition systems.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["formal_verification"],
    "logical_implication": ["implication", "formal_verification"],
    "logical_equivalence": ["equivalence", "formal_verification"],
    "invariant_check": ["invariant", "formal_verification"],
    "induction_validity": ["induction", "formal_verification"],
    "k_induction_validity": ["k_induction", "induction"],
    "ltl_eventually_check": ["ltl_eventually", "ltl"],
    "ltl_globally_check": ["ltl_globally", "ltl"],
    "ltl_until_check": ["ltl_until", "ltl"],
    "ctl_ex_check": ["ctl", "formal_verification"],
    "ctl_ax_check": ["ctl", "formal_verification"],
    "state_space_bound": ["state_space", "formal_verification"],
    "proof_obligation_completion": ["proof_obligations", "formal_verification"],
    "counterexample_within_bound": ["counterexample", "bmc"],
    "bmc_bug_depth": ["bmc", "counterexample"],
    "ranking_function_decrease": ["ranking_function", "formal_verification"],
    "deadlock_presence": ["deadlock", "transition_totality"],
    "transition_totality": ["transition_totality", "formal_verification"],
    "deterministic_transition_relation": ["determinism", "formal_verification"],
    "bisimulation_candidate": ["bisimulation", "simulation_relation"],
    "assume_guarantee_rule": ["assume_guarantee", "formal_verification"],
    "hoare_consequence_rule": ["hoare_logic", "formal_verification"],
    "safety_violation_trace": ["safety", "counterexample"],
    "liveness_witness": ["liveness", "formal_verification"],
    "fairness_check": ["fairness", "liveness"],
    "simulation_relation_check": ["simulation_relation", "formal_verification"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "formal_verification"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]