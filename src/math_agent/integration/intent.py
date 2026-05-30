"""Richer natural-language intent classification.

Upgrades the single-keyword router into a layered classifier that:
  1. Splits compound requests on connectors ("then", "and then", ";", ",").
  2. Scores each clause against every module's keyword grammar.
  3. Returns an *ordered list* of intents so the agent can answer
     compound questions like "find the eigenvalues, then use them in the ODE".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

# module -> weighted keyword grammar. Longer/more specific phrases score higher.
_GRAMMAR: Dict[str, Dict[str, float]] = {
    "orbital_mechanics": {
        "reentry": 3, "re-entry": 3, "hohmann": 3, "transfer orbit": 3,
        "orbital velocity": 3, "escape velocity": 3, "launch window": 3,
        "rendezvous": 3, "orbit": 2, "orbital": 2, "kepler": 2, "apoapsis": 2,
        "periapsis": 2, "propagate": 2, "trajectory": 1,
    },
    "rsa": {
        "rsa": 3, "public key": 3, "private key": 3, "encrypt": 2,
        "decrypt": 2, "sign": 1, "cipher": 2,
    },
    "number_theory": {
        "miller-rabin": 3, "modular inverse": 3, "mod inverse": 3,
        "factoriz": 2, "prime": 2, "gcd": 2, "lcm": 2, "totient": 2,
        "congruence": 2, "modular": 1,
    },
    "numerical_methods": {
        "euler's method": 3, "euler method": 3, "runge-kutta": 3, "runge kutta": 3,
        "rk4": 3, "verlet": 3, "numerical integration": 2, "numerical": 1,
    },
    "differential_equations": {
        "differential equation": 3, "ode": 2, "dy/dx": 2, "y''": 2, "y'": 1,
        "solve the ode": 3,
    },
    "calculus": {
        "derivative": 3, "differentiate": 3, "integral": 3, "integrate": 3,
        "limit": 2, "gradient": 2, "taylor": 2,
    },
    "linear_algebra": {
        "eigenvalue": 3, "eigenvector": 3, "determinant": 3, "matrix": 2,
        "linear system": 3, "inverse": 1, "vector": 1, "svd": 3, "dot product": 2,
    },
    "combinatorics": {
        "permutation": 3, "combination": 3, "factorial": 2, "partition": 2,
        "how many ways": 3, "binomial": 2,
    },
    "probability": {
        "bayes": 3, "probability": 2, "distribution": 2, "expected value": 3,
        "likelihood": 2, "variance": 1,
    },
    "statistics": {
        "regression": 3, "hypothesis": 3, "t-test": 3, "curve fit": 3,
        "standard deviation": 3, "mean": 1, "median": 2, "describe": 1,
    },
    "analytic_geometry": {
        "conic": 3, "ellipse": 2, "parabola": 2, "hyperbola": 2,
        "coordinate transform": 3, "rotate": 1,
    },
    "topology": {
        "euler characteristic": 3, "homeomorph": 3, "genus": 2, "betti": 3,
        "continuous": 2, "topolog": 2,
    },
    "geometry": {
        "distance": 2, "polygon": 2, "area": 2, "circle": 2, "sphere": 2,
        "triangle": 2, "angle": 1,
    },
    "algebra": {
        "solve": 2, "factor": 2, "simplify": 2, "expand": 2, "equation": 2,
    },
    "arithmetic": {
        "evaluate": 2, "compute": 1, "calculate": 1,
    },
}

_CONNECTORS = re.compile(r"\b(?:and then|then|after that|next|;|,|\band\b)\b", re.IGNORECASE)


@dataclass
class Intent:
    module: str
    clause: str
    confidence: float


@dataclass
class IntentPlan:
    intents: List[Intent] = field(default_factory=list)

    @property
    def is_compound(self) -> bool:
        return len(self.intents) > 1

    def as_dict(self) -> dict:
        return {
            "compound": self.is_compound,
            "steps": [
                {"module": i.module, "clause": i.clause, "confidence": round(i.confidence, 2)}
                for i in self.intents
            ],
        }


class IntentClassifier:
    """Score-based, multi-intent natural-language classifier."""

    def _score_clause(self, clause: str) -> Intent:
        text = clause.lower()
        best_module = "arithmetic"
        best_score = 0.0
        for module, grammar in _GRAMMAR.items():
            score = sum(weight for phrase, weight in grammar.items() if phrase in text)
            if score > best_score:
                best_score, best_module = score, module
        # Fallback: a bare arithmetic expression.
        if best_score == 0 and re.search(r"[0-9].*[+\-*/^].*[0-9]", text):
            best_module, best_score = "arithmetic", 1.0
        confidence = min(1.0, best_score / 4.0) if best_score else 0.2
        return Intent(module=best_module, clause=clause.strip(), confidence=confidence)

    def classify(self, query: str) -> IntentPlan:
        raw_clauses = [c for c in _CONNECTORS.split(query) if c and c.strip()]
        # Drop the connector tokens themselves.
        clauses = [c for c in raw_clauses if not _CONNECTORS.fullmatch(c.strip())]
        if not clauses:
            clauses = [query]
        intents = [self._score_clause(c) for c in clauses]
        # Merge adjacent duplicates that classify to the same module.
        merged: List[Intent] = []
        for intent in intents:
            if merged and merged[-1].module == intent.module:
                merged[-1].clause = f"{merged[-1].clause}; {intent.clause}"
            else:
                merged.append(intent)
        return IntentPlan(intents=merged)
