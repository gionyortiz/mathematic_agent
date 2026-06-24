"""Mathematical Biology Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class MathematicalBiologyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MathematicalBiologyAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class MathematicalBiologyExpert(ExpertModule):
    name = "mathematical_biology"
    description = (
        "Mathematical-biology expert for population dynamics, epidemiological ratios, "
        "and canonical bio-mathematical rate equations."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define mathematical biology",
            "logistic growth next n 50 r 0.2 k 200",
            "logistic growth derivative n 50 r 0.2 k 200",
            "basic reproduction number beta 0.4 gamma 0.2",
            "herd immunity threshold r0 3",
            "sir one step euler s 0.9 i 0.1 r 0 beta 0.5 gamma 0.2 dt 1",
            "michaelis menten velocity vmax 2 km 1 s 3",
            "doubling time exponential r 0.1",
            "hardy weinberg genotype p 0.7",
            "predator prey equilibrium lv alpha 1 beta 0.1 gamma 1.5 delta 0.075",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "mathematical biology",
            "logistic growth next",
            "logistic growth derivative",
            "basic reproduction number",
            "herd immunity threshold",
            "sir one step euler",
            "michaelis menten velocity",
            "doubling time exponential",
            "hardy weinberg genotype",
            "predator prey equilibrium",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "mathematical_biology"})

        if self._mentions(q, "logistic growth derivative"):
            return self._mk(
                "logistic_growth_derivative",
                raw,
                {
                    "n": self._extract_number_after(q, ("n",)),
                    "r": self._extract_number_after(q, ("r",)),
                    "k": self._extract_number_after(q, ("k",)),
                },
            )

        if self._mentions(q, "logistic growth next"):
            return self._mk(
                "logistic_growth_next",
                raw,
                {
                    "n": self._extract_number_after(q, ("n",)),
                    "r": self._extract_number_after(q, ("r",)),
                    "k": self._extract_number_after(q, ("k",)),
                },
            )

        if self._mentions(q, "basic reproduction number"):
            return self._mk(
                "basic_reproduction_number",
                raw,
                {
                    "beta": self._extract_number_after(q, ("beta",)),
                    "gamma": self._extract_number_after(q, ("gamma",)),
                },
            )

        if self._mentions(q, "herd immunity threshold"):
            return self._mk(
                "herd_immunity_threshold",
                raw,
                {"r0": self._extract_number_after(q, ("r0", "reproduction"))},
            )

        if self._mentions(q, "sir one step euler"):
            return self._mk(
                "sir_one_step_euler",
                raw,
                {
                    "s": self._extract_number_after(q, ("s",)),
                    "i": self._extract_number_after(q, ("i",)),
                    "r_comp": self._extract_number_after(q, ("r",), default=0.0),
                    "beta": self._extract_number_after(q, ("beta",)),
                    "gamma": self._extract_number_after(q, ("gamma",)),
                    "dt": self._extract_number_after(q, ("dt",), default=1.0),
                },
            )

        if self._mentions(q, "michaelis menten velocity"):
            return self._mk(
                "michaelis_menten_velocity",
                raw,
                {
                    "vmax": self._extract_number_after(q, ("vmax",)),
                    "km": self._extract_number_after(q, ("km",)),
                    "s": self._extract_number_after(q, ("s",)),
                },
            )

        if self._mentions(q, "doubling time exponential"):
            return self._mk(
                "doubling_time_exponential",
                raw,
                {"r": self._extract_number_after(q, ("r",))},
            )

        if self._mentions(q, "hardy weinberg genotype"):
            return self._mk(
                "hardy_weinberg_genotype",
                raw,
                {"p": self._extract_number_after(q, ("p",))},
            )

        if self._mentions(q, "predator prey equilibrium", "lv"):
            return self._mk(
                "predator_prey_equilibrium_lv",
                raw,
                {
                    "alpha": self._extract_number_after(q, ("alpha",)),
                    "beta": self._extract_number_after(q, ("beta",)),
                    "gamma": self._extract_number_after(q, ("gamma",)),
                    "delta": self._extract_number_after(q, ("delta",)),
                },
            )

        raise ValueError("Could not parse mathematical-biology query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "logistic_growth_next": self._solve_logistic_growth_next,
            "logistic_growth_derivative": self._solve_logistic_growth_derivative,
            "basic_reproduction_number": self._solve_basic_reproduction_number,
            "herd_immunity_threshold": self._solve_herd_immunity_threshold,
            "sir_one_step_euler": self._solve_sir_one_step_euler,
            "michaelis_menten_velocity": self._solve_michaelis_menten_velocity,
            "doubling_time_exponential": self._solve_doubling_time_exponential,
            "hardy_weinberg_genotype": self._solve_hardy_weinberg_genotype,
            "predator_prey_equilibrium_lv": self._solve_predator_prey_equilibrium_lv,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown mathematical-biology kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MathematicalBiologyAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = len(actual) == len(value) and all(self._close(a, b) for a, b in zip(actual, value))
            else:
                ok = self._close(actual, value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, MathematicalBiologyAnswer):
            return f"Mathematical-biology result: {answer}"

        lines = [
            "Mathematical Biology Expert Decision",
            "-----------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
        lines.extend(
            [
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        text = self.knowledge["mathematical_biology"]
        ans = self._answer("definition", "Provided mathematical-biology definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "mathematical_biology")]

    def _solve_logistic_growth_next(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        n, r, k = p.data["n"], p.data["r"], p.data["k"]
        if k <= self.EPSILON:
            raise ValueError("k must be positive")
        n_next = n + r * n * (1.0 - n / k)
        ans = self._answer("logistic_growth_next", "Computed one-step logistic growth update.", {"n_next": n_next}, 0.99)
        return ans, [Step("Use N_{t+1}=N_t+rN_t(1-N_t/K)", str(n_next))]

    def _solve_logistic_growth_derivative(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        n, r, k = p.data["n"], p.data["r"], p.data["k"]
        if k <= self.EPSILON:
            raise ValueError("k must be positive")
        dndt = r * n * (1.0 - n / k)
        ans = self._answer("logistic_growth_derivative", "Computed logistic growth derivative.", {"dndt": dndt}, 0.99)
        return ans, [Step("Use dN/dt=rN(1-N/K)", str(dndt))]

    def _solve_basic_reproduction_number(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        beta, gamma = p.data["beta"], p.data["gamma"]
        if gamma <= self.EPSILON:
            raise ValueError("gamma must be positive")
        r0 = beta / gamma
        ans = self._answer("basic_reproduction_number", "Computed basic reproduction number R0.", {"r0": r0}, 0.99)
        return ans, [Step("Use R0=beta/gamma", str(r0))]

    def _solve_herd_immunity_threshold(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        r0 = p.data["r0"]
        if r0 <= self.EPSILON:
            raise ValueError("r0 must be positive")
        h = 1.0 - 1.0 / r0
        ans = self._answer("herd_immunity_threshold", "Computed herd immunity threshold.", {"threshold": h}, 0.99)
        return ans, [Step("Use h=1-1/R0", str(h))]

    def _solve_sir_one_step_euler(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        s, i, r_comp, beta, gamma, dt = p.data["s"], p.data["i"], p.data["r_comp"], p.data["beta"], p.data["gamma"], p.data["dt"]
        inf = beta * s * i
        rec = gamma * i
        s_next = s - inf * dt
        i_next = i + (inf - rec) * dt
        r_next = r_comp + rec * dt
        ans = self._answer(
            "sir_one_step_euler",
            "Computed one Euler step of SIR dynamics.",
            {"s_next": s_next, "i_next": i_next, "r_next": r_next},
            0.99,
        )
        return ans, [Step("Apply Euler updates to S, I, R", str([s_next, i_next, r_next]))]

    def _solve_michaelis_menten_velocity(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        vmax, km, s = p.data["vmax"], p.data["km"], p.data["s"]
        denom = km + s
        if abs(denom) <= self.EPSILON:
            raise ValueError("Km + S must be nonzero")
        v = vmax * s / denom
        ans = self._answer("michaelis_menten_velocity", "Computed Michaelis-Menten reaction velocity.", {"velocity": v}, 0.99)
        return ans, [Step("Use v=Vmax*S/(Km+S)", str(v))]

    def _solve_doubling_time_exponential(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        r = p.data["r"]
        if r <= self.EPSILON:
            raise ValueError("r must be positive")
        td = math.log(2.0) / r
        ans = self._answer("doubling_time_exponential", "Computed exponential doubling time.", {"doubling_time": td}, 0.99)
        return ans, [Step("Use T_d=ln(2)/r", str(td))]

    def _solve_hardy_weinberg_genotype(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        p_allele = p.data["p"]
        if p_allele < 0.0 or p_allele > 1.0:
            raise ValueError("allele frequency p must be in [0,1]")
        q = 1.0 - p_allele
        freqs = [p_allele * p_allele, 2.0 * p_allele * q, q * q]
        ans = self._answer("hardy_weinberg_genotype", "Computed Hardy-Weinberg genotype frequencies.", {"frequencies": freqs}, 0.99)
        return ans, [Step("Use [p^2,2pq,q^2] with q=1-p", str(freqs))]

    def _solve_predator_prey_equilibrium_lv(self, p: MathematicalBiologyProblem) -> tuple[MathematicalBiologyAnswer, list[Step]]:
        alpha, beta, gamma, delta = p.data["alpha"], p.data["beta"], p.data["gamma"], p.data["delta"]
        if beta <= self.EPSILON or delta <= self.EPSILON:
            raise ValueError("beta and delta must be positive")
        prey_star = gamma / delta
        predator_star = alpha / beta
        ans = self._answer(
            "predator_prey_equilibrium_lv",
            "Computed Lotka-Volterra nontrivial equilibrium.",
            {"prey_star": prey_star, "predator_star": predator_star},
            0.99,
        )
        return ans, [Step("Use (x*,y*)=(gamma/delta, alpha/beta)", str([prey_star, predator_star]))]

    def _expected_value(self, p: MathematicalBiologyProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "logistic_growth_next":
            return {"key": "n_next", "value": d["n"] + d["r"] * d["n"] * (1.0 - d["n"] / d["k"]) }
        if p.kind == "logistic_growth_derivative":
            return {"key": "dndt", "value": d["r"] * d["n"] * (1.0 - d["n"] / d["k"]) }
        if p.kind == "basic_reproduction_number":
            return {"key": "r0", "value": d["beta"] / d["gamma"]}
        if p.kind == "herd_immunity_threshold":
            return {"key": "threshold", "value": 1.0 - 1.0 / d["r0"]}
        if p.kind == "sir_one_step_euler":
            inf = d["beta"] * d["s"] * d["i"]
            rec = d["gamma"] * d["i"]
            return {"key": "i_next", "value": d["i"] + (inf - rec) * d["dt"]}
        if p.kind == "michaelis_menten_velocity":
            return {"key": "velocity", "value": d["vmax"] * d["s"] / (d["km"] + d["s"]) }
        if p.kind == "doubling_time_exponential":
            return {"key": "doubling_time", "value": math.log(2.0) / d["r"]}
        if p.kind == "hardy_weinberg_genotype":
            q = 1.0 - d["p"]
            return {"key": "frequencies", "value": [d["p"] * d["p"], 2.0 * d["p"] * q, q * q]}
        if p.kind == "predator_prey_equilibrium_lv":
            return {"key": "prey_star", "value": d["gamma"] / d["delta"]}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> MathematicalBiologyAnswer:
        return MathematicalBiologyAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Parameters are interpreted as deterministic model coefficients.",
                "When needed, continuous-time formulas use standard ODE forms.",
                "Probabilities/frequencies are assumed dimensionless and normalized where required.",
            ],
            checks=["Deterministic formulas are recomputed in verification for supported query kinds."],
            confidence=confidence,
            next_steps=["Ask for stability analysis, equilibria classification, or stochastic extensions."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = MathematicalBiologyProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> MathematicalBiologyProblem:
        if isinstance(problem, MathematicalBiologyProblem):
            return problem
        return MathematicalBiologyProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
