"""Biomathematics Expert Agent.

Complete biomathematics reasoning subsystem.

Handles:
- exponential population growth
- logistic growth
- carrying capacity
- doubling time
- half-life decay
- birth-death balance
- basic SIR epidemic model
- reproduction number R0
- herd immunity threshold
- predator-prey Lotka-Volterra equilibrium
- Michaelis-Menten enzyme kinetics
- drug concentration decay
- tumor growth approximation
- population density
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class BiomathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class BiomathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class BiomathematicsExpert(ExpertModule):
    name = "biomathematics"
    description = (
        "Biomathematics expert for population growth, logistic growth, carrying capacity, "
        "doubling time, half-life, epidemiology, SIR basics, R0, herd immunity, "
        "predator-prey equilibria, enzyme kinetics, biological decay, and density models."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "exponential growth initial 100 rate 0.05 time 10",
            "logistic growth initial 100 rate 0.1 carrying capacity 1000 time 20",
            "doubling time rate 0.05",
            "half life decay rate 0.02",
            "birth death growth birth rate 0.04 death rate 0.01 population 1000",
            "sir r0 beta 0.3 gamma 0.1",
            "herd immunity r0 3",
            "sir step s 990 i 10 r 0 beta 0.3 gamma 0.1 population 1000 dt 1",
            "predator prey equilibrium alpha 1 beta 0.1 delta 0.075 gamma 1.5",
            "michaelis menten vmax 100 substrate 5 km 2",
            "drug concentration initial 100 half life 6 time 12",
            "tumor exponential initial 1.2 rate 0.03 time 30",
            "population density population 10000 area 250",
            "define biomathematics",
            "define logistic growth",
            "define sir model",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "biomathematics",
            "mathematical biology",
            "population growth",
            "exponential growth",
            "logistic growth",
            "carrying capacity",
            "doubling time",
            "half life",
            "half-life",
            "birth death",
            "sir",
            "epidemic",
            "epidemiology",
            "r0",
            "reproduction number",
            "herd immunity",
            "predator prey",
            "lotka volterra",
            "michaelis menten",
            "enzyme kinetics",
            "drug concentration",
            "tumor",
            "population density",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return BiomathematicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "logistic growth"):
            return BiomathematicsProblem(
                kind="logistic_growth",
                raw_query=raw,
                data={
                    "initial": self._extract_number_after(q, ("initial", "p0")),
                    "rate": self._extract_rate_after(q, ("rate", "r")),
                    "carrying_capacity": self._extract_number_after(q, ("carrying capacity", "capacity", "k")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "exponential growth"):
            return BiomathematicsProblem(
                kind="exponential_growth",
                raw_query=raw,
                data={
                    "initial": self._extract_number_after(q, ("initial", "p0")),
                    "rate": self._extract_rate_after(q, ("rate", "r")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "doubling time"):
            return BiomathematicsProblem(
                kind="doubling_time",
                raw_query=raw,
                data={"rate": self._extract_rate_after(q, ("rate", "r"))},
            ).__dict__

        if self._mentions(q, "drug concentration"):
            return BiomathematicsProblem(
                kind="drug_concentration_half_life",
                raw_query=raw,
                data={
                    "initial": self._extract_number_after(q, ("initial", "c0")),
                    "half_life": self._extract_number_after(q, ("half life", "half-life")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "half life", "half-life"):
            return BiomathematicsProblem(
                kind="half_life_from_decay_rate",
                raw_query=raw,
                data={"decay_rate": self._extract_rate_after(q, ("decay rate", "rate", "lambda"))},
            ).__dict__

        if self._mentions(q, "birth death"):
            return BiomathematicsProblem(
                kind="birth_death_growth",
                raw_query=raw,
                data={
                    "birth_rate": self._extract_rate_after(q, ("birth rate", "birth")),
                    "death_rate": self._extract_rate_after(q, ("death rate", "death")),
                    "population": self._extract_number_after(q, ("population", "n")),
                },
            ).__dict__

        if self._mentions(q, "sir r0", "r0 beta", "reproduction number"):
            return BiomathematicsProblem(
                kind="sir_r0",
                raw_query=raw,
                data={
                    "beta": self._extract_number_after(q, ("beta",)),
                    "gamma": self._extract_number_after(q, ("gamma",)),
                },
            ).__dict__

        if self._mentions(q, "herd immunity"):
            return BiomathematicsProblem(
                kind="herd_immunity_threshold",
                raw_query=raw,
                data={"r0": self._extract_number_after(q, ("r0",))},
            ).__dict__

        if self._mentions(q, "sir step"):
            return BiomathematicsProblem(
                kind="sir_one_step",
                raw_query=raw,
                data={
                    "s": self._extract_number_after(q, ("s",)),
                    "i": self._extract_number_after(q, ("i",)),
                    "r": self._extract_number_after(q, ("r",)),
                    "beta": self._extract_number_after(q, ("beta",)),
                    "gamma": self._extract_number_after(q, ("gamma",)),
                    "population": self._extract_number_after(q, ("population", "n")),
                    "dt": self._extract_number_after(q, ("dt",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "predator prey", "lotka volterra"):
            return BiomathematicsProblem(
                kind="lotka_volterra_equilibrium",
                raw_query=raw,
                data={
                    "alpha": self._extract_number_after(q, ("alpha",)),
                    "beta": self._extract_number_after(q, ("beta",)),
                    "delta": self._extract_number_after(q, ("delta",)),
                    "gamma": self._extract_number_after(q, ("gamma",)),
                },
            ).__dict__

        if self._mentions(q, "michaelis menten", "enzyme kinetics"):
            return BiomathematicsProblem(
                kind="michaelis_menten_rate",
                raw_query=raw,
                data={
                    "vmax": self._extract_number_after(q, ("vmax", "v max")),
                    "substrate": self._extract_number_after(q, ("substrate", "s")),
                    "km": self._extract_number_after(q, ("km", "k m")),
                },
            ).__dict__

        if self._mentions(q, "tumor exponential"):
            return BiomathematicsProblem(
                kind="tumor_exponential_growth",
                raw_query=raw,
                data={
                    "initial": self._extract_number_after(q, ("initial", "v0", "volume")),
                    "rate": self._extract_rate_after(q, ("rate", "r")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "population density"):
            return BiomathematicsProblem(
                kind="population_density",
                raw_query=raw,
                data={
                    "population": self._extract_number_after(q, ("population", "n")),
                    "area": self._extract_number_after(q, ("area", "a")),
                },
            ).__dict__

        raise ValueError("Could not parse biomathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "exponential_growth": self._solve_exponential_growth,
            "logistic_growth": self._solve_logistic_growth,
            "doubling_time": self._solve_doubling_time,
            "half_life_from_decay_rate": self._solve_half_life,
            "birth_death_growth": self._solve_birth_death_growth,
            "sir_r0": self._solve_sir_r0,
            "herd_immunity_threshold": self._solve_herd_immunity,
            "sir_one_step": self._solve_sir_one_step,
            "lotka_volterra_equilibrium": self._solve_lotka_volterra_equilibrium,
            "michaelis_menten_rate": self._solve_michaelis_menten,
            "drug_concentration_half_life": self._solve_drug_concentration,
            "tumor_exponential_growth": self._solve_tumor_growth,
            "population_density": self._solve_population_density,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown biomathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, BiomathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            ok = self._close(answer.result[key], value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, BiomathematicsAnswer):
            return f"Biomathematics result: {answer}"

        lines = [
            "Biomathematics Expert Decision",
            "------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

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

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("biomathematics"))

        answer = BiomathematicsAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual biomathematics query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for growth, SIR, enzyme kinetics, predator-prey, or biological decay calculations."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_exponential_growth(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        p0 = self._nonnegative(p.data["initial"], "initial")
        r = p.data["rate"]
        t = p.data["time"]
        value = p0 * math.exp(r * t)

        answer = self._answer(
            "exponential_growth",
            "Computed continuous biological exponential growth.",
            {"population": value, "initial": p0, "rate": r, "time": t},
            0.99,
        )
        return answer, [Step("Apply N(t)=N0e^(rt)", str(value))]

    def _solve_logistic_growth(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        p0 = self._positive(p.data["initial"], "initial")
        r = p.data["rate"]
        k = self._positive(p.data["carrying_capacity"], "carrying capacity")
        t = p.data["time"]

        value = k / (1 + ((k - p0) / p0) * math.exp(-r * t))

        answer = self._answer(
            "logistic_growth",
            "Computed logistic growth with carrying capacity.",
            {"population": value, "initial": p0, "rate": r, "carrying_capacity": k, "time": t},
            0.99,
        )
        return answer, [Step("Apply logistic model", str(value))]

    def _solve_doubling_time(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        r = self._positive(p.data["rate"], "growth rate")
        doubling_time = math.log(2) / r

        answer = self._answer(
            "doubling_time",
            "Computed doubling time from exponential growth rate.",
            {"doubling_time": doubling_time},
            0.99,
        )
        return answer, [Step("Use T_double=ln(2)/r", str(doubling_time))]

    def _solve_half_life(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        decay_rate = self._positive(p.data["decay_rate"], "decay rate")
        half_life = math.log(2) / decay_rate

        answer = self._answer(
            "half_life",
            "Computed half-life from decay rate.",
            {"half_life": half_life},
            0.99,
        )
        return answer, [Step("Use T_half=ln(2)/lambda", str(half_life))]

    def _solve_birth_death_growth(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        birth = p.data["birth_rate"]
        death = p.data["death_rate"]
        population = self._nonnegative(p.data["population"], "population")
        net_rate = birth - death
        change_rate = net_rate * population

        answer = self._answer(
            "birth_death_growth",
            "Computed net population change rate from birth and death rates.",
            {"net_rate": net_rate, "population_change_rate": change_rate},
            0.99,
        )
        return answer, [Step("Use dN/dt=(b-d)N", str(change_rate))]

    def _solve_sir_r0(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        beta = self._positive(p.data["beta"], "beta")
        gamma = self._positive(p.data["gamma"], "gamma")
        r0 = beta / gamma

        answer = self._answer(
            "sir_r0",
            "Computed basic reproduction number for SIR model.",
            {"r0": r0, "beta": beta, "gamma": gamma},
            0.99,
        )
        return answer, [Step("Use R0=beta/gamma", str(r0))]

    def _solve_herd_immunity(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        r0 = self._positive(p.data["r0"], "R0")
        threshold = 1 - 1 / r0 if r0 > 1 else 0.0

        answer = self._answer(
            "herd_immunity_threshold",
            "Computed herd-immunity threshold.",
            {"threshold": threshold, "percentage": threshold * 100},
            0.98,
        )
        return answer, [Step("Use HIT=1-1/R0", str(threshold))]

    def _solve_sir_one_step(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        s = self._nonnegative(p.data["s"], "S")
        i = self._nonnegative(p.data["i"], "I")
        r = self._nonnegative(p.data["r"], "R")
        beta = self._positive(p.data["beta"], "beta")
        gamma = self._positive(p.data["gamma"], "gamma")
        n = self._positive(p.data["population"], "population")
        dt = self._positive(p.data["dt"], "dt")

        d_s = -beta * s * i / n
        d_i = beta * s * i / n - gamma * i
        d_r = gamma * i

        s_next = s + d_s * dt
        i_next = i + d_i * dt
        r_next = r + d_r * dt

        answer = self._answer(
            "sir_one_step",
            "Computed one Euler step of the SIR epidemic model.",
            {
                "dS_dt": d_s,
                "dI_dt": d_i,
                "dR_dt": d_r,
                "S_next": s_next,
                "I_next": i_next,
                "R_next": r_next,
            },
            0.97,
        )
        return answer, [Step("Apply SIR differential equations for one step", f"S={s_next}, I={i_next}, R={r_next}")]

    def _solve_lotka_volterra_equilibrium(
        self, p: BiomathematicsProblem
    ) -> tuple[BiomathematicsAnswer, list[Step]]:
        alpha = self._positive(p.data["alpha"], "alpha")
        beta = self._positive(p.data["beta"], "beta")
        delta = self._positive(p.data["delta"], "delta")
        gamma = self._positive(p.data["gamma"], "gamma")

        prey_equilibrium = gamma / delta
        predator_equilibrium = alpha / beta

        answer = self._answer(
            "lotka_volterra_equilibrium",
            "Computed nonzero predator-prey equilibrium.",
            {"prey_equilibrium": prey_equilibrium, "predator_equilibrium": predator_equilibrium},
            0.98,
        )
        return answer, [
            Step("Use x*=gamma/delta, y*=alpha/beta", f"x={prey_equilibrium}, y={predator_equilibrium}")
        ]

    def _solve_michaelis_menten(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        vmax = self._positive(p.data["vmax"], "Vmax")
        substrate = self._nonnegative(p.data["substrate"], "substrate")
        km = self._positive(p.data["km"], "Km")

        rate = vmax * substrate / (km + substrate)

        answer = self._answer(
            "michaelis_menten_rate",
            "Computed enzyme reaction velocity using Michaelis-Menten equation.",
            {"rate": rate, "vmax": vmax, "substrate": substrate, "km": km},
            0.99,
        )
        return answer, [Step("Use v=Vmax*S/(Km+S)", str(rate))]

    def _solve_drug_concentration(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        c0 = self._nonnegative(p.data["initial"], "initial concentration")
        half_life = self._positive(p.data["half_life"], "half life")
        time = self._nonnegative(p.data["time"], "time")

        concentration = c0 * (0.5 ** (time / half_life))

        answer = self._answer(
            "drug_concentration_decay",
            "Computed drug concentration after half-life decay.",
            {"concentration": concentration, "initial": c0, "half_life": half_life, "time": time},
            0.99,
        )
        return answer, [Step("Use C=C0(1/2)^(t/T_half)", str(concentration))]

    def _solve_tumor_growth(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        initial = self._nonnegative(p.data["initial"], "initial")
        rate = p.data["rate"]
        time = p.data["time"]
        value = initial * math.exp(rate * time)

        answer = self._answer(
            "tumor_exponential_growth",
            "Computed simplified exponential tumor growth.",
            {"tumor_size": value, "initial": initial, "rate": rate, "time": time},
            0.90,
        )
        return answer, [Step("Apply V=V0e^(rt)", str(value))]

    def _solve_population_density(self, p: BiomathematicsProblem) -> tuple[BiomathematicsAnswer, list[Step]]:
        population = self._nonnegative(p.data["population"], "population")
        area = self._positive(p.data["area"], "area")
        density = population / area

        answer = self._answer(
            "population_density",
            "Computed population density.",
            {"density": density, "population": population, "area": area},
            0.99,
        )
        return answer, [Step("Use density=population/area", str(density))]

    def _expected_value(self, p: BiomathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "exponential_growth":
            return {"key": "population", "value": d["initial"] * math.exp(d["rate"] * d["time"])}

        if p.kind == "logistic_growth":
            p0, r, k, t = d["initial"], d["rate"], d["carrying_capacity"], d["time"]
            return {"key": "population", "value": k / (1 + ((k - p0) / p0) * math.exp(-r * t))}

        if p.kind == "doubling_time":
            return {"key": "doubling_time", "value": math.log(2) / d["rate"]}

        if p.kind == "half_life_from_decay_rate":
            return {"key": "half_life", "value": math.log(2) / d["decay_rate"]}

        if p.kind == "birth_death_growth":
            return {"key": "population_change_rate", "value": (d["birth_rate"] - d["death_rate"]) * d["population"]}

        if p.kind == "sir_r0":
            return {"key": "r0", "value": d["beta"] / d["gamma"]}

        if p.kind == "herd_immunity_threshold":
            return {"key": "threshold", "value": 1 - 1 / d["r0"] if d["r0"] > 1 else 0.0}

        if p.kind == "sir_one_step":
            s, i, n = d["s"], d["i"], d["population"]
            beta, gamma, dt = d["beta"], d["gamma"], d["dt"]
            d_i = beta * s * i / n - gamma * i
            return {"key": "I_next", "value": i + d_i * dt}

        if p.kind == "lotka_volterra_equilibrium":
            return {"key": "prey_equilibrium", "value": d["gamma"] / d["delta"]}

        if p.kind == "michaelis_menten_rate":
            return {"key": "rate", "value": d["vmax"] * d["substrate"] / (d["km"] + d["substrate"])}

        if p.kind == "drug_concentration_half_life":
            return {"key": "concentration", "value": d["initial"] * (0.5 ** (d["time"] / d["half_life"]))}

        if p.kind == "tumor_exponential_growth":
            return {"key": "tumor_size", "value": d["initial"] * math.exp(d["rate"] * d["time"])}

        if p.kind == "population_density":
            return {"key": "density", "value": d["population"] / d["area"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> BiomathematicsAnswer:
        return BiomathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Biological systems are simplified into mathematical models.",
                "Rates are assumed compatible with the time unit.",
                "Environmental stochasticity and individual variation are ignored unless specified.",
            ],
            checks=["Result is recomputed independently during verification."],
            confidence=confidence,
            next_steps=["Ask for simulation, parameter sweep, stability check, or uncertainty analysis."],
        )

    def _coerce(self, problem: dict[str, Any]) -> BiomathematicsProblem:
        if isinstance(problem, BiomathematicsProblem):
            return problem
        return BiomathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _nonnegative(value: float, name: str) -> float:
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("half-life", "half life")
            .replace("lotka-volterra", "lotka volterra")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(
        query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_rate_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            percent_pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)%"
            match = re.search(percent_pattern, query)
            if match:
                return float(match.group(1)) / 100.0

            value_pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(value_pattern, query)
            if match:
                value = float(match.group(1))
                return value / 100.0 if abs(value) > 1 else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract rate after anchors {anchors}.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "biomathematics": "biomathematics",
            "mathematical biology": "mathematical_biology",
            "logistic growth": "logistic_growth",
            "exponential growth": "exponential_growth",
            "sir model": "sir_model",
            "r0": "basic_reproduction_number",
            "herd immunity": "herd_immunity",
            "predator prey": "predator_prey_model",
            "lotka volterra": "lotka_volterra",
            "michaelis menten": "michaelis_menten",
            "enzyme kinetics": "enzyme_kinetics",
            "population density": "population_density",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "biomathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
