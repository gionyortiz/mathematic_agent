"""Applied Mathematics Expert Agent.

Complete applied-mathematics reasoning subsystem.

Handles:
- unit-rate modeling
- proportional models
- linear models
- exponential growth/decay
- compound interest
- optimization basics
- dimensional analysis
- error propagation
- engineering safety factor
- work, power, energy
- force and acceleration
- density, mass, volume
- heat-transfer basics
- fluid-flow basics
- population growth
- project feasibility math
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AppliedMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AppliedMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AppliedMathematicsExpert(ExpertModule):
    name = "applied_mathematics"
    description = (
        "Applied mathematics expert for engineering formulas, modeling, "
        "optimization, dimensional analysis, safety factors, error propagation, "
        "energy, work, power, force, density, heat transfer, and growth models."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "linear model slope 3 intercept 5 x 10",
            "proportional model k 4 x 12",
            "exponential growth initial 100 rate 0.05 time 10",
            "exponential decay initial 100 rate 0.05 time 10",
            "compound interest principal 1000 rate 5% years 10",
            "safety factor strength 500 load 125",
            "force mass 10 acceleration 9.8",
            "work force 100 distance 20",
            "power work 2000 time 10",
            "kinetic energy mass 5 velocity 12",
            "potential energy mass 10 gravity 9.8 height 20",
            "density mass 100 volume 25",
            "heat transfer q k 200 area 2 deltaT 50 thickness 0.1",
            "flow rate area 0.5 velocity 3",
            "percent error measured 98 actual 100",
            "error propagation product a 10 da 0.1 b 20 db 0.5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "applied mathematics",
            "engineering math",
            "model",
            "linear model",
            "proportional model",
            "exponential growth",
            "exponential decay",
            "compound interest",
            "optimization",
            "dimensional analysis",
            "safety factor",
            "force",
            "work",
            "power",
            "energy",
            "kinetic energy",
            "potential energy",
            "density",
            "heat transfer",
            "flow rate",
            "percent error",
            "error propagation",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "linear model"):
            return AppliedMathematicsProblem(
                kind="linear_model",
                raw_query=raw,
                data={
                    "slope": self._extract_number_after(q, ("slope", "m")),
                    "intercept": self._extract_number_after(q, ("intercept", "b")),
                    "x": self._extract_number_after(q, ("x",)),
                },
            ).__dict__

        if self._mentions(q, "proportional model"):
            return AppliedMathematicsProblem(
                kind="proportional_model",
                raw_query=raw,
                data={
                    "k": self._extract_number_after(q, ("k", "constant")),
                    "x": self._extract_number_after(q, ("x",)),
                },
            ).__dict__

        if self._mentions(q, "exponential growth"):
            return AppliedMathematicsProblem(
                kind="exponential_growth",
                raw_query=raw,
                data={
                    "initial": self._extract_number_after(q, ("initial", "p0", "start")),
                    "rate": self._extract_rate_after(q, ("rate", "r")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "exponential decay"):
            return AppliedMathematicsProblem(
                kind="exponential_decay",
                raw_query=raw,
                data={
                    "initial": self._extract_number_after(q, ("initial", "p0", "start")),
                    "rate": self._extract_rate_after(q, ("rate", "r")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "compound interest"):
            return AppliedMathematicsProblem(
                kind="compound_interest",
                raw_query=raw,
                data={
                    "principal": self._extract_number_after(q, ("principal", "p")),
                    "rate": self._extract_rate_after(q, ("rate", "r")),
                    "years": self._extract_number_after(q, ("years", "time", "t")),
                    "n": self._extract_number_after(q, ("n", "compound"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "safety factor"):
            return AppliedMathematicsProblem(
                kind="safety_factor",
                raw_query=raw,
                data={
                    "strength": self._extract_number_after(q, ("strength", "capacity")),
                    "load": self._extract_number_after(q, ("load", "demand")),
                },
            ).__dict__

        if self._mentions(q, "power"):
            return AppliedMathematicsProblem(
                kind="power",
                raw_query=raw,
                data={
                    "work": self._extract_number_after(q, ("work", "energy", "w")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "work"):
            return AppliedMathematicsProblem(
                kind="work",
                raw_query=raw,
                data={
                    "force": self._extract_number_after(q, ("force", "f")),
                    "distance": self._extract_number_after(q, ("distance", "d")),
                },
            ).__dict__

        if self._mentions(q, "force"):
            return AppliedMathematicsProblem(
                kind="force",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "acceleration": self._extract_number_after(q, ("acceleration", "a")),
                },
            ).__dict__

        if self._mentions(q, "kinetic energy"):
            return AppliedMathematicsProblem(
                kind="kinetic_energy",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "potential energy"):
            return AppliedMathematicsProblem(
                kind="potential_energy",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "gravity": self._extract_number_after(q, ("gravity", "g"), default=9.80665),
                    "height": self._extract_number_after(q, ("height", "h")),
                },
            ).__dict__

        if self._mentions(q, "density"):
            return AppliedMathematicsProblem(
                kind="density",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "volume": self._extract_number_after(q, ("volume", "v")),
                },
            ).__dict__

        if self._mentions(q, "heat transfer"):
            return AppliedMathematicsProblem(
                kind="conduction_heat_transfer",
                raw_query=raw,
                data={
                    "k": self._extract_number_after(q, ("k", "conductivity")),
                    "area": self._extract_number_after(q, ("area", "a")),
                    "delta_t": self._extract_number_after(q, ("deltat", "delta t", "temperature")),
                    "thickness": self._extract_number_after(q, ("thickness", "l")),
                },
            ).__dict__

        if self._mentions(q, "flow rate"):
            return AppliedMathematicsProblem(
                kind="flow_rate",
                raw_query=raw,
                data={
                    "area": self._extract_number_after(q, ("area", "a")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "percent error"):
            return AppliedMathematicsProblem(
                kind="percent_error",
                raw_query=raw,
                data={
                    "measured": self._extract_number_after(q, ("measured", "estimate")),
                    "actual": self._extract_number_after(q, ("actual", "true")),
                },
            ).__dict__

        if self._mentions(q, "error propagation product"):
            return AppliedMathematicsProblem(
                kind="error_propagation_product",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "da": self._extract_number_after(q, ("da", "delta a")),
                    "b": self._extract_number_after(q, ("b",)),
                    "db": self._extract_number_after(q, ("db", "delta b")),
                },
            ).__dict__

        raise ValueError("Could not parse applied mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "linear_model": self._solve_linear_model,
            "proportional_model": self._solve_proportional_model,
            "exponential_growth": self._solve_exponential_growth,
            "exponential_decay": self._solve_exponential_decay,
            "compound_interest": self._solve_compound_interest,
            "safety_factor": self._solve_safety_factor,
            "force": self._solve_force,
            "work": self._solve_work,
            "power": self._solve_power,
            "kinetic_energy": self._solve_kinetic_energy,
            "potential_energy": self._solve_potential_energy,
            "density": self._solve_density,
            "conduction_heat_transfer": self._solve_heat_transfer,
            "flow_rate": self._solve_flow_rate,
            "percent_error": self._solve_percent_error,
            "error_propagation_product": self._solve_error_product,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown applied mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AppliedMathematicsAnswer):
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
        if not isinstance(answer, AppliedMathematicsAnswer):
            return f"Applied mathematics result: {answer}"

        lines = [
            "Applied Mathematics Expert Decision",
            "-----------------------------------",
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

    def _solve_linear_model(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        slope, intercept, x_value = p.data["slope"], p.data["intercept"], p.data["x"]
        y_value = slope * x_value + intercept
        answer = self._answer(
            "linear_model", "Computed y = mx + b.", {"y": y_value, "slope": slope, "intercept": intercept, "x": x_value}, 0.99
        )
        return answer, [Step("Apply linear model", f"y = {slope}*{x_value}+{intercept} = {y_value}")]

    def _solve_proportional_model(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        k_value, x_value = p.data["k"], p.data["x"]
        y_value = k_value * x_value
        answer = self._answer("proportional_model", "Computed y = kx.", {"y": y_value, "k": k_value, "x": x_value}, 0.99)
        return answer, [Step("Apply proportional model", f"y = {k_value}*{x_value} = {y_value}")]

    def _solve_exponential_growth(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        p0, rate, time = p.data["initial"], p.data["rate"], p.data["time"]
        value = p0 * math.exp(rate * time)
        answer = self._answer("exponential_growth", "Computed continuous exponential growth.", {"value": value}, 0.98)
        return answer, [Step("Apply growth model", f"P = P0 e^(rt) = {value}")]

    def _solve_exponential_decay(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        p0, rate, time = p.data["initial"], p.data["rate"], p.data["time"]
        value = p0 * math.exp(-rate * time)
        answer = self._answer("exponential_decay", "Computed continuous exponential decay.", {"value": value}, 0.98)
        return answer, [Step("Apply decay model", f"P = P0 e^(-rt) = {value}")]

    def _solve_compound_interest(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        principal, rate, years, n_value = p.data["principal"], p.data["rate"], p.data["years"], p.data["n"]
        amount = principal * (1 + rate / n_value) ** (n_value * years)
        answer = self._answer("compound_interest", "Computed compound interest.", {"amount": amount}, 0.99)
        return answer, [Step("Apply compound interest", f"A = P(1+r/n)^(nt) = {amount}")]

    def _solve_safety_factor(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        strength, load = p.data["strength"], self._positive(p.data["load"], "load")
        factor = strength / load
        answer = self._answer("safety_factor", "Computed engineering safety factor.", {"safety_factor": factor}, 0.99)
        return answer, [Step("Divide strength by load", f"SF = {strength}/{load} = {factor}")]

    def _solve_force(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        force = p.data["mass"] * p.data["acceleration"]
        answer = self._answer("force", "Computed force using Newton's second law.", {"force": force, "unit": "N"}, 0.99)
        return answer, [Step("Apply F=ma", str(force))]

    def _solve_work(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        work = p.data["force"] * p.data["distance"]
        answer = self._answer("work", "Computed work from force and distance.", {"work": work, "unit": "J"}, 0.99)
        return answer, [Step("Apply W=Fd", str(work))]

    def _solve_power(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        time = self._positive(p.data["time"], "time")
        power = p.data["work"] / time
        answer = self._answer("power", "Computed power from work over time.", {"power": power, "unit": "W"}, 0.99)
        return answer, [Step("Apply P=W/t", str(power))]

    def _solve_kinetic_energy(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        energy = 0.5 * p.data["mass"] * p.data["velocity"] ** 2
        answer = self._answer("kinetic_energy", "Computed kinetic energy.", {"kinetic_energy": energy, "unit": "J"}, 0.99)
        return answer, [Step("Apply KE=1/2mv^2", str(energy))]

    def _solve_potential_energy(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        energy = p.data["mass"] * p.data["gravity"] * p.data["height"]
        answer = self._answer(
            "potential_energy", "Computed gravitational potential energy.", {"potential_energy": energy, "unit": "J"}, 0.99
        )
        return answer, [Step("Apply PE=mgh", str(energy))]

    def _solve_density(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        volume = self._positive(p.data["volume"], "volume")
        density = p.data["mass"] / volume
        answer = self._answer("density", "Computed density from mass and volume.", {"density": density}, 0.99)
        return answer, [Step("Apply rho=m/V", str(density))]

    def _solve_heat_transfer(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        thickness = self._positive(p.data["thickness"], "thickness")
        q_dot = p.data["k"] * p.data["area"] * p.data["delta_t"] / thickness
        answer = self._answer(
            "heat_transfer", "Computed conduction heat transfer rate.", {"heat_transfer_rate": q_dot, "unit": "W"}, 0.97
        )
        return answer, [Step("Apply Fourier conduction", f"Qdot=kA deltaT/L={q_dot}")]

    def _solve_flow_rate(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        flow = p.data["area"] * p.data["velocity"]
        answer = self._answer("flow_rate", "Computed volumetric flow rate.", {"flow_rate": flow}, 0.99)
        return answer, [Step("Apply Q=Av", str(flow))]

    def _solve_percent_error(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        actual = self._positive(abs(p.data["actual"]), "actual magnitude")
        error = abs(p.data["measured"] - p.data["actual"]) / actual * 100
        answer = self._answer("percent_error", "Computed percent error.", {"percent_error": error}, 0.99)
        return answer, [Step("Apply percent error", str(error))]

    def _solve_error_product(self, p: AppliedMathematicsProblem) -> tuple[AppliedMathematicsAnswer, list[Step]]:
        a_value, da_value, b_value, db_value = p.data["a"], p.data["da"], p.data["b"], p.data["db"]
        value = a_value * b_value
        relative_error = math.sqrt((da_value / a_value) ** 2 + (db_value / b_value) ** 2)
        absolute_error = abs(value) * relative_error
        answer = self._answer(
            "error_propagation",
            "Computed uncertainty for product z=ab.",
            {"value": value, "relative_error": relative_error, "absolute_error": absolute_error},
            0.96,
        )
        return answer, [Step("Propagate product error", f"dz/z=sqrt((da/a)^2+(db/b)^2)={relative_error}")]

    def _expected_value(self, p: AppliedMathematicsProblem) -> dict[str, float]:
        d = p.data

        if p.kind == "linear_model":
            return {"key": "y", "value": d["slope"] * d["x"] + d["intercept"]}
        if p.kind == "proportional_model":
            return {"key": "y", "value": d["k"] * d["x"]}
        if p.kind == "exponential_growth":
            return {"key": "value", "value": d["initial"] * math.exp(d["rate"] * d["time"])}
        if p.kind == "exponential_decay":
            return {"key": "value", "value": d["initial"] * math.exp(-d["rate"] * d["time"])}
        if p.kind == "compound_interest":
            return {"key": "amount", "value": d["principal"] * (1 + d["rate"] / d["n"]) ** (d["n"] * d["years"])}
        if p.kind == "safety_factor":
            return {"key": "safety_factor", "value": d["strength"] / d["load"]}
        if p.kind == "force":
            return {"key": "force", "value": d["mass"] * d["acceleration"]}
        if p.kind == "work":
            return {"key": "work", "value": d["force"] * d["distance"]}
        if p.kind == "power":
            return {"key": "power", "value": d["work"] / d["time"]}
        if p.kind == "kinetic_energy":
            return {"key": "kinetic_energy", "value": 0.5 * d["mass"] * d["velocity"] ** 2}
        if p.kind == "potential_energy":
            return {"key": "potential_energy", "value": d["mass"] * d["gravity"] * d["height"]}
        if p.kind == "density":
            return {"key": "density", "value": d["mass"] / d["volume"]}
        if p.kind == "conduction_heat_transfer":
            return {"key": "heat_transfer_rate", "value": d["k"] * d["area"] * d["delta_t"] / d["thickness"]}
        if p.kind == "flow_rate":
            return {"key": "flow_rate", "value": d["area"] * d["velocity"]}
        if p.kind == "percent_error":
            return {"key": "percent_error", "value": abs(d["measured"] - d["actual"]) / abs(d["actual"]) * 100}
        if p.kind == "error_propagation_product":
            value = d["a"] * d["b"]
            relative_error = math.sqrt((d["da"] / d["a"]) ** 2 + (d["db"] / d["b"]) ** 2)
            return {"key": "absolute_error", "value": abs(value) * relative_error}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> AppliedMathematicsAnswer:
        return AppliedMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=["Inputs are treated as consistent engineering/math quantities.", "Units must be compatible."],
            checks=["Formula result recomputed during verification."],
            confidence=confidence,
            next_steps=["Ask for unit conversion, sensitivity check, or uncertainty analysis."],
        )

    def _coerce(self, problem: dict[str, Any]) -> AppliedMathematicsProblem:
        if isinstance(problem, AppliedMathematicsProblem):
            return problem
        return AppliedMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("deltat", "delta t").replace("δ", "delta").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_rate_after(query: str, anchors: tuple[str, ...]) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern_percent = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)%"
            match = re.search(pattern_percent, query)
            if match:
                return float(match.group(1)) / 100.0

            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return value / 100.0 if abs(value) > 1 else value

        raise ValueError(f"Could not extract rate after anchors {anchors}.")

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)
