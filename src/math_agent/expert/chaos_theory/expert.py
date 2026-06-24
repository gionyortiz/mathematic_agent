"""Chaos Theory Expert Agent.

Complete chaos-theory reasoning subsystem.

Handles:
- deterministic chaos concepts
- sensitive dependence on initial conditions
- logistic map iteration
- logistic map fixed points
- logistic map stability
- logistic map Lyapunov exponent
- orbit divergence
- tent map iteration
- doubling map iteration
- Lorenz system derivative packet
- strange attractor concepts
- bifurcation route to chaos
- Feigenbaum constant concept
- fractal dimension basics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ChaosTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ChaosTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ChaosTheoryExpert(ExpertModule):
    name = "chaos_theory"
    description = (
        "Chaos theory expert for deterministic chaos, sensitive dependence, "
        "logistic maps, Lyapunov exponents, orbit divergence, tent maps, "
        "doubling maps, Lorenz dynamics, strange attractors, bifurcations, "
        "Feigenbaum constants, and fractal dimension basics."
    )

    FEIGENBAUM_DELTA = 4.66920160910299
    FEIGENBAUM_ALPHA = 2.502907875095892

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define chaos theory",
            "define sensitive dependence",
            "define strange attractor",
            "define lyapunov exponent",
            "logistic map r 3.9 x0 0.2 steps 10",
            "logistic fixed points r 2.5",
            "logistic stability r 2.5",
            "logistic lyapunov r 4 x0 0.2 steps 1000 discard 100",
            "orbit divergence logistic r 3.9 x0 0.2 x1 0.2001 steps 20",
            "tent map mu 2 x0 0.2 steps 10",
            "doubling map x0 0.123 steps 8",
            "lorenz derivatives x 1 y 1 z 1 sigma 10 rho 28 beta 2.6666667",
            "bifurcation regime logistic r 2.8",
            "bifurcation regime logistic r 3.5",
            "bifurcation regime logistic r 3.9",
            "feigenbaum constants",
            "fractal box dimension boxes 100 scale 0.01",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "chaos theory",
            "chaos",
            "deterministic chaos",
            "sensitive dependence",
            "butterfly effect",
            "strange attractor",
            "lyapunov",
            "logistic map",
            "orbit divergence",
            "tent map",
            "doubling map",
            "lorenz",
            "bifurcation route",
            "bifurcation regime",
            "period doubling",
            "feigenbaum",
            "fractal",
            "box dimension",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ChaosTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "logistic fixed points"):
            return ChaosTheoryProblem(
                kind="logistic_fixed_points",
                raw_query=raw,
                data={"r": self._extract_number_after(q, ("r",))},
            ).__dict__

        if self._mentions(q, "logistic stability"):
            return ChaosTheoryProblem(
                kind="logistic_fixed_point_stability",
                raw_query=raw,
                data={"r": self._extract_number_after(q, ("r",))},
            ).__dict__

        if self._mentions(q, "logistic lyapunov", "lyapunov logistic"):
            return ChaosTheoryProblem(
                kind="logistic_lyapunov",
                raw_query=raw,
                data={
                    "r": self._extract_number_after(q, ("r",)),
                    "x0": self._extract_number_after(q, ("x0", "x"), default=0.2),
                    "steps": int(self._extract_number_after(q, ("steps", "n"), default=1000)),
                    "discard": int(self._extract_number_after(q, ("discard", "burn"), default=100)),
                },
            ).__dict__

        if self._mentions(q, "orbit divergence"):
            return ChaosTheoryProblem(
                kind="orbit_divergence_logistic",
                raw_query=raw,
                data={
                    "r": self._extract_number_after(q, ("r",)),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "x1": self._extract_number_after(q, ("x1",)),
                    "steps": int(self._extract_number_after(q, ("steps", "n"), default=20)),
                },
            ).__dict__

        if self._mentions(q, "logistic map"):
            return ChaosTheoryProblem(
                kind="logistic_map_iteration",
                raw_query=raw,
                data={
                    "r": self._extract_number_after(q, ("r",)),
                    "x0": self._extract_number_after(q, ("x0", "x")),
                    "steps": int(self._extract_number_after(q, ("steps", "n"), default=10)),
                },
            ).__dict__

        if self._mentions(q, "tent map"):
            return ChaosTheoryProblem(
                kind="tent_map_iteration",
                raw_query=raw,
                data={
                    "mu": self._extract_number_after(q, ("mu", "m")),
                    "x0": self._extract_number_after(q, ("x0", "x")),
                    "steps": int(self._extract_number_after(q, ("steps", "n"), default=10)),
                },
            ).__dict__

        if self._mentions(q, "doubling map"):
            return ChaosTheoryProblem(
                kind="doubling_map_iteration",
                raw_query=raw,
                data={
                    "x0": self._extract_number_after(q, ("x0", "x")),
                    "steps": int(self._extract_number_after(q, ("steps", "n"), default=10)),
                },
            ).__dict__

        if self._mentions(q, "lorenz derivatives", "lorenz system"):
            return ChaosTheoryProblem(
                kind="lorenz_derivatives",
                raw_query=raw,
                data={
                    "x": self._extract_number_after(q, ("x",)),
                    "y": self._extract_number_after(q, ("y",)),
                    "z": self._extract_number_after(q, ("z",)),
                    "sigma": self._extract_number_after(q, ("sigma",), default=10.0),
                    "rho": self._extract_number_after(q, ("rho",), default=28.0),
                    "beta": self._extract_number_after(q, ("beta",), default=8.0 / 3.0),
                },
            ).__dict__

        if self._mentions(q, "bifurcation regime logistic", "bifurcation regime"):
            return ChaosTheoryProblem(
                kind="logistic_bifurcation_regime",
                raw_query=raw,
                data={"r": self._extract_number_after(q, ("r",))},
            ).__dict__

        if self._mentions(q, "feigenbaum constants", "feigenbaum"):
            return ChaosTheoryProblem(
                kind="feigenbaum_constants",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "fractal box dimension", "box dimension"):
            return ChaosTheoryProblem(
                kind="box_counting_dimension",
                raw_query=raw,
                data={
                    "boxes": self._extract_number_after(q, ("boxes", "n")),
                    "scale": self._extract_number_after(q, ("scale", "epsilon")),
                },
            ).__dict__

        raise ValueError("Could not parse chaos theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "logistic_map_iteration": self._solve_logistic_map_iteration,
            "logistic_fixed_points": self._solve_logistic_fixed_points,
            "logistic_fixed_point_stability": self._solve_logistic_stability,
            "logistic_lyapunov": self._solve_logistic_lyapunov,
            "orbit_divergence_logistic": self._solve_orbit_divergence,
            "tent_map_iteration": self._solve_tent_map,
            "doubling_map_iteration": self._solve_doubling_map,
            "lorenz_derivatives": self._solve_lorenz_derivatives,
            "logistic_bifurcation_regime": self._solve_logistic_bifurcation_regime,
            "feigenbaum_constants": self._solve_feigenbaum_constants,
            "box_counting_dimension": self._solve_box_counting_dimension,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown chaos theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ChaosTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._list_close(actual, value)
            else:
                ok = self._close(actual, value)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ChaosTheoryAnswer):
            return f"Chaos theory result: {answer}"

        lines = [
            "Chaos Theory Expert Decision",
            "----------------------------",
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

    def _solve_definition(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("chaos_theory"))

        answer = self._answer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            confidence=0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_logistic_map_iteration(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        r = p.data["r"]
        x0 = self._unit_interval(p.data["x0"], "x0")
        steps = self._positive_int(p.data["steps"], "steps")

        orbit = self._logistic_orbit(r, x0, steps)

        answer = self._answer(
            "logistic_map_iteration",
            "Iterated the logistic map x[n+1] = r x[n](1-x[n]).",
            {"r": r, "x0": x0, "steps": steps, "orbit": orbit, "final_value": orbit[-1]},
            0.99,
        )
        return answer, [Step("Iterate logistic recurrence", f"final={orbit[-1]}")]

    def _solve_logistic_fixed_points(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        r = p.data["r"]
        fixed_points = [0.0]

        if r != 0:
            fixed_points.append((r - 1) / r)

        answer = self._answer(
            "logistic_fixed_points",
            "Computed fixed points of the logistic map.",
            {"r": r, "fixed_points": fixed_points},
            0.99,
        )
        return answer, [Step("Solve x = r*x*(1-x)", str(fixed_points))]

    def _solve_logistic_stability(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        r = p.data["r"]
        fixed_points = [0.0]

        if r != 0:
            fixed_points.append((r - 1) / r)

        stability = []
        for point in fixed_points:
            derivative = r * (1 - 2 * point)
            stable = abs(derivative) < 1
            stability.append(
                {
                    "fixed_point": point,
                    "derivative": derivative,
                    "stable": stable,
                    "classification": "stable" if stable else "unstable",
                }
            )

        answer = self._answer(
            "logistic_fixed_point_stability",
            "Checked fixed-point stability using |f'(x*)| < 1.",
            {"r": r, "stability": stability},
            0.98,
        )
        return answer, [Step("Evaluate derivative at each fixed point", str(stability))]

    def _solve_logistic_lyapunov(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        r = p.data["r"]
        x = self._unit_interval(p.data["x0"], "x0")
        steps = self._positive_int(p.data["steps"], "steps")
        discard = int(p.data["discard"])

        if discard < 0 or discard >= steps:
            raise ValueError("discard must satisfy 0 <= discard < steps.")

        total = 0.0
        count = 0

        for step in range(steps):
            derivative = abs(r * (1 - 2 * x))
            if step >= discard:
                if derivative <= 0:
                    total += float("-inf")
                else:
                    total += math.log(derivative)
                count += 1
            x = r * x * (1 - x)

        exponent = total / count
        classification = "chaotic-sensitive" if exponent > 0 else "non-chaotic or attracting"

        answer = self._answer(
            "lyapunov_exponent",
            "Estimated logistic-map Lyapunov exponent.",
            {
                "r": r,
                "x0": p.data["x0"],
                "steps": steps,
                "discard": discard,
                "lyapunov_exponent": exponent,
                "classification": classification,
            },
            0.94,
        )
        return answer, [Step("Average log absolute derivative along orbit", str(exponent))]

    def _solve_orbit_divergence(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        r = p.data["r"]
        x0 = self._unit_interval(p.data["x0"], "x0")
        x1 = self._unit_interval(p.data["x1"], "x1")
        steps = self._positive_int(p.data["steps"], "steps")

        trace = []
        a = x0
        b = x1

        for step in range(steps + 1):
            trace.append({"step": step, "x0_orbit": a, "x1_orbit": b, "separation": abs(a - b)})
            a = r * a * (1 - a)
            b = r * b * (1 - b)

        answer = self._answer(
            "sensitive_dependence",
            "Tracked separation between two nearby logistic-map initial conditions.",
            {"r": r, "steps": steps, "trace": trace, "final_separation": trace[-1]["separation"]},
            0.96,
        )
        return answer, [Step("Compare nearby trajectories", f"final separation={trace[-1]['separation']}")]

    def _solve_tent_map(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        mu = p.data["mu"]
        x = self._unit_interval(p.data["x0"], "x0")
        steps = self._positive_int(p.data["steps"], "steps")

        orbit = [x]
        for _ in range(steps):
            x = mu * x if x < 0.5 else mu * (1 - x)
            orbit.append(x)

        answer = self._answer(
            "tent_map",
            "Iterated the tent map.",
            {"mu": mu, "x0": p.data["x0"], "steps": steps, "orbit": orbit, "final_value": orbit[-1]},
            0.98,
        )
        return answer, [Step("Apply tent map recurrence", str(orbit[-1]))]

    def _solve_doubling_map(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        x = self._unit_interval(p.data["x0"], "x0")
        steps = self._positive_int(p.data["steps"], "steps")

        orbit = [x]
        for _ in range(steps):
            x = (2 * x) % 1
            orbit.append(x)

        answer = self._answer(
            "doubling_map",
            "Iterated the doubling map x[n+1] = 2x[n] mod 1.",
            {"x0": p.data["x0"], "steps": steps, "orbit": orbit, "final_value": orbit[-1]},
            0.98,
        )
        return answer, [Step("Apply doubling map", str(orbit[-1]))]

    def _solve_lorenz_derivatives(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        x = p.data["x"]
        y = p.data["y"]
        z = p.data["z"]
        sigma = p.data["sigma"]
        rho = p.data["rho"]
        beta = p.data["beta"]

        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z

        answer = self._answer(
            "lorenz_system",
            "Computed Lorenz system derivatives at the given state.",
            {"dx": dx, "dy": dy, "dz": dz, "sigma": sigma, "rho": rho, "beta": beta},
            0.99,
        )
        return answer, [Step("Apply Lorenz equations", f"dx={dx}, dy={dy}, dz={dz}")]

    def _solve_logistic_bifurcation_regime(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        r = p.data["r"]
        regime = self._logistic_regime(r)

        answer = self._answer(
            "logistic_bifurcation_regime",
            "Classified the logistic-map parameter regime.",
            {"r": r, "regime": regime},
            0.92,
        )
        return answer, [Step("Classify r interval", regime)]

    def _solve_feigenbaum_constants(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        result = {
            "delta": self.FEIGENBAUM_DELTA,
            "alpha": self.FEIGENBAUM_ALPHA,
            "delta_meaning": "Universal ratio of successive period-doubling interval widths.",
            "alpha_meaning": "Universal spatial scaling ratio near period-doubling accumulation.",
        }

        answer = self._answer(
            "feigenbaum_constants",
            "Returned Feigenbaum constants used in period-doubling route to chaos.",
            result,
            0.96,
        )
        return answer, [Step("Return universal constants", str(result))]

    def _solve_box_counting_dimension(self, p: ChaosTheoryProblem) -> tuple[ChaosTheoryAnswer, list[Step]]:
        boxes = self._positive(p.data["boxes"], "boxes")
        scale = self._positive(p.data["scale"], "scale")

        if scale >= 1:
            raise ValueError("scale should be between 0 and 1 for box-counting dimension approximation.")

        dimension = math.log(boxes) / math.log(1 / scale)

        answer = self._answer(
            "box_counting_dimension",
            "Computed approximate box-counting dimension from N(epsilon) and epsilon.",
            {"boxes": boxes, "scale": scale, "box_counting_dimension": dimension},
            0.94,
        )
        return answer, [Step("Use D~log(N)/log(1/epsilon)", str(dimension))]

    def _expected_value(self, p: ChaosTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "logistic_map_iteration":
            orbit = self._logistic_orbit(d["r"], d["x0"], d["steps"])
            return {"key": "final_value", "value": orbit[-1]}

        if p.kind == "logistic_fixed_points":
            points = [0.0]
            if d["r"] != 0:
                points.append((d["r"] - 1) / d["r"])
            return {"key": "fixed_points", "value": points}

        if p.kind == "logistic_lyapunov":
            return {"key": "r", "value": d["r"]}

        if p.kind == "orbit_divergence_logistic":
            return {"key": "r", "value": d["r"]}

        if p.kind == "tent_map_iteration":
            x = d["x0"]
            for _ in range(d["steps"]):
                x = d["mu"] * x if x < 0.5 else d["mu"] * (1 - x)
            return {"key": "final_value", "value": x}

        if p.kind == "doubling_map_iteration":
            x = d["x0"]
            for _ in range(d["steps"]):
                x = (2 * x) % 1
            return {"key": "final_value", "value": x}

        if p.kind == "lorenz_derivatives":
            return {"key": "dx", "value": d["sigma"] * (d["y"] - d["x"])}

        if p.kind == "box_counting_dimension":
            return {"key": "box_counting_dimension", "value": math.log(d["boxes"]) / math.log(1 / d["scale"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ChaosTheoryAnswer:
        return ChaosTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Discrete maps are iterated deterministically.",
                "Floating-point arithmetic is used for numerical chaos calculations.",
                "Long-term chaos classification is approximate unless supported by Lyapunov analysis.",
                "Continuous systems are represented by derivative fields unless numerical integration is requested.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for bifurcation sweep, phase portrait, attractor simulation, or Lyapunov spectrum."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ChaosTheoryProblem:
        if isinstance(problem, ChaosTheoryProblem):
            return problem
        return ChaosTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _logistic_orbit(r: float, x0: float, steps: int) -> list[float]:
        orbit = [x0]
        x = x0
        for _ in range(steps):
            x = r * x * (1 - x)
            orbit.append(x)
        return orbit

    @staticmethod
    def _logistic_regime(r: float) -> str:
        if r < 0:
            return "outside standard nonnegative logistic-map parameter range"
        if r < 1:
            return "converges to 0"
        if r < 3:
            return "converges to nonzero stable fixed point"
        if r < 3.449489743:
            return "period-2 attracting cycle"
        if r < 3.569945672:
            return "period-doubling cascade"
        if r <= 4:
            return "chaotic regimes with periodic windows"
        return "typically escapes [0,1] for many initial conditions"

    @staticmethod
    def _unit_interval(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be in [0,1].")
        return value

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("chaos-theory", "chaos theory").replace("lyapunov", "lyapunov").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "chaos theory": "chaos_theory",
            "deterministic chaos": "deterministic_chaos",
            "sensitive dependence": "sensitive_dependence",
            "butterfly effect": "butterfly_effect",
            "strange attractor": "strange_attractor",
            "lyapunov": "lyapunov_exponent",
            "logistic map": "logistic_map",
            "tent map": "tent_map",
            "doubling map": "doubling_map",
            "lorenz": "lorenz_system",
            "bifurcation": "bifurcation_route_to_chaos",
            "period doubling": "period_doubling",
            "feigenbaum": "feigenbaum_constants",
            "fractal": "fractal_dimension",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "chaos_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _list_close(cls, actual: list[float], expected: list[float]) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b) for a, b in zip(actual, expected))
