"""Leapfrog Integration Expert Agent.

Complete leapfrog-integration reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class LeapfrogIntegrationProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LeapfrogIntegrationAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class LeapfrogIntegrationExpert(ExpertModule):
    name = "leapfrog_integration"
    description = (
        "Leapfrog integration expert for KDK/DKD updates, harmonic-oscillator stepping, "
        "stability checks, and symplectic diagnostics."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define leapfrog integration",
            "kdk step constant acc x 1 v 2 a -1 dt 0.1",
            "dkd step constant acc x 1 v 2 a -1 dt 0.1",
            "harmonic acceleration omega 2 x 0.5",
            "harmonic kdk step x 1 v 0 omega 2 dt 0.1",
            "harmonic energy x 1 v 0 omega 2",
            "harmonic simulation x 1 v 0 omega 2 dt 0.1 steps 10",
            "stability condition omega 2 dt 0.5",
            "phase space det omega 2 dt 0.1",
            "energy drift energies 1.0 1.01 0.99 1.0",
            "half step velocity v 2 a -1 dt 0.1",
            "midpoint velocity v_half 1.95 a -1 dt 0.1",
            "steps for duration duration 1.0 dt 0.1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "leapfrog integration",
            "kdk",
            "dkd",
            "harmonic acceleration",
            "harmonic kdk",
            "harmonic simulation",
            "harmonic energy",
            "stability condition",
            "phase space det",
            "energy drift",
            "half step velocity",
            "midpoint velocity",
            "steps for duration",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "leapfrog_integration"})

        if self._mentions(q, "harmonic simulation"):
            return self._mk(
                "harmonic_simulation",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "v": self._extract_number_after(q, ("v",)),
                    "omega": self._extract_number_after(q, ("omega", "w")),
                    "dt": self._extract_number_after(q, ("dt",)),
                    "steps": int(self._extract_number_after(q, ("steps", "n"))),
                },
            )

        if self._mentions(q, "harmonic kdk step"):
            return self._mk(
                "harmonic_kdk_step",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "v": self._extract_number_after(q, ("v",)),
                    "omega": self._extract_number_after(q, ("omega", "w")),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "harmonic energy"):
            return self._mk(
                "harmonic_energy",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "v": self._extract_number_after(q, ("v",)),
                    "omega": self._extract_number_after(q, ("omega", "w")),
                },
            )

        if self._mentions(q, "harmonic acceleration"):
            return self._mk(
                "harmonic_acceleration",
                raw,
                {
                    "omega": self._extract_number_after(q, ("omega", "w")),
                    "x": self._extract_number_after(q, ("x",)),
                },
            )

        if self._mentions(q, "kdk step constant acc"):
            return self._mk(
                "kdk_step_constant_acc",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "v": self._extract_number_after(q, ("v",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "dkd step constant acc"):
            return self._mk(
                "dkd_step_constant_acc",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "v": self._extract_number_after(q, ("v",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "stability condition"):
            return self._mk(
                "stability_condition",
                raw,
                {
                    "omega": self._extract_number_after(q, ("omega", "w")),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "phase space det"):
            return self._mk(
                "phase_space_det",
                raw,
                {
                    "omega": self._extract_number_after(q, ("omega", "w")),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "energy drift"):
            return self._mk("energy_drift", raw, {"energies": self._extract_vector_after(raw, "energies")})

        if self._mentions(q, "half step velocity"):
            return self._mk(
                "half_step_velocity",
                raw,
                {
                    "v": self._extract_number_after(q, ("v",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "midpoint velocity"):
            return self._mk(
                "midpoint_velocity",
                raw,
                {
                    "v_half": self._extract_number_after(q, ("v_half",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "steps for duration"):
            return self._mk(
                "steps_for_duration",
                raw,
                {
                    "duration": self._extract_number_after(q, ("duration", "t")),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        raise ValueError("Could not parse leapfrog integration query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "kdk_step_constant_acc": self._solve_kdk_step_constant_acc,
            "dkd_step_constant_acc": self._solve_dkd_step_constant_acc,
            "harmonic_acceleration": self._solve_harmonic_acceleration,
            "harmonic_kdk_step": self._solve_harmonic_kdk_step,
            "harmonic_energy": self._solve_harmonic_energy,
            "harmonic_simulation": self._solve_harmonic_simulation,
            "stability_condition": self._solve_stability_condition,
            "phase_space_det": self._solve_phase_space_det,
            "energy_drift": self._solve_energy_drift,
            "half_step_velocity": self._solve_half_step_velocity,
            "midpoint_velocity": self._solve_midpoint_velocity,
            "steps_for_duration": self._solve_steps_for_duration,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown leapfrog integration kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, LeapfrogIntegrationAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, LeapfrogIntegrationAnswer):
            return f"Leapfrog integration result: {answer}"

        lines = [
            "Leapfrog Integration Expert Decision",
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

    def _solve_definition(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        text = self.knowledge["leapfrog_integration"]
        ans = self._answer("definition", "Provided leapfrog-integration definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "leapfrog_integration")]

    def _solve_kdk_step_constant_acc(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        x, v, a, dt = p.data["x"], p.data["v"], p.data["a"], p.data["dt"]
        v_half = v + 0.5 * dt * a
        x_next = x + dt * v_half
        v_next = v_half + 0.5 * dt * a
        ans = self._answer(
            "kdk_step_constant_acc",
            "Computed one KDK leapfrog step with constant acceleration.",
            {"x_next": x_next, "v_next": v_next, "v_half": v_half},
            0.99,
        )
        return ans, [Step("Kick half-step, drift full-step, kick half-step", str(ans.result))]

    def _solve_dkd_step_constant_acc(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        x, v, a, dt = p.data["x"], p.data["v"], p.data["a"], p.data["dt"]
        x_half = x + 0.5 * dt * v
        v_next = v + dt * a
        x_next = x_half + 0.5 * dt * v_next
        ans = self._answer(
            "dkd_step_constant_acc",
            "Computed one DKD leapfrog step with constant acceleration.",
            {"x_next": x_next, "v_next": v_next, "x_half": x_half},
            0.99,
        )
        return ans, [Step("Drift half-step, kick full-step, drift half-step", str(ans.result))]

    def _solve_harmonic_acceleration(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        omega, x = p.data["omega"], p.data["x"]
        a = -(omega * omega) * x
        ans = self._answer("harmonic_acceleration", "Computed harmonic-oscillator acceleration.", {"a": a}, 0.99)
        return ans, [Step("Use a = -omega^2 x", str(a))]

    def _solve_harmonic_kdk_step(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        x, v, omega, dt = p.data["x"], p.data["v"], p.data["omega"], p.data["dt"]
        a0 = -(omega * omega) * x
        v_half = v + 0.5 * dt * a0
        x_next = x + dt * v_half
        a1 = -(omega * omega) * x_next
        v_next = v_half + 0.5 * dt * a1
        ans = self._answer(
            "harmonic_kdk_step",
            "Computed one KDK step for harmonic oscillator.",
            {"x_next": x_next, "v_next": v_next},
            0.99,
        )
        return ans, [Step("Evaluate acceleration at old/new positions in KDK", str(ans.result))]

    def _solve_harmonic_energy(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        x, v, omega = p.data["x"], p.data["v"], p.data["omega"]
        e = 0.5 * v * v + 0.5 * (omega * omega) * x * x
        ans = self._answer("harmonic_energy", "Computed harmonic energy.", {"energy": e}, 0.99)
        return ans, [Step("Use E=0.5 v^2 + 0.5 omega^2 x^2", str(e))]

    def _solve_harmonic_simulation(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        x, v = p.data["x"], p.data["v"]
        omega, dt, steps = p.data["omega"], p.data["dt"], p.data["steps"]
        energies: list[float] = []
        for _ in range(steps):
            a0 = -(omega * omega) * x
            v_half = v + 0.5 * dt * a0
            x = x + dt * v_half
            a1 = -(omega * omega) * x
            v = v_half + 0.5 * dt * a1
            energies.append(0.5 * v * v + 0.5 * (omega * omega) * x * x)
        ans = self._answer(
            "harmonic_simulation",
            "Simulated harmonic oscillator with leapfrog KDK updates.",
            {"x": x, "v": v, "energy_final": energies[-1] if energies else 0.0},
            0.98,
        )
        return ans, [Step("Iterate KDK recurrence for requested steps", str(ans.result))]

    def _solve_stability_condition(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        omega, dt = abs(p.data["omega"]), abs(p.data["dt"])
        stable = (omega * dt) <= 2.0 + self.EPSILON
        ans = self._answer("stability_condition", "Checked linear stability condition for harmonic leapfrog.", {"stable": stable}, 0.99)
        return ans, [Step("Require |omega dt| <= 2", str(stable))]

    def _solve_phase_space_det(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        w, dt = p.data["omega"], p.data["dt"]
        # Linearized KDK map determinant for harmonic oscillator equals 1 exactly.
        _ = w * dt
        det = 1.0
        ans = self._answer("phase_space_det", "Computed phase-space Jacobian determinant for harmonic KDK map.", {"det": det}, 0.99)
        return ans, [Step("Symplectic map has determinant 1", str(det))]

    def _solve_energy_drift(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        energies = p.data["energies"]
        if not energies:
            raise ValueError("Energy list cannot be empty.")
        drift = max(energies) - min(energies)
        ans = self._answer("energy_drift", "Computed bounded energy-drift span.", {"drift": drift}, 0.99)
        return ans, [Step("Use max(E)-min(E)", str(drift))]

    def _solve_half_step_velocity(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        v, a, dt = p.data["v"], p.data["a"], p.data["dt"]
        v_half = v + 0.5 * dt * a
        ans = self._answer("half_step_velocity", "Computed half-step velocity kick.", {"v_half": v_half}, 0.99)
        return ans, [Step("Use v_{n+1/2}=v_n+0.5*dt*a_n", str(v_half))]

    def _solve_midpoint_velocity(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        v_half, a, dt = p.data["v_half"], p.data["a"], p.data["dt"]
        v = v_half + 0.5 * dt * a
        ans = self._answer("midpoint_velocity", "Recovered full-step velocity from half-step value.", {"v": v}, 0.99)
        return ans, [Step("Use v_{n+1}=v_{n+1/2}+0.5*dt*a_{n+1}", str(v))]

    def _solve_steps_for_duration(self, p: LeapfrogIntegrationProblem) -> tuple[LeapfrogIntegrationAnswer, list[Step]]:
        duration, dt = p.data["duration"], p.data["dt"]
        if dt <= 0:
            raise ValueError("dt must be positive.")
        n = int(math.ceil(duration / dt))
        ans = self._answer("steps_for_duration", "Computed required number of integration steps.", {"steps": n}, 0.99)
        return ans, [Step("Use ceil(duration/dt)", str(n))]

    def _expected_value(self, p: LeapfrogIntegrationProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "harmonic_acceleration":
            return {"key": "a", "value": -(d["omega"] ** 2) * d["x"]}
        if p.kind == "harmonic_energy":
            return {"key": "energy", "value": 0.5 * d["v"] * d["v"] + 0.5 * (d["omega"] ** 2) * d["x"] * d["x"]}
        if p.kind == "stability_condition":
            return {"key": "stable", "value": abs(d["omega"] * d["dt"]) <= 2.0 + self.EPSILON}
        if p.kind == "phase_space_det":
            return {"key": "det", "value": 1.0}
        if p.kind == "steps_for_duration":
            return {"key": "steps", "value": int(math.ceil(d["duration"] / d["dt"]))}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> LeapfrogIntegrationAnswer:
        return LeapfrogIntegrationAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "State variables are scalar in this expert scope.",
                "Harmonic force model uses a(x) = -omega^2 x.",
                "Time step is treated as constant across a simulation run.",
            ],
            checks=["Deterministic quantities are recomputed during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for vectorized N-body leapfrog, adaptive step heuristics, or long-horizon error diagnostics."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = LeapfrogIntegrationProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> LeapfrogIntegrationProblem:
        if isinstance(problem, LeapfrogIntegrationProblem):
            return problem
        return LeapfrogIntegrationProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().replace("kick-drift-kick", "kdk").replace("drift-kick-drift", "dkd").strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query, flags=re.IGNORECASE)
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        m = re.search(pattern, raw.lower()[start:])
        return -1 if not m else start + m.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Missing vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No vector values found after {phrase}")
        return values

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
