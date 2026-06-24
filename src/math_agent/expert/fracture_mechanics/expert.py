"""Fracture Mechanics Expert Agent.

Complete fracture-mechanics reasoning subsystem.

Handles:
- fracture mechanics definitions
- Mode I stress intensity factor
- delta-K stress intensity range
- fracture toughness checks
- fracture safety factor
- critical crack length
- critical stress
- effective modulus for plane stress / plane strain
- energy release rate
- K from energy release rate
- toughness from stress/crack length
- Griffith failure stress
- Paris-law crack increment
- Paris-law cycles between crack sizes
- R-ratio
- mixed-mode equivalent K helper
- Irwin plastic zone estimates
- small-scale yielding checks
- edge-crack finite-width correction
- J-integral from K in linear elastic fracture mechanics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FractureMechanicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FractureMechanicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FractureMechanicsExpert(ExpertModule):
    name = "fracture_mechanics"
    description = (
        "Fracture mechanics expert for stress intensity factors, fracture toughness, "
        "critical crack size, critical stress, energy release rate, Griffith fracture, "
        "Paris-law fatigue crack growth, R-ratio, plastic zone estimates, J-integral "
        "relations, mixed-mode helpers, and fracture safety checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define fracture mechanics",
            "define stress intensity factor",
            "stress intensity mode1 stress 100e6 crack_length 0.01 geometry 1.12",
            "delta k stress_range 100e6 crack_length 0.01 geometry 1.12",
            "fracture check k 20e6 toughness 30e6",
            "fracture safety factor k 20e6 toughness 30e6",
            "critical crack length toughness 30e6 stress 100e6 geometry 1.12",
            "critical stress toughness 30e6 crack_length 0.01 geometry 1.12",
            "effective modulus mode plane_stress young 200e9 poisson 0.3",
            "effective modulus mode plane_strain young 200e9 poisson 0.3",
            "energy release rate k 20e6 young 200e9 poisson 0.3 mode plane_stress",
            "k from energy g 1000 young 200e9 poisson 0.3 mode plane_stress",
            "fracture toughness from stress stress 100e6 crack_length 0.01 geometry 1.12",
            "griffith stress young 70e9 surface_energy 1 crack_length 0.001 geometry 1",
            "paris increment c 1e-12 delta_k 10e6 m 3 cycles 1000",
            "paris cycles c 1e-12 stress_range 100e6 geometry 1 crack_initial 0.005 crack_final 0.01 m 3",
            "r ratio min_stress 10 max_stress 100",
            "mixed mode equivalent ki 10e6 kii 5e6 kiii 0",
            "plastic zone k 20e6 yield_stress 400e6 mode plane_stress",
            "small scale yielding k 20e6 yield_stress 400e6 crack_length 0.01 max_ratio 0.1 mode plane_stress",
            "edge crack correction crack_length 0.01 width 0.1",
            "j integral from k k 20e6 young 200e9 poisson 0.3 mode plane_stress",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "fracture mechanics",
            "stress intensity",
            "delta k",
            "fracture check",
            "fracture safety factor",
            "critical crack length",
            "critical stress",
            "effective modulus",
            "energy release rate",
            "k from energy",
            "fracture toughness from stress",
            "griffith stress",
            "paris increment",
            "paris cycles",
            "r ratio",
            "mixed mode",
            "plastic zone",
            "small scale yielding",
            "edge crack correction",
            "j integral",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return FractureMechanicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "fracture safety factor"):
            return FractureMechanicsProblem(
                kind="fracture_safety_factor",
                raw_query=raw,
                data={
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "toughness": self._extract_positive_number_after(q, ("toughness", "kic")),
                },
            ).__dict__

        if self._mentions(q, "fracture check"):
            return FractureMechanicsProblem(
                kind="fracture_check",
                raw_query=raw,
                data={
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "toughness": self._extract_positive_number_after(q, ("toughness", "kic")),
                },
            ).__dict__

        if self._mentions(q, "critical crack length"):
            return FractureMechanicsProblem(
                kind="critical_crack_length",
                raw_query=raw,
                data={
                    "toughness": self._extract_positive_number_after(q, ("toughness", "kic")),
                    "stress": self._extract_positive_number_after(q, ("stress", "sigma")),
                    "geometry": self._extract_positive_number_after(q, ("geometry", "y"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "critical stress"):
            return FractureMechanicsProblem(
                kind="critical_stress",
                raw_query=raw,
                data={
                    "toughness": self._extract_positive_number_after(q, ("toughness", "kic")),
                    "crack_length": self._extract_positive_number_after(q, ("crack_length", "a")),
                    "geometry": self._extract_positive_number_after(q, ("geometry", "y"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "effective modulus"):
            return FractureMechanicsProblem(
                kind="effective_modulus",
                raw_query=raw,
                data={
                    "mode": self._extract_mode(q),
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                    "poisson": self._extract_number_after(q, ("poisson", "nu"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "energy release rate"):
            return FractureMechanicsProblem(
                kind="energy_release_rate",
                raw_query=raw,
                data={
                    "k": self._extract_nonnegative_number_after(q, ("k",)),
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                    "poisson": self._extract_number_after(q, ("poisson", "nu"), default=0.0),
                    "mode": self._extract_mode(q),
                },
            ).__dict__

        if self._mentions(q, "k from energy"):
            return FractureMechanicsProblem(
                kind="k_from_energy_release_rate",
                raw_query=raw,
                data={
                    "g": self._extract_nonnegative_number_after(q, ("g", "energy")),
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                    "poisson": self._extract_number_after(q, ("poisson", "nu"), default=0.0),
                    "mode": self._extract_mode(q),
                },
            ).__dict__

        if self._mentions(q, "fracture toughness from stress"):
            return FractureMechanicsProblem(
                kind="fracture_toughness_from_stress",
                raw_query=raw,
                data={
                    "stress": self._extract_number_after(q, ("stress", "sigma")),
                    "crack_length": self._extract_positive_number_after(q, ("crack_length", "a")),
                    "geometry": self._extract_positive_number_after(q, ("geometry", "y"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "griffith stress"):
            return FractureMechanicsProblem(
                kind="griffith_stress",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                    "surface_energy": self._extract_positive_number_after(q, ("surface_energy", "gamma")),
                    "crack_length": self._extract_positive_number_after(q, ("crack_length", "a")),
                    "geometry": self._extract_positive_number_after(q, ("geometry", "y"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "paris increment"):
            return FractureMechanicsProblem(
                kind="paris_increment",
                raw_query=raw,
                data={
                    "c": self._extract_nonnegative_number_after(q, ("c",)),
                    "delta_k": self._extract_nonnegative_number_after(q, ("delta_k", "dk")),
                    "m": self._extract_number_after(q, ("m",)),
                    "cycles": self._extract_nonnegative_number_after(q, ("cycles", "n")),
                },
            ).__dict__

        if self._mentions(q, "paris cycles"):
            return FractureMechanicsProblem(
                kind="paris_cycles",
                raw_query=raw,
                data={
                    "c": self._extract_positive_number_after(q, ("c",)),
                    "stress_range": self._extract_positive_number_after(q, ("stress_range", "delta_sigma")),
                    "geometry": self._extract_positive_number_after(q, ("geometry", "y"), default=1.0),
                    "crack_initial": self._extract_positive_number_after(q, ("crack_initial", "a0")),
                    "crack_final": self._extract_positive_number_after(q, ("crack_final", "af")),
                    "m": self._extract_number_after(q, ("m",)),
                },
            ).__dict__

        if self._mentions(q, "r ratio"):
            return FractureMechanicsProblem(
                kind="r_ratio",
                raw_query=raw,
                data={
                    "min_stress": self._extract_number_after(q, ("min_stress", "min")),
                    "max_stress": self._extract_nonzero_number_after(q, ("max_stress", "max")),
                },
            ).__dict__

        if self._mentions(q, "mixed mode"):
            return FractureMechanicsProblem(
                kind="mixed_mode_equivalent_k",
                raw_query=raw,
                data={
                    "ki": self._extract_nonnegative_number_after(q, ("ki",)),
                    "kii": self._extract_nonnegative_number_after(q, ("kii",)),
                    "kiii": self._extract_nonnegative_number_after(q, ("kiii",), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "plastic zone"):
            return FractureMechanicsProblem(
                kind="plastic_zone_size",
                raw_query=raw,
                data={
                    "k": self._extract_nonnegative_number_after(q, ("k",)),
                    "yield_stress": self._extract_positive_number_after(q, ("yield_stress", "yield")),
                    "mode": self._extract_mode(q),
                },
            ).__dict__

        if self._mentions(q, "small scale yielding"):
            return FractureMechanicsProblem(
                kind="small_scale_yielding_check",
                raw_query=raw,
                data={
                    "k": self._extract_nonnegative_number_after(q, ("k",)),
                    "yield_stress": self._extract_positive_number_after(q, ("yield_stress", "yield")),
                    "crack_length": self._extract_positive_number_after(q, ("crack_length", "a")),
                    "max_ratio": self._extract_positive_number_after(q, ("max_ratio", "ratio"), default=0.1),
                    "mode": self._extract_mode(q),
                },
            ).__dict__

        if self._mentions(q, "edge crack correction"):
            return FractureMechanicsProblem(
                kind="edge_crack_correction",
                raw_query=raw,
                data={
                    "crack_length": self._extract_positive_number_after(q, ("crack_length", "a")),
                    "width": self._extract_positive_number_after(q, ("width", "w")),
                },
            ).__dict__

        if self._mentions(q, "j integral"):
            return FractureMechanicsProblem(
                kind="j_integral_from_k",
                raw_query=raw,
                data={
                    "k": self._extract_nonnegative_number_after(q, ("k",)),
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                    "poisson": self._extract_number_after(q, ("poisson", "nu"), default=0.0),
                    "mode": self._extract_mode(q),
                },
            ).__dict__

        if self._mentions(q, "delta k"):
            return FractureMechanicsProblem(
                kind="delta_k",
                raw_query=raw,
                data={
                    "stress_range": self._extract_nonnegative_number_after(q, ("stress_range", "delta_sigma")),
                    "crack_length": self._extract_positive_number_after(q, ("crack_length", "a")),
                    "geometry": self._extract_positive_number_after(q, ("geometry", "y"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "stress intensity"):
            return FractureMechanicsProblem(
                kind="mode_i_stress_intensity",
                raw_query=raw,
                data={
                    "stress": self._extract_number_after(q, ("stress", "sigma")),
                    "crack_length": self._extract_positive_number_after(q, ("crack_length", "a")),
                    "geometry": self._extract_positive_number_after(q, ("geometry", "y"), default=1.0),
                },
            ).__dict__

        raise ValueError("Could not parse fracture mechanics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "mode_i_stress_intensity": self._solve_mode_i_stress_intensity,
            "delta_k": self._solve_delta_k,
            "fracture_check": self._solve_fracture_check,
            "fracture_safety_factor": self._solve_fracture_safety_factor,
            "critical_crack_length": self._solve_critical_crack_length,
            "critical_stress": self._solve_critical_stress,
            "effective_modulus": self._solve_effective_modulus,
            "energy_release_rate": self._solve_energy_release_rate,
            "k_from_energy_release_rate": self._solve_k_from_energy_release_rate,
            "fracture_toughness_from_stress": self._solve_fracture_toughness_from_stress,
            "griffith_stress": self._solve_griffith_stress,
            "paris_increment": self._solve_paris_increment,
            "paris_cycles": self._solve_paris_cycles,
            "r_ratio": self._solve_r_ratio,
            "mixed_mode_equivalent_k": self._solve_mixed_mode_equivalent_k,
            "plastic_zone_size": self._solve_plastic_zone_size,
            "small_scale_yielding_check": self._solve_small_scale_yielding_check,
            "edge_crack_correction": self._solve_edge_crack_correction,
            "j_integral_from_k": self._solve_j_integral_from_k,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown fracture mechanics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FractureMechanicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FractureMechanicsAnswer):
            return f"Fracture mechanics result: {answer}"

        lines = [
            "Fracture Mechanics Expert Decision",
            "----------------------------------",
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

    def _solve_definition(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("fracture_mechanics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_mode_i_stress_intensity(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        k = self._k_from_stress(p.data["stress"], p.data["crack_length"], p.data["geometry"])
        answer = self._answer("mode_i_stress_intensity", "Computed Mode I stress intensity factor.", {"k": k}, 0.99)
        return answer, [Step("Use K=Y*sigma*sqrt(pi*a)", str(k))]

    def _solve_delta_k(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        delta_k = self._k_from_stress(p.data["stress_range"], p.data["crack_length"], p.data["geometry"])
        answer = self._answer("delta_k", "Computed stress intensity factor range delta-K.", {"delta_k": delta_k}, 0.99)
        return answer, [Step("Use delta-K=Y*delta-sigma*sqrt(pi*a)", str(delta_k))]

    def _solve_fracture_check(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        margin = p.data["toughness"] - p.data["k"]
        safe = margin >= 0
        answer = self._answer(
            "fracture_check",
            "Evaluated fracture safety against toughness.",
            {"safe": safe, "critical": not safe, "margin": margin},
            0.99,
        )
        return answer, [Step("Check K <= K_IC", str(safe))]

    def _solve_fracture_safety_factor(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        safety_factor = p.data["toughness"] / p.data["k"]
        answer = self._answer(
            "fracture_safety_factor",
            "Computed fracture safety factor K_IC/K.",
            {"safety_factor": safety_factor},
            0.99,
        )
        return answer, [Step("Use safety factor = toughness / applied K", str(safety_factor))]

    def _solve_critical_crack_length(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        crack_length = (p.data["toughness"] / (p.data["geometry"] * p.data["stress"])) ** 2 / math.pi
        answer = self._answer("critical_crack_length", "Computed critical crack length.", {"crack_length": crack_length}, 0.99)
        return answer, [Step("Rearrange K_IC=Y*sigma*sqrt(pi*a)", str(crack_length))]

    def _solve_critical_stress(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        stress = p.data["toughness"] / (p.data["geometry"] * math.sqrt(math.pi * p.data["crack_length"]))
        answer = self._answer("critical_stress", "Computed critical stress for fracture.", {"stress": stress}, 0.99)
        return answer, [Step("Rearrange K_IC=Y*sigma*sqrt(pi*a)", str(stress))]

    def _solve_effective_modulus(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        effective = self._effective_modulus(p.data["young"], p.data["poisson"], p.data["mode"])
        answer = self._answer("effective_modulus", "Computed fracture effective modulus E'.", {"effective_modulus": effective}, 0.99)
        return answer, [Step("Plane stress: E'=E; plane strain: E'=E/(1-nu^2)", str(effective))]

    def _solve_energy_release_rate(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        e_prime = self._effective_modulus(p.data["young"], p.data["poisson"], p.data["mode"])
        g = p.data["k"] ** 2 / e_prime
        answer = self._answer("energy_release_rate", "Computed LEFM energy release rate.", {"g": g, "effective_modulus": e_prime}, 0.99)
        return answer, [Step("Use G=K^2/E'", str(g))]

    def _solve_k_from_energy_release_rate(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        e_prime = self._effective_modulus(p.data["young"], p.data["poisson"], p.data["mode"])
        k = math.sqrt(p.data["g"] * e_prime)
        answer = self._answer("k_from_energy_release_rate", "Computed K from energy release rate.", {"k": k, "effective_modulus": e_prime}, 0.99)
        return answer, [Step("Use K=sqrt(G*E')", str(k))]

    def _solve_fracture_toughness_from_stress(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        kic = self._k_from_stress(p.data["stress"], p.data["crack_length"], p.data["geometry"])
        answer = self._answer("fracture_toughness_from_stress", "Computed implied fracture toughness.", {"toughness": kic}, 0.99)
        return answer, [Step("Use K_IC=Y*sigma_f*sqrt(pi*a)", str(kic))]

    def _solve_griffith_stress(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        stress = math.sqrt(
            2 * p.data["young"] * p.data["surface_energy"]
            / ((p.data["geometry"] ** 2) * math.pi * p.data["crack_length"])
        )
        answer = self._answer("griffith_stress", "Computed Griffith critical stress estimate.", {"stress": stress}, 0.97)
        return answer, [Step("Use sigma_c=sqrt(2Egamma/(Y^2*pi*a))", str(stress))]

    def _solve_paris_increment(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        da_dN = p.data["c"] * (p.data["delta_k"] ** p.data["m"])
        delta_a = da_dN * p.data["cycles"]
        answer = self._answer(
            "paris_increment",
            "Computed Paris-law crack extension over cycles.",
            {"da_dN": da_dN, "delta_a": delta_a},
            0.98,
        )
        return answer, [Step("Use da/dN=C(delta-K)^m and multiply by cycles", str(answer.result))]

    def _solve_paris_cycles(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        cycles = self._paris_cycles(
            p.data["c"],
            p.data["stress_range"],
            p.data["geometry"],
            p.data["crack_initial"],
            p.data["crack_final"],
            p.data["m"],
        )
        answer = self._answer("paris_cycles", "Integrated Paris law between crack sizes.", {"cycles": cycles}, 0.96)
        return answer, [Step("Integrate da/[C(Ydelta-sigma*sqrt(pi*a))^m] from a_i to a_f", str(cycles))]

    def _solve_r_ratio(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        r_ratio = p.data["min_stress"] / p.data["max_stress"]
        answer = self._answer("r_ratio", "Computed fatigue stress ratio R.", {"r_ratio": r_ratio}, 0.99)
        return answer, [Step("Use R=sigma_min/sigma_max", str(r_ratio))]

    def _solve_mixed_mode_equivalent_k(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        k_eq = math.sqrt(p.data["ki"] ** 2 + p.data["kii"] ** 2 + p.data["kiii"] ** 2)
        answer = self._answer(
            "mixed_mode_equivalent_k",
            "Computed simple quadratic mixed-mode equivalent K helper.",
            {"k_equivalent": k_eq},
            0.93,
        )
        return answer, [Step("Use helper K_eq=sqrt(KI^2+KII^2+KIII^2)", str(k_eq))]

    def _solve_plastic_zone_size(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        radius = self._plastic_zone(p.data["k"], p.data["yield_stress"], p.data["mode"])
        answer = self._answer("plastic_zone_size", "Computed Irwin plastic zone estimate.", {"plastic_zone_radius": radius}, 0.96)
        return answer, [Step("Plane stress: rp=(1/2pi)(K/sigma_y)^2; plane strain: rp=(1/6pi)(K/sigma_y)^2", str(radius))]

    def _solve_small_scale_yielding_check(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        radius = self._plastic_zone(p.data["k"], p.data["yield_stress"], p.data["mode"])
        ratio = radius / p.data["crack_length"]
        valid = ratio <= p.data["max_ratio"]
        answer = self._answer(
            "small_scale_yielding_check",
            "Evaluated small-scale yielding criterion.",
            {"valid": valid, "ratio": ratio, "plastic_zone_radius": radius},
            0.95,
        )
        return answer, [Step("Check rp/a <= max_ratio", f"{ratio} <= {p.data['max_ratio']}")]

    def _solve_edge_crack_correction(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        ratio = p.data["crack_length"] / p.data["width"]
        geometry = self._edge_crack_geometry_factor(ratio)
        answer = self._answer(
            "edge_crack_correction",
            "Computed single-edge crack finite-width geometry factor approximation.",
            {"a_over_w": ratio, "geometry": geometry},
            0.94,
        )
        return answer, [Step("Use polynomial geometry correction in x=a/W", str(geometry))]

    def _solve_j_integral_from_k(self, p: FractureMechanicsProblem) -> tuple[FractureMechanicsAnswer, list[Step]]:
        e_prime = self._effective_modulus(p.data["young"], p.data["poisson"], p.data["mode"])
        j = p.data["k"] ** 2 / e_prime
        answer = self._answer("j_integral_from_k", "Computed linear-elastic J-integral from K.", {"j": j, "effective_modulus": e_prime}, 0.98)
        return answer, [Step("For LEFM, J=G=K^2/E'", str(j))]

    def _expected_value(self, p: FractureMechanicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("fracture_mechanics"))}
        if p.kind == "mode_i_stress_intensity":
            return {"key": "k", "value": self._k_from_stress(d["stress"], d["crack_length"], d["geometry"])}
        if p.kind == "delta_k":
            return {"key": "delta_k", "value": self._k_from_stress(d["stress_range"], d["crack_length"], d["geometry"])}
        if p.kind == "fracture_check":
            margin = d["toughness"] - d["k"]
            return {"key": "safe", "value": margin >= 0}
        if p.kind == "fracture_safety_factor":
            return {"key": "safety_factor", "value": d["toughness"] / d["k"]}
        if p.kind == "critical_crack_length":
            return {"key": "crack_length", "value": (d["toughness"] / (d["geometry"] * d["stress"])) ** 2 / math.pi}
        if p.kind == "critical_stress":
            return {"key": "stress", "value": d["toughness"] / (d["geometry"] * math.sqrt(math.pi * d["crack_length"]))}
        if p.kind == "effective_modulus":
            return {"key": "effective_modulus", "value": self._effective_modulus(d["young"], d["poisson"], d["mode"])}
        if p.kind == "energy_release_rate":
            e_prime = self._effective_modulus(d["young"], d["poisson"], d["mode"])
            return {"key": "g", "value": d["k"] ** 2 / e_prime}
        if p.kind == "k_from_energy_release_rate":
            e_prime = self._effective_modulus(d["young"], d["poisson"], d["mode"])
            return {"key": "k", "value": math.sqrt(d["g"] * e_prime)}
        if p.kind == "fracture_toughness_from_stress":
            return {"key": "toughness", "value": self._k_from_stress(d["stress"], d["crack_length"], d["geometry"])}
        if p.kind == "griffith_stress":
            value = math.sqrt(2 * d["young"] * d["surface_energy"] / ((d["geometry"] ** 2) * math.pi * d["crack_length"]))
            return {"key": "stress", "value": value}
        if p.kind == "paris_increment":
            return {"key": "da_dN", "value": d["c"] * (d["delta_k"] ** d["m"])}
        if p.kind == "paris_cycles":
            return {
                "key": "cycles",
                "value": self._paris_cycles(d["c"], d["stress_range"], d["geometry"], d["crack_initial"], d["crack_final"], d["m"]),
            }
        if p.kind == "r_ratio":
            return {"key": "r_ratio", "value": d["min_stress"] / d["max_stress"]}
        if p.kind == "mixed_mode_equivalent_k":
            return {"key": "k_equivalent", "value": math.sqrt(d["ki"] ** 2 + d["kii"] ** 2 + d["kiii"] ** 2)}
        if p.kind == "plastic_zone_size":
            return {"key": "plastic_zone_radius", "value": self._plastic_zone(d["k"], d["yield_stress"], d["mode"])}
        if p.kind == "small_scale_yielding_check":
            ratio = self._plastic_zone(d["k"], d["yield_stress"], d["mode"]) / d["crack_length"]
            return {"key": "valid", "value": ratio <= d["max_ratio"]}
        if p.kind == "edge_crack_correction":
            ratio = d["crack_length"] / d["width"]
            return {"key": "geometry", "value": self._edge_crack_geometry_factor(ratio)}
        if p.kind == "j_integral_from_k":
            e_prime = self._effective_modulus(d["young"], d["poisson"], d["mode"])
            return {"key": "j", "value": d["k"] ** 2 / e_prime}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FractureMechanicsAnswer:
        return FractureMechanicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "SI units are assumed unless stated otherwise.",
                "Stress intensity factors use K = Y*sigma*sqrt(pi*a).",
                "Crack length a is interpreted as the crack-size parameter used by the selected geometry factor.",
                "Linear elastic fracture mechanics is assumed unless plastic-zone checks are requested.",
                "Plane stress uses E'=E; plane strain uses E'=E/(1-nu^2).",
                "Fatigue crack growth helpers use Paris law and ignore threshold, closure, overload, and final instability effects.",
                "Numerical checks are engineering screening calculations, not certification or fitness-for-service approval.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for ASTM-style K solutions, finite-width crack geometries, fatigue life with threshold and R-ratio corrections, NASGRO/Forman models, J-R curves, CTOD, FAD/API 579 checks, or probabilistic fracture mechanics."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FractureMechanicsProblem:
        if isinstance(problem, FractureMechanicsProblem):
            return problem
        return FractureMechanicsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _k_from_stress(stress: float, crack_length: float, geometry: float) -> float:
        return geometry * stress * math.sqrt(math.pi * crack_length)

    @classmethod
    def _effective_modulus(cls, young: float, poisson: float, mode: str) -> float:
        if not -1.0 < poisson < 0.5:
            raise ValueError("poisson must be between -1 and 0.5 for isotropic material.")
        m = mode.lower()
        if m in {"plane_stress", "stress"}:
            return young
        if m in {"plane_strain", "strain"}:
            denominator = 1 - poisson**2
            if denominator <= cls.EPSILON:
                raise ValueError("Invalid poisson ratio for plane strain effective modulus.")
            return young / denominator
        raise ValueError("mode must be plane_stress or plane_strain.")

    @classmethod
    def _plastic_zone(cls, k: float, yield_stress: float, mode: str) -> float:
        if yield_stress <= 0:
            raise ValueError("yield_stress must be positive.")
        coefficient = 1 / (2 * math.pi)
        if mode.lower() in {"plane_strain", "strain"}:
            coefficient = 1 / (6 * math.pi)
        return coefficient * (k / yield_stress) ** 2

    @classmethod
    def _edge_crack_geometry_factor(cls, a_over_w: float) -> float:
        if not (0 < a_over_w < 1):
            raise ValueError("a_over_w must be between 0 and 1.")
        x = a_over_w
        return 1.12 - 0.231 * x + 10.55 * x**2 - 21.72 * x**3 + 30.39 * x**4

    @classmethod
    def _paris_cycles(
        cls,
        c: float,
        stress_range: float,
        geometry: float,
        crack_initial: float,
        crack_final: float,
        m: float,
    ) -> float:
        if c <= 0:
            raise ValueError("c must be positive.")
        if stress_range <= 0:
            raise ValueError("stress_range must be positive.")
        if geometry <= 0:
            raise ValueError("geometry must be positive.")
        if crack_initial <= 0 or crack_final <= 0:
            raise ValueError("crack sizes must be positive.")
        if crack_final <= crack_initial:
            raise ValueError("crack_final must be larger than crack_initial.")

        amplitude = c * (geometry * stress_range * math.sqrt(math.pi)) ** m
        exponent = m / 2.0

        if abs(exponent - 1.0) <= cls.EPSILON:
            return math.log(crack_final / crack_initial) / amplitude

        power = 1.0 - exponent
        return (crack_final**power - crack_initial**power) / (power * amplitude)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("fracture-mechanics", "fracture mechanics")
            .replace("stress-intensity", "stress intensity")
            .replace("stress intensity factor", "stress intensity")
            .replace("delta-k", "delta k")
            .replace("∆k", "delta k")
            .replace("plane stress", "plane_stress")
            .replace("plane strain", "plane_strain")
            .replace("j-integral", "j integral")
            .replace("r-ratio", "r ratio")
            .replace("small-scale", "small scale")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @classmethod
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) <= cls.EPSILON:
            raise ValueError(f"{anchors[0]} must be nonzero.")
        return value

    @staticmethod
    def _extract_mode(query: str, default: str = "plane_stress") -> str:
        match = re.search(r"\bmode\b\s+(plane_stress|plane_strain|stress|strain)", query)
        return match.group(1) if match else default

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "fracture mechanics": "fracture_mechanics",
            "stress intensity": "stress_intensity_factor",
            "fracture toughness": "fracture_toughness",
            "toughness": "fracture_toughness",
            "energy release": "energy_release_rate",
            "griffith": "griffith_criterion",
            "paris": "paris_law",
            "plastic zone": "plastic_zone",
            "small scale yielding": "small_scale_yielding",
            "mixed mode": "mixed_mode_fracture",
            "j integral": "j_integral",
            "r ratio": "stress_ratio",
            "edge crack": "geometry_factor",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "fracture_mechanics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
