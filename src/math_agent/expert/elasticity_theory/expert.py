"""Elasticity Theory Expert Agent.

Complete elasticity-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ElasticityTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ElasticityTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ElasticityTheoryExpert(ExpertModule):
    name = "elasticity_theory"
    description = (
        "Elasticity theory expert for stress, strain, Hooke's law, Young's modulus, shear modulus, "
        "bulk modulus, Poisson ratio, elastic strain energy, axial deformation, torsion, "
        "thermal strain, pressure compression, and linear-elastic material checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define elasticity theory",
            "define hooke law",
            "normal stress force 1000 area 0.01",
            "normal strain delta_length 0.002 length 1",
            "young modulus stress 200000000 strain 0.001",
            "hooke stress young 200000000000 strain 0.001",
            "hooke strain stress 200000000 young 200000000000",
            "axial deformation force 1000 length 2 area 0.01 young 200000000000",
            "shear stress force 500 area 0.01",
            "shear strain displacement 0.001 height 0.1",
            "shear modulus shear_stress 50000 shear_strain 0.001",
            "bulk modulus pressure 1000000 volumetric_strain 0.0005",
            "volume change pressure 1000000 volume 1 bulk 2000000000",
            "poisson lateral_strain -0.0003 axial_strain 0.001",
            "young from shear poisson shear 80000000000 poisson 0.25",
            "bulk from young poisson young 200000000000 poisson 0.25",
            "shear from young poisson young 200000000000 poisson 0.25",
            "strain energy density stress 200000000 strain 0.001",
            "axial strain energy force 1000 deformation 0.002",
            "thermal strain alpha 0.000012 delta_temp 50",
            "thermal stress young 200000000000 alpha 0.000012 delta_temp 50",
            "longitudinal wave speed young 200000000000 density 7850",
            "shear wave speed shear 80000000000 density 7850",
            "torsion shear stress torque 100 radius 0.05 polar_moment 1e-6",
            "torsion angle torque 100 length 2 shear 80000000000 polar_moment 1e-6",
            "elastic check stress 200000000 yield 250000000",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "elasticity theory",
            "hooke",
            "normal stress",
            "normal strain",
            "young modulus",
            "axial deformation",
            "shear stress",
            "shear strain",
            "shear modulus",
            "bulk modulus",
            "volume change",
            "poisson",
            "young from shear",
            "bulk from young",
            "shear from young",
            "strain energy",
            "thermal strain",
            "thermal stress",
            "longitudinal wave speed",
            "shear wave speed",
            "torsion",
            "elastic check",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "normal stress"):
            return self._mk(
                "normal_stress",
                raw,
                {
                    "force": self._extract_number_after(q, ("force", "f")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )
        if self._mentions(q, "normal strain"):
            return self._mk(
                "normal_strain",
                raw,
                {
                    "delta_length": self._extract_number_after(q, ("delta_length", "delta", "dl")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                },
            )
        if self._mentions(q, "young from shear"):
            return self._mk(
                "young_from_shear_poisson",
                raw,
                {
                    "shear": self._extract_number_after(q, ("shear", "g")),
                    "poisson": self._extract_number_after(q, ("poisson", "nu")),
                },
            )
        if self._mentions(q, "young modulus"):
            return self._mk(
                "young_modulus",
                raw,
                {
                    "stress": self._extract_number_after(q, ("stress",)),
                    "strain": self._extract_nonzero_number_after(q, ("strain",)),
                },
            )
        if self._mentions(q, "hooke stress"):
            return self._mk(
                "hooke_stress",
                raw,
                {
                    "young": self._extract_number_after(q, ("young", "e")),
                    "strain": self._extract_number_after(q, ("strain",)),
                },
            )
        if self._mentions(q, "hooke strain"):
            return self._mk(
                "hooke_strain",
                raw,
                {
                    "stress": self._extract_number_after(q, ("stress",)),
                    "young": self._extract_nonzero_number_after(q, ("young", "e")),
                },
            )
        if self._mentions(q, "axial deformation"):
            return self._mk(
                "axial_deformation",
                raw,
                {
                    "force": self._extract_number_after(q, ("force", "f")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                },
            )
        if self._mentions(q, "torsion shear stress"):
            return self._mk(
                "torsion_shear_stress",
                raw,
                {
                    "torque": self._extract_number_after(q, ("torque", "t")),
                    "radius": self._extract_number_after(q, ("radius", "r")),
                    "polar_moment": self._extract_nonzero_number_after(q, ("polar_moment", "j")),
                },
            )
        if self._mentions(q, "torsion angle"):
            return self._mk(
                "torsion_angle",
                raw,
                {
                    "torque": self._extract_number_after(q, ("torque", "t")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "shear": self._extract_positive_number_after(q, ("shear", "g")),
                    "polar_moment": self._extract_nonzero_number_after(q, ("polar_moment", "j")),
                },
            )
        if self._mentions(q, "shear wave speed"):
            return self._mk(
                "shear_wave_speed",
                raw,
                {
                    "shear": self._extract_positive_number_after(q, ("shear", "g")),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                },
            )
        if self._mentions(q, "shear stress"):
            return self._mk(
                "shear_stress",
                raw,
                {
                    "force": self._extract_number_after(q, ("force", "f")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )
        if self._mentions(q, "shear strain"):
            return self._mk(
                "shear_strain",
                raw,
                {
                    "displacement": self._extract_number_after(q, ("displacement", "delta")),
                    "height": self._extract_positive_number_after(q, ("height", "h")),
                },
            )
        if self._mentions(q, "shear from young"):
            return self._mk(
                "shear_from_young_poisson",
                raw,
                {
                    "young": self._extract_number_after(q, ("young", "e")),
                    "poisson": self._extract_number_after(q, ("poisson", "nu")),
                },
            )
        if self._mentions(q, "shear modulus") and not self._mentions(q, "shear wave"):
            return self._mk(
                "shear_modulus",
                raw,
                {
                    "shear_stress": self._extract_number_after(q, ("shear_stress", "stress")),
                    "shear_strain": self._extract_nonzero_number_after(q, ("shear_strain", "strain")),
                },
            )
        if self._mentions(q, "bulk from young"):
            return self._mk(
                "bulk_from_young_poisson",
                raw,
                {
                    "young": self._extract_number_after(q, ("young", "e")),
                    "poisson": self._extract_number_after(q, ("poisson", "nu")),
                },
            )
        if self._mentions(q, "bulk modulus"):
            return self._mk(
                "bulk_modulus",
                raw,
                {
                    "pressure": self._extract_number_after(q, ("pressure", "p")),
                    "volumetric_strain": self._extract_nonzero_number_after(q, ("volumetric_strain", "strain")),
                },
            )
        if self._mentions(q, "volume change"):
            return self._mk(
                "volume_change_pressure",
                raw,
                {
                    "pressure": self._extract_number_after(q, ("pressure", "p")),
                    "volume": self._extract_number_after(q, ("volume", "v")),
                    "bulk": self._extract_nonzero_number_after(q, ("bulk", "k")),
                },
            )
        if self._mentions(q, "poisson lateral"):
            return self._mk(
                "poisson_ratio",
                raw,
                {
                    "lateral_strain": self._extract_number_after(q, ("lateral_strain", "lateral")),
                    "axial_strain": self._extract_nonzero_number_after(q, ("axial_strain", "axial")),
                },
            )
        if self._mentions(q, "strain energy density"):
            return self._mk(
                "strain_energy_density",
                raw,
                {
                    "stress": self._extract_number_after(q, ("stress",)),
                    "strain": self._extract_number_after(q, ("strain",)),
                },
            )
        if self._mentions(q, "axial strain energy"):
            return self._mk(
                "axial_strain_energy",
                raw,
                {
                    "force": self._extract_number_after(q, ("force", "f")),
                    "deformation": self._extract_number_after(q, ("deformation", "delta")),
                },
            )
        if self._mentions(q, "thermal strain"):
            return self._mk(
                "thermal_strain",
                raw,
                {
                    "alpha": self._extract_number_after(q, ("alpha",)),
                    "delta_temp": self._extract_number_after(q, ("delta_temp", "dt")),
                },
            )
        if self._mentions(q, "thermal stress"):
            return self._mk(
                "thermal_stress_constrained",
                raw,
                {
                    "young": self._extract_number_after(q, ("young", "e")),
                    "alpha": self._extract_number_after(q, ("alpha",)),
                    "delta_temp": self._extract_number_after(q, ("delta_temp", "dt")),
                },
            )
        if self._mentions(q, "longitudinal wave speed"):
            return self._mk(
                "longitudinal_wave_speed_rod",
                raw,
                {
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                },
            )
        if self._mentions(q, "elastic check"):
            return self._mk(
                "elastic_limit_check",
                raw,
                {
                    "stress": self._extract_number_after(q, ("stress",)),
                    "yield": self._extract_positive_number_after(q, ("yield", "yield_stress")),
                },
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse elasticity theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "normal_stress": self._solve_normal_stress,
            "normal_strain": self._solve_normal_strain,
            "young_modulus": self._solve_young_modulus,
            "hooke_stress": self._solve_hooke_stress,
            "hooke_strain": self._solve_hooke_strain,
            "axial_deformation": self._solve_axial_deformation,
            "shear_stress": self._solve_shear_stress,
            "shear_strain": self._solve_shear_strain,
            "shear_modulus": self._solve_shear_modulus,
            "bulk_modulus": self._solve_bulk_modulus,
            "volume_change_pressure": self._solve_volume_change_pressure,
            "poisson_ratio": self._solve_poisson_ratio,
            "young_from_shear_poisson": self._solve_young_from_shear_poisson,
            "bulk_from_young_poisson": self._solve_bulk_from_young_poisson,
            "shear_from_young_poisson": self._solve_shear_from_young_poisson,
            "strain_energy_density": self._solve_strain_energy_density,
            "axial_strain_energy": self._solve_axial_strain_energy,
            "thermal_strain": self._solve_thermal_strain,
            "thermal_stress_constrained": self._solve_thermal_stress_constrained,
            "longitudinal_wave_speed_rod": self._solve_longitudinal_wave_speed_rod,
            "shear_wave_speed": self._solve_shear_wave_speed,
            "torsion_shear_stress": self._solve_torsion_shear_stress,
            "torsion_angle": self._solve_torsion_angle,
            "elastic_limit_check": self._solve_elastic_limit_check,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown elasticity theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, ElasticityTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence

            actual = answer.result[expected["key"]]
            value = expected["value"]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ElasticityTheoryAnswer):
            return f"Elasticity theory result: {answer}"

        lines = [
            "Elasticity Theory Expert Decision",
            "---------------------------------",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("elasticity_theory"))
        return self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96), [
            Step("Retrieve definition", topic)
        ]

    def _solve_normal_stress(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        stress = p.data["force"] / p.data["area"]
        return self._answer("normal_stress", "Computed normal stress.", {"stress": stress}, 0.99), [
            Step("Use sigma=F/A", str(stress))
        ]

    def _solve_normal_strain(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        strain = p.data["delta_length"] / p.data["length"]
        return self._answer("normal_strain", "Computed normal strain.", {"strain": strain}, 0.99), [
            Step("Use epsilon=dL/L", str(strain))
        ]

    def _solve_young_modulus(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        young = p.data["stress"] / p.data["strain"]
        return self._answer("young_modulus", "Computed Young's modulus.", {"young": young}, 0.99), [
            Step("Use E=sigma/epsilon", str(young))
        ]

    def _solve_hooke_stress(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        stress = p.data["young"] * p.data["strain"]
        return self._answer("hooke_stress", "Computed stress from Hooke's law.", {"stress": stress}, 0.99), [
            Step("Use sigma=E*epsilon", str(stress))
        ]

    def _solve_hooke_strain(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        strain = p.data["stress"] / p.data["young"]
        return self._answer("hooke_strain", "Computed strain from Hooke's law.", {"strain": strain}, 0.99), [
            Step("Use epsilon=sigma/E", str(strain))
        ]

    def _solve_axial_deformation(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        deformation = p.data["force"] * p.data["length"] / (p.data["area"] * p.data["young"])
        return self._answer(
            "axial_deformation",
            "Computed axial deformation of prismatic bar.",
            {"deformation": deformation},
            0.99,
        ), [Step("Use delta=FL/(AE)", str(deformation))]

    def _solve_shear_stress(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        stress = p.data["force"] / p.data["area"]
        return self._answer("shear_stress", "Computed average shear stress.", {"shear_stress": stress}, 0.99), [
            Step("Use tau=F/A", str(stress))
        ]

    def _solve_shear_strain(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        strain = p.data["displacement"] / p.data["height"]
        return self._answer("shear_strain", "Computed engineering shear strain.", {"shear_strain": strain}, 0.99), [
            Step("Use gamma=dx/h", str(strain))
        ]

    def _solve_shear_modulus(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        shear = p.data["shear_stress"] / p.data["shear_strain"]
        return self._answer("shear_modulus", "Computed shear modulus.", {"shear": shear}, 0.99), [
            Step("Use G=tau/gamma", str(shear))
        ]

    def _solve_bulk_modulus(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        bulk = abs(p.data["pressure"] / p.data["volumetric_strain"])
        return self._answer("bulk_modulus", "Computed bulk modulus magnitude.", {"bulk": bulk}, 0.99), [
            Step("Use K=|p/volumetric_strain|", str(bulk))
        ]

    def _solve_volume_change_pressure(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        delta_v = -p.data["pressure"] * p.data["volume"] / p.data["bulk"]
        return self._answer("volume_change_pressure", "Computed pressure-induced volume change.", {"delta_volume": delta_v}, 0.99), [
            Step("Use dV=-pV/K", str(delta_v))
        ]

    def _solve_poisson_ratio(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        poisson = -p.data["lateral_strain"] / p.data["axial_strain"]
        return self._answer("poisson_ratio", "Computed Poisson ratio.", {"poisson": poisson}, 0.99), [
            Step("Use nu=-epsilon_lateral/epsilon_axial", str(poisson))
        ]

    def _solve_young_from_shear_poisson(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        young = 2 * p.data["shear"] * (1 + p.data["poisson"])
        return self._answer(
            "young_from_shear_poisson",
            "Computed Young's modulus from shear modulus and Poisson ratio.",
            {"young": young},
            0.99,
        ), [Step("Use E=2G(1+nu)", str(young))]

    def _solve_bulk_from_young_poisson(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        denominator = 3 * (1 - 2 * p.data["poisson"])
        if abs(denominator) < self.EPSILON:
            raise ValueError("Bulk modulus relation is singular when poisson is 0.5.")
        bulk = p.data["young"] / denominator
        return self._answer(
            "bulk_from_young_poisson",
            "Computed bulk modulus from Young's modulus and Poisson ratio.",
            {"bulk": bulk},
            0.99,
        ), [Step("Use K=E/[3(1-2nu)]", str(bulk))]

    def _solve_shear_from_young_poisson(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        denominator = 2 * (1 + p.data["poisson"])
        if abs(denominator) < self.EPSILON:
            raise ValueError("Shear modulus relation is singular when poisson is -1.")
        shear = p.data["young"] / denominator
        return self._answer(
            "shear_from_young_poisson",
            "Computed shear modulus from Young's modulus and Poisson ratio.",
            {"shear": shear},
            0.99,
        ), [Step("Use G=E/[2(1+nu)]", str(shear))]

    def _solve_strain_energy_density(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        density = 0.5 * p.data["stress"] * p.data["strain"]
        return self._answer(
            "strain_energy_density",
            "Computed uniaxial elastic strain energy density.",
            {"energy_density": density},
            0.99,
        ), [Step("Use u=1/2 sigma*epsilon", str(density))]

    def _solve_axial_strain_energy(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        energy = 0.5 * p.data["force"] * p.data["deformation"]
        return self._answer("axial_strain_energy", "Computed axial elastic strain energy.", {"energy": energy}, 0.99), [
            Step("Use U=1/2 F*delta", str(energy))
        ]

    def _solve_thermal_strain(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        strain = round(p.data["alpha"] * p.data["delta_temp"], 15)
        return self._answer("thermal_strain", "Computed free thermal strain.", {"thermal_strain": strain}, 0.99), [
            Step("Use epsilon_th=alpha*dT", str(strain))
        ]

    def _solve_thermal_stress_constrained(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        stress = p.data["young"] * p.data["alpha"] * p.data["delta_temp"]
        return self._answer(
            "thermal_stress_constrained",
            "Computed fully constrained thermal stress magnitude.",
            {"stress": stress},
            0.98,
        ), [Step("Use sigma=E*alpha*dT for fully constrained expansion", str(stress))]

    def _solve_longitudinal_wave_speed_rod(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        speed = math.sqrt(p.data["young"] / p.data["density"])
        return self._answer(
            "longitudinal_wave_speed_rod",
            "Computed longitudinal wave speed in slender rod approximation.",
            {"speed": speed},
            0.98,
        ), [Step("Use c=sqrt(E/rho)", str(speed))]

    def _solve_shear_wave_speed(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        speed = math.sqrt(p.data["shear"] / p.data["density"])
        return self._answer("shear_wave_speed", "Computed shear wave speed.", {"speed": speed}, 0.98), [
            Step("Use c_s=sqrt(G/rho)", str(speed))
        ]

    def _solve_torsion_shear_stress(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        stress = p.data["torque"] * p.data["radius"] / p.data["polar_moment"]
        return self._answer("torsion_shear_stress", "Computed torsional shear stress.", {"shear_stress": stress}, 0.99), [
            Step("Use tau=Tr/J", str(stress))
        ]

    def _solve_torsion_angle(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        angle = p.data["torque"] * p.data["length"] / (p.data["shear"] * p.data["polar_moment"])
        return self._answer("torsion_angle", "Computed shaft twist angle in radians.", {"angle_rad": angle}, 0.99), [
            Step("Use theta=TL/(GJ)", str(angle))
        ]

    def _solve_elastic_limit_check(self, p: ElasticityTheoryProblem) -> tuple[ElasticityTheoryAnswer, list[Step]]:
        elastic = abs(p.data["stress"]) <= p.data["yield"]
        margin = p.data["yield"] - abs(p.data["stress"])
        return self._answer(
            "elastic_limit_check",
            "Checked stress against yield stress elastic limit.",
            {"elastic": elastic, "margin": margin},
            0.99,
        ), [Step("Compare |stress| with yield stress", f"elastic={elastic}, margin={margin}")]

    def _expected_value(self, p: ElasticityTheoryProblem) -> dict[str, Any] | None:
        d = p.data
        if p.kind == "definition":
            return None
        if p.kind == "normal_stress":
            return {"key": "stress", "value": d["force"] / d["area"]}
        if p.kind == "normal_strain":
            return {"key": "strain", "value": d["delta_length"] / d["length"]}
        if p.kind == "young_modulus":
            return {"key": "young", "value": d["stress"] / d["strain"]}
        if p.kind == "hooke_stress":
            return {"key": "stress", "value": d["young"] * d["strain"]}
        if p.kind == "hooke_strain":
            return {"key": "strain", "value": d["stress"] / d["young"]}
        if p.kind == "axial_deformation":
            return {"key": "deformation", "value": d["force"] * d["length"] / (d["area"] * d["young"])}
        if p.kind == "shear_stress":
            return {"key": "shear_stress", "value": d["force"] / d["area"]}
        if p.kind == "shear_strain":
            return {"key": "shear_strain", "value": d["displacement"] / d["height"]}
        if p.kind == "shear_modulus":
            return {"key": "shear", "value": d["shear_stress"] / d["shear_strain"]}
        if p.kind == "bulk_modulus":
            return {"key": "bulk", "value": abs(d["pressure"] / d["volumetric_strain"])}
        if p.kind == "volume_change_pressure":
            return {"key": "delta_volume", "value": -d["pressure"] * d["volume"] / d["bulk"]}
        if p.kind == "poisson_ratio":
            return {"key": "poisson", "value": -d["lateral_strain"] / d["axial_strain"]}
        if p.kind == "young_from_shear_poisson":
            return {"key": "young", "value": 2 * d["shear"] * (1 + d["poisson"])}
        if p.kind == "bulk_from_young_poisson":
            return {"key": "bulk", "value": d["young"] / (3 * (1 - 2 * d["poisson"]))}
        if p.kind == "shear_from_young_poisson":
            return {"key": "shear", "value": d["young"] / (2 * (1 + d["poisson"]))}
        if p.kind == "strain_energy_density":
            return {"key": "energy_density", "value": 0.5 * d["stress"] * d["strain"]}
        if p.kind == "axial_strain_energy":
            return {"key": "energy", "value": 0.5 * d["force"] * d["deformation"]}
        if p.kind == "thermal_strain":
            return {"key": "thermal_strain", "value": round(d["alpha"] * d["delta_temp"], 15)}
        if p.kind == "thermal_stress_constrained":
            return {"key": "stress", "value": d["young"] * d["alpha"] * d["delta_temp"]}
        if p.kind == "longitudinal_wave_speed_rod":
            return {"key": "speed", "value": math.sqrt(d["young"] / d["density"])}
        if p.kind == "shear_wave_speed":
            return {"key": "speed", "value": math.sqrt(d["shear"] / d["density"])}
        if p.kind == "torsion_shear_stress":
            return {"key": "shear_stress", "value": d["torque"] * d["radius"] / d["polar_moment"]}
        if p.kind == "torsion_angle":
            return {"key": "angle_rad", "value": d["torque"] * d["length"] / (d["shear"] * d["polar_moment"])}
        if p.kind == "elastic_limit_check":
            return {"key": "elastic", "value": abs(d["stress"]) <= d["yield"]}
        return None

    def _answer(self, topic: str, conclusion: str, result: Any, confidence: float) -> ElasticityTheoryAnswer:
        return ElasticityTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "SI units are assumed unless stated otherwise.",
                "Small-strain linear elasticity is assumed.",
                "Material is treated as homogeneous and isotropic for modulus relationship formulas.",
                "Stress values are signed when meaningful, but limit checks use absolute stress magnitude.",
                "Thermal stress formula assumes fully constrained expansion.",
                "Torsion formulas assume circular shafts and linear elastic behavior.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for 3D stress tensors, strain tensors, Hooke's law matrix form, plane stress/plane strain, "
                "Mohr's circle, finite elasticity, beam bending, or finite-element stiffness matrices."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ElasticityTheoryProblem:
        if isinstance(problem, ElasticityTheoryProblem):
            return problem
        return ElasticityTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return ElasticityTheoryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("elasticity-theory", "elasticity theory")
            .replace("hooke's", "hooke")
            .replace("young's", "young")
            .replace("poisson's", "poisson")
            .replace("delta temperature", "delta_temp")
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
    def _extract_positive_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonzero_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) < cls.EPSILON:
            raise ValueError(f"{anchors[0]} must be nonzero.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "elasticity theory": "elasticity_theory",
            "hooke": "hooke_law",
            "stress": "stress",
            "strain": "strain",
            "young": "young_modulus",
            "shear modulus": "shear_modulus",
            "bulk modulus": "bulk_modulus",
            "poisson": "poisson_ratio",
            "strain energy": "strain_energy",
            "thermal": "thermal_strain",
            "torsion": "torsion",
            "wave": "elastic_wave_speed",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "elasticity_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)