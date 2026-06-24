"""Continuum Mechanics Expert Agent.

Complete continuum-mechanics reasoning subsystem.

Handles:
- normal stress
- shear stress
- engineering strain
- true strain
- volumetric strain
- Hooke's law stress/strain
- Young's modulus
- shear modulus
- bulk modulus
- Poisson ratio relations
- Lame parameters
- 2D principal stresses
- maximum shear stress
- von Mises stress for plane stress
- hydrostatic pressure
- fluid continuity
- Reynolds number
- strain energy density
- Cauchy stress traction vector
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ContinuumMechanicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ContinuumMechanicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ContinuumMechanicsExpert(ExpertModule):
    name = "continuum_mechanics"
    description = (
        "Continuum mechanics expert for stress, strain, elasticity, fluids, "
        "tensor reasoning, conservation-law concepts, Hooke's law, principal stress, "
        "von Mises stress, Reynolds number, hydrostatic pressure, and traction vectors."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define continuum mechanics",
            "define stress tensor",
            "normal stress force 1000 area 0.01",
            "shear stress force 500 area 0.02",
            "engineering strain original 10 final 10.5",
            "true strain original 10 final 10.5",
            "volumetric strain initial volume 100 final volume 103",
            "hooke stress young 200000000000 strain 0.001",
            "hooke strain stress 200000000 young 200000000000",
            "young modulus stress 200000000 strain 0.001",
            "shear modulus shear stress 50000000 shear strain 0.001",
            "bulk modulus pressure 1000000 volumetric strain 0.0005",
            "poisson lateral strain -0.0003 axial strain 0.001",
            "lame parameters young 200000000000 poisson 0.3",
            "principal stress sx 100 sy 50 txy 25",
            "max shear stress sx 100 sy 50 txy 25",
            "von mises plane stress sx 100 sy 50 txy 25",
            "hydrostatic pressure density 1000 gravity 9.81 depth 10",
            "reynolds density 1000 velocity 2 length 0.5 viscosity 0.001",
            "continuity incompressible area1 2 velocity1 3 area2 1",
            "strain energy density stress 200000000 strain 0.001",
            "traction stress xx 10 xy 3 yx 3 yy 5 normal 1 0",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "continuum mechanics",
            "stress tensor",
            "strain tensor",
            "normal stress",
            "shear stress",
            "engineering strain",
            "true strain",
            "volumetric strain",
            "hooke stress",
            "hooke strain",
            "young modulus",
            "shear modulus",
            "bulk modulus",
            "poisson",
            "lame",
            "principal stress",
            "max shear stress",
            "von mises",
            "hydrostatic pressure",
            "reynolds",
            "continuity incompressible",
            "strain energy density",
            "traction",
            "cauchy",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ContinuumMechanicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "max shear stress"):
            return ContinuumMechanicsProblem(
                kind="max_shear_stress_2d",
                raw_query=raw,
                data={
                    "sx": self._extract_number_after(q, ("sx", "sigma_x")),
                    "sy": self._extract_number_after(q, ("sy", "sigma_y")),
                    "txy": self._extract_number_after(q, ("txy", "tau_xy")),
                },
            ).__dict__

        if self._mentions(q, "shear modulus"):
            return ContinuumMechanicsProblem(
                kind="shear_modulus",
                raw_query=raw,
                data={
                    "shear_stress": self._extract_number_after(q, ("shear stress", "tau")),
                    "shear_strain": self._extract_nonzero_number_after(q, ("shear strain", "gamma")),
                },
            ).__dict__

        if self._mentions(q, "bulk modulus"):
            return ContinuumMechanicsProblem(
                kind="bulk_modulus",
                raw_query=raw,
                data={
                    "pressure": self._extract_number_after(q, ("pressure", "p")),
                    "volumetric_strain": self._extract_nonzero_number_after(q, ("volumetric strain", "strain")),
                },
            ).__dict__

        if self._mentions(q, "lame parameters"):
            return ContinuumMechanicsProblem(
                kind="lame_parameters",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                    "poisson": self._extract_number_after(q, ("poisson", "nu")),
                },
            ).__dict__

        if self._mentions(q, "normal stress"):
            return ContinuumMechanicsProblem(
                kind="normal_stress",
                raw_query=raw,
                data={
                    "force": self._extract_number_after(q, ("force", "f")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            ).__dict__

        if self._mentions(q, "shear stress"):
            return ContinuumMechanicsProblem(
                kind="shear_stress",
                raw_query=raw,
                data={
                    "force": self._extract_number_after(q, ("force", "f")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            ).__dict__

        if self._mentions(q, "engineering strain"):
            return ContinuumMechanicsProblem(
                kind="engineering_strain",
                raw_query=raw,
                data={
                    "original": self._extract_positive_number_after(q, ("original", "l0")),
                    "final": self._extract_positive_number_after(q, ("final", "l")),
                },
            ).__dict__

        if self._mentions(q, "true strain"):
            return ContinuumMechanicsProblem(
                kind="true_strain",
                raw_query=raw,
                data={
                    "original": self._extract_positive_number_after(q, ("original", "l0")),
                    "final": self._extract_positive_number_after(q, ("final", "l")),
                },
            ).__dict__

        if self._mentions(q, "volumetric strain"):
            return ContinuumMechanicsProblem(
                kind="volumetric_strain",
                raw_query=raw,
                data={
                    "initial_volume": self._extract_positive_number_after(q, ("initial volume", "v0")),
                    "final_volume": self._extract_positive_number_after(q, ("final volume", "v")),
                },
            ).__dict__

        if self._mentions(q, "hooke stress"):
            return ContinuumMechanicsProblem(
                kind="hooke_stress",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                    "strain": self._extract_number_after(q, ("strain",)),
                },
            ).__dict__

        if self._mentions(q, "hooke strain"):
            return ContinuumMechanicsProblem(
                kind="hooke_strain",
                raw_query=raw,
                data={
                    "stress": self._extract_number_after(q, ("stress", "sigma")),
                    "young": self._extract_positive_number_after(q, ("young", "e")),
                },
            ).__dict__

        if self._mentions(q, "young modulus"):
            return ContinuumMechanicsProblem(
                kind="young_modulus",
                raw_query=raw,
                data={
                    "stress": self._extract_number_after(q, ("stress", "sigma")),
                    "strain": self._extract_nonzero_number_after(q, ("strain", "epsilon")),
                },
            ).__dict__

        if self._mentions(q, "poisson"):
            return ContinuumMechanicsProblem(
                kind="poisson_ratio",
                raw_query=raw,
                data={
                    "lateral_strain": self._extract_number_after(q, ("lateral strain", "lateral")),
                    "axial_strain": self._extract_nonzero_number_after(q, ("axial strain", "axial")),
                },
            ).__dict__

        if self._mentions(q, "principal stress"):
            return ContinuumMechanicsProblem(
                kind="principal_stress_2d",
                raw_query=raw,
                data={
                    "sx": self._extract_number_after(q, ("sx", "sigma_x")),
                    "sy": self._extract_number_after(q, ("sy", "sigma_y")),
                    "txy": self._extract_number_after(q, ("txy", "tau_xy")),
                },
            ).__dict__

        if self._mentions(q, "von mises"):
            return ContinuumMechanicsProblem(
                kind="von_mises_plane_stress",
                raw_query=raw,
                data={
                    "sx": self._extract_number_after(q, ("sx", "sigma_x")),
                    "sy": self._extract_number_after(q, ("sy", "sigma_y")),
                    "txy": self._extract_number_after(q, ("txy", "tau_xy")),
                },
            ).__dict__

        if self._mentions(q, "hydrostatic pressure"):
            return ContinuumMechanicsProblem(
                kind="hydrostatic_pressure",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g")),
                    "depth": self._extract_nonnegative_number_after(q, ("depth", "h")),
                },
            ).__dict__

        if self._mentions(q, "reynolds"):
            return ContinuumMechanicsProblem(
                kind="reynolds_number",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity": self._extract_positive_number_after(q, ("velocity", "v")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "viscosity": self._extract_positive_number_after(q, ("viscosity", "mu")),
                },
            ).__dict__

        if self._mentions(q, "continuity incompressible"):
            return ContinuumMechanicsProblem(
                kind="continuity_incompressible",
                raw_query=raw,
                data={
                    "area1": self._extract_positive_number_after(q, ("area1", "a1")),
                    "velocity1": self._extract_number_after(q, ("velocity1", "v1")),
                    "area2": self._extract_positive_number_after(q, ("area2", "a2")),
                },
            ).__dict__

        if self._mentions(q, "strain energy density"):
            return ContinuumMechanicsProblem(
                kind="strain_energy_density_linear",
                raw_query=raw,
                data={
                    "stress": self._extract_number_after(q, ("stress", "sigma")),
                    "strain": self._extract_number_after(q, ("strain", "epsilon")),
                },
            ).__dict__

        if self._mentions(q, "traction"):
            normal_x, normal_y = self._extract_vector_pair_after(q, "normal")
            return ContinuumMechanicsProblem(
                kind="traction_vector_2d",
                raw_query=raw,
                data={
                    "xx": self._extract_number_after(q, ("xx",)),
                    "xy": self._extract_number_after(q, ("xy",)),
                    "yx": self._extract_number_after(q, ("yx",)),
                    "yy": self._extract_number_after(q, ("yy",)),
                    "normal_x": normal_x,
                    "normal_y": normal_y,
                },
            ).__dict__

        raise ValueError("Could not parse continuum mechanics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "normal_stress": self._solve_normal_stress,
            "shear_stress": self._solve_shear_stress,
            "engineering_strain": self._solve_engineering_strain,
            "true_strain": self._solve_true_strain,
            "volumetric_strain": self._solve_volumetric_strain,
            "hooke_stress": self._solve_hooke_stress,
            "hooke_strain": self._solve_hooke_strain,
            "young_modulus": self._solve_young_modulus,
            "shear_modulus": self._solve_shear_modulus,
            "bulk_modulus": self._solve_bulk_modulus,
            "poisson_ratio": self._solve_poisson_ratio,
            "lame_parameters": self._solve_lame_parameters,
            "principal_stress_2d": self._solve_principal_stress_2d,
            "max_shear_stress_2d": self._solve_max_shear_stress_2d,
            "von_mises_plane_stress": self._solve_von_mises_plane_stress,
            "hydrostatic_pressure": self._solve_hydrostatic_pressure,
            "reynolds_number": self._solve_reynolds_number,
            "continuity_incompressible": self._solve_continuity_incompressible,
            "strain_energy_density_linear": self._solve_strain_energy_density,
            "traction_vector_2d": self._solve_traction_vector_2d,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown continuum mechanics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ContinuumMechanicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]

            if key == "lambda_mu":
                ok = self._close(answer.result["lambda"], value[0]) and self._close(answer.result["mu"], value[1])
                return ok, answer.confidence if ok else 0.0

            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, (int, float)):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ContinuumMechanicsAnswer):
            return f"Continuum mechanics result: {answer}"

        lines = [
            "Continuum Mechanics Expert Decision",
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

    def _solve_definition(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("continuum_mechanics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_normal_stress(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        stress = p.data["force"] / p.data["area"]
        answer = self._answer("normal_stress", "Computed normal stress.", {"stress": stress, "unit": "Pa"}, 0.99)
        return answer, [Step("Use sigma=F/A", str(stress))]

    def _solve_shear_stress(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        stress = p.data["force"] / p.data["area"]
        answer = self._answer("shear_stress", "Computed shear stress.", {"shear_stress": stress, "unit": "Pa"}, 0.99)
        return answer, [Step("Use tau=F/A", str(stress))]

    def _solve_engineering_strain(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        strain = (p.data["final"] - p.data["original"]) / p.data["original"]
        answer = self._answer("engineering_strain", "Computed engineering strain.", {"strain": strain}, 0.99)
        return answer, [Step("Use epsilon=(L-L0)/L0", str(strain))]

    def _solve_true_strain(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        strain = math.log(p.data["final"] / p.data["original"])
        answer = self._answer("true_strain", "Computed logarithmic true strain.", {"true_strain": strain}, 0.99)
        return answer, [Step("Use epsilon_true=ln(L/L0)", str(strain))]

    def _solve_volumetric_strain(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        strain = (p.data["final_volume"] - p.data["initial_volume"]) / p.data["initial_volume"]
        answer = self._answer("volumetric_strain", "Computed volumetric strain.", {"volumetric_strain": strain}, 0.99)
        return answer, [Step("Use DeltaV/V0", str(strain))]

    def _solve_hooke_stress(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        stress = p.data["young"] * p.data["strain"]
        answer = self._answer("hooke_stress", "Computed stress from Hooke's law.", {"stress": stress, "unit": "Pa"}, 0.99)
        return answer, [Step("Use sigma=E*epsilon", str(stress))]

    def _solve_hooke_strain(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        strain = p.data["stress"] / p.data["young"]
        answer = self._answer("hooke_strain", "Computed strain from Hooke's law.", {"strain": strain}, 0.99)
        return answer, [Step("Use epsilon=sigma/E", str(strain))]

    def _solve_young_modulus(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        young = p.data["stress"] / p.data["strain"]
        answer = self._answer("young_modulus", "Computed Young's modulus.", {"young_modulus": young, "unit": "Pa"}, 0.99)
        return answer, [Step("Use E=sigma/epsilon", str(young))]

    def _solve_shear_modulus(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        shear_modulus = p.data["shear_stress"] / p.data["shear_strain"]
        answer = self._answer("shear_modulus", "Computed shear modulus.", {"shear_modulus": shear_modulus, "unit": "Pa"}, 0.99)
        return answer, [Step("Use G=tau/gamma", str(shear_modulus))]

    def _solve_bulk_modulus(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        bulk = p.data["pressure"] / p.data["volumetric_strain"]
        answer = self._answer("bulk_modulus", "Computed bulk modulus magnitude.", {"bulk_modulus": bulk, "unit": "Pa"}, 0.98)
        return answer, [Step("Use K=pressure/volumetric strain", str(bulk))]

    def _solve_poisson_ratio(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        nu = -p.data["lateral_strain"] / p.data["axial_strain"]
        answer = self._answer("poisson_ratio", "Computed Poisson ratio.", {"poisson_ratio": nu}, 0.99)
        return answer, [Step("Use nu=-lateral/axial", str(nu))]

    def _solve_lame_parameters(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        e = p.data["young"]
        nu = p.data["poisson"]

        if abs(1 + nu) < 1e-12 or abs(1 - 2 * nu) < 1e-12:
            raise ValueError("Invalid Poisson ratio for Lame parameter formulas.")

        lam = e * nu / ((1 + nu) * (1 - 2 * nu))
        mu = e / (2 * (1 + nu))

        answer = self._answer(
            "lame_parameters",
            "Computed Lame parameters from Young's modulus and Poisson ratio.",
            {"lambda": lam, "mu": mu, "unit": "Pa"},
            0.99,
        )
        return answer, [Step("Use lambda=E*nu/((1+nu)*(1-2*nu))", str(lam)), Step("Use mu=E/(2*(1+nu))", str(mu))]

    def _solve_principal_stress_2d(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        sx, sy, txy = p.data["sx"], p.data["sy"], p.data["txy"]
        center = (sx + sy) / 2
        radius = math.sqrt(((sx - sy) / 2) ** 2 + txy**2)
        s1 = center + radius
        s2 = center - radius

        answer = self._answer(
            "principal_stress_2d",
            "Computed 2D principal stresses.",
            {"sigma_1": s1, "sigma_2": s2, "center": center, "radius": radius},
            0.99,
        )
        return answer, [Step("Use Mohr-circle principal stress formula", f"s1={s1}, s2={s2}")]

    def _solve_max_shear_stress_2d(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        sx, sy, txy = p.data["sx"], p.data["sy"], p.data["txy"]
        max_shear = math.sqrt(((sx - sy) / 2) ** 2 + txy**2)

        answer = self._answer(
            "max_shear_stress_2d",
            "Computed 2D maximum in-plane shear stress.",
            {"max_shear_stress": max_shear},
            0.99,
        )
        return answer, [Step("Use Mohr-circle radius", str(max_shear))]

    def _solve_von_mises_plane_stress(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        sx, sy, txy = p.data["sx"], p.data["sy"], p.data["txy"]
        vm = math.sqrt(sx**2 - sx * sy + sy**2 + 3 * txy**2)

        answer = self._answer(
            "von_mises_plane_stress",
            "Computed plane-stress von Mises equivalent stress.",
            {"von_mises": vm},
            0.99,
        )
        return answer, [Step("Use sqrt(sx^2-sx*sy+sy^2+3*txy^2)", str(vm))]

    def _solve_hydrostatic_pressure(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        pressure = p.data["density"] * p.data["gravity"] * p.data["depth"]
        answer = self._answer("hydrostatic_pressure", "Computed hydrostatic pressure.", {"pressure": pressure, "unit": "Pa"}, 0.99)
        return answer, [Step("Use p=rho*g*h", str(pressure))]

    def _solve_reynolds_number(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        re_value = p.data["density"] * p.data["velocity"] * p.data["length"] / p.data["viscosity"]

        if re_value < 2300:
            regime = "laminar"
        elif re_value < 4000:
            regime = "transitional"
        else:
            regime = "turbulent"

        answer = self._answer(
            "reynolds_number",
            "Computed Reynolds number and estimated flow regime.",
            {"reynolds_number": re_value, "regime": regime},
            0.99,
        )
        return answer, [Step("Use Re=rho*v*L/mu", str(re_value)), Step("Classify via canonical pipe-flow thresholds", regime)]

    def _solve_continuity_incompressible(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        velocity2 = p.data["area1"] * p.data["velocity1"] / p.data["area2"]
        flow_rate = p.data["area1"] * p.data["velocity1"]

        answer = self._answer(
            "continuity_incompressible",
            "Computed downstream velocity using incompressible continuity.",
            {"velocity2": velocity2, "flow_rate": flow_rate},
            0.99,
        )
        return answer, [Step("Use A1*v1=A2*v2", str(velocity2))]

    def _solve_strain_energy_density(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        energy = 0.5 * p.data["stress"] * p.data["strain"]
        answer = self._answer(
            "strain_energy_density",
            "Computed linear elastic strain energy density.",
            {"energy_density": energy, "unit": "J/m^3"},
            0.99,
        )
        return answer, [Step("Use U=0.5*sigma*epsilon", str(energy))]

    def _solve_traction_vector_2d(self, p: ContinuumMechanicsProblem) -> tuple[ContinuumMechanicsAnswer, list[Step]]:
        xx, xy, yx, yy = p.data["xx"], p.data["xy"], p.data["yx"], p.data["yy"]
        nx, ny = p.data["normal_x"], p.data["normal_y"]

        traction = [xx * nx + xy * ny, yx * nx + yy * ny]

        answer = self._answer(
            "traction_vector_2d",
            "Computed Cauchy traction vector t = sigma*n.",
            {"traction": traction},
            0.99,
        )
        return answer, [Step("Multiply stress tensor by unit normal", str(traction))]

    def _expected_value(self, p: ContinuumMechanicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["continuum_mechanics"])}

        if p.kind == "normal_stress":
            return {"key": "stress", "value": d["force"] / d["area"]}

        if p.kind == "shear_stress":
            return {"key": "shear_stress", "value": d["force"] / d["area"]}

        if p.kind == "engineering_strain":
            return {"key": "strain", "value": (d["final"] - d["original"]) / d["original"]}

        if p.kind == "true_strain":
            return {"key": "true_strain", "value": math.log(d["final"] / d["original"])}

        if p.kind == "volumetric_strain":
            return {"key": "volumetric_strain", "value": (d["final_volume"] - d["initial_volume"]) / d["initial_volume"]}

        if p.kind == "hooke_stress":
            return {"key": "stress", "value": d["young"] * d["strain"]}

        if p.kind == "hooke_strain":
            return {"key": "strain", "value": d["stress"] / d["young"]}

        if p.kind == "young_modulus":
            return {"key": "young_modulus", "value": d["stress"] / d["strain"]}

        if p.kind == "shear_modulus":
            return {"key": "shear_modulus", "value": d["shear_stress"] / d["shear_strain"]}

        if p.kind == "bulk_modulus":
            return {"key": "bulk_modulus", "value": d["pressure"] / d["volumetric_strain"]}

        if p.kind == "poisson_ratio":
            return {"key": "poisson_ratio", "value": -d["lateral_strain"] / d["axial_strain"]}

        if p.kind == "lame_parameters":
            lam = d["young"] * d["poisson"] / ((1 + d["poisson"]) * (1 - 2 * d["poisson"]))
            mu = d["young"] / (2 * (1 + d["poisson"]))
            return {"key": "lambda_mu", "value": [lam, mu]}

        if p.kind == "principal_stress_2d":
            sx, sy, txy = d["sx"], d["sy"], d["txy"]
            center = (sx + sy) / 2
            radius = math.sqrt(((sx - sy) / 2) ** 2 + txy**2)
            return {"key": "sigma_1", "value": center + radius}

        if p.kind == "max_shear_stress_2d":
            sx, sy, txy = d["sx"], d["sy"], d["txy"]
            return {"key": "max_shear_stress", "value": math.sqrt(((sx - sy) / 2) ** 2 + txy**2)}

        if p.kind == "von_mises_plane_stress":
            sx, sy, txy = d["sx"], d["sy"], d["txy"]
            return {"key": "von_mises", "value": math.sqrt(sx**2 - sx * sy + sy**2 + 3 * txy**2)}

        if p.kind == "hydrostatic_pressure":
            return {"key": "pressure", "value": d["density"] * d["gravity"] * d["depth"]}

        if p.kind == "reynolds_number":
            return {"key": "reynolds_number", "value": d["density"] * d["velocity"] * d["length"] / d["viscosity"]}

        if p.kind == "continuity_incompressible":
            return {"key": "velocity2", "value": d["area1"] * d["velocity1"] / d["area2"]}

        if p.kind == "strain_energy_density_linear":
            return {"key": "energy_density", "value": 0.5 * d["stress"] * d["strain"]}

        if p.kind == "traction_vector_2d":
            return {
                "key": "traction",
                "value": [
                    d["xx"] * d["normal_x"] + d["xy"] * d["normal_y"],
                    d["yx"] * d["normal_x"] + d["yy"] * d["normal_y"],
                ],
            }

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ContinuumMechanicsAnswer:
        return ContinuumMechanicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Material is treated as a continuum rather than discrete particles.",
                "Small-strain linear formulas are used unless true strain or nonlinear behavior is requested.",
                "SI units are assumed unless stated otherwise.",
                "Tensor calculations are simplified to 2D where specified.",
                "Constitutive response is assumed isotropic and linear-elastic for elasticity formulas.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for full 3D stress tensor invariants, Navier-Stokes terms, deformation gradient, finite strain, or FEM-ready forms."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ContinuumMechanicsProblem:
        if isinstance(problem, ContinuumMechanicsProblem):
            return problem
        return ContinuumMechanicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("continuum-mechanics", "continuum mechanics")
            .replace("von-mises", "von mises")
            .replace("poisson's", "poisson")
            .replace("hooke's", "hooke")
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
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value for anchors {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) <= 1e-15:
            raise ValueError(f"Expected non-zero value for anchors {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected non-negative value for anchors {anchors}, got {value}.")
        return value

    @staticmethod
    def _extract_vector_pair_after(query: str, phrase: str) -> tuple[float, float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        values = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query[idx + len(phrase) :])
        if len(values) < 2:
            raise ValueError(f"Expected 2-vector values after '{phrase}'.")

        return float(values[0]), float(values[1])

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "continuum mechanics": "continuum_mechanics",
            "stress tensor": "stress_tensor",
            "strain tensor": "strain_tensor",
            "normal stress": "normal_stress",
            "shear stress": "shear_stress",
            "engineering strain": "engineering_strain",
            "true strain": "true_strain",
            "volumetric strain": "volumetric_strain",
            "hooke": "hookes_law",
            "young": "young_modulus",
            "bulk": "bulk_modulus",
            "shear modulus": "shear_modulus",
            "poisson": "poisson_ratio",
            "lame": "lame_parameters",
            "principal stress": "principal_stress",
            "von mises": "von_mises_stress",
            "hydrostatic": "hydrostatic_pressure",
            "reynolds": "reynolds_number",
            "continuity": "continuity_equation",
            "traction": "traction_vector",
            "cauchy": "cauchy_stress",
            "conservation": "conservation_laws",
            "strain energy density": "strain_energy_density",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "continuum_mechanics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
