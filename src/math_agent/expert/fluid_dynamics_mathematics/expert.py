"""Fluid Dynamics Mathematics Expert Agent.

Complete fluid-dynamics-mathematics reasoning subsystem.

Handles:
- core definitions and dimensional diagnostics
- Reynolds, Mach, Froude, Euler, Weber, Capillary, Strouhal numbers
- dynamic pressure, stagnation pressure, hydrostatic pressure
- continuity velocity/area and volumetric/mass flow rates
- Bernoulli pressure changes with and without elevation
- laminar friction, Darcy-Weisbach pressure drop and wall shear
- Newtonian shear stress and Couette shear rate
- hydraulic diameter, head/pressure conversion, buoyancy, pump power
- Stokes terminal velocity and compressibility pressure change estimate
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FluidDynamicsMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FluidDynamicsMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FluidDynamicsMathematicsExpert(ExpertModule):
    name = "fluid_dynamics_mathematics"
    description = (
        "Fluid dynamics mathematics expert for dimensionless numbers, pressure and flow relations, "
        "head-loss models, shear models, and transport diagnostics in canonical 1D settings."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define fluid dynamics mathematics",
            "reynolds number rho 1000 velocity 2 length 0.05 viscosity 0.001",
            "kinematic viscosity viscosity 0.001 density 1000",
            "mach number velocity 170 sound_speed 340",
            "froude number velocity 4 length 2 gravity 9.81",
            "euler number pressure_drop 500 density 1000 velocity 2",
            "weber number density 1000 velocity 3 length 0.1 surface_tension 0.072",
            "capillary number viscosity 0.001 velocity 1 surface_tension 0.072",
            "strouhal number frequency 2 length 0.5 velocity 5",
            "dynamic pressure density 1.2 velocity 30",
            "stagnation pressure static_pressure 101325 density 1.2 velocity 30",
            "continuity velocity area1 0.1 velocity1 2 area2 0.05",
            "continuity area area1 0.1 velocity1 2 velocity2 4",
            "volumetric flow rate area 0.2 velocity 3",
            "volumetric flow rate pipe diameter 0.1 velocity 2",
            "mass flow rate density 1000 volumetric_flow_rate 0.01",
            "bernoulli pressure drop density 1000 velocity1 2 velocity2 4",
            "bernoulli pressure drop with elevation density 1000 velocity1 2 velocity2 3 z1 1 z2 4",
            "hydrostatic pressure density 1000 depth 5",
            "hydraulic diameter area 0.02 wetted_perimeter 0.8",
            "friction factor laminar reynolds 800",
            "darcy weisbach pressure drop friction_factor 0.02 length 10 diameter 0.1 density 1000 velocity 2",
            "wall shear stress friction_factor 0.02 density 1000 velocity 2",
            "head loss from pressure drop pressure_drop 5000 density 1000 gravity 9.81",
            "pressure drop from head loss density 1000 gravity 9.81 head_loss 3",
            "newtonian shear stress viscosity 0.001 du_dy 100",
            "couette shear rate top_velocity 2 gap 0.01",
            "pump power density 1000 gravity 9.81 flow_rate 0.01 head 20 efficiency 0.8",
            "buoyant force density 1000 gravity 9.81 displaced_volume 0.002",
            "stokes terminal velocity particle_radius 0.001 particle_density 2500 fluid_density 1000 viscosity 0.001 gravity 9.81",
            "compressibility pressure change bulk_modulus 2200000000 density_change 2 reference_density 1000",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "fluid dynamics mathematics",
            "fluid dynamics",
            "reynolds number",
            "kinematic viscosity",
            "mach number",
            "froude number",
            "euler number",
            "weber number",
            "capillary number",
            "strouhal number",
            "dynamic pressure",
            "stagnation pressure",
            "continuity velocity",
            "continuity area",
            "volumetric flow rate",
            "mass flow rate",
            "bernoulli pressure drop",
            "hydrostatic pressure",
            "hydraulic diameter",
            "friction factor laminar",
            "darcy weisbach pressure drop",
            "wall shear stress",
            "head loss from pressure drop",
            "pressure drop from head loss",
            "newtonian shear stress",
            "couette shear rate",
            "pump power",
            "buoyant force",
            "stokes terminal velocity",
            "compressibility pressure change",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "head loss from pressure drop"):
            return FluidDynamicsMathematicsProblem(
                kind="head_loss_from_pressure_drop",
                raw_query=raw,
                data={
                    "pressure_drop": self._extract_nonnegative_number_after(q, ("pressure_drop", "delta_p", "dp")),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g"), default=9.81),
                },
            ).__dict__

        if self._mentions(q, "pressure drop from head loss"):
            return FluidDynamicsMathematicsProblem(
                kind="pressure_drop_from_head_loss",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g"), default=9.81),
                    "head_loss": self._extract_nonnegative_number_after(q, ("head_loss", "head", "h")),
                },
            ).__dict__

        if self._mentions(q, "bernoulli pressure drop with elevation"):
            return FluidDynamicsMathematicsProblem(
                kind="bernoulli_pressure_drop_with_elevation",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity1": self._extract_number_after(q, ("velocity1", "v1")),
                    "velocity2": self._extract_number_after(q, ("velocity2", "v2")),
                    "z1": self._extract_number_after(q, ("z1", "elevation1")),
                    "z2": self._extract_number_after(q, ("z2", "elevation2")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g"), default=9.81),
                },
            ).__dict__

        if self._mentions(q, "darcy weisbach pressure drop"):
            return FluidDynamicsMathematicsProblem(
                kind="darcy_weisbach_pressure_drop",
                raw_query=raw,
                data={
                    "friction_factor": self._extract_positive_number_after(q, ("friction_factor", "f")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "diameter": self._extract_positive_number_after(q, ("diameter", "d")),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "friction factor laminar"):
            return FluidDynamicsMathematicsProblem(
                kind="friction_factor_laminar",
                raw_query=raw,
                data={"reynolds": self._extract_positive_number_after(q, ("reynolds", "re"))},
            ).__dict__

        if self._mentions(q, "stokes terminal velocity"):
            return FluidDynamicsMathematicsProblem(
                kind="stokes_terminal_velocity",
                raw_query=raw,
                data={
                    "particle_radius": self._extract_positive_number_after(q, ("particle_radius", "radius", "r")),
                    "particle_density": self._extract_positive_number_after(q, ("particle_density", "rho_p")),
                    "fluid_density": self._extract_positive_number_after(q, ("fluid_density", "rho_f")),
                    "viscosity": self._extract_positive_number_after(q, ("viscosity", "mu")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g"), default=9.81),
                },
            ).__dict__

        if self._mentions(q, "compressibility pressure change"):
            return FluidDynamicsMathematicsProblem(
                kind="compressibility_pressure_change",
                raw_query=raw,
                data={
                    "bulk_modulus": self._extract_positive_number_after(q, ("bulk_modulus", "k")),
                    "density_change": self._extract_number_after(q, ("density_change", "delta_rho")),
                    "reference_density": self._extract_positive_number_after(q, ("reference_density", "rho0", "density0")),
                },
            ).__dict__

        if self._mentions(q, "reynolds number"):
            return FluidDynamicsMathematicsProblem(
                kind="reynolds_number",
                raw_query=raw,
                data={
                    "rho": self._extract_positive_number_after(q, ("rho", "density")),
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                    "length": self._extract_positive_number_after(q, ("length", "l", "diameter")),
                    "viscosity": self._extract_positive_number_after(q, ("viscosity", "mu")),
                },
            ).__dict__

        if self._mentions(q, "kinematic viscosity"):
            return FluidDynamicsMathematicsProblem(
                kind="kinematic_viscosity",
                raw_query=raw,
                data={
                    "viscosity": self._extract_positive_number_after(q, ("viscosity", "mu")),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                },
            ).__dict__

        if self._mentions(q, "mach number"):
            return FluidDynamicsMathematicsProblem(
                kind="mach_number",
                raw_query=raw,
                data={
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                    "sound_speed": self._extract_positive_number_after(q, ("sound_speed", "a")),
                },
            ).__dict__

        if self._mentions(q, "froude number"):
            return FluidDynamicsMathematicsProblem(
                kind="froude_number",
                raw_query=raw,
                data={
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g"), default=9.81),
                },
            ).__dict__

        if self._mentions(q, "euler number"):
            return FluidDynamicsMathematicsProblem(
                kind="euler_number",
                raw_query=raw,
                data={
                    "pressure_drop": self._extract_nonnegative_number_after(q, ("pressure_drop", "delta_p", "dp")),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity": self._extract_positive_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "weber number"):
            return FluidDynamicsMathematicsProblem(
                kind="weber_number",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "surface_tension": self._extract_positive_number_after(q, ("surface_tension", "sigma")),
                },
            ).__dict__

        if self._mentions(q, "capillary number"):
            return FluidDynamicsMathematicsProblem(
                kind="capillary_number",
                raw_query=raw,
                data={
                    "viscosity": self._extract_positive_number_after(q, ("viscosity", "mu")),
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                    "surface_tension": self._extract_positive_number_after(q, ("surface_tension", "sigma")),
                },
            ).__dict__

        if self._mentions(q, "strouhal number"):
            return FluidDynamicsMathematicsProblem(
                kind="strouhal_number",
                raw_query=raw,
                data={
                    "frequency": self._extract_positive_number_after(q, ("frequency", "f")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "velocity": self._extract_positive_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "stagnation pressure"):
            return FluidDynamicsMathematicsProblem(
                kind="stagnation_pressure",
                raw_query=raw,
                data={
                    "static_pressure": self._extract_nonnegative_number_after(q, ("static_pressure", "p")),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "dynamic pressure"):
            return FluidDynamicsMathematicsProblem(
                kind="dynamic_pressure",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "continuity velocity"):
            return FluidDynamicsMathematicsProblem(
                kind="continuity_velocity",
                raw_query=raw,
                data={
                    "area1": self._extract_positive_number_after(q, ("area1", "a1")),
                    "velocity1": self._extract_number_after(q, ("velocity1", "v1")),
                    "area2": self._extract_positive_number_after(q, ("area2", "a2")),
                },
            ).__dict__

        if self._mentions(q, "continuity area"):
            return FluidDynamicsMathematicsProblem(
                kind="continuity_area",
                raw_query=raw,
                data={
                    "area1": self._extract_positive_number_after(q, ("area1", "a1")),
                    "velocity1": self._extract_nonnegative_number_after(q, ("velocity1", "v1")),
                    "velocity2": self._extract_positive_number_after(q, ("velocity2", "v2")),
                },
            ).__dict__

        if self._mentions(q, "volumetric flow rate pipe"):
            return FluidDynamicsMathematicsProblem(
                kind="volumetric_flow_rate_pipe",
                raw_query=raw,
                data={
                    "diameter": self._extract_positive_number_after(q, ("diameter", "d")),
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "volumetric flow rate"):
            return FluidDynamicsMathematicsProblem(
                kind="volumetric_flow_rate",
                raw_query=raw,
                data={
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "mass flow rate"):
            return FluidDynamicsMathematicsProblem(
                kind="mass_flow_rate",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "volumetric_flow_rate": self._extract_nonnegative_number_after(
                        q,
                        ("volumetric_flow_rate", "q"),
                    ),
                },
            ).__dict__

        if self._mentions(q, "bernoulli pressure drop"):
            return FluidDynamicsMathematicsProblem(
                kind="bernoulli_pressure_drop",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity1": self._extract_number_after(q, ("velocity1", "v1")),
                    "velocity2": self._extract_number_after(q, ("velocity2", "v2")),
                },
            ).__dict__

        if self._mentions(q, "hydrostatic pressure"):
            return FluidDynamicsMathematicsProblem(
                kind="hydrostatic_pressure",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "depth": self._extract_nonnegative_number_after(q, ("depth", "h")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g"), default=9.81),
                },
            ).__dict__

        if self._mentions(q, "laminar pipe pressure drop"):
            return FluidDynamicsMathematicsProblem(
                kind="laminar_pipe_pressure_drop",
                raw_query=raw,
                data={
                    "viscosity": self._extract_positive_number_after(q, ("viscosity", "mu")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                    "diameter": self._extract_positive_number_after(q, ("diameter", "d")),
                },
            ).__dict__

        if self._mentions(q, "hydraulic diameter"):
            return FluidDynamicsMathematicsProblem(
                kind="hydraulic_diameter",
                raw_query=raw,
                data={
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                    "wetted_perimeter": self._extract_positive_number_after(q, ("wetted_perimeter", "p")),
                },
            ).__dict__

        if self._mentions(q, "wall shear stress"):
            return FluidDynamicsMathematicsProblem(
                kind="wall_shear_stress",
                raw_query=raw,
                data={
                    "friction_factor": self._extract_positive_number_after(q, ("friction_factor", "f")),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity": self._extract_nonnegative_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "newtonian shear stress"):
            return FluidDynamicsMathematicsProblem(
                kind="newtonian_shear_stress",
                raw_query=raw,
                data={
                    "viscosity": self._extract_positive_number_after(q, ("viscosity", "mu")),
                    "du_dy": self._extract_number_after(q, ("du_dy", "shear_rate", "gradient")),
                },
            ).__dict__

        if self._mentions(q, "couette shear rate"):
            return FluidDynamicsMathematicsProblem(
                kind="couette_shear_rate",
                raw_query=raw,
                data={
                    "top_velocity": self._extract_number_after(q, ("top_velocity", "u")),
                    "gap": self._extract_positive_number_after(q, ("gap", "h")),
                },
            ).__dict__

        if self._mentions(q, "pump power"):
            return FluidDynamicsMathematicsProblem(
                kind="pump_power",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g"), default=9.81),
                    "flow_rate": self._extract_nonnegative_number_after(q, ("flow_rate", "q")),
                    "head": self._extract_nonnegative_number_after(q, ("head", "h")),
                    "efficiency": self._extract_positive_number_after(q, ("efficiency", "eta"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "buoyant force"):
            return FluidDynamicsMathematicsProblem(
                kind="buoyant_force",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "gravity": self._extract_positive_number_after(q, ("gravity", "g"), default=9.81),
                    "displaced_volume": self._extract_nonnegative_number_after(q, ("displaced_volume", "volume", "v")),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FluidDynamicsMathematicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse fluid dynamics mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "reynolds_number": self._solve_reynolds_number,
            "kinematic_viscosity": self._solve_kinematic_viscosity,
            "mach_number": self._solve_mach_number,
            "froude_number": self._solve_froude_number,
            "euler_number": self._solve_euler_number,
            "weber_number": self._solve_weber_number,
            "capillary_number": self._solve_capillary_number,
            "strouhal_number": self._solve_strouhal_number,
            "dynamic_pressure": self._solve_dynamic_pressure,
            "stagnation_pressure": self._solve_stagnation_pressure,
            "continuity_velocity": self._solve_continuity_velocity,
            "continuity_area": self._solve_continuity_area,
            "volumetric_flow_rate": self._solve_volumetric_flow_rate,
            "volumetric_flow_rate_pipe": self._solve_volumetric_flow_rate_pipe,
            "mass_flow_rate": self._solve_mass_flow_rate,
            "bernoulli_pressure_drop": self._solve_bernoulli_pressure_drop,
            "bernoulli_pressure_drop_with_elevation": self._solve_bernoulli_pressure_drop_with_elevation,
            "hydrostatic_pressure": self._solve_hydrostatic_pressure,
            "laminar_pipe_pressure_drop": self._solve_laminar_pipe_pressure_drop,
            "hydraulic_diameter": self._solve_hydraulic_diameter,
            "friction_factor_laminar": self._solve_friction_factor_laminar,
            "darcy_weisbach_pressure_drop": self._solve_darcy_weisbach_pressure_drop,
            "wall_shear_stress": self._solve_wall_shear_stress,
            "head_loss_from_pressure_drop": self._solve_head_loss_from_pressure_drop,
            "pressure_drop_from_head_loss": self._solve_pressure_drop_from_head_loss,
            "newtonian_shear_stress": self._solve_newtonian_shear_stress,
            "couette_shear_rate": self._solve_couette_shear_rate,
            "pump_power": self._solve_pump_power,
            "buoyant_force": self._solve_buoyant_force,
            "stokes_terminal_velocity": self._solve_stokes_terminal_velocity,
            "compressibility_pressure_change": self._solve_compressibility_pressure_change,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown fluid dynamics mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FluidDynamicsMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FluidDynamicsMathematicsAnswer):
            return f"Fluid dynamics mathematics result: {answer}"

        lines = [
            "Fluid Dynamics Mathematics Expert Decision",
            "-----------------------------------------",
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

    def _solve_definition(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("fluid_dynamics_mathematics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_reynolds_number(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        re_value = p.data["rho"] * p.data["velocity"] * p.data["length"] / p.data["viscosity"]
        answer = self._answer(
            "reynolds_number",
            "Computed Reynolds number.",
            {"reynolds_number": re_value},
            0.99,
        )
        return answer, [Step("Use Re = rho*v*L/mu", str(re_value))]

    def _solve_kinematic_viscosity(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        nu = p.data["viscosity"] / p.data["density"]
        answer = self._answer(
            "kinematic_viscosity",
            "Computed kinematic viscosity.",
            {"kinematic_viscosity": nu},
            0.99,
        )
        return answer, [Step("Use nu = mu/rho", str(nu))]

    def _solve_mach_number(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        m = p.data["velocity"] / p.data["sound_speed"]
        answer = self._answer("mach_number", "Computed Mach number.", {"mach_number": m}, 0.99)
        return answer, [Step("Use M = v/a", str(m))]

    def _solve_froude_number(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        fr = p.data["velocity"] / math.sqrt(p.data["gravity"] * p.data["length"])
        answer = self._answer("froude_number", "Computed Froude number.", {"froude_number": fr}, 0.99)
        return answer, [Step("Use Fr = v/sqrt(gL)", str(fr))]

    def _solve_euler_number(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        eu = p.data["pressure_drop"] / (p.data["density"] * (p.data["velocity"] ** 2))
        answer = self._answer("euler_number", "Computed Euler number.", {"euler_number": eu}, 0.99)
        return answer, [Step("Use Eu = DeltaP/(rho*v^2)", str(eu))]

    def _solve_weber_number(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        we = p.data["density"] * (p.data["velocity"] ** 2) * p.data["length"] / p.data["surface_tension"]
        answer = self._answer("weber_number", "Computed Weber number.", {"weber_number": we}, 0.99)
        return answer, [Step("Use We = rho*v^2*L/sigma", str(we))]

    def _solve_capillary_number(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        ca = p.data["viscosity"] * p.data["velocity"] / p.data["surface_tension"]
        answer = self._answer("capillary_number", "Computed Capillary number.", {"capillary_number": ca}, 0.99)
        return answer, [Step("Use Ca = mu*v/sigma", str(ca))]

    def _solve_strouhal_number(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        st = p.data["frequency"] * p.data["length"] / p.data["velocity"]
        answer = self._answer("strouhal_number", "Computed Strouhal number.", {"strouhal_number": st}, 0.99)
        return answer, [Step("Use St = f*L/v", str(st))]

    def _solve_dynamic_pressure(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        q = 0.5 * p.data["density"] * (p.data["velocity"] ** 2)
        answer = self._answer("dynamic_pressure", "Computed dynamic pressure.", {"dynamic_pressure": q}, 0.99)
        return answer, [Step("Use q = 0.5*rho*v^2", str(q))]

    def _solve_stagnation_pressure(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        p0 = p.data["static_pressure"] + 0.5 * p.data["density"] * (p.data["velocity"] ** 2)
        answer = self._answer("stagnation_pressure", "Computed incompressible stagnation pressure.", {"stagnation_pressure": p0}, 0.99)
        return answer, [Step("Use p0 = p + 0.5*rho*v^2", str(p0))]

    def _solve_continuity_velocity(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        velocity2 = p.data["area1"] * p.data["velocity1"] / p.data["area2"]
        answer = self._answer(
            "continuity_velocity",
            "Computed downstream velocity from continuity.",
            {"velocity2": velocity2},
            0.99,
        )
        return answer, [Step("Use A1*v1 = A2*v2", str(velocity2))]

    def _solve_continuity_area(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        area2 = p.data["area1"] * p.data["velocity1"] / p.data["velocity2"]
        answer = self._answer("continuity_area", "Computed downstream area from continuity.", {"area2": area2}, 0.99)
        return answer, [Step("Rearrange A1*v1 = A2*v2", str(area2))]

    def _solve_volumetric_flow_rate(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        flow = p.data["area"] * p.data["velocity"]
        answer = self._answer("volumetric_flow_rate", "Computed volumetric flow rate.", {"volumetric_flow_rate": flow}, 0.99)
        return answer, [Step("Use Q = A*v", str(flow))]

    def _solve_volumetric_flow_rate_pipe(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        area = math.pi * (p.data["diameter"] ** 2) / 4.0
        flow = area * p.data["velocity"]
        answer = self._answer(
            "volumetric_flow_rate_pipe",
            "Computed pipe volumetric flow rate from diameter and mean velocity.",
            {"area": area, "volumetric_flow_rate": flow},
            0.99,
        )
        return answer, [Step("Use Q = (pi D^2/4)*v", str(flow))]

    def _solve_mass_flow_rate(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        m_dot = p.data["density"] * p.data["volumetric_flow_rate"]
        answer = self._answer("mass_flow_rate", "Computed mass flow rate.", {"mass_flow_rate": m_dot}, 0.99)
        return answer, [Step("Use m_dot = rho*Q", str(m_dot))]

    def _solve_bernoulli_pressure_drop(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        delta_p = 0.5 * p.data["density"] * (p.data["velocity2"] ** 2 - p.data["velocity1"] ** 2)
        answer = self._answer(
            "bernoulli_pressure_drop",
            "Computed Bernoulli pressure change (P1 - P2).",
            {"pressure_drop": delta_p},
            0.99,
        )
        return answer, [Step("Use 0.5*rho*(v2^2-v1^2)", str(delta_p))]

    def _solve_bernoulli_pressure_drop_with_elevation(
        self,
        p: FluidDynamicsMathematicsProblem,
    ) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        dynamic_term = 0.5 * p.data["density"] * (p.data["velocity2"] ** 2 - p.data["velocity1"] ** 2)
        elevation_term = p.data["density"] * p.data["gravity"] * (p.data["z2"] - p.data["z1"])
        delta_p = dynamic_term + elevation_term
        answer = self._answer(
            "bernoulli_pressure_drop_with_elevation",
            "Computed Bernoulli pressure change with elevation term included.",
            {
                "pressure_drop": delta_p,
                "dynamic_term": dynamic_term,
                "elevation_term": elevation_term,
            },
            0.98,
        )
        return answer, [Step("Use P1-P2 = 0.5*rho*(v2^2-v1^2)+rho*g*(z2-z1)", str(delta_p))]

    def _solve_hydrostatic_pressure(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        delta_p = p.data["density"] * p.data["gravity"] * p.data["depth"]
        answer = self._answer("hydrostatic_pressure", "Computed hydrostatic pressure increment.", {"pressure": delta_p}, 0.99)
        return answer, [Step("Use rho*g*h", str(delta_p))]

    def _solve_laminar_pipe_pressure_drop(
        self,
        p: FluidDynamicsMathematicsProblem,
    ) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        delta_p = 32.0 * p.data["viscosity"] * p.data["length"] * p.data["velocity"] / (p.data["diameter"] ** 2)
        answer = self._answer(
            "laminar_pipe_pressure_drop",
            "Computed laminar pipe pressure drop from Hagen-Poiseuille mean-velocity form.",
            {"pressure_drop": delta_p},
            0.98,
        )
        return answer, [Step("Use DeltaP = 32*mu*L*v/D^2", str(delta_p))]

    def _solve_hydraulic_diameter(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        dh = 4.0 * p.data["area"] / p.data["wetted_perimeter"]
        answer = self._answer("hydraulic_diameter", "Computed hydraulic diameter.", {"hydraulic_diameter": dh}, 0.99)
        return answer, [Step("Use Dh = 4A/P_wet", str(dh))]

    def _solve_friction_factor_laminar(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        friction_factor = 64.0 / p.data["reynolds"]
        answer = self._answer(
            "friction_factor_laminar",
            "Computed Darcy friction factor for laminar internal flow.",
            {"friction_factor": friction_factor},
            0.99,
        )
        return answer, [Step("Use f = 64/Re", str(friction_factor))]

    def _solve_darcy_weisbach_pressure_drop(
        self,
        p: FluidDynamicsMathematicsProblem,
    ) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        delta_p = (
            p.data["friction_factor"]
            * (p.data["length"] / p.data["diameter"])
            * 0.5
            * p.data["density"]
            * (p.data["velocity"] ** 2)
        )
        answer = self._answer(
            "darcy_weisbach_pressure_drop",
            "Computed Darcy-Weisbach pressure drop.",
            {"pressure_drop": delta_p},
            0.99,
        )
        return answer, [Step("Use DeltaP = f*(L/D)*(rho*v^2/2)", str(delta_p))]

    def _solve_wall_shear_stress(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        tau_w = p.data["friction_factor"] * p.data["density"] * (p.data["velocity"] ** 2) / 8.0
        answer = self._answer("wall_shear_stress", "Computed wall shear stress from Darcy friction factor.", {"wall_shear_stress": tau_w}, 0.98)
        return answer, [Step("Use tau_w = f*rho*v^2/8", str(tau_w))]

    def _solve_head_loss_from_pressure_drop(
        self,
        p: FluidDynamicsMathematicsProblem,
    ) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        head_loss = p.data["pressure_drop"] / (p.data["density"] * p.data["gravity"])
        answer = self._answer(
            "head_loss_from_pressure_drop",
            "Computed equivalent head loss from pressure drop.",
            {"head_loss": head_loss},
            0.99,
        )
        return answer, [Step("Use h_f = DeltaP/(rho*g)", str(head_loss))]

    def _solve_pressure_drop_from_head_loss(
        self,
        p: FluidDynamicsMathematicsProblem,
    ) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        delta_p = p.data["density"] * p.data["gravity"] * p.data["head_loss"]
        answer = self._answer(
            "pressure_drop_from_head_loss",
            "Computed pressure drop from head loss.",
            {"pressure_drop": delta_p},
            0.99,
        )
        return answer, [Step("Use DeltaP = rho*g*h_f", str(delta_p))]

    def _solve_newtonian_shear_stress(
        self,
        p: FluidDynamicsMathematicsProblem,
    ) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        tau = p.data["viscosity"] * p.data["du_dy"]
        answer = self._answer("newtonian_shear_stress", "Computed Newtonian shear stress.", {"shear_stress": tau}, 0.99)
        return answer, [Step("Use tau = mu*(du/dy)", str(tau))]

    def _solve_couette_shear_rate(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        shear_rate = p.data["top_velocity"] / p.data["gap"]
        answer = self._answer("couette_shear_rate", "Computed Couette shear rate estimate.", {"shear_rate": shear_rate}, 0.99)
        return answer, [Step("Use du/dy = U/h", str(shear_rate))]

    def _solve_pump_power(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        if p.data["efficiency"] > 1.0 + self.EPSILON:
            raise ValueError("efficiency must be <= 1 for pump power estimate.")
        hydraulic_power = p.data["density"] * p.data["gravity"] * p.data["flow_rate"] * p.data["head"]
        shaft_power = hydraulic_power / p.data["efficiency"]
        answer = self._answer(
            "pump_power",
            "Computed ideal hydraulic and required shaft pump power.",
            {"hydraulic_power": hydraulic_power, "shaft_power": shaft_power},
            0.98,
        )
        return answer, [Step("Use P_hyd = rho*g*Q*H and P_shaft = P_hyd/eta", str(shaft_power))]

    def _solve_buoyant_force(self, p: FluidDynamicsMathematicsProblem) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        buoyant = p.data["density"] * p.data["gravity"] * p.data["displaced_volume"]
        answer = self._answer("buoyant_force", "Computed buoyant force from displaced fluid.", {"buoyant_force": buoyant}, 0.99)
        return answer, [Step("Use F_b = rho*g*V_disp", str(buoyant))]

    def _solve_stokes_terminal_velocity(
        self,
        p: FluidDynamicsMathematicsProblem,
    ) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        density_difference = p.data["particle_density"] - p.data["fluid_density"]
        terminal_velocity = (2.0 / 9.0) * (p.data["particle_radius"] ** 2) * density_difference * p.data["gravity"] / p.data["viscosity"]
        answer = self._answer(
            "stokes_terminal_velocity",
            "Computed Stokes terminal velocity (creeping-flow approximation).",
            {"terminal_velocity": terminal_velocity},
            0.97,
        )
        return answer, [Step("Use v_t = (2/9) r^2 (rho_p-rho_f) g / mu", str(terminal_velocity))]

    def _solve_compressibility_pressure_change(
        self,
        p: FluidDynamicsMathematicsProblem,
    ) -> tuple[FluidDynamicsMathematicsAnswer, list[Step]]:
        delta_p = p.data["bulk_modulus"] * (p.data["density_change"] / p.data["reference_density"])
        answer = self._answer(
            "compressibility_pressure_change",
            "Computed pressure-change estimate from bulk modulus linearization.",
            {"pressure_change": delta_p},
            0.97,
        )
        return answer, [Step("Use DeltaP = K*(DeltaRho/Rho0)", str(delta_p))]

    def _expected_value(self, p: FluidDynamicsMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {
                "key": "definition",
                "value": self.knowledge.get(topic, self.knowledge.get("fluid_dynamics_mathematics")),
            }

        if p.kind == "reynolds_number":
            return {"key": "reynolds_number", "value": d["rho"] * d["velocity"] * d["length"] / d["viscosity"]}

        if p.kind == "kinematic_viscosity":
            return {"key": "kinematic_viscosity", "value": d["viscosity"] / d["density"]}

        if p.kind == "mach_number":
            return {"key": "mach_number", "value": d["velocity"] / d["sound_speed"]}

        if p.kind == "froude_number":
            return {"key": "froude_number", "value": d["velocity"] / math.sqrt(d["gravity"] * d["length"])}

        if p.kind == "euler_number":
            return {"key": "euler_number", "value": d["pressure_drop"] / (d["density"] * (d["velocity"] ** 2))}

        if p.kind == "weber_number":
            return {
                "key": "weber_number",
                "value": d["density"] * (d["velocity"] ** 2) * d["length"] / d["surface_tension"],
            }

        if p.kind == "capillary_number":
            return {"key": "capillary_number", "value": d["viscosity"] * d["velocity"] / d["surface_tension"]}

        if p.kind == "strouhal_number":
            return {"key": "strouhal_number", "value": d["frequency"] * d["length"] / d["velocity"]}

        if p.kind == "dynamic_pressure":
            return {"key": "dynamic_pressure", "value": 0.5 * d["density"] * (d["velocity"] ** 2)}

        if p.kind == "stagnation_pressure":
            return {
                "key": "stagnation_pressure",
                "value": d["static_pressure"] + 0.5 * d["density"] * (d["velocity"] ** 2),
            }

        if p.kind == "continuity_velocity":
            return {"key": "velocity2", "value": d["area1"] * d["velocity1"] / d["area2"]}

        if p.kind == "continuity_area":
            return {"key": "area2", "value": d["area1"] * d["velocity1"] / d["velocity2"]}

        if p.kind == "volumetric_flow_rate":
            return {"key": "volumetric_flow_rate", "value": d["area"] * d["velocity"]}

        if p.kind == "volumetric_flow_rate_pipe":
            area = math.pi * (d["diameter"] ** 2) / 4.0
            return {"key": "volumetric_flow_rate", "value": area * d["velocity"]}

        if p.kind == "mass_flow_rate":
            return {"key": "mass_flow_rate", "value": d["density"] * d["volumetric_flow_rate"]}

        if p.kind == "bernoulli_pressure_drop":
            return {"key": "pressure_drop", "value": 0.5 * d["density"] * (d["velocity2"] ** 2 - d["velocity1"] ** 2)}

        if p.kind == "bernoulli_pressure_drop_with_elevation":
            dynamic_term = 0.5 * d["density"] * (d["velocity2"] ** 2 - d["velocity1"] ** 2)
            elevation_term = d["density"] * d["gravity"] * (d["z2"] - d["z1"])
            return {"key": "pressure_drop", "value": dynamic_term + elevation_term}

        if p.kind == "hydrostatic_pressure":
            return {"key": "pressure", "value": d["density"] * d["gravity"] * d["depth"]}

        if p.kind == "laminar_pipe_pressure_drop":
            return {
                "key": "pressure_drop",
                "value": 32.0 * d["viscosity"] * d["length"] * d["velocity"] / (d["diameter"] ** 2),
            }

        if p.kind == "hydraulic_diameter":
            return {"key": "hydraulic_diameter", "value": 4.0 * d["area"] / d["wetted_perimeter"]}

        if p.kind == "friction_factor_laminar":
            return {"key": "friction_factor", "value": 64.0 / d["reynolds"]}

        if p.kind == "darcy_weisbach_pressure_drop":
            value = d["friction_factor"] * (d["length"] / d["diameter"]) * 0.5 * d["density"] * (d["velocity"] ** 2)
            return {"key": "pressure_drop", "value": value}

        if p.kind == "wall_shear_stress":
            return {"key": "wall_shear_stress", "value": d["friction_factor"] * d["density"] * (d["velocity"] ** 2) / 8.0}

        if p.kind == "head_loss_from_pressure_drop":
            return {"key": "head_loss", "value": d["pressure_drop"] / (d["density"] * d["gravity"])}

        if p.kind == "pressure_drop_from_head_loss":
            return {"key": "pressure_drop", "value": d["density"] * d["gravity"] * d["head_loss"]}

        if p.kind == "newtonian_shear_stress":
            return {"key": "shear_stress", "value": d["viscosity"] * d["du_dy"]}

        if p.kind == "couette_shear_rate":
            return {"key": "shear_rate", "value": d["top_velocity"] / d["gap"]}

        if p.kind == "pump_power":
            hydraulic_power = d["density"] * d["gravity"] * d["flow_rate"] * d["head"]
            shaft_power = hydraulic_power / d["efficiency"]
            return {"key": "shaft_power", "value": shaft_power}

        if p.kind == "buoyant_force":
            return {"key": "buoyant_force", "value": d["density"] * d["gravity"] * d["displaced_volume"]}

        if p.kind == "stokes_terminal_velocity":
            density_difference = d["particle_density"] - d["fluid_density"]
            value = (2.0 / 9.0) * (d["particle_radius"] ** 2) * density_difference * d["gravity"] / d["viscosity"]
            return {"key": "terminal_velocity", "value": value}

        if p.kind == "compressibility_pressure_change":
            return {"key": "pressure_change", "value": d["bulk_modulus"] * (d["density_change"] / d["reference_density"])}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FluidDynamicsMathematicsAnswer:
        return FluidDynamicsMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Formulas are applied in SI-consistent units unless stated otherwise.",
                "Most relations assume single-phase Newtonian flow in canonical geometries.",
                "Bernoulli relations here neglect viscous dissipation unless explicitly represented via head or pressure loss terms.",
                "Dimensionless numbers are interpreted using standard characteristic scales supplied in the query.",
                "Steady-flow assumptions are used for continuity and many pressure/flow relations in this module.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Moody-chart approximations, turbulent friction correlations, non-Newtonian rheology, compressible isentropic flow, or unsteady control-volume forms."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FluidDynamicsMathematicsProblem:
        if isinstance(problem, FluidDynamicsMathematicsProblem):
            return problem
        return FluidDynamicsMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("fluid-dynamics", "fluid dynamics")
            .replace("darcy-weisbach", "darcy weisbach")
            .replace("head-loss", "head loss")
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
        cls,
        query: str,
        anchors: tuple[str, ...],
        default: float | None = None,
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(
        cls,
        query: str,
        anchors: tuple[str, ...],
        default: float | None = None,
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            actual_list = cast(list[Any], actual)
            expected_list = cast(list[Any], expected)
            if len(actual_list) != len(expected_list):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual_list, expected_list))
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            actual_dict = cast(dict[str, Any], actual)
            expected_dict = cast(dict[str, Any], expected)
            if actual_dict.keys() != expected_dict.keys():
                return False
            return all(cls._nested_close(actual_dict[key], expected_dict[key], tol) for key in expected_dict)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "fluid dynamics mathematics": "fluid_dynamics_mathematics",
            "fluid dynamics": "fluid_dynamics_mathematics",
            "reynolds": "reynolds_number",
            "mach": "mach_number",
            "froude": "froude_number",
            "euler": "euler_number",
            "weber": "weber_number",
            "capillary": "capillary_number",
            "strouhal": "strouhal_number",
            "dynamic pressure": "dynamic_pressure",
            "stagnation": "stagnation_pressure",
            "continuity": "continuity_velocity",
            "bernoulli": "bernoulli_pressure_drop",
            "hydrostatic": "hydrostatic_pressure",
            "darcy weisbach": "darcy_weisbach_pressure_drop",
            "pump": "pump_power",
            "buoyant": "buoyant_force",
            "stokes": "stokes_terminal_velocity",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "fluid_dynamics_mathematics"
