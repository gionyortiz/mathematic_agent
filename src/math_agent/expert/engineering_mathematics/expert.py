"""Engineering Mathematics Expert Agent.

Complete engineering-mathematics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class EngineeringMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EngineeringMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EngineeringMathematicsExpert(ExpertModule):
    name = "engineering_mathematics"
    description = (
        "Engineering mathematics expert for practical engineering calculations: vectors, "
        "forces, moments, stress/strain, safety factor, pressure, flow, Reynolds number, "
        "heat transfer, circuits, interpolation, numerical differentiation, integration, "
        "RMS, and engineering error checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define engineering mathematics",
            "vector magnitude values 3 4",
            "dot product a 1 2 3 b 4 5 6",
            "cross product a 1 0 0 b 0 1 0",
            "resultant force vectors 10 0;0 5",
            "moment force 10 distance 2 angle 90",
            "torque vector r 1 0 0 f 0 10 0",
            "equilibrium force sum_fx 0 sum_fy 0 sum_m 0",
            "stress force 1000 area 0.01",
            "strain delta_length 0.002 length 1",
            "safety factor strength 250000000 stress 125000000",
            "beam bending stress moment 1000 c 0.05 inertia 1e-6",
            "pressure force 1000 area 0.5",
            "density mass 10 volume 2",
            "flow rate area 0.1 velocity 3",
            "reynolds density 1000 velocity 2 length 0.05 viscosity 0.001",
            "conduction heat k 200 area 0.01 delta_temp 50 length 0.1",
            "convection heat h 25 area 2 delta_temp 10",
            "thermal resistance conduction length 0.1 k 200 area 0.01",
            "thermal resistance convection h 25 area 2",
            "ohms voltage current 2 resistance 5",
            "electric power voltage 10 current 2",
            "linear interpolation x0 0 y0 0 x1 10 y1 100 x 2.5",
            "percent error measured 98 true 100",
            "rms values 1 2 3",
            "numerical derivative y0 10 y1 15 dx 0.5",
            "trapezoidal integration x 0 1 2 y 0 1 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "engineering mathematics",
            "vector magnitude",
            "dot product",
            "cross product",
            "resultant force",
            "moment force",
            "torque vector",
            "equilibrium force",
            "stress",
            "strain",
            "safety factor",
            "beam bending stress",
            "pressure",
            "density",
            "flow rate",
            "reynolds",
            "conduction heat",
            "convection heat",
            "thermal resistance",
            "ohms",
            "electric power",
            "linear interpolation",
            "percent error",
            "rms",
            "numerical derivative",
            "trapezoidal integration",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "vector magnitude"):
            return self._mk("vector_magnitude", raw, {"values": self._extract_vector_after(q, "values")})
        if self._mentions(q, "dot product"):
            return self._mk(
                "dot_product",
                raw,
                {"a": self._extract_vector_after(q, "a"), "b": self._extract_vector_after(q, "b")},
            )
        if self._mentions(q, "cross product"):
            return self._mk(
                "cross_product",
                raw,
                {"a": self._extract_vector_after(q, "a"), "b": self._extract_vector_after(q, "b")},
            )
        if self._mentions(q, "resultant force"):
            return self._mk("resultant_force", raw, {"vectors": self._extract_vector_list_after(raw, "vectors")})
        if self._mentions(q, "moment force"):
            return self._mk(
                "moment_from_force_distance",
                raw,
                {
                    "force": self._extract_number_after(q, ("force", "f")),
                    "distance": self._extract_number_after(q, ("distance", "r")),
                    "angle": self._extract_number_after(q, ("angle",), default=90.0),
                },
            )
        if self._mentions(q, "torque vector"):
            return self._mk(
                "torque_vector",
                raw,
                {"r": self._extract_vector_after(q, "r"), "f": self._extract_vector_after(q, "f")},
            )
        if self._mentions(q, "equilibrium force"):
            return self._mk(
                "static_equilibrium_check",
                raw,
                {
                    "sum_fx": self._extract_number_after(q, ("sum_fx", "fx")),
                    "sum_fy": self._extract_number_after(q, ("sum_fy", "fy")),
                    "sum_m": self._extract_number_after(q, ("sum_m", "m")),
                },
            )
        if self._mentions(q, "beam bending stress"):
            return self._mk(
                "beam_bending_stress",
                raw,
                {
                    "moment": self._extract_number_after(q, ("moment", "m")),
                    "c": self._extract_number_after(q, ("c",)),
                    "inertia": self._extract_nonzero_number_after(q, ("inertia", "i")),
                },
            )
        if self._mentions(q, "safety factor"):
            return self._mk(
                "safety_factor",
                raw,
                {
                    "strength": self._extract_positive_number_after(q, ("strength", "yield")),
                    "stress": self._extract_positive_number_after(q, ("stress",)),
                },
            )
        if self._mentions(q, "stress"):
            return self._mk(
                "normal_stress",
                raw,
                {
                    "force": self._extract_number_after(q, ("force", "f")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )
        if self._mentions(q, "strain"):
            return self._mk(
                "normal_strain",
                raw,
                {
                    "delta_length": self._extract_number_after(q, ("delta_length", "delta", "dl")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                },
            )
        if self._mentions(q, "pressure"):
            return self._mk(
                "pressure",
                raw,
                {
                    "force": self._extract_number_after(q, ("force", "f")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )
        if self._mentions(q, "reynolds"):
            return self._mk(
                "reynolds_number",
                raw,
                {
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "viscosity": self._extract_positive_number_after(q, ("viscosity", "mu")),
                },
            )
        if self._mentions(q, "density"):
            return self._mk(
                "density",
                raw,
                {
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "volume": self._extract_positive_number_after(q, ("volume", "v")),
                },
            )
        if self._mentions(q, "flow rate"):
            return self._mk(
                "flow_rate",
                raw,
                {
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                },
            )
        if self._mentions(q, "thermal resistance conduction"):
            return self._mk(
                "thermal_resistance_conduction",
                raw,
                {
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )
        if self._mentions(q, "thermal resistance convection"):
            return self._mk(
                "thermal_resistance_convection",
                raw,
                {
                    "h": self._extract_positive_number_after(q, ("h",)),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )
        if self._mentions(q, "conduction heat"):
            return self._mk(
                "conduction_heat_rate",
                raw,
                {
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                    "delta_temp": self._extract_number_after(q, ("delta_temp", "dt")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                },
            )
        if self._mentions(q, "convection heat"):
            return self._mk(
                "convection_heat_rate",
                raw,
                {
                    "h": self._extract_positive_number_after(q, ("h",)),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                    "delta_temp": self._extract_number_after(q, ("delta_temp", "dt")),
                },
            )
        if self._mentions(q, "ohms"):
            return self._mk(
                "ohms_law_voltage",
                raw,
                {
                    "current": self._extract_number_after(q, ("current", "i")),
                    "resistance": self._extract_number_after(q, ("resistance", "r")),
                },
            )
        if self._mentions(q, "electric power"):
            return self._mk(
                "electric_power",
                raw,
                {
                    "voltage": self._extract_number_after(q, ("voltage", "v")),
                    "current": self._extract_number_after(q, ("current", "i")),
                },
            )
        if self._mentions(q, "linear interpolation"):
            return self._mk(
                "linear_interpolation",
                raw,
                {
                    "x0": self._extract_number_after(q, ("x0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "x1": self._extract_number_after(q, ("x1",)),
                    "y1": self._extract_number_after(q, ("y1",)),
                    "x": self._extract_number_after(q, ("x",)),
                },
            )
        if self._mentions(q, "percent error"):
            return self._mk(
                "percent_error",
                raw,
                {
                    "measured": self._extract_number_after(q, ("measured",)),
                    "true": self._extract_nonzero_number_after(q, ("true", "actual")),
                },
            )
        if self._mentions(q, "rms"):
            return self._mk("root_mean_square", raw, {"values": self._extract_vector_after(q, "values")})
        if self._mentions(q, "numerical derivative"):
            return self._mk(
                "numerical_derivative_first",
                raw,
                {
                    "y0": self._extract_number_after(q, ("y0",)),
                    "y1": self._extract_number_after(q, ("y1",)),
                    "dx": self._extract_nonzero_number_after(q, ("dx",)),
                },
            )
        if self._mentions(q, "trapezoidal integration"):
            return self._mk(
                "trapezoidal_integration",
                raw,
                {"x": self._extract_vector_after(q, "x"), "y": self._extract_vector_after(q, "y")},
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse engineering mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "vector_magnitude": self._solve_vector_magnitude,
            "dot_product": self._solve_dot_product,
            "cross_product": self._solve_cross_product,
            "resultant_force": self._solve_resultant_force,
            "moment_from_force_distance": self._solve_moment_from_force_distance,
            "torque_vector": self._solve_torque_vector,
            "static_equilibrium_check": self._solve_static_equilibrium_check,
            "normal_stress": self._solve_normal_stress,
            "normal_strain": self._solve_normal_strain,
            "safety_factor": self._solve_safety_factor,
            "beam_bending_stress": self._solve_beam_bending_stress,
            "pressure": self._solve_pressure,
            "density": self._solve_density,
            "flow_rate": self._solve_flow_rate,
            "reynolds_number": self._solve_reynolds_number,
            "conduction_heat_rate": self._solve_conduction_heat_rate,
            "convection_heat_rate": self._solve_convection_heat_rate,
            "thermal_resistance_conduction": self._solve_thermal_resistance_conduction,
            "thermal_resistance_convection": self._solve_thermal_resistance_convection,
            "ohms_law_voltage": self._solve_ohms_law_voltage,
            "electric_power": self._solve_electric_power,
            "linear_interpolation": self._solve_linear_interpolation,
            "percent_error": self._solve_percent_error,
            "root_mean_square": self._solve_root_mean_square,
            "numerical_derivative_first": self._solve_numerical_derivative_first,
            "trapezoidal_integration": self._solve_trapezoidal_integration,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown engineering mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, EngineeringMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence

            actual = answer.result[expected["key"]]
            value = expected["value"]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, EngineeringMathematicsAnswer):
            return f"Engineering mathematics result: {answer}"

        lines = [
            "Engineering Mathematics Expert Decision",
            "---------------------------------------",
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

    def _solve_definition(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("engineering_mathematics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_vector_magnitude(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        magnitude = self._norm(p.data["values"])
        answer = self._answer("vector_magnitude", "Computed vector magnitude.", {"magnitude": magnitude}, 0.99)
        return answer, [Step("Use sqrt(sum(v_i^2))", str(magnitude))]

    def _solve_dot_product(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        value = self._dot(p.data["a"], p.data["b"])
        answer = self._answer("dot_product", "Computed dot product.", {"dot": value}, 0.99)
        return answer, [Step("Use sum(a_i*b_i)", str(value))]

    def _solve_cross_product(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        value = self._cross(p.data["a"], p.data["b"])
        answer = self._answer("cross_product", "Computed 3D cross product.", {"cross": value}, 0.99)
        return answer, [Step("Use determinant/cross-product formula", str(value))]

    def _solve_resultant_force(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        vectors = p.data["vectors"]
        if not vectors:
            raise ValueError("At least one force vector is required.")
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise ValueError("All force vectors must have the same dimension.")

        resultant = [sum(vector[index] for vector in vectors) for index in range(dimension)]
        magnitude = self._norm(resultant)
        answer = self._answer(
            "resultant_force",
            "Computed resultant force vector and magnitude.",
            {"resultant": resultant, "magnitude": magnitude},
            0.99,
        )
        return answer, [Step("Sum force vectors componentwise", str(answer.result))]

    def _solve_moment_from_force_distance(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        moment = p.data["force"] * p.data["distance"] * math.sin(math.radians(p.data["angle"]))
        answer = self._answer("moment_from_force_distance", "Computed moment magnitude.", {"moment": moment}, 0.99)
        return answer, [Step("Use M=F*r*sin(theta)", str(moment))]

    def _solve_torque_vector(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        torque = self._cross(p.data["r"], p.data["f"])
        answer = self._answer("torque_vector", "Computed torque vector r x F.", {"torque": torque}, 0.99)
        return answer, [Step("Use tau=r x F", str(torque))]

    def _solve_static_equilibrium_check(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        equilibrium = (
            abs(p.data["sum_fx"]) < self.EPSILON
            and abs(p.data["sum_fy"]) < self.EPSILON
            and abs(p.data["sum_m"]) < self.EPSILON
        )
        answer = self._answer(
            "static_equilibrium_check",
            "Checked 2D static equilibrium from force and moment sums.",
            {"equilibrium": equilibrium},
            0.99,
        )
        return answer, [Step("Check sum_fx=sum_fy=sum_m=0", str(equilibrium))]

    def _solve_normal_stress(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        stress = p.data["force"] / p.data["area"]
        answer = self._answer("normal_stress", "Computed normal stress.", {"stress": stress}, 0.99)
        return answer, [Step("Use sigma=F/A", str(stress))]

    def _solve_normal_strain(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        strain = p.data["delta_length"] / p.data["length"]
        answer = self._answer("normal_strain", "Computed normal strain.", {"strain": strain}, 0.99)
        return answer, [Step("Use epsilon=delta_length/length", str(strain))]

    def _solve_safety_factor(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        factor = p.data["strength"] / p.data["stress"]
        answer = self._answer("safety_factor", "Computed safety factor.", {"safety_factor": factor}, 0.99)
        return answer, [Step("Use safety_factor=strength/applied_stress", str(factor))]

    def _solve_beam_bending_stress(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        stress = p.data["moment"] * p.data["c"] / p.data["inertia"]
        answer = self._answer("beam_bending_stress", "Computed bending stress.", {"stress": stress}, 0.99)
        return answer, [Step("Use sigma=M*c/I", str(stress))]

    def _solve_pressure(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        pressure = p.data["force"] / p.data["area"]
        answer = self._answer("pressure", "Computed pressure.", {"pressure": pressure}, 0.99)
        return answer, [Step("Use P=F/A", str(pressure))]

    def _solve_density(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        density = p.data["mass"] / p.data["volume"]
        answer = self._answer("density", "Computed density.", {"density": density}, 0.99)
        return answer, [Step("Use rho=m/V", str(density))]

    def _solve_flow_rate(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        flow = p.data["area"] * p.data["velocity"]
        answer = self._answer("flow_rate", "Computed volumetric flow rate.", {"flow_rate": flow}, 0.99)
        return answer, [Step("Use Q=A*v", str(flow))]

    def _solve_reynolds_number(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        re_value = p.data["density"] * abs(p.data["velocity"]) * p.data["length"] / p.data["viscosity"]
        answer = self._answer("reynolds_number", "Computed Reynolds number.", {"reynolds": re_value}, 0.99)
        return answer, [Step("Use Re=rho*v*L/mu", str(re_value))]

    def _solve_conduction_heat_rate(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        heat = p.data["k"] * p.data["area"] * p.data["delta_temp"] / p.data["length"]
        answer = self._answer("conduction_heat_rate", "Computed conductive heat transfer rate.", {"heat_rate": heat}, 0.99)
        return answer, [Step("Use q=k*A*deltaT/L", str(heat))]

    def _solve_convection_heat_rate(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        heat = p.data["h"] * p.data["area"] * p.data["delta_temp"]
        answer = self._answer("convection_heat_rate", "Computed convective heat transfer rate.", {"heat_rate": heat}, 0.99)
        return answer, [Step("Use q=h*A*deltaT", str(heat))]

    def _solve_thermal_resistance_conduction(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        resistance = p.data["length"] / (p.data["k"] * p.data["area"])
        answer = self._answer(
            "thermal_resistance_conduction",
            "Computed conductive thermal resistance.",
            {"resistance": resistance},
            0.99,
        )
        return answer, [Step("Use R=L/(kA)", str(resistance))]

    def _solve_thermal_resistance_convection(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        resistance = 1 / (p.data["h"] * p.data["area"])
        answer = self._answer(
            "thermal_resistance_convection",
            "Computed convective thermal resistance.",
            {"resistance": resistance},
            0.99,
        )
        return answer, [Step("Use R=1/(hA)", str(resistance))]

    def _solve_ohms_law_voltage(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        voltage = p.data["current"] * p.data["resistance"]
        answer = self._answer("ohms_law_voltage", "Computed voltage by Ohm's law.", {"voltage": voltage}, 0.99)
        return answer, [Step("Use V=IR", str(voltage))]

    def _solve_electric_power(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        power = p.data["voltage"] * p.data["current"]
        answer = self._answer("electric_power", "Computed electric power.", {"power": power}, 0.99)
        return answer, [Step("Use P=VI", str(power))]

    def _solve_linear_interpolation(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        dx = p.data["x1"] - p.data["x0"]
        if abs(dx) < self.EPSILON:
            raise ValueError("x0 and x1 must be distinct for interpolation.")
        y_value = p.data["y0"] + (p.data["x"] - p.data["x0"]) * (p.data["y1"] - p.data["y0"]) / dx
        answer = self._answer("linear_interpolation", "Computed linear interpolation.", {"y": y_value}, 0.99)
        return answer, [Step("Use y=y0+(x-x0)(y1-y0)/(x1-x0)", str(y_value))]

    def _solve_percent_error(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        error = abs((p.data["measured"] - p.data["true"]) / p.data["true"]) * 100
        answer = self._answer("percent_error", "Computed percent error.", {"percent_error": error}, 0.99)
        return answer, [Step("Use |measured-true|/|true|*100", str(error))]

    def _solve_root_mean_square(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        values = p.data["values"]
        if not values:
            raise ValueError("RMS requires at least one value.")
        rms = math.sqrt(sum(value * value for value in values) / len(values))
        answer = self._answer("root_mean_square", "Computed root mean square.", {"rms": rms}, 0.99)
        return answer, [Step("Use sqrt(mean(x^2))", str(rms))]

    def _solve_numerical_derivative_first(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        derivative = (p.data["y1"] - p.data["y0"]) / p.data["dx"]
        answer = self._answer(
            "numerical_derivative_first",
            "Computed first finite-difference derivative.",
            {"derivative": derivative},
            0.99,
        )
        return answer, [Step("Use (y1-y0)/dx", str(derivative))]

    def _solve_trapezoidal_integration(self, p: EngineeringMathematicsProblem) -> tuple[EngineeringMathematicsAnswer, list[Step]]:
        x_values = p.data["x"]
        y_values = p.data["y"]
        self._require_same_length(x_values, y_values)
        if len(x_values) < 2:
            raise ValueError("Trapezoidal integration requires at least two points.")

        integral = 0.0
        for index in range(len(x_values) - 1):
            dx = x_values[index + 1] - x_values[index]
            integral += dx * (y_values[index] + y_values[index + 1]) / 2

        answer = self._answer("trapezoidal_integration", "Computed trapezoidal-rule integral.", {"integral": integral}, 0.99)
        return answer, [Step("Sum trapezoids over adjacent data points", str(integral))]

    def _expected_value(self, p: EngineeringMathematicsProblem) -> dict[str, Any] | None:
        d = p.data
        if p.kind == "definition":
            return None
        if p.kind == "vector_magnitude":
            return {"key": "magnitude", "value": self._norm(d["values"])}
        if p.kind == "dot_product":
            return {"key": "dot", "value": self._dot(d["a"], d["b"])}
        if p.kind == "cross_product":
            return {"key": "cross", "value": self._cross(d["a"], d["b"])}
        if p.kind == "resultant_force":
            dimension = len(d["vectors"][0])
            resultant = [sum(vector[index] for vector in d["vectors"]) for index in range(dimension)]
            return {"key": "resultant", "value": resultant}
        if p.kind == "moment_from_force_distance":
            return {"key": "moment", "value": d["force"] * d["distance"] * math.sin(math.radians(d["angle"]))}
        if p.kind == "torque_vector":
            return {"key": "torque", "value": self._cross(d["r"], d["f"])}
        if p.kind == "static_equilibrium_check":
            equilibrium = abs(d["sum_fx"]) < self.EPSILON and abs(d["sum_fy"]) < self.EPSILON and abs(d["sum_m"]) < self.EPSILON
            return {"key": "equilibrium", "value": equilibrium}
        if p.kind == "normal_stress":
            return {"key": "stress", "value": d["force"] / d["area"]}
        if p.kind == "normal_strain":
            return {"key": "strain", "value": d["delta_length"] / d["length"]}
        if p.kind == "safety_factor":
            return {"key": "safety_factor", "value": d["strength"] / d["stress"]}
        if p.kind == "beam_bending_stress":
            return {"key": "stress", "value": d["moment"] * d["c"] / d["inertia"]}
        if p.kind == "pressure":
            return {"key": "pressure", "value": d["force"] / d["area"]}
        if p.kind == "density":
            return {"key": "density", "value": d["mass"] / d["volume"]}
        if p.kind == "flow_rate":
            return {"key": "flow_rate", "value": d["area"] * d["velocity"]}
        if p.kind == "reynolds_number":
            return {"key": "reynolds", "value": d["density"] * abs(d["velocity"]) * d["length"] / d["viscosity"]}
        if p.kind == "conduction_heat_rate":
            return {"key": "heat_rate", "value": d["k"] * d["area"] * d["delta_temp"] / d["length"]}
        if p.kind == "convection_heat_rate":
            return {"key": "heat_rate", "value": d["h"] * d["area"] * d["delta_temp"]}
        if p.kind == "thermal_resistance_conduction":
            return {"key": "resistance", "value": d["length"] / (d["k"] * d["area"])}
        if p.kind == "thermal_resistance_convection":
            return {"key": "resistance", "value": 1 / (d["h"] * d["area"])}
        if p.kind == "ohms_law_voltage":
            return {"key": "voltage", "value": d["current"] * d["resistance"]}
        if p.kind == "electric_power":
            return {"key": "power", "value": d["voltage"] * d["current"]}
        if p.kind == "linear_interpolation":
            return {"key": "y", "value": d["y0"] + (d["x"] - d["x0"]) * (d["y1"] - d["y0"]) / (d["x1"] - d["x0"])}
        if p.kind == "percent_error":
            return {"key": "percent_error", "value": abs((d["measured"] - d["true"]) / d["true"]) * 100}
        if p.kind == "root_mean_square":
            return {"key": "rms", "value": math.sqrt(sum(v * v for v in d["values"]) / len(d["values"]))}
        if p.kind == "numerical_derivative_first":
            return {"key": "derivative", "value": (d["y1"] - d["y0"]) / d["dx"]}
        if p.kind == "trapezoidal_integration":
            integral = 0.0
            for index in range(len(d["x"]) - 1):
                dx = d["x"][index + 1] - d["x"][index]
                integral += dx * (d["y"][index] + d["y"][index + 1]) / 2
            return {"key": "integral", "value": integral}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> EngineeringMathematicsAnswer:
        return EngineeringMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "SI units are assumed unless stated otherwise.",
                "Vectors are numeric lists in Cartesian coordinates.",
                "Engineering formulas are baseline idealized formulas unless advanced context is provided.",
                "Static equilibrium is checked in 2D using force and moment sums.",
                "Heat transfer formulas assume one-dimensional steady approximations where applicable.",
                "Numerical formulas assume clean aligned data points.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for dimensional verification, finite-element math, control math, thermal-network models, fluid-system sizing, structural sizing, uncertainty propagation, or engineering optimization."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> EngineeringMathematicsProblem:
        if isinstance(problem, EngineeringMathematicsProblem):
            return problem
        return EngineeringMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return EngineeringMathematicsProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _require_same_length(a: list[Any], b: list[Any]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @classmethod
    def _dot(cls, a: list[float], b: list[float]) -> float:
        cls._require_same_length(a, b)
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _norm(values: list[float]) -> float:
        if not values:
            raise ValueError("Vector cannot be empty.")
        return math.sqrt(sum(value * value for value in values))

    @staticmethod
    def _cross(a: list[float], b: list[float]) -> list[float]:
        if len(a) != 3 or len(b) != 3:
            raise ValueError("Cross product requires 3D vectors.")
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("engineering-mathematics", "engineering mathematics")
            .replace("ohm's", "ohms")
            .replace("delta temperature", "delta_temp")
            .replace("percent-error", "percent error")
            .replace("root mean square", "rms")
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
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) < cls.EPSILON:
            raise ValueError(f"{anchors[0]} must be nonzero.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        match = re.search(rf"\b{re.escape(phrase)}\b", query)
        if not match:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[match.end():]
        stop = re.search(
            r"\b(?:a|b|r|f|x|y|dx|area|velocity|current|resistance|voltage|true|measured|"
            r"sum_fx|sum_fy|sum_m|length|distance|angle|force|stress|strength|mass|volume|"
            r"density|viscosity|delta_temp|moment|inertia|c|lat1|lon1|lat2|lon2|radius|curvature|"
            r"x0|y0|x1|y1|side_a|angle_a|angle_b)\b",
            body,
        )
        if stop:
            body = body[: stop.start()]

        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_vector_list_after(raw: str, phrase: str) -> list[list[float]]:
        match = re.search(rf"\b{re.escape(phrase)}\b", raw, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Could not find vector-list phrase: {phrase}")

        body = raw[match.end():]
        chunks = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        vectors: list[list[float]] = []
        for chunk in chunks:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", chunk)]
            if values:
                vectors.append(values)

        if not vectors:
            raise ValueError("No vectors found. Use format: vectors x y; x y")
        return vectors

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "engineering mathematics": "engineering_mathematics",
            "vector": "vectors",
            "force": "forces",
            "moment": "moments",
            "torque": "moments",
            "equilibrium": "static_equilibrium",
            "stress": "stress",
            "strain": "strain",
            "safety factor": "safety_factor",
            "pressure": "pressure",
            "density": "density",
            "flow": "flow_rate",
            "reynolds": "reynolds_number",
            "conduction": "conduction_heat_transfer",
            "convection": "convection_heat_transfer",
            "thermal resistance": "thermal_resistance",
            "ohms": "ohms_law",
            "electric power": "electric_power",
            "interpolation": "linear_interpolation",
            "percent error": "percent_error",
            "rms": "root_mean_square",
            "derivative": "numerical_derivative",
            "integration": "trapezoidal_integration",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "engineering_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-8) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))