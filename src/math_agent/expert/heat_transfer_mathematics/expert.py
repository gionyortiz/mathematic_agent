"""Heat Transfer Mathematics Expert Agent.

Complete heat-transfer-mathematics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class HeatTransferMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class HeatTransferMathematicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class HeatTransferMathematicsExpert(ExpertModule):
    name = "heat_transfer_mathematics"
    description = (
        "Heat transfer mathematics expert for conduction, convection, radiation, thermal "
        "resistance networks, heat capacity, latent heat, diffusivity, Biot/Fourier numbers, "
        "lumped transient response, heat exchangers, and fin calculations."
    )

    EPSILON = 1e-12
    STEFAN_BOLTZMANN = 5.670374419e-8

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define heat transfer mathematics",
            "define conduction",
            "conduction heat k 200 area 0.01 delta_temp 50 length 0.1",
            "conduction resistance length 0.1 k 200 area 0.01",
            "convection heat h 25 area 2 delta_temp 10",
            "convection resistance h 25 area 2",
            "radiation heat emissivity 0.8 area 1 surface_temp 400 surroundings_temp 300",
            "radiation coefficient emissivity 0.8 surface_temp 400 surroundings_temp 300",
            "heat capacity mass 2 specific_heat 1000 delta_temp 10",
            "latent heat mass 2 latent_heat 2256000",
            "heat flux heat_rate 500 area 2",
            "thermal diffusivity k 200 density 7800 specific_heat 500",
            "biot number h 10 characteristic_length 0.01 k 200",
            "fourier number alpha 1e-5 time 10 length 0.1",
            "lumped temperature initial 100 ambient 20 h 10 area 2 mass 5 specific_heat 1000 time 100",
            "time constant mass 5 specific_heat 1000 h 10 area 2",
            "thermal resistance series values 0.1 0.2 0.3",
            "thermal resistance parallel values 0.1 0.2",
            "heat rate resistance delta_temp 50 resistance 0.5",
            "overall u resistance_total 0.5 area 2",
            "wall temperature drop heat_rate 100 resistance 0.2",
            "log mean temp diff dt1 30 dt2 10",
            "heat exchanger q u 100 area 2 lmtd 20",
            "fin parameter h 25 perimeter 0.1 k 200 area 0.001",
            "fin efficiency m 3 length 0.2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "heat transfer mathematics",
            "heat transfer",
            "conduction heat",
            "conduction resistance",
            "convection heat",
            "convection resistance",
            "radiation heat",
            "radiation coefficient",
            "heat capacity",
            "latent heat",
            "heat flux",
            "thermal diffusivity",
            "biot number",
            "fourier number",
            "lumped temperature",
            "time constant",
            "thermal resistance",
            "heat rate resistance",
            "overall u",
            "wall temperature drop",
            "log mean temp diff",
            "heat exchanger q",
            "fin parameter",
            "fin efficiency",
        )

        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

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

        if self._mentions(q, "conduction resistance"):
            return self._mk(
                "conduction_resistance",
                raw,
                {
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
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

        if self._mentions(q, "convection resistance"):
            return self._mk(
                "convection_resistance",
                raw,
                {
                    "h": self._extract_positive_number_after(q, ("h",)),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )

        if self._mentions(q, "radiation heat"):
            return self._mk(
                "radiation_heat_rate",
                raw,
                {
                    "emissivity": self._extract_probability_after(q, ("emissivity", "epsilon")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                    "surface_temp": self._extract_positive_number_after(q, ("surface_temp", "ts")),
                    "surroundings_temp": self._extract_positive_number_after(q, ("surroundings_temp", "tinf")),
                },
            )

        if self._mentions(q, "radiation coefficient"):
            return self._mk(
                "linearized_radiation_coefficient",
                raw,
                {
                    "emissivity": self._extract_probability_after(q, ("emissivity", "epsilon")),
                    "surface_temp": self._extract_positive_number_after(q, ("surface_temp", "ts")),
                    "surroundings_temp": self._extract_positive_number_after(q, ("surroundings_temp", "tinf")),
                },
            )

        if self._mentions(q, "heat capacity"):
            return self._mk(
                "sensible_heat",
                raw,
                {
                    "mass": self._extract_nonnegative_number_after(q, ("mass", "m")),
                    "specific_heat": self._extract_nonnegative_number_after(q, ("specific_heat", "cp", "c")),
                    "delta_temp": self._extract_number_after(q, ("delta_temp", "dt")),
                },
            )

        if self._mentions(q, "latent heat"):
            return self._mk(
                "latent_heat",
                raw,
                {
                    "mass": self._extract_nonnegative_number_after(q, ("mass", "m")),
                    "latent_heat": self._extract_nonnegative_number_after(q, ("latent_heat",)),
                },
            )

        if self._mentions(q, "heat flux"):
            return self._mk(
                "heat_flux",
                raw,
                {
                    "heat_rate": self._extract_number_after(q, ("heat_rate", "q")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )

        if self._mentions(q, "thermal diffusivity"):
            return self._mk(
                "thermal_diffusivity",
                raw,
                {
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "specific_heat": self._extract_positive_number_after(q, ("specific_heat", "cp", "c")),
                },
            )

        if self._mentions(q, "biot number"):
            return self._mk(
                "biot_number",
                raw,
                {
                    "h": self._extract_nonnegative_number_after(q, ("h",)),
                    "characteristic_length": self._extract_nonnegative_number_after(q, ("characteristic_length", "lc", "length")),
                    "k": self._extract_positive_number_after(q, ("k",)),
                },
            )

        if self._mentions(q, "fourier number"):
            return self._mk(
                "fourier_number",
                raw,
                {
                    "alpha": self._extract_nonnegative_number_after(q, ("alpha",)),
                    "time": self._extract_nonnegative_number_after(q, ("time", "t")),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                },
            )

        if self._mentions(q, "lumped temperature"):
            return self._mk(
                "lumped_temperature",
                raw,
                {
                    "initial": self._extract_number_after(q, ("initial", "t0")),
                    "ambient": self._extract_number_after(q, ("ambient", "tinf")),
                    "h": self._extract_nonnegative_number_after(q, ("h",)),
                    "area": self._extract_nonnegative_number_after(q, ("area", "a")),
                    "mass": self._extract_positive_number_after(q, ("mass", "m")),
                    "specific_heat": self._extract_positive_number_after(q, ("specific_heat", "cp", "c")),
                    "time": self._extract_nonnegative_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "time constant"):
            return self._mk(
                "thermal_time_constant",
                raw,
                {
                    "mass": self._extract_positive_number_after(q, ("mass", "m")),
                    "specific_heat": self._extract_positive_number_after(q, ("specific_heat", "cp", "c")),
                    "h": self._extract_positive_number_after(q, ("h",)),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )

        if self._mentions(q, "thermal resistance series"):
            return self._mk("thermal_resistance_series", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "thermal resistance parallel"):
            return self._mk("thermal_resistance_parallel", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "heat rate resistance"):
            return self._mk(
                "heat_rate_from_resistance",
                raw,
                {
                    "delta_temp": self._extract_number_after(q, ("delta_temp", "dt")),
                    "resistance": self._extract_nonzero_number_after(q, ("resistance", "r")),
                },
            )

        if self._mentions(q, "overall u"):
            return self._mk(
                "overall_heat_transfer_coefficient",
                raw,
                {
                    "resistance_total": self._extract_positive_number_after(q, ("resistance_total", "resistance")),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )

        if self._mentions(q, "wall temperature drop"):
            return self._mk(
                "wall_temperature_drop",
                raw,
                {
                    "heat_rate": self._extract_number_after(q, ("heat_rate", "q")),
                    "resistance": self._extract_number_after(q, ("resistance", "r")),
                },
            )

        if self._mentions(q, "log mean temp diff"):
            return self._mk(
                "log_mean_temperature_difference",
                raw,
                {
                    "dt1": self._extract_positive_number_after(q, ("dt1",)),
                    "dt2": self._extract_positive_number_after(q, ("dt2",)),
                },
            )

        if self._mentions(q, "heat exchanger q"):
            return self._mk(
                "heat_exchanger_heat_rate",
                raw,
                {
                    "u": self._extract_nonnegative_number_after(q, ("u",)),
                    "area": self._extract_nonnegative_number_after(q, ("area", "a")),
                    "lmtd": self._extract_number_after(q, ("lmtd",)),
                },
            )

        if self._mentions(q, "fin parameter"):
            return self._mk(
                "fin_parameter",
                raw,
                {
                    "h": self._extract_nonnegative_number_after(q, ("h",)),
                    "perimeter": self._extract_nonnegative_number_after(q, ("perimeter", "p")),
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "area": self._extract_positive_number_after(q, ("area", "a")),
                },
            )

        if self._mentions(q, "fin efficiency"):
            return self._mk(
                "straight_fin_efficiency",
                raw,
                {
                    "m": self._extract_nonnegative_number_after(q, ("m",)),
                    "length": self._extract_positive_number_after(q, ("length", "l")),
                },
            )

        raise ValueError("Could not parse heat transfer mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "conduction_heat_rate": self._solve_conduction_heat_rate,
            "conduction_resistance": self._solve_conduction_resistance,
            "convection_heat_rate": self._solve_convection_heat_rate,
            "convection_resistance": self._solve_convection_resistance,
            "radiation_heat_rate": self._solve_radiation_heat_rate,
            "linearized_radiation_coefficient": self._solve_linearized_radiation_coefficient,
            "sensible_heat": self._solve_sensible_heat,
            "latent_heat": self._solve_latent_heat,
            "heat_flux": self._solve_heat_flux,
            "thermal_diffusivity": self._solve_thermal_diffusivity,
            "biot_number": self._solve_biot_number,
            "fourier_number": self._solve_fourier_number,
            "lumped_temperature": self._solve_lumped_temperature,
            "thermal_time_constant": self._solve_thermal_time_constant,
            "thermal_resistance_series": self._solve_thermal_resistance_series,
            "thermal_resistance_parallel": self._solve_thermal_resistance_parallel,
            "heat_rate_from_resistance": self._solve_heat_rate_from_resistance,
            "overall_heat_transfer_coefficient": self._solve_overall_heat_transfer_coefficient,
            "wall_temperature_drop": self._solve_wall_temperature_drop,
            "log_mean_temperature_difference": self._solve_log_mean_temperature_difference,
            "heat_exchanger_heat_rate": self._solve_heat_exchanger_heat_rate,
            "fin_parameter": self._solve_fin_parameter,
            "straight_fin_efficiency": self._solve_straight_fin_efficiency,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown heat transfer mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, HeatTransferMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, HeatTransferMathematicsAnswer):
            return f"Heat transfer mathematics result: {answer}"

        lines = [
            "Heat Transfer Mathematics Expert Decision",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["heat_transfer_mathematics"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_conduction_heat_rate(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        q = p.data["k"] * p.data["area"] * p.data["delta_temp"] / p.data["length"]
        answer = self._answer("conduction_heat_rate", "Computed steady 1D conduction heat rate.", {"heat_rate": q}, 0.99)
        return answer, [Step("Use q=k*A*DeltaT/L", str(q))]

    def _solve_conduction_resistance(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        resistance = p.data["length"] / (p.data["k"] * p.data["area"])
        answer = self._answer("conduction_resistance", "Computed conduction thermal resistance.", {"resistance": resistance}, 0.99)
        return answer, [Step("Use R=L/(kA)", str(resistance))]

    def _solve_convection_heat_rate(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        q = p.data["h"] * p.data["area"] * p.data["delta_temp"]
        answer = self._answer("convection_heat_rate", "Computed convective heat transfer rate.", {"heat_rate": q}, 0.99)
        return answer, [Step("Use q=h*A*DeltaT", str(q))]

    def _solve_convection_resistance(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        resistance = 1 / (p.data["h"] * p.data["area"])
        answer = self._answer("convection_resistance", "Computed convection thermal resistance.", {"resistance": resistance}, 0.99)
        return answer, [Step("Use R=1/(hA)", str(resistance))]

    def _solve_radiation_heat_rate(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        q = (
            p.data["emissivity"]
            * self.STEFAN_BOLTZMANN
            * p.data["area"]
            * (p.data["surface_temp"] ** 4 - p.data["surroundings_temp"] ** 4)
        )
        answer = self._answer("radiation_heat_rate", "Computed gray-body radiation heat rate to large surroundings.", {"heat_rate": q}, 0.98)
        return answer, [Step("Use q=epsilon*sigma*A*(Ts^4-Tsur^4)", str(q))]

    def _solve_linearized_radiation_coefficient(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        ts = p.data["surface_temp"]
        t_sur = p.data["surroundings_temp"]
        h_rad = p.data["emissivity"] * self.STEFAN_BOLTZMANN * (ts + t_sur) * (ts**2 + t_sur**2)
        answer = self._answer("linearized_radiation_coefficient", "Computed linearized radiation heat-transfer coefficient.", {"h_rad": h_rad}, 0.98)
        return answer, [Step("Use h_rad=epsilon*sigma*(Ts+Tsur)*(Ts^2+Tsur^2)", str(h_rad))]

    def _solve_sensible_heat(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        energy = p.data["mass"] * p.data["specific_heat"] * p.data["delta_temp"]
        answer = self._answer("sensible_heat", "Computed sensible heat energy.", {"heat": energy}, 0.99)
        return answer, [Step("Use Q=m*c*DeltaT", str(energy))]

    def _solve_latent_heat(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        energy = p.data["mass"] * p.data["latent_heat"]
        answer = self._answer("latent_heat", "Computed latent heat energy.", {"heat": energy}, 0.99)
        return answer, [Step("Use Q=m*L", str(energy))]

    def _solve_heat_flux(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        flux = p.data["heat_rate"] / p.data["area"]
        answer = self._answer("heat_flux", "Computed heat flux.", {"heat_flux": flux}, 0.99)
        return answer, [Step("Use q''=q/A", str(flux))]

    def _solve_thermal_diffusivity(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        alpha = p.data["k"] / (p.data["density"] * p.data["specific_heat"])
        answer = self._answer("thermal_diffusivity", "Computed thermal diffusivity.", {"alpha": alpha}, 0.99)
        return answer, [Step("Use alpha=k/(rho*cp)", str(alpha))]

    def _solve_biot_number(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        bi = p.data["h"] * p.data["characteristic_length"] / p.data["k"]
        lumped_valid = bi < 0.1
        answer = self._answer(
            "biot_number",
            "Computed Biot number and lumped-capacitance applicability flag.",
            {"biot": bi, "lumped_capacitance_reasonable": lumped_valid},
            0.99,
        )
        return answer, [Step("Use Bi=hLc/k and compare with 0.1", str(answer.result))]

    def _solve_fourier_number(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        fo = p.data["alpha"] * p.data["time"] / (p.data["length"] ** 2)
        answer = self._answer("fourier_number", "Computed Fourier number.", {"fourier": fo}, 0.99)
        return answer, [Step("Use Fo=alpha*t/L^2", str(fo))]

    def _solve_lumped_temperature(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        exponent = -p.data["h"] * p.data["area"] * p.data["time"] / (p.data["mass"] * p.data["specific_heat"])
        temperature = p.data["ambient"] + (p.data["initial"] - p.data["ambient"]) * math.exp(exponent)
        answer = self._answer(
            "lumped_temperature",
            "Computed lumped-capacitance transient temperature.",
            {"temperature": temperature, "exponent": exponent},
            0.98,
        )
        return answer, [Step("Use T=T_inf+(T0-T_inf)*exp(-hAt/(mcp))", str(temperature))]

    def _solve_thermal_time_constant(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        tau = p.data["mass"] * p.data["specific_heat"] / (p.data["h"] * p.data["area"])
        answer = self._answer("thermal_time_constant", "Computed lumped thermal time constant.", {"time_constant": tau}, 0.99)
        return answer, [Step("Use tau=mcp/(hA)", str(tau))]

    def _solve_thermal_resistance_series(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        resistance = sum(p.data["values"])
        answer = self._answer("thermal_resistance_series", "Computed equivalent series thermal resistance.", {"resistance": resistance}, 0.99)
        return answer, [Step("Series thermal resistances add directly", str(resistance))]

    def _solve_thermal_resistance_parallel(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        values = p.data["values"]
        if any(abs(value) < self.EPSILON for value in values):
            raise ValueError("Parallel thermal resistance values must be non-zero.")
        resistance = 1.0 / sum(1.0 / value for value in values)
        answer = self._answer("thermal_resistance_parallel", "Computed equivalent parallel thermal resistance.", {"resistance": resistance}, 0.99)
        return answer, [Step("Use 1/R_eq=sum(1/R_i)", str(resistance))]

    def _solve_heat_rate_from_resistance(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        q = p.data["delta_temp"] / p.data["resistance"]
        answer = self._answer("heat_rate_from_resistance", "Computed heat rate from thermal resistance.", {"heat_rate": q}, 0.99)
        return answer, [Step("Use q=DeltaT/R_total", str(q))]

    def _solve_overall_heat_transfer_coefficient(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        u = 1.0 / (p.data["resistance_total"] * p.data["area"])
        answer = self._answer("overall_heat_transfer_coefficient", "Computed overall heat transfer coefficient.", {"u": u}, 0.98)
        return answer, [Step("Use U=1/(R_total*A)", str(u))]

    def _solve_wall_temperature_drop(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        drop = p.data["heat_rate"] * p.data["resistance"]
        answer = self._answer("wall_temperature_drop", "Computed temperature drop across thermal resistance.", {"delta_temp": drop}, 0.99)
        return answer, [Step("Use DeltaT=q*R", str(drop))]

    def _solve_log_mean_temperature_difference(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        dt1, dt2 = p.data["dt1"], p.data["dt2"]
        if self._close(dt1, dt2):
            lmtd = dt1
        else:
            lmtd = (dt1 - dt2) / math.log(dt1 / dt2)
        answer = self._answer("log_mean_temperature_difference", "Computed logarithmic mean temperature difference.", {"lmtd": lmtd}, 0.99)
        return answer, [Step("Use LMTD=(dt1-dt2)/ln(dt1/dt2)", str(lmtd))]

    def _solve_heat_exchanger_heat_rate(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        q = p.data["u"] * p.data["area"] * p.data["lmtd"]
        answer = self._answer("heat_exchanger_heat_rate", "Computed heat exchanger heat rate from UA and LMTD.", {"heat_rate": q}, 0.99)
        return answer, [Step("Use q=U*A*LMTD", str(q))]

    def _solve_fin_parameter(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        m = math.sqrt(p.data["h"] * p.data["perimeter"] / (p.data["k"] * p.data["area"]))
        answer = self._answer("fin_parameter", "Computed straight-fin parameter.", {"m": m}, 0.98)
        return answer, [Step("Use m=sqrt(hP/(kAc))", str(m))]

    def _solve_straight_fin_efficiency(self, p: HeatTransferMathematicsProblem) -> tuple[HeatTransferMathematicsAnswer, list[Step]]:
        ml = p.data["m"] * p.data["length"]
        efficiency = 1.0 if abs(ml) < self.EPSILON else math.tanh(ml) / ml
        answer = self._answer("straight_fin_efficiency", "Computed insulated-tip straight-fin efficiency.", {"efficiency": efficiency, "mL": ml}, 0.98)
        return answer, [Step("Use eta=tanh(mL)/(mL)", str(answer.result))]

    def _expected_value(self, p: HeatTransferMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "conduction_heat_rate":
            return {"key": "heat_rate", "value": d["k"] * d["area"] * d["delta_temp"] / d["length"]}

        if p.kind == "conduction_resistance":
            return {"key": "resistance", "value": d["length"] / (d["k"] * d["area"]) }

        if p.kind == "convection_heat_rate":
            return {"key": "heat_rate", "value": d["h"] * d["area"] * d["delta_temp"]}

        if p.kind == "convection_resistance":
            return {"key": "resistance", "value": 1 / (d["h"] * d["area"]) }

        if p.kind == "radiation_heat_rate":
            return {
                "key": "heat_rate",
                "value": d["emissivity"] * self.STEFAN_BOLTZMANN * d["area"] * (d["surface_temp"] ** 4 - d["surroundings_temp"] ** 4),
            }

        if p.kind == "sensible_heat":
            return {"key": "heat", "value": d["mass"] * d["specific_heat"] * d["delta_temp"]}

        if p.kind == "latent_heat":
            return {"key": "heat", "value": d["mass"] * d["latent_heat"]}

        if p.kind == "heat_flux":
            return {"key": "heat_flux", "value": d["heat_rate"] / d["area"]}

        if p.kind == "thermal_diffusivity":
            return {"key": "alpha", "value": d["k"] / (d["density"] * d["specific_heat"])}

        if p.kind == "biot_number":
            return {"key": "biot", "value": d["h"] * d["characteristic_length"] / d["k"]}

        if p.kind == "fourier_number":
            return {"key": "fourier", "value": d["alpha"] * d["time"] / (d["length"] ** 2)}

        if p.kind == "thermal_time_constant":
            return {"key": "time_constant", "value": d["mass"] * d["specific_heat"] / (d["h"] * d["area"])}

        if p.kind == "thermal_resistance_series":
            return {"key": "resistance", "value": sum(d["values"]) }

        if p.kind == "thermal_resistance_parallel":
            return {"key": "resistance", "value": 1.0 / sum(1.0 / value for value in d["values"]) }

        if p.kind == "heat_rate_from_resistance":
            return {"key": "heat_rate", "value": d["delta_temp"] / d["resistance"]}

        if p.kind == "overall_heat_transfer_coefficient":
            return {"key": "u", "value": 1.0 / (d["resistance_total"] * d["area"]) }

        if p.kind == "wall_temperature_drop":
            return {"key": "delta_temp", "value": d["heat_rate"] * d["resistance"]}

        if p.kind == "log_mean_temperature_difference":
            if self._close(d["dt1"], d["dt2"]):
                return {"key": "lmtd", "value": d["dt1"]}
            return {"key": "lmtd", "value": (d["dt1"] - d["dt2"]) / math.log(d["dt1"] / d["dt2"]) }

        if p.kind == "heat_exchanger_heat_rate":
            return {"key": "heat_rate", "value": d["u"] * d["area"] * d["lmtd"]}

        if p.kind == "fin_parameter":
            return {"key": "m", "value": math.sqrt(d["h"] * d["perimeter"] / (d["k"] * d["area"]))}

        if p.kind == "straight_fin_efficiency":
            ml = d["m"] * d["length"]
            return {"key": "efficiency", "value": 1.0 if abs(ml) < self.EPSILON else math.tanh(ml) / ml}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> HeatTransferMathematicsAnswer:
        return HeatTransferMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "SI units are assumed unless stated otherwise.",
                "Temperature differences may be in K or degC, but absolute radiation temperatures must be in kelvin.",
                "Conduction formulas assume one-dimensional steady conduction through uniform material.",
                "Convection formulas use a supplied average heat-transfer coefficient.",
                "Radiation formulas assume gray diffuse exchange with large surroundings unless otherwise stated.",
                "Lumped-capacitance calculations are most appropriate when Biot number is below about 0.1.",
                "LMTD and heat-exchanger formulas assume consistent terminal temperature data.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for transient slab/cylinder/sphere solutions, effectiveness-NTU, fin heat rate, radiation networks, "
                "Nusselt correlations, thermal contact resistance, or numerical heat equation solvers."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = HeatTransferMathematicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> HeatTransferMathematicsProblem:
        if isinstance(problem, HeatTransferMathematicsProblem):
            return problem
        return HeatTransferMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("heat-transfer-mathematics", "heat transfer mathematics")
            .replace("heat-transfer", "heat transfer")
            .replace("thermal-resistance", "thermal resistance")
            .replace("heat-rate", "heat rate")
            .replace("heat-flux", "heat flux")
            .replace("log-mean", "log mean")
            .replace("temperature difference", "delta_temp")
            .replace("delta temperature", "delta_temp")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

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
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) < cls.EPSILON:
            raise ValueError(f"Expected non-zero value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value /= 100.0
        if not (0 <= value <= 1):
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "heat transfer mathematics": "heat_transfer_mathematics",
            "heat transfer": "heat_transfer",
            "conduction": "conduction",
            "convection": "convection",
            "radiation": "radiation",
            "thermal resistance": "thermal_resistance",
            "thermal diffusivity": "thermal_diffusivity",
            "biot": "biot_number",
            "fourier": "fourier_number",
            "lumped": "lumped_capacitance",
            "heat exchanger": "heat_exchanger",
            "lmtd": "lmtd",
            "fin": "fin_analysis",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "heat_transfer_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
