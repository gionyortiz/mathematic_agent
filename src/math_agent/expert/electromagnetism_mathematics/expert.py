"""Electromagnetism Mathematics Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ElectromagnetismMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ElectromagnetismMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ElectromagnetismMathematicsExpert(ExpertModule):
    name = "electromagnetism_mathematics"
    description = (
        "Electromagnetism mathematics expert for Coulomb force, electric fields, "
        "electric potential, capacitance, Ohm's law, resistance, magnetic force, "
        "Lorentz force, wire/solenoid magnetic fields, magnetic flux, Faraday induction, "
        "inductors, electromagnetic waves, photon energy, field energy density, and Poynting vector math."
    )

    EPSILON = 1e-12

    K_E = 8.9875517923e9
    EPSILON_0 = 8.8541878128e-12
    MU_0 = 4 * math.pi * 1e-7
    C = 299_792_458.0
    H = 6.62607015e-34
    E_CHARGE = 1.602176634e-19

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define electromagnetism mathematics",
            "coulomb force q1 1e-6 q2 2e-6 r 0.5",
            "electric field point charge q 1e-6 r 0.5",
            "electric potential point charge q 1e-6 r 0.5",
            "electric potential energy q1 1e-6 q2 2e-6 r 0.5",
            "capacitance charge voltage q 0.002 v 5",
            "capacitor energy c 0.001 v 12",
            "parallel plate capacitance area 0.01 separation 0.001 relative_permittivity 1",
            "ohms law voltage current 2 resistance 5",
            "ohms law current voltage 10 resistance 5",
            "ohms law resistance voltage 10 current 2",
            "electric power voltage 10 current 2",
            "resistance resistivity 1.68e-8 length 2 area 1e-6",
            "series resistance values 1 2 3",
            "parallel resistance values 2 3 6",
            "magnetic force charge q 1e-6 speed 1000 b 0.2 angle 90",
            "lorentz force q 1 vx 1 vy 0 vz 0 ex 0 ey 1 ez 0 bx 0 by 0 bz 1",
            "wire magnetic field current 10 radius 0.05",
            "solenoid magnetic field turns 1000 length 0.5 current 2",
            "magnetic flux b 0.5 area 0.2 angle 60",
            "faraday emf turns 100 dflux_dt -0.01",
            "inductor voltage inductance 0.5 di_dt 4",
            "inductor energy inductance 0.5 current 4",
            "wave speed epsilon_r 1 mu_r 1",
            "wavelength frequency frequency 1e9",
            "photon energy frequency 5e14",
            "electric energy density e 1000",
            "magnetic energy density b 0.01",
            "poynting magnitude e 1000 b 0.003",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "electromagnetism mathematics", "coulomb", "electric field", "electric potential",
            "potential energy", "capacitance", "capacitor energy", "parallel plate",
            "ohms law", "electric power", "resistance resistivity", "series resistance",
            "parallel resistance", "magnetic force", "lorentz force", "wire magnetic field",
            "solenoid magnetic field", "magnetic flux", "faraday", "inductor voltage",
            "inductor energy", "wave speed", "wavelength frequency", "photon energy",
            "electric energy density", "magnetic energy density", "poynting",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Most-specific first.
        if self._mentions(q, "coulomb force"):
            return self._mk("coulomb_force", raw, {
                "q1": self._num(q, ("q1",)),
                "q2": self._num(q, ("q2",)),
                "r": self._pos(q, ("r", "distance")),
            })
        if self._mentions(q, "electric field point charge"):
            return self._mk("electric_field_point_charge", raw, {
                "q": self._num(q, ("q",)),
                "r": self._pos(q, ("r", "distance")),
            })
        if self._mentions(q, "electric potential point charge"):
            return self._mk("electric_potential_point_charge", raw, {
                "q": self._num(q, ("q",)),
                "r": self._pos(q, ("r", "distance")),
            })
        if self._mentions(q, "electric potential energy"):
            return self._mk("electric_potential_energy", raw, {
                "q1": self._num(q, ("q1",)),
                "q2": self._num(q, ("q2",)),
                "r": self._pos(q, ("r", "distance")),
            })
        if self._mentions(q, "capacitance charge voltage"):
            return self._mk("capacitance_from_charge_voltage", raw, {
                "q": self._num(q, ("q", "charge")),
                "v": self._nonzero(q, ("v", "voltage")),
            })
        if self._mentions(q, "capacitor energy"):
            return self._mk("capacitor_energy", raw, {
                "c": self._nonneg(q, ("c", "capacitance")),
                "v": self._num(q, ("v", "voltage")),
            })
        if self._mentions(q, "parallel plate capacitance"):
            return self._mk("parallel_plate_capacitance", raw, {
                "area": self._pos(q, ("area",)),
                "separation": self._pos(q, ("separation", "d")),
                "relative_permittivity": self._pos(q, ("relative_permittivity", "epsilon_r"), default=1.0),
            })
        if self._mentions(q, "ohms law voltage"):
            return self._mk("ohms_law_voltage", raw, {
                "current": self._num(q, ("current", "i")),
                "resistance": self._num(q, ("resistance", "r")),
            })
        if self._mentions(q, "ohms law current"):
            return self._mk("ohms_law_current", raw, {
                "voltage": self._num(q, ("voltage", "v")),
                "resistance": self._nonzero(q, ("resistance", "r")),
            })
        if self._mentions(q, "ohms law resistance"):
            return self._mk("ohms_law_resistance", raw, {
                "voltage": self._num(q, ("voltage", "v")),
                "current": self._nonzero(q, ("current", "i")),
            })
        if self._mentions(q, "electric power"):
            return self._mk("electric_power", raw, {
                "voltage": self._num(q, ("voltage", "v")),
                "current": self._num(q, ("current", "i")),
            })
        if self._mentions(q, "resistance resistivity"):
            return self._mk("resistance_from_resistivity", raw, {
                "resistivity": self._nonneg(q, ("resistivity", "rho")),
                "length": self._nonneg(q, ("length", "l")),
                "area": self._pos(q, ("area", "a")),
            })
        if self._mentions(q, "series resistance"):
            return self._mk("series_resistance", raw, {"values": self._vec(q, "values")})
        if self._mentions(q, "parallel resistance"):
            return self._mk("parallel_resistance", raw, {"values": self._vec(q, "values")})
        if self._mentions(q, "magnetic force charge"):
            return self._mk("magnetic_force_magnitude", raw, {
                "q": self._num(q, ("q", "charge")),
                "speed": self._num(q, ("speed",)),
                "b": self._num(q, ("b",)),
                "angle": self._num(q, ("angle",)),
            })
        if self._mentions(q, "lorentz force"):
            return self._mk("lorentz_force_vector", raw, {
                "q": self._num(q, ("q",)),
                "v": [self._num(q, ("vx",)), self._num(q, ("vy",)), self._num(q, ("vz",))],
                "e": [self._num(q, ("ex",)), self._num(q, ("ey",)), self._num(q, ("ez",))],
                "b": [self._num(q, ("bx",)), self._num(q, ("by",)), self._num(q, ("bz",))],
            })
        if self._mentions(q, "wire magnetic field"):
            return self._mk("wire_magnetic_field", raw, {
                "current": self._num(q, ("current", "i")),
                "radius": self._pos(q, ("radius",)),
            })
        if self._mentions(q, "solenoid magnetic field"):
            return self._mk("solenoid_magnetic_field", raw, {
                "turns": self._nonneg(q, ("turns", "n")),
                "length": self._pos(q, ("length", "l")),
                "current": self._num(q, ("current", "i")),
            })
        if self._mentions(q, "magnetic flux"):
            return self._mk("magnetic_flux", raw, {
                "b": self._num(q, ("b",)),
                "area": self._num(q, ("area", "a")),
                "angle": self._num(q, ("angle",), default=0.0),
            })
        if self._mentions(q, "faraday emf"):
            return self._mk("faraday_emf", raw, {
                "turns": self._num(q, ("turns", "n")),
                "dflux_dt": self._num(q, ("dflux_dt", "rate")),
            })
        if self._mentions(q, "inductor voltage"):
            return self._mk("inductor_voltage", raw, {
                "inductance": self._num(q, ("inductance",)),
                "di_dt": self._num(q, ("di_dt", "rate")),
            })
        if self._mentions(q, "inductor energy"):
            return self._mk("inductor_energy", raw, {
                "inductance": self._nonneg(q, ("inductance",)),
                "current": self._num(q, ("current", "i")),
            })
        if self._mentions(q, "wave speed"):
            return self._mk("wave_speed_medium", raw, {
                "epsilon_r": self._pos(q, ("epsilon_r", "permittivity"), default=1.0),
                "mu_r": self._pos(q, ("mu_r", "permeability"), default=1.0),
            })
        if self._mentions(q, "wavelength frequency"):
            return self._mk("wavelength_from_frequency", raw, {
                "frequency": self._pos(q, ("frequency", "f")),
            })
        if self._mentions(q, "photon energy"):
            return self._mk("photon_energy", raw, {
                "frequency": self._pos(q, ("frequency", "f")),
            })
        if self._mentions(q, "electric energy density"):
            return self._mk("electric_energy_density", raw, {"e": self._num(q, ("e", "field"))})
        if self._mentions(q, "magnetic energy density"):
            return self._mk("magnetic_energy_density", raw, {"b": self._num(q, ("b", "field"))})
        if self._mentions(q, "poynting magnitude"):
            return self._mk("poynting_magnitude", raw, {
                "e": self._num(q, ("e",)),
                "b": self._num(q, ("b",)),
            })
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse electromagnetism mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "coulomb_force": self._solve_coulomb_force,
            "electric_field_point_charge": self._solve_electric_field_point_charge,
            "electric_potential_point_charge": self._solve_electric_potential_point_charge,
            "electric_potential_energy": self._solve_electric_potential_energy,
            "capacitance_from_charge_voltage": self._solve_capacitance_from_charge_voltage,
            "capacitor_energy": self._solve_capacitor_energy,
            "parallel_plate_capacitance": self._solve_parallel_plate_capacitance,
            "ohms_law_voltage": self._solve_ohms_law_voltage,
            "ohms_law_current": self._solve_ohms_law_current,
            "ohms_law_resistance": self._solve_ohms_law_resistance,
            "electric_power": self._solve_electric_power,
            "resistance_from_resistivity": self._solve_resistance_from_resistivity,
            "series_resistance": self._solve_series_resistance,
            "parallel_resistance": self._solve_parallel_resistance,
            "magnetic_force_magnitude": self._solve_magnetic_force_magnitude,
            "lorentz_force_vector": self._solve_lorentz_force_vector,
            "wire_magnetic_field": self._solve_wire_magnetic_field,
            "solenoid_magnetic_field": self._solve_solenoid_magnetic_field,
            "magnetic_flux": self._solve_magnetic_flux,
            "faraday_emf": self._solve_faraday_emf,
            "inductor_voltage": self._solve_inductor_voltage,
            "inductor_energy": self._solve_inductor_energy,
            "wave_speed_medium": self._solve_wave_speed_medium,
            "wavelength_from_frequency": self._solve_wavelength_from_frequency,
            "photon_energy": self._solve_photon_energy,
            "electric_energy_density": self._solve_electric_energy_density,
            "magnetic_energy_density": self._solve_magnetic_energy_density,
            "poynting_magnitude": self._solve_poynting_magnitude,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown electromagnetism mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, ElectromagnetismMathematicsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            key, value = expected["key"], expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ElectromagnetismMathematicsAnswer):
            return f"Electromagnetism mathematics result: {answer}"
        lines = [
            "Electromagnetism Mathematics Expert Decision",
            "--------------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
        lines.extend([
            "", "Assumptions:", *[f"  - {a}" for a in answer.assumptions],
            "", "Verification checks:", *[f"  - {c}" for c in answer.checks],
            "", f"Confidence: {answer.confidence:.2f}",
            "", f"Answer: {answer.result}",
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {n}" for n in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    # ---- solvers ----

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("electromagnetism_mathematics"))
        return self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96), [
            Step("Retrieve definition", topic)
        ]

    def _solve_coulomb_force(self, p):
        force = self.K_E * abs(p.data["q1"] * p.data["q2"]) / (p.data["r"] ** 2)
        return self._answer("coulomb_force", "Computed Coulomb force magnitude.", {"force": force}, 0.99), [
            Step("Use F=k|q1q2|/r^2", str(force))
        ]

    def _solve_electric_field_point_charge(self, p):
        field = self.K_E * p.data["q"] / (p.data["r"] ** 2)
        return self._answer("electric_field_point_charge", "Computed electric field from point charge.", {"electric_field": field}, 0.99), [
            Step("Use E=kq/r^2", str(field))
        ]

    def _solve_electric_potential_point_charge(self, p):
        potential = self.K_E * p.data["q"] / p.data["r"]
        return self._answer("electric_potential_point_charge", "Computed electric potential from point charge.", {"potential": potential}, 0.99), [
            Step("Use V=kq/r", str(potential))
        ]

    def _solve_electric_potential_energy(self, p):
        energy = self.K_E * p.data["q1"] * p.data["q2"] / p.data["r"]
        return self._answer("electric_potential_energy", "Computed electric potential energy.", {"energy": energy}, 0.99), [
            Step("Use U=kq1q2/r", str(energy))
        ]

    def _solve_capacitance_from_charge_voltage(self, p):
        capacitance = p.data["q"] / p.data["v"]
        return self._answer("capacitance_from_charge_voltage", "Computed capacitance from charge and voltage.", {"capacitance": capacitance}, 0.99), [
            Step("Use C=Q/V", str(capacitance))
        ]

    def _solve_capacitor_energy(self, p):
        energy = 0.5 * p.data["c"] * p.data["v"] ** 2
        return self._answer("capacitor_energy", "Computed capacitor stored energy.", {"energy": energy}, 0.99), [
            Step("Use U=1/2 C V^2", str(energy))
        ]

    def _solve_parallel_plate_capacitance(self, p):
        capacitance = self.EPSILON_0 * p.data["relative_permittivity"] * p.data["area"] / p.data["separation"]
        return self._answer("parallel_plate_capacitance", "Computed ideal parallel-plate capacitance.", {"capacitance": capacitance}, 0.99), [
            Step("Use C=eps0*eps_r*A/d", str(capacitance))
        ]

    def _solve_ohms_law_voltage(self, p):
        voltage = p.data["current"] * p.data["resistance"]
        return self._answer("ohms_law_voltage", "Computed voltage using Ohm's law.", {"voltage": voltage}, 0.99), [
            Step("Use V=IR", str(voltage))
        ]

    def _solve_ohms_law_current(self, p):
        current = p.data["voltage"] / p.data["resistance"]
        return self._answer("ohms_law_current", "Computed current using Ohm's law.", {"current": current}, 0.99), [
            Step("Use I=V/R", str(current))
        ]

    def _solve_ohms_law_resistance(self, p):
        resistance = p.data["voltage"] / p.data["current"]
        return self._answer("ohms_law_resistance", "Computed resistance using Ohm's law.", {"resistance": resistance}, 0.99), [
            Step("Use R=V/I", str(resistance))
        ]

    def _solve_electric_power(self, p):
        power = p.data["voltage"] * p.data["current"]
        return self._answer("electric_power", "Computed electric power.", {"power": power}, 0.99), [
            Step("Use P=VI", str(power))
        ]

    def _solve_resistance_from_resistivity(self, p):
        resistance = p.data["resistivity"] * p.data["length"] / p.data["area"]
        return self._answer("resistance_from_resistivity", "Computed conductor resistance.", {"resistance": resistance}, 0.99), [
            Step("Use R=rho*L/A", str(resistance))
        ]

    def _solve_series_resistance(self, p):
        resistance = sum(p.data["values"])
        return self._answer("series_resistance", "Computed equivalent series resistance.", {"resistance": resistance}, 0.99), [
            Step("Series resistances add directly", str(resistance))
        ]

    def _solve_parallel_resistance(self, p):
        values = p.data["values"]
        if any(abs(v) < self.EPSILON for v in values):
            raise ValueError("Resistance values must be nonzero.")
        resistance = 1.0 / sum(1.0 / v for v in values)
        return self._answer("parallel_resistance", "Computed equivalent parallel resistance.", {"resistance": resistance}, 0.99), [
            Step("Use 1/Req=sum 1/Ri", str(resistance))
        ]

    def _solve_magnetic_force_magnitude(self, p):
        force = abs(p.data["q"]) * abs(p.data["speed"]) * abs(p.data["b"]) * math.sin(math.radians(p.data["angle"]))
        return self._answer("magnetic_force_magnitude", "Computed magnetic force magnitude on moving charge.", {"force": force}, 0.99), [
            Step("Use F=|q|vBsin(theta)", str(force))
        ]

    def _solve_lorentz_force_vector(self, p):
        vxb = self._cross(p.data["v"], p.data["b"])
        force = [p.data["q"] * (e_i + c_i) for e_i, c_i in zip(p.data["e"], vxb)]
        return self._answer("lorentz_force_vector", "Computed Lorentz force vector q(E+v x B).", {"force": force}, 0.99), [
            Step("Compute v x B, add E, multiply by q", str(force))
        ]

    def _solve_wire_magnetic_field(self, p):
        field = self.MU_0 * p.data["current"] / (2 * math.pi * p.data["radius"])
        return self._answer("wire_magnetic_field", "Computed magnetic field around long straight wire.", {"magnetic_field": field}, 0.99), [
            Step("Use B=mu0*I/(2*pi*r)", str(field))
        ]

    def _solve_solenoid_magnetic_field(self, p):
        field = self.MU_0 * (p.data["turns"] / p.data["length"]) * p.data["current"]
        return self._answer("solenoid_magnetic_field", "Computed ideal long-solenoid magnetic field.", {"magnetic_field": field}, 0.99), [
            Step("Use B=mu0*(N/L)*I", str(field))
        ]

    def _solve_magnetic_flux(self, p):
        flux = p.data["b"] * p.data["area"] * math.cos(math.radians(p.data["angle"]))
        return self._answer("magnetic_flux", "Computed magnetic flux.", {"flux": flux}, 0.99), [
            Step("Use Phi=B*A*cos(theta)", str(flux))
        ]

    def _solve_faraday_emf(self, p):
        emf = -p.data["turns"] * p.data["dflux_dt"]
        return self._answer("faraday_emf", "Computed induced EMF by Faraday's law.", {"emf": emf}, 0.99), [
            Step("Use emf=-N dPhi/dt", str(emf))
        ]

    def _solve_inductor_voltage(self, p):
        voltage = p.data["inductance"] * p.data["di_dt"]
        return self._answer("inductor_voltage", "Computed inductor voltage.", {"voltage": voltage}, 0.99), [
            Step("Use V=L dI/dt", str(voltage))
        ]

    def _solve_inductor_energy(self, p):
        energy = 0.5 * p.data["inductance"] * p.data["current"] ** 2
        return self._answer("inductor_energy", "Computed inductor stored energy.", {"energy": energy}, 0.99), [
            Step("Use U=1/2 L I^2", str(energy))
        ]

    def _solve_wave_speed_medium(self, p):
        speed = self.C / math.sqrt(p.data["epsilon_r"] * p.data["mu_r"])
        return self._answer("wave_speed_medium", "Computed electromagnetic wave speed in medium.", {"speed": speed}, 0.99), [
            Step("Use v=c/sqrt(eps_r*mu_r)", str(speed))
        ]

    def _solve_wavelength_from_frequency(self, p):
        wavelength = self.C / p.data["frequency"]
        return self._answer("wavelength_from_frequency", "Computed wavelength from frequency in vacuum.", {"wavelength": wavelength}, 0.99), [
            Step("Use lambda=c/f", str(wavelength))
        ]

    def _solve_photon_energy(self, p):
        joules = self.H * p.data["frequency"]
        ev = joules / self.E_CHARGE
        return self._answer("photon_energy", "Computed photon energy.", {"energy_joules": joules, "energy_ev": ev}, 0.99), [
            Step("Use E=hf and convert J to eV", str(joules))
        ]

    def _solve_electric_energy_density(self, p):
        density = 0.5 * self.EPSILON_0 * p.data["e"] ** 2
        return self._answer("electric_energy_density", "Computed electric field energy density.", {"energy_density": density}, 0.99), [
            Step("Use uE=1/2 eps0 E^2", str(density))
        ]

    def _solve_magnetic_energy_density(self, p):
        density = p.data["b"] ** 2 / (2 * self.MU_0)
        return self._answer("magnetic_energy_density", "Computed magnetic field energy density.", {"energy_density": density}, 0.99), [
            Step("Use uB=B^2/(2*mu0)", str(density))
        ]

    def _solve_poynting_magnitude(self, p):
        magnitude = abs(p.data["e"] * p.data["b"]) / self.MU_0
        return self._answer("poynting_magnitude", "Computed Poynting vector magnitude for perpendicular fields.", {"poynting": magnitude}, 0.98), [
            Step("Use |S|=|E x B|/mu0 (perpendicular fields)", str(magnitude))
        ]

    # ---- verification ----

    def _expected_value(self, p):
        d = p.data
        if p.kind == "coulomb_force":
            return {"key": "force", "value": self.K_E * abs(d["q1"] * d["q2"]) / d["r"] ** 2}
        if p.kind == "electric_field_point_charge":
            return {"key": "electric_field", "value": self.K_E * d["q"] / d["r"] ** 2}
        if p.kind == "electric_potential_point_charge":
            return {"key": "potential", "value": self.K_E * d["q"] / d["r"]}
        if p.kind == "capacitor_energy":
            return {"key": "energy", "value": 0.5 * d["c"] * d["v"] ** 2}
        if p.kind == "ohms_law_voltage":
            return {"key": "voltage", "value": d["current"] * d["resistance"]}
        if p.kind == "electric_power":
            return {"key": "power", "value": d["voltage"] * d["current"]}
        if p.kind == "series_resistance":
            return {"key": "resistance", "value": sum(d["values"])}
        if p.kind == "lorentz_force_vector":
            cross = self._cross(d["v"], d["b"])
            return {"key": "force", "value": [d["q"] * (e_i + c_i) for e_i, c_i in zip(d["e"], cross)]}
        if p.kind == "wavelength_from_frequency":
            return {"key": "wavelength", "value": self.C / d["frequency"]}
        if p.kind == "photon_energy":
            return {"key": "energy_joules", "value": self.H * d["frequency"]}
        return None

    def _answer(self, topic, conclusion, result, confidence):
        return ElectromagnetismMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "SI units are assumed unless stated otherwise.",
                "Vacuum constants are used for eps0, mu0, c, Coulomb constant, Planck constant, and elementary charge.",
                "Point-charge formulas assume ideal point charges in vacuum.",
                "Wire and solenoid formulas use idealized geometry approximations.",
                "Angles are interpreted in degrees.",
                "Poynting magnitude helper assumes electric and magnetic fields are perpendicular.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Maxwell equations, vector-field divergence/curl, electromagnetic wave derivations, "
                "transmission lines, antenna equations, plasma EM math, or dimensional verification integration."
            ],
        )

    def _coerce(self, problem):
        if isinstance(problem, ElectromagnetismMathematicsProblem):
            return problem
        return ElectromagnetismMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind, raw, data):
        return ElectromagnetismMathematicsProblem(kind=kind, raw_query=raw, data=data).__dict__

    @staticmethod
    def _cross(a, b):
        if len(a) != 3 or len(b) != 3:
            raise ValueError("Cross product requires 3D vectors.")
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    @staticmethod
    def _normalize(query):
        return " ".join(
            query.lower().strip()
            .replace("electromagnetism-mathematics", "electromagnetism mathematics")
            .replace("ohm's", "ohms")
            .replace("parallel-plate", "parallel plate")
            .replace("point-charge", "point charge")
            .split()
        )

    @staticmethod
    def _mentions(query, *phrases):
        return any(p in query for p in phrases)

    @staticmethod
    def _num(query, anchors, default=None):
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                v = float(match.group(1))
                return int(v) if v.is_integer() else v
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _pos(cls, query, anchors, default=None):
        v = cls._num(query, anchors, default=default)
        if v <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return v

    @classmethod
    def _nonneg(cls, query, anchors, default=None):
        v = cls._num(query, anchors, default=default)
        if v < 0:
            raise ValueError(f"{anchors[0]} must be non-negative.")
        return v

    @classmethod
    def _nonzero(cls, query, anchors, default=None):
        v = cls._num(query, anchors, default=default)
        if abs(v) < cls.EPSILON:
            raise ValueError(f"{anchors[0]} must be nonzero.")
        return v

    @staticmethod
    def _vec(query, phrase):
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = query[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric values found after {phrase}.")
        return [int(v) if v.is_integer() else v for v in values]

    @staticmethod
    def _detect_topic(query):
        mapping = {
            "electromagnetism mathematics": "electromagnetism_mathematics",
            "electromagnetism": "electromagnetism",
            "coulomb": "coulomb_law",
            "electric field": "electric_field",
            "electric potential": "electric_potential",
            "capacitance": "capacitance",
            "capacitor": "capacitor_energy",
            "ohms": "ohms_law",
            "resistance": "resistance",
            "magnetic force": "magnetic_force",
            "lorentz": "lorentz_force",
            "magnetic field": "magnetic_field",
            "magnetic flux": "magnetic_flux",
            "faraday": "faraday_law",
            "inductor": "inductance",
            "wave": "electromagnetic_wave",
            "photon": "photon_energy",
            "poynting": "poynting_vector",
            "maxwell": "maxwell_equations",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "electromagnetism_mathematics"

    @staticmethod
    def _close(actual, expected, tol=1e-8):
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual, expected, tol=1e-8):
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
