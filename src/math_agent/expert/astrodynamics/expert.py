"""Astrodynamics Expert Agent.

Complete astrodynamics reasoning subsystem.

Handles:
- standard gravitational parameter
- circular orbital velocity
- escape velocity
- orbital period
- specific orbital energy
- vis-viva equation
- semi-major axis from radius and velocity
- Hohmann transfer delta-v
- Hohmann transfer time
- sphere of influence
- synodic period
- mean motion
- Kepler third law
- periapsis / apoapsis from orbital elements
- propellant mass using rocket equation
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AstrodynamicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AstrodynamicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AstrodynamicsExpert(ExpertModule):
    name = "astrodynamics"
    description = (
        "Astrodynamics expert for orbital velocity, escape velocity, period, "
        "vis-viva, orbital energy, Hohmann transfers, sphere of influence, "
        "synodic period, Kepler law, and rocket equation calculations."
    )

    EARTH_MU = 3.986004418e14
    EARTH_RADIUS = 6_371_000.0
    G0 = 9.80665

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "circular velocity radius 6771000 mu 3.986004418e14",
            "leo velocity altitude 400000",
            "escape velocity radius 6771000 mu 3.986004418e14",
            "orbital period radius 6771000 mu 3.986004418e14",
            "vis viva radius 7000000 semi major axis 10000000 mu 3.986004418e14",
            "specific orbital energy semi major axis 10000000 mu 3.986004418e14",
            "semi major axis radius 7000000 velocity 7800 mu 3.986004418e14",
            "hohmann transfer r1 7000000 r2 42164000 mu 3.986004418e14",
            "hohmann time r1 7000000 r2 42164000 mu 3.986004418e14",
            "mean motion semi major axis 7000000 mu 3.986004418e14",
            "kepler period semi major axis 7000000 mu 3.986004418e14",
            "sphere of influence semi major axis 149600000000 planet mass 5.972e24 sun mass 1.989e30",
            "synodic period period1 365.25 period2 687",
            "periapsis apoapsis semi major axis 10000000 eccentricity 0.2",
            "rocket equation delta v 9400 isp 450 initial mass 100000",
            "propellant mass delta v 9400 isp 450 final mass 12000",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "astrodynamics",
            "orbital velocity",
            "circular velocity",
            "leo velocity",
            "escape velocity",
            "orbital period",
            "kepler period",
            "vis viva",
            "vis-viva",
            "specific orbital energy",
            "semi major axis",
            "hohmann",
            "transfer delta v",
            "delta-v",
            "sphere of influence",
            "synodic period",
            "mean motion",
            "periapsis",
            "apoapsis",
            "rocket equation",
            "propellant mass",
            "mission design",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "leo velocity"):
            altitude = self._extract_number_after(q, ("altitude", "h"), default=400_000.0)
            return AstrodynamicsProblem(
                kind="leo_circular_velocity",
                raw_query=raw,
                data={"altitude": altitude, "mu": self.EARTH_MU, "radius_body": self.EARTH_RADIUS},
            ).__dict__

        if self._mentions(q, "circular velocity", "orbital velocity"):
            return AstrodynamicsProblem(
                kind="circular_velocity",
                raw_query=raw,
                data={
                    "radius": self._extract_number_after(q, ("radius", "r")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "escape velocity"):
            return AstrodynamicsProblem(
                kind="escape_velocity",
                raw_query=raw,
                data={
                    "radius": self._extract_number_after(q, ("radius", "r")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "orbital period", "kepler period"):
            return AstrodynamicsProblem(
                kind="orbital_period",
                raw_query=raw,
                data={
                    "radius": self._extract_number_after(q, ("radius", "semi major axis", "a", "r")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "mean motion"):
            return AstrodynamicsProblem(
                kind="mean_motion",
                raw_query=raw,
                data={
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "vis viva", "vis-viva"):
            return AstrodynamicsProblem(
                kind="vis_viva_velocity",
                raw_query=raw,
                data={
                    "radius": self._extract_number_after(q, ("radius", "r")),
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "specific orbital energy"):
            return AstrodynamicsProblem(
                kind="specific_orbital_energy",
                raw_query=raw,
                data={
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "hohmann time"):
            return AstrodynamicsProblem(
                kind="hohmann_transfer_time",
                raw_query=raw,
                data={
                    "r1": self._extract_number_after(q, ("r1", "inner radius")),
                    "r2": self._extract_number_after(q, ("r2", "outer radius")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "hohmann transfer", "hohmann"):
            return AstrodynamicsProblem(
                kind="hohmann_transfer",
                raw_query=raw,
                data={
                    "r1": self._extract_number_after(q, ("r1", "inner radius")),
                    "r2": self._extract_number_after(q, ("r2", "outer radius")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "sphere of influence"):
            return AstrodynamicsProblem(
                kind="sphere_of_influence",
                raw_query=raw,
                data={
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                    "planet_mass": self._extract_number_after(q, ("planet mass", "m")),
                    "sun_mass": self._extract_number_after(q, ("sun mass", "central mass", "M")),
                },
            ).__dict__

        if self._mentions(q, "synodic period"):
            return AstrodynamicsProblem(
                kind="synodic_period",
                raw_query=raw,
                data={
                    "period1": self._extract_number_after(q, ("period1", "p1")),
                    "period2": self._extract_number_after(q, ("period2", "p2")),
                },
            ).__dict__

        if self._mentions(q, "periapsis apoapsis", "apoapsis periapsis"):
            return AstrodynamicsProblem(
                kind="periapsis_apoapsis",
                raw_query=raw,
                data={
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                    "eccentricity": self._extract_number_after(q, ("eccentricity", "e")),
                },
            ).__dict__

        if self._mentions(q, "semi major axis"):
            return AstrodynamicsProblem(
                kind="semi_major_axis_from_state",
                raw_query=raw,
                data={
                    "radius": self._extract_number_after(q, ("radius", "r")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                },
            ).__dict__

        if self._mentions(q, "rocket equation"):
            return AstrodynamicsProblem(
                kind="rocket_equation_final_mass",
                raw_query=raw,
                data={
                    "delta_v": self._extract_number_after(q, ("delta v", "delta-v", "dv")),
                    "isp": self._extract_number_after(q, ("isp", "specific impulse")),
                    "initial_mass": self._extract_number_after(q, ("initial mass", "m0")),
                },
            ).__dict__

        if self._mentions(q, "propellant mass"):
            return AstrodynamicsProblem(
                kind="propellant_mass_from_final",
                raw_query=raw,
                data={
                    "delta_v": self._extract_number_after(q, ("delta v", "delta-v", "dv")),
                    "isp": self._extract_number_after(q, ("isp", "specific impulse")),
                    "final_mass": self._extract_number_after(q, ("final mass", "mf")),
                },
            ).__dict__

        raise ValueError("Could not parse astrodynamics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "leo_circular_velocity": self._solve_leo_circular_velocity,
            "circular_velocity": self._solve_circular_velocity,
            "escape_velocity": self._solve_escape_velocity,
            "orbital_period": self._solve_orbital_period,
            "mean_motion": self._solve_mean_motion,
            "vis_viva_velocity": self._solve_vis_viva_velocity,
            "specific_orbital_energy": self._solve_specific_energy,
            "semi_major_axis_from_state": self._solve_semi_major_axis_from_state,
            "hohmann_transfer": self._solve_hohmann_transfer,
            "hohmann_transfer_time": self._solve_hohmann_time,
            "sphere_of_influence": self._solve_sphere_of_influence,
            "synodic_period": self._solve_synodic_period,
            "periapsis_apoapsis": self._solve_periapsis_apoapsis,
            "rocket_equation_final_mass": self._solve_rocket_final_mass,
            "propellant_mass_from_final": self._solve_propellant_mass_from_final,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown astrodynamics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AstrodynamicsAnswer):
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
        if not isinstance(answer, AstrodynamicsAnswer):
            return f"Astrodynamics result: {answer}"

        lines = [
            "Astrodynamics Expert Decision",
            "-----------------------------",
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

    def _solve_leo_circular_velocity(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        radius = p.data["radius_body"] + p.data["altitude"]
        mu = p.data["mu"]
        velocity = math.sqrt(mu / radius)

        answer = self._answer(
            "leo_circular_velocity",
            "Computed circular orbital velocity from Earth radius plus altitude.",
            {"radius": radius, "velocity": velocity, "unit": "m/s"},
            0.99,
        )
        return answer, [Step("Use v=sqrt(mu/r)", f"v = sqrt({mu}/{radius}) = {velocity}")]

    def _solve_circular_velocity(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        radius = self._positive(p.data["radius"], "radius")
        mu = self._positive(p.data["mu"], "mu")
        velocity = math.sqrt(mu / radius)

        answer = self._answer(
            "circular_velocity",
            "Computed circular orbital velocity.",
            {"velocity": velocity, "radius": radius, "mu": mu, "unit": "m/s"},
            0.99,
        )
        return answer, [Step("Use circular velocity", f"v = sqrt(mu/r) = {velocity}")]

    def _solve_escape_velocity(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        radius = self._positive(p.data["radius"], "radius")
        mu = self._positive(p.data["mu"], "mu")
        velocity = math.sqrt(2 * mu / radius)

        answer = self._answer(
            "escape_velocity",
            "Computed escape velocity.",
            {"escape_velocity": velocity, "radius": radius, "mu": mu, "unit": "m/s"},
            0.99,
        )
        return answer, [Step("Use escape velocity", f"v_escape = sqrt(2mu/r) = {velocity}")]

    def _solve_orbital_period(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        radius = self._positive(p.data["radius"], "radius/semi-major axis")
        mu = self._positive(p.data["mu"], "mu")
        period = 2 * math.pi * math.sqrt(radius**3 / mu)

        answer = self._answer(
            "orbital_period",
            "Computed orbital period for circular orbit or semi-major axis.",
            {"period": period, "unit": "s"},
            0.99,
        )
        return answer, [Step("Use Kepler period", f"T = 2πsqrt(a^3/mu) = {period}")]

    def _solve_mean_motion(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        mu = self._positive(p.data["mu"], "mu")
        n = math.sqrt(mu / a**3)

        answer = self._answer(
            "mean_motion",
            "Computed mean motion.",
            {"mean_motion": n, "unit": "rad/s"},
            0.99,
        )
        return answer, [Step("Use n=sqrt(mu/a^3)", f"n = {n}")]

    def _solve_vis_viva_velocity(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        r = self._positive(p.data["radius"], "radius")
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        mu = self._positive(p.data["mu"], "mu")
        velocity = math.sqrt(mu * (2 / r - 1 / a))

        answer = self._answer(
            "vis_viva_velocity",
            "Computed orbital speed using the vis-viva equation.",
            {"velocity": velocity, "unit": "m/s"},
            0.99,
        )
        return answer, [Step("Use vis-viva", f"v = sqrt(mu(2/r - 1/a)) = {velocity}")]

    def _solve_specific_energy(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        mu = self._positive(p.data["mu"], "mu")
        energy = -mu / (2 * a)

        answer = self._answer(
            "specific_orbital_energy",
            "Computed specific orbital energy for a bound Keplerian orbit.",
            {"specific_energy": energy, "unit": "J/kg"},
            0.99,
        )
        return answer, [Step("Use epsilon=-mu/(2a)", f"epsilon = {energy}")]

    def _solve_semi_major_axis_from_state(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        r = self._positive(p.data["radius"], "radius")
        v = self._positive(p.data["velocity"], "velocity")
        mu = self._positive(p.data["mu"], "mu")
        denominator = 2 / r - v**2 / mu

        if denominator == 0:
            raise ValueError("Parabolic trajectory gives infinite semi-major axis.")

        a = 1 / denominator

        answer = self._answer(
            "semi_major_axis",
            "Computed semi-major axis from radius and velocity using vis-viva rearrangement.",
            {"semi_major_axis": a, "unit": "m"},
            0.98,
        )
        return answer, [Step("Rearrange vis-viva", f"a = 1/(2/r - v^2/mu) = {a}")]

    def _solve_hohmann_transfer(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        r1 = self._positive(p.data["r1"], "r1")
        r2 = self._positive(p.data["r2"], "r2")
        mu = self._positive(p.data["mu"], "mu")

        a_transfer = (r1 + r2) / 2
        v1 = math.sqrt(mu / r1)
        v2 = math.sqrt(mu / r2)
        vt1 = math.sqrt(mu * (2 / r1 - 1 / a_transfer))
        vt2 = math.sqrt(mu * (2 / r2 - 1 / a_transfer))

        dv1 = abs(vt1 - v1)
        dv2 = abs(v2 - vt2)
        total = dv1 + dv2

        answer = self._answer(
            "hohmann_transfer",
            "Computed Hohmann transfer delta-v.",
            {
                "transfer_semi_major_axis": a_transfer,
                "delta_v_1": dv1,
                "delta_v_2": dv2,
                "total_delta_v": total,
                "unit": "m/s",
            },
            0.97,
        )
        return answer, [Step("Compute transfer velocities", f"dv1={dv1}, dv2={dv2}, total={total}")]

    def _solve_hohmann_time(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        r1 = self._positive(p.data["r1"], "r1")
        r2 = self._positive(p.data["r2"], "r2")
        mu = self._positive(p.data["mu"], "mu")

        a_transfer = (r1 + r2) / 2
        time = math.pi * math.sqrt(a_transfer**3 / mu)

        answer = self._answer(
            "hohmann_transfer_time",
            "Computed half-period transfer time for Hohmann transfer.",
            {"transfer_time": time, "unit": "s"},
            0.97,
        )
        return answer, [Step("Use half transfer ellipse period", f"t = pi*sqrt(a_t^3/mu) = {time}")]

    def _solve_sphere_of_influence(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        m = self._positive(p.data["planet_mass"], "planet mass")
        m_central = self._positive(p.data["sun_mass"], "central mass")
        soi = a * (m / m_central) ** (2 / 5)

        answer = self._answer(
            "sphere_of_influence",
            "Computed Laplace sphere of influence approximation.",
            {"sphere_of_influence": soi, "unit": "m"},
            0.94,
        )
        return answer, [Step("Use SOI=a(m/M)^(2/5)", f"SOI = {soi}")]

    def _solve_synodic_period(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        p1 = self._positive(p.data["period1"], "period1")
        p2 = self._positive(p.data["period2"], "period2")
        denominator = abs(1 / p1 - 1 / p2)

        if denominator == 0:
            raise ValueError("Synodic period is infinite for equal periods.")

        synodic = 1 / denominator

        answer = self._answer(
            "synodic_period",
            "Computed synodic period between two orbital periods.",
            {"synodic_period": synodic},
            0.98,
        )
        return answer, [Step("Use 1/S=|1/P1-1/P2|", f"S = {synodic}")]

    def _solve_periapsis_apoapsis(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        e = p.data["eccentricity"]

        if e < 0 or e >= 1:
            raise ValueError("This bound-orbit periapsis/apoapsis formula requires 0 <= e < 1.")

        rp = a * (1 - e)
        ra = a * (1 + e)

        answer = self._answer(
            "periapsis_apoapsis",
            "Computed periapsis and apoapsis radii.",
            {"periapsis": rp, "apoapsis": ra, "unit": "m"},
            0.99,
        )
        return answer, [Step("Use rp=a(1-e), ra=a(1+e)", f"rp={rp}, ra={ra}")]

    def _solve_rocket_final_mass(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        dv = self._positive(p.data["delta_v"], "delta-v")
        isp = self._positive(p.data["isp"], "Isp")
        m0 = self._positive(p.data["initial_mass"], "initial mass")

        mass_ratio = math.exp(dv / (isp * self.G0))
        mf = m0 / mass_ratio
        propellant = m0 - mf

        answer = self._answer(
            "rocket_equation",
            "Computed final mass and propellant mass from Tsiolkovsky rocket equation.",
            {"mass_ratio": mass_ratio, "final_mass": mf, "propellant_mass": propellant},
            0.98,
        )
        return answer, [Step("Use delta_v=Isp*g0*ln(m0/mf)", f"mf={mf}, propellant={propellant}")]

    def _solve_propellant_mass_from_final(self, p: AstrodynamicsProblem) -> tuple[AstrodynamicsAnswer, list[Step]]:
        dv = self._positive(p.data["delta_v"], "delta-v")
        isp = self._positive(p.data["isp"], "Isp")
        mf = self._positive(p.data["final_mass"], "final mass")

        mass_ratio = math.exp(dv / (isp * self.G0))
        m0 = mf * mass_ratio
        propellant = m0 - mf

        answer = self._answer(
            "propellant_mass",
            "Computed required propellant mass from final dry/payload mass.",
            {"mass_ratio": mass_ratio, "initial_mass": m0, "propellant_mass": propellant},
            0.98,
        )
        return answer, [Step("Invert rocket equation", f"m0={m0}, propellant={propellant}")]

    def _expected_value(self, p: AstrodynamicsProblem) -> dict[str, float]:
        d = p.data

        if p.kind == "leo_circular_velocity":
            r = d["radius_body"] + d["altitude"]
            return {"key": "velocity", "value": math.sqrt(d["mu"] / r)}

        if p.kind == "circular_velocity":
            return {"key": "velocity", "value": math.sqrt(d["mu"] / d["radius"])}

        if p.kind == "escape_velocity":
            return {"key": "escape_velocity", "value": math.sqrt(2 * d["mu"] / d["radius"])}

        if p.kind == "orbital_period":
            return {"key": "period", "value": 2 * math.pi * math.sqrt(d["radius"] ** 3 / d["mu"])}

        if p.kind == "mean_motion":
            return {"key": "mean_motion", "value": math.sqrt(d["mu"] / d["semi_major_axis"] ** 3)}

        if p.kind == "vis_viva_velocity":
            return {
                "key": "velocity",
                "value": math.sqrt(d["mu"] * (2 / d["radius"] - 1 / d["semi_major_axis"])),
            }

        if p.kind == "specific_orbital_energy":
            return {"key": "specific_energy", "value": -d["mu"] / (2 * d["semi_major_axis"])}

        if p.kind == "semi_major_axis_from_state":
            return {"key": "semi_major_axis", "value": 1 / (2 / d["radius"] - d["velocity"] ** 2 / d["mu"])}

        if p.kind == "hohmann_transfer":
            r1, r2, mu = d["r1"], d["r2"], d["mu"]
            at = (r1 + r2) / 2
            v1 = math.sqrt(mu / r1)
            v2 = math.sqrt(mu / r2)
            vt1 = math.sqrt(mu * (2 / r1 - 1 / at))
            vt2 = math.sqrt(mu * (2 / r2 - 1 / at))
            return {"key": "total_delta_v", "value": abs(vt1 - v1) + abs(v2 - vt2)}

        if p.kind == "hohmann_transfer_time":
            at = (d["r1"] + d["r2"]) / 2
            return {"key": "transfer_time", "value": math.pi * math.sqrt(at**3 / d["mu"])}

        if p.kind == "sphere_of_influence":
            return {
                "key": "sphere_of_influence",
                "value": d["semi_major_axis"] * (d["planet_mass"] / d["sun_mass"]) ** (2 / 5),
            }

        if p.kind == "synodic_period":
            return {"key": "synodic_period", "value": 1 / abs(1 / d["period1"] - 1 / d["period2"])}

        if p.kind == "periapsis_apoapsis":
            return {"key": "periapsis", "value": d["semi_major_axis"] * (1 - d["eccentricity"])}

        if p.kind == "rocket_equation_final_mass":
            mass_ratio = math.exp(d["delta_v"] / (d["isp"] * self.G0))
            return {"key": "final_mass", "value": d["initial_mass"] / mass_ratio}

        if p.kind == "propellant_mass_from_final":
            mass_ratio = math.exp(d["delta_v"] / (d["isp"] * self.G0))
            return {"key": "propellant_mass", "value": d["final_mass"] * mass_ratio - d["final_mass"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> AstrodynamicsAnswer:
        return AstrodynamicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Two-body Keplerian dynamics unless otherwise stated.",
                "Inputs are SI units unless the query clearly says otherwise.",
                "Perturbations, atmosphere, finite burns, and third-body effects are ignored.",
            ],
            checks=["Result is recomputed independently during verification."],
            confidence=confidence,
            next_steps=["Ask for perturbations, launch window, multi-body propagation, or trajectory optimization."],
        )

    def _coerce(self, problem: dict[str, Any]) -> AstrodynamicsProblem:
        if isinstance(problem, AstrodynamicsProblem):
            return problem
        return AstrodynamicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("delta-v", "delta v").replace("Δv", "delta v").split())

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
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
