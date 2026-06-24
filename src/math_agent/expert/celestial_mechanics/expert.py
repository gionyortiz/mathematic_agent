"""Celestial Mechanics Expert Agent.

Complete celestial-mechanics reasoning subsystem.

Handles:
- Newtonian gravitational force
- standard gravitational parameter
- circular orbital velocity
- escape velocity
- orbital period
- Kepler third law
- vis-viva equation
- specific orbital energy
- specific angular momentum
- periapsis / apoapsis
- eccentricity from periapsis and apoapsis
- barycenter two-body location
- Hill sphere
- Roche limit
- orbital resonance ratio
- synodic period
- reduced mass
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CelestialMechanicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CelestialMechanicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CelestialMechanicsExpert(ExpertModule):
    name = "celestial_mechanics"
    description = (
        "Celestial mechanics expert for Newtonian gravity, two-body motion, "
        "Keplerian orbits, vis-viva, orbital energy, angular momentum, "
        "periapsis, apoapsis, barycenters, Hill spheres, Roche limits, "
        "resonance ratios, and synodic periods."
    )

    G = 6.67430e-11
    EARTH_MU = 3.986004418e14
    SUN_MU = 1.32712440018e20

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "gravitational force m1 5.972e24 m2 1000 distance 7000000",
            "standard gravitational parameter mass 5.972e24",
            "circular velocity mu 3.986004418e14 radius 7000000",
            "escape velocity mu 3.986004418e14 radius 7000000",
            "orbital period mu 3.986004418e14 semi major axis 7000000",
            "kepler third law mu 1.32712440018e20 semi major axis 149600000000",
            "vis viva mu 3.986004418e14 radius 7000000 semi major axis 10000000",
            "specific orbital energy mu 3.986004418e14 semi major axis 10000000",
            "angular momentum mu 3.986004418e14 semi major axis 10000000 eccentricity 0.2",
            "periapsis apoapsis semi major axis 10000000 eccentricity 0.2",
            "eccentricity from apsides periapsis 8000000 apoapsis 12000000",
            "barycenter distance separation 384400000 m1 5.972e24 m2 7.348e22",
            "hill sphere semi major axis 149600000000 planet mass 5.972e24 star mass 1.989e30",
            "roche limit primary radius 6371000 primary density 5515 satellite density 3340",
            "synodic period period1 365.25 period2 687",
            "orbital resonance period1 2 period2 3",
            "reduced mass m1 5.972e24 m2 7.348e22",
            "define celestial mechanics",
            "define two body problem",
            "define kepler laws",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "celestial mechanics",
            "two body",
            "two-body",
            "kepler",
            "keplerian",
            "gravitational force",
            "standard gravitational parameter",
            "circular velocity",
            "escape velocity",
            "orbital period",
            "vis viva",
            "vis-viva",
            "specific orbital energy",
            "angular momentum",
            "periapsis",
            "apoapsis",
            "apsides",
            "barycenter",
            "hill sphere",
            "roche limit",
            "synodic period",
            "orbital resonance",
            "reduced mass",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CelestialMechanicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "gravitational force"):
            return CelestialMechanicsProblem(
                kind="gravitational_force",
                raw_query=raw,
                data={
                    "m1": self._extract_number_after(q, ("m1", "mass1")),
                    "m2": self._extract_number_after(q, ("m2", "mass2")),
                    "distance": self._extract_number_after(q, ("distance", "r")),
                },
            ).__dict__

        if self._mentions(q, "standard gravitational parameter"):
            return CelestialMechanicsProblem(
                kind="standard_gravitational_parameter",
                raw_query=raw,
                data={"mass": self._extract_number_after(q, ("mass", "m"))},
            ).__dict__

        if self._mentions(q, "circular velocity"):
            return CelestialMechanicsProblem(
                kind="circular_velocity",
                raw_query=raw,
                data={
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                    "radius": self._extract_number_after(q, ("radius", "r")),
                },
            ).__dict__

        if self._mentions(q, "escape velocity"):
            return CelestialMechanicsProblem(
                kind="escape_velocity",
                raw_query=raw,
                data={
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                    "radius": self._extract_number_after(q, ("radius", "r")),
                },
            ).__dict__

        if self._mentions(q, "orbital period", "kepler third law"):
            return CelestialMechanicsProblem(
                kind="orbital_period",
                raw_query=raw,
                data={
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a", "radius")),
                },
            ).__dict__

        if self._mentions(q, "vis viva", "vis-viva"):
            return CelestialMechanicsProblem(
                kind="vis_viva_velocity",
                raw_query=raw,
                data={
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                    "radius": self._extract_number_after(q, ("radius", "r")),
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                },
            ).__dict__

        if self._mentions(q, "specific orbital energy"):
            return CelestialMechanicsProblem(
                kind="specific_orbital_energy",
                raw_query=raw,
                data={
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                },
            ).__dict__

        if self._mentions(q, "angular momentum"):
            return CelestialMechanicsProblem(
                kind="specific_angular_momentum",
                raw_query=raw,
                data={
                    "mu": self._extract_number_after(q, ("mu",), default=self.EARTH_MU),
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                    "eccentricity": self._extract_number_after(q, ("eccentricity", "e")),
                },
            ).__dict__

        if self._mentions(q, "periapsis apoapsis", "apoapsis periapsis"):
            return CelestialMechanicsProblem(
                kind="periapsis_apoapsis",
                raw_query=raw,
                data={
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                    "eccentricity": self._extract_number_after(q, ("eccentricity", "e")),
                },
            ).__dict__

        if self._mentions(q, "eccentricity from apsides"):
            return CelestialMechanicsProblem(
                kind="eccentricity_from_apsides",
                raw_query=raw,
                data={
                    "periapsis": self._extract_number_after(q, ("periapsis", "rp")),
                    "apoapsis": self._extract_number_after(q, ("apoapsis", "ra")),
                },
            ).__dict__

        if self._mentions(q, "barycenter"):
            return CelestialMechanicsProblem(
                kind="barycenter_two_body",
                raw_query=raw,
                data={
                    "separation": self._extract_number_after(q, ("separation", "distance")),
                    "m1": self._extract_number_after(q, ("m1", "mass1")),
                    "m2": self._extract_number_after(q, ("m2", "mass2")),
                },
            ).__dict__

        if self._mentions(q, "hill sphere"):
            return CelestialMechanicsProblem(
                kind="hill_sphere",
                raw_query=raw,
                data={
                    "semi_major_axis": self._extract_number_after(q, ("semi major axis", "a")),
                    "planet_mass": self._extract_number_after(q, ("planet mass", "m")),
                    "star_mass": self._extract_number_after(q, ("star mass", "central mass", "M")),
                },
            ).__dict__

        if self._mentions(q, "roche limit"):
            return CelestialMechanicsProblem(
                kind="roche_limit_fluid",
                raw_query=raw,
                data={
                    "primary_radius": self._extract_number_after(q, ("primary radius", "radius")),
                    "primary_density": self._extract_number_after(q, ("primary density",)),
                    "satellite_density": self._extract_number_after(q, ("satellite density",)),
                },
            ).__dict__

        if self._mentions(q, "synodic period"):
            return CelestialMechanicsProblem(
                kind="synodic_period",
                raw_query=raw,
                data={
                    "period1": self._extract_number_after(q, ("period1", "p1")),
                    "period2": self._extract_number_after(q, ("period2", "p2")),
                },
            ).__dict__

        if self._mentions(q, "orbital resonance"):
            return CelestialMechanicsProblem(
                kind="orbital_resonance_ratio",
                raw_query=raw,
                data={
                    "period1": self._extract_number_after(q, ("period1", "p1")),
                    "period2": self._extract_number_after(q, ("period2", "p2")),
                },
            ).__dict__

        if self._mentions(q, "reduced mass"):
            return CelestialMechanicsProblem(
                kind="reduced_mass",
                raw_query=raw,
                data={
                    "m1": self._extract_number_after(q, ("m1", "mass1")),
                    "m2": self._extract_number_after(q, ("m2", "mass2")),
                },
            ).__dict__

        raise ValueError("Could not parse celestial mechanics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "gravitational_force": self._solve_gravitational_force,
            "standard_gravitational_parameter": self._solve_standard_gravitational_parameter,
            "circular_velocity": self._solve_circular_velocity,
            "escape_velocity": self._solve_escape_velocity,
            "orbital_period": self._solve_orbital_period,
            "vis_viva_velocity": self._solve_vis_viva_velocity,
            "specific_orbital_energy": self._solve_specific_orbital_energy,
            "specific_angular_momentum": self._solve_specific_angular_momentum,
            "periapsis_apoapsis": self._solve_periapsis_apoapsis,
            "eccentricity_from_apsides": self._solve_eccentricity_from_apsides,
            "barycenter_two_body": self._solve_barycenter,
            "hill_sphere": self._solve_hill_sphere,
            "roche_limit_fluid": self._solve_roche_limit,
            "synodic_period": self._solve_synodic_period,
            "orbital_resonance_ratio": self._solve_orbital_resonance,
            "reduced_mass": self._solve_reduced_mass,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown celestial mechanics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CelestialMechanicsAnswer):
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
        if not isinstance(answer, CelestialMechanicsAnswer):
            return f"Celestial mechanics result: {answer}"

        lines = [
            "Celestial Mechanics Expert Decision",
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

    def _solve_definition(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("celestial_mechanics"))

        answer = self._answer(
            "definition",
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_gravitational_force(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        m1 = self._positive(p.data["m1"], "m1")
        m2 = self._positive(p.data["m2"], "m2")
        r = self._positive(p.data["distance"], "distance")
        force = self.G * m1 * m2 / (r * r)

        answer = self._answer(
            "gravitational_force",
            "Computed Newtonian gravitational force.",
            {"force": force, "unit": "N"},
            0.99,
        )
        return answer, [Step("Apply F=G*m1*m2/r^2", str(force))]

    def _solve_standard_gravitational_parameter(
        self,
        p: CelestialMechanicsProblem,
    ) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        mass = self._positive(p.data["mass"], "mass")
        mu = self.G * mass

        answer = self._answer(
            "standard_gravitational_parameter",
            "Computed mu = G*M.",
            {"mu": mu, "unit": "m^3/s^2"},
            0.99,
        )
        return answer, [Step("Multiply G by mass", str(mu))]

    def _solve_circular_velocity(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        mu = self._positive(p.data["mu"], "mu")
        r = self._positive(p.data["radius"], "radius")
        velocity = math.sqrt(mu / r)

        answer = self._answer(
            "circular_velocity",
            "Computed circular orbital speed.",
            {"velocity": velocity, "unit": "m/s"},
            0.99,
        )
        return answer, [Step("Apply v=sqrt(mu/r)", str(velocity))]

    def _solve_escape_velocity(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        mu = self._positive(p.data["mu"], "mu")
        r = self._positive(p.data["radius"], "radius")
        velocity = math.sqrt(2 * mu / r)

        answer = self._answer(
            "escape_velocity",
            "Computed escape speed.",
            {"escape_velocity": velocity, "unit": "m/s"},
            0.99,
        )
        return answer, [Step("Apply v_escape=sqrt(2*mu/r)", str(velocity))]

    def _solve_orbital_period(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        mu = self._positive(p.data["mu"], "mu")
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        period = 2 * math.pi * math.sqrt(a**3 / mu)

        answer = self._answer(
            "orbital_period",
            "Computed orbital period using Kepler's third law.",
            {"period": period, "unit": "s"},
            0.99,
        )
        return answer, [Step("Apply T=2*pi*sqrt(a^3/mu)", str(period))]

    def _solve_vis_viva_velocity(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        mu = self._positive(p.data["mu"], "mu")
        r = self._positive(p.data["radius"], "radius")
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        velocity = math.sqrt(mu * (2 / r - 1 / a))

        answer = self._answer(
            "vis_viva_velocity",
            "Computed orbital speed using vis-viva equation.",
            {"velocity": velocity, "unit": "m/s"},
            0.99,
        )
        return answer, [Step("Apply v^2=mu*(2/r-1/a)", str(velocity))]

    def _solve_specific_orbital_energy(
        self,
        p: CelestialMechanicsProblem,
    ) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        mu = self._positive(p.data["mu"], "mu")
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        energy = -mu / (2 * a)

        answer = self._answer(
            "specific_orbital_energy",
            "Computed specific orbital energy for a bound Keplerian orbit.",
            {"specific_energy": energy, "unit": "J/kg"},
            0.99,
        )
        return answer, [Step("Apply epsilon=-mu/(2a)", str(energy))]

    def _solve_specific_angular_momentum(
        self,
        p: CelestialMechanicsProblem,
    ) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        mu = self._positive(p.data["mu"], "mu")
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        e = self._eccentricity(p.data["eccentricity"])
        h = math.sqrt(mu * a * (1 - e * e))

        answer = self._answer(
            "specific_angular_momentum",
            "Computed specific angular momentum of a Keplerian ellipse.",
            {"specific_angular_momentum": h, "unit": "m^2/s"},
            0.99,
        )
        return answer, [Step("Apply h=sqrt(mu*a*(1-e^2))", str(h))]

    def _solve_periapsis_apoapsis(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        e = self._eccentricity(p.data["eccentricity"])
        rp = a * (1 - e)
        ra = a * (1 + e)

        answer = self._answer(
            "periapsis_apoapsis",
            "Computed periapsis and apoapsis radii.",
            {"periapsis": rp, "apoapsis": ra, "unit": "m"},
            0.99,
        )
        return answer, [Step("Apply rp=a*(1-e), ra=a*(1+e)", f"rp={rp}, ra={ra}")]

    def _solve_eccentricity_from_apsides(
        self,
        p: CelestialMechanicsProblem,
    ) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        rp = self._positive(p.data["periapsis"], "periapsis")
        ra = self._positive(p.data["apoapsis"], "apoapsis")
        if ra < rp:
            raise ValueError("apoapsis must be greater than or equal to periapsis.")

        e = (ra - rp) / (ra + rp)
        a = (ra + rp) / 2

        answer = self._answer(
            "eccentricity_from_apsides",
            "Computed eccentricity and semi-major axis from apsides.",
            {"eccentricity": e, "semi_major_axis": a},
            0.99,
        )
        return answer, [Step("Use e=(ra-rp)/(ra+rp)", str(e))]

    def _solve_barycenter(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        separation = self._positive(p.data["separation"], "separation")
        m1 = self._positive(p.data["m1"], "m1")
        m2 = self._positive(p.data["m2"], "m2")

        distance_from_m1 = separation * m2 / (m1 + m2)
        distance_from_m2 = separation * m1 / (m1 + m2)

        answer = self._answer(
            "barycenter",
            "Computed two-body barycenter distances from each mass.",
            {
                "distance_from_m1": distance_from_m1,
                "distance_from_m2": distance_from_m2,
                "unit": "m",
            },
            0.99,
        )
        return answer, [Step("Use center-of-mass relation", f"from m1={distance_from_m1}, from m2={distance_from_m2}")]

    def _solve_hill_sphere(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        a = self._positive(p.data["semi_major_axis"], "semi-major axis")
        m = self._positive(p.data["planet_mass"], "planet mass")
        M = self._positive(p.data["star_mass"], "star mass")
        radius = a * (m / (3 * M)) ** (1 / 3)

        answer = self._answer(
            "hill_sphere",
            "Computed approximate Hill sphere radius.",
            {"hill_radius": radius, "unit": "m"},
            0.96,
        )
        return answer, [Step("Apply r_H=a*(m/(3M))^(1/3)", str(radius))]

    def _solve_roche_limit(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        radius = self._positive(p.data["primary_radius"], "primary radius")
        rho_primary = self._positive(p.data["primary_density"], "primary density")
        rho_satellite = self._positive(p.data["satellite_density"], "satellite density")

        roche = 2.44 * radius * (rho_primary / rho_satellite) ** (1 / 3)

        answer = self._answer(
            "roche_limit",
            "Computed fluid Roche limit approximation.",
            {"roche_limit": roche, "unit": "m"},
            0.94,
        )
        return answer, [Step("Apply fluid Roche limit", str(roche))]

    def _solve_synodic_period(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        p1 = self._positive(p.data["period1"], "period1")
        p2 = self._positive(p.data["period2"], "period2")
        denominator = abs(1 / p1 - 1 / p2)

        if denominator == 0:
            raise ValueError("Synodic period is infinite for equal orbital periods.")

        synodic = 1 / denominator

        answer = self._answer(
            "synodic_period",
            "Computed synodic period between two orbital periods.",
            {"synodic_period": synodic},
            0.99,
        )
        return answer, [Step("Apply 1/S=|1/P1-1/P2|", str(synodic))]

    def _solve_orbital_resonance(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        p1 = self._positive(p.data["period1"], "period1")
        p2 = self._positive(p.data["period2"], "period2")
        ratio = p2 / p1
        simple_ratio = self._simple_ratio(p2, p1)

        answer = self._answer(
            "orbital_resonance",
            "Computed orbital period ratio and simple resonance approximation.",
            {"period_ratio": ratio, "simple_ratio": simple_ratio},
            0.95,
        )
        return answer, [Step("Compare orbital periods", f"ratio={ratio}, simple={simple_ratio}")]

    def _solve_reduced_mass(self, p: CelestialMechanicsProblem) -> tuple[CelestialMechanicsAnswer, list[Step]]:
        m1 = self._positive(p.data["m1"], "m1")
        m2 = self._positive(p.data["m2"], "m2")
        reduced = m1 * m2 / (m1 + m2)

        answer = self._answer(
            "reduced_mass",
            "Computed two-body reduced mass.",
            {"reduced_mass": reduced, "unit": "kg"},
            0.99,
        )
        return answer, [Step("Apply mu_red=m1*m2/(m1+m2)", str(reduced))]

    def _expected_value(self, p: CelestialMechanicsProblem) -> dict[str, float]:
        d = p.data

        if p.kind == "gravitational_force":
            return {"key": "force", "value": self.G * d["m1"] * d["m2"] / d["distance"]**2}

        if p.kind == "standard_gravitational_parameter":
            return {"key": "mu", "value": self.G * d["mass"]}

        if p.kind == "circular_velocity":
            return {"key": "velocity", "value": math.sqrt(d["mu"] / d["radius"]) }

        if p.kind == "escape_velocity":
            return {"key": "escape_velocity", "value": math.sqrt(2 * d["mu"] / d["radius"]) }

        if p.kind == "orbital_period":
            return {"key": "period", "value": 2 * math.pi * math.sqrt(d["semi_major_axis"]**3 / d["mu"]) }

        if p.kind == "vis_viva_velocity":
            return {"key": "velocity", "value": math.sqrt(d["mu"] * (2 / d["radius"] - 1 / d["semi_major_axis"])) }

        if p.kind == "specific_orbital_energy":
            return {"key": "specific_energy", "value": -d["mu"] / (2 * d["semi_major_axis"]) }

        if p.kind == "specific_angular_momentum":
            return {
                "key": "specific_angular_momentum",
                "value": math.sqrt(d["mu"] * d["semi_major_axis"] * (1 - d["eccentricity"] ** 2)),
            }

        if p.kind == "periapsis_apoapsis":
            return {"key": "periapsis", "value": d["semi_major_axis"] * (1 - d["eccentricity"]) }

        if p.kind == "eccentricity_from_apsides":
            return {"key": "eccentricity", "value": (d["apoapsis"] - d["periapsis"]) / (d["apoapsis"] + d["periapsis"]) }

        if p.kind == "barycenter_two_body":
            return {"key": "distance_from_m1", "value": d["separation"] * d["m2"] / (d["m1"] + d["m2"]) }

        if p.kind == "hill_sphere":
            return {
                "key": "hill_radius",
                "value": d["semi_major_axis"] * (d["planet_mass"] / (3 * d["star_mass"])) ** (1 / 3),
            }

        if p.kind == "roche_limit_fluid":
            return {
                "key": "roche_limit",
                "value": 2.44 * d["primary_radius"] * (d["primary_density"] / d["satellite_density"]) ** (1 / 3),
            }

        if p.kind == "synodic_period":
            return {"key": "synodic_period", "value": 1 / abs(1 / d["period1"] - 1 / d["period2"]) }

        if p.kind == "orbital_resonance_ratio":
            return {"key": "period_ratio", "value": d["period2"] / d["period1"] }

        if p.kind == "reduced_mass":
            return {"key": "reduced_mass", "value": d["m1"] * d["m2"] / (d["m1"] + d["m2"]) }

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CelestialMechanicsAnswer:
        return CelestialMechanicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Newtonian gravity is assumed.",
                "Two-body or simplified restricted three-body approximations are used unless stated otherwise.",
                "Inputs are SI units unless the query clearly says otherwise.",
                "Relativity, drag, non-spherical gravity, and perturbations are ignored in this baseline expert.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for perturbation theory, n-body propagation, orbital elements, or mission trajectory coupling."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CelestialMechanicsProblem:
        if isinstance(problem, CelestialMechanicsProblem):
            return problem
        return CelestialMechanicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _eccentricity(value: float) -> float:
        if value < 0 or value >= 1:
            raise ValueError("This baseline elliptical-orbit method requires 0 <= eccentricity < 1.")
        return value

    @staticmethod
    def _simple_ratio(a: float, b: float, max_denominator: int = 100) -> str:
        from fractions import Fraction

        fraction = Fraction(a / b).limit_denominator(max_denominator)
        return f"{fraction.numerator}:{fraction.denominator}"

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("two-body", "two body").replace("vis-viva", "vis viva").split())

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
            "celestial mechanics": "celestial_mechanics",
            "two body": "two_body_problem",
            "kepler laws": "kepler_laws",
            "kepler": "kepler_laws",
            "gravitational force": "newtonian_gravity",
            "vis viva": "vis_viva",
            "barycenter": "barycenter",
            "hill sphere": "hill_sphere",
            "roche limit": "roche_limit",
            "orbital resonance": "orbital_resonance",
            "synodic period": "synodic_period",
            "reduced mass": "reduced_mass",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "celestial_mechanics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
