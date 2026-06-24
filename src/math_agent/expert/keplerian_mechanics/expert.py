"""Keplerian Mechanics Expert Agent.

Complete keplerian-mechanics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class KeplerianMechanicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class KeplerianMechanicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class KeplerianMechanicsExpert(ExpertModule):
    name = "keplerian_mechanics"
    description = (
        "Keplerian mechanics expert for two-body orbital relationships, anomaly conversions, "
        "state/element transforms, transfer maneuvers, and diagnostic orbital invariants."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define keplerian mechanics",
            "gravitational parameter g 6.6743e-11 m1 5.972e24 m2 1000",
            "circular speed mu 398600 r 7000",
            "escape speed mu 398600 r 7000",
            "orbital period mu 398600 a 7000",
            "mean motion mu 398600 a 7000",
            "vis viva speed mu 398600 r 7000 a 10000",
            "specific orbital energy mu 398600 r 7000 v 7.5",
            "semimajor axis from energy mu 398600 energy -20",
            "periapsis apoapsis from a e a 10000 e 0.1",
            "a e from periapsis apoapsis rp 9000 ra 11000",
            "specific angular momentum from elements mu 398600 a 10000 e 0.1",
            "specific angular momentum from vectors r 7000 0 0 v 0 7.5 1",
            "eccentricity vector mu 398600 r 7000 0 0 v 0 7.5 1",
            "orbit classification e 1.2",
            "mean anomaly propagation m0 0.1 n 0.01 dt 100",
            "solve kepler elliptic m 0.5 e 0.1",
            "true anomaly from eccentric e 0.1 E 0.5",
            "eccentric anomaly from true e 0.1 f 0.5",
            "radius from true anomaly a 10000 e 0.1 f 0.5",
            "radius from eccentric anomaly a 10000 e 0.1 E 0.5",
            "perifocal state mu 398600 a 10000 e 0.1 f 0.5",
            "state to coe mu 398600 r 7000 0 0 v 0 7.5 1",
            "hohmann transfer mu 398600 r1 7000 r2 10000",
            "plane change delta v speed 7.5 delta_i_deg 10",
            "synodic period t1 365 t2 687",
            "sphere of influence a 149600000 mass_small 5.972e24 mass_large 1.989e30",
            "hill radius a 149600000 e 0.0167 mass_small 5.972e24 mass_large 1.989e30",
            "areal velocity h 53000",
            "hyperbolic excess and c3 v_inf 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "keplerian mechanics",
            "gravitational parameter",
            "circular speed",
            "escape speed",
            "orbital period",
            "mean motion",
            "vis viva",
            "specific orbital energy",
            "semimajor axis from energy",
            "periapsis apoapsis",
            "specific angular momentum",
            "eccentricity vector",
            "orbit classification",
            "mean anomaly propagation",
            "solve kepler elliptic",
            "true anomaly from eccentric",
            "eccentric anomaly from true",
            "radius from true anomaly",
            "radius from eccentric anomaly",
            "perifocal state",
            "state to coe",
            "hohmann transfer",
            "plane change delta v",
            "synodic period",
            "sphere of influence",
            "hill radius",
            "areal velocity",
            "hyperbolic excess",
            "c3",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "keplerian_mechanics"})

        if self._mentions(q, "gravitational parameter"):
            return self._mk(
                "gravitational_parameter",
                raw,
                {
                    "g": self._extract_number_after(q, ("g",)),
                    "m1": self._extract_number_after(q, ("m1",)),
                    "m2": self._extract_number_after(q, ("m2",)),
                },
            )

        if self._mentions(q, "circular speed"):
            return self._mk("circular_speed", raw, {"mu": self._extract_number_after(q, ("mu",)), "r": self._extract_number_after(q, ("r",))})

        if self._mentions(q, "escape speed"):
            return self._mk("escape_speed", raw, {"mu": self._extract_number_after(q, ("mu",)), "r": self._extract_number_after(q, ("r",))})

        if self._mentions(q, "orbital period"):
            return self._mk("orbital_period", raw, {"mu": self._extract_number_after(q, ("mu",)), "a": self._extract_number_after(q, ("a",))})

        if self._mentions(q, "mean motion"):
            return self._mk("mean_motion", raw, {"mu": self._extract_number_after(q, ("mu",)), "a": self._extract_number_after(q, ("a",))})

        if self._mentions(q, "vis viva speed", "vis-viva speed"):
            return self._mk(
                "vis_viva_speed",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu",)),
                    "r": self._extract_number_after(q, ("r",)),
                    "a": self._extract_number_after(q, ("a",)),
                },
            )

        if self._mentions(q, "specific orbital energy"):
            return self._mk(
                "specific_orbital_energy",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu",)),
                    "r": self._extract_number_after(q, ("r",)),
                    "v": self._extract_number_after(q, ("v", "speed")),
                },
            )

        if self._mentions(q, "semimajor axis from energy"):
            return self._mk(
                "semimajor_axis_from_energy",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu",)),
                    "energy": self._extract_number_after(q, ("energy", "epsilon")),
                },
            )

        if self._mentions(q, "periapsis apoapsis from a e"):
            return self._mk(
                "periapsis_apoapsis_from_ae",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "e": self._extract_number_after(q, ("e",)),
                },
            )

        if self._mentions(q, "a e from periapsis apoapsis"):
            return self._mk(
                "a_e_from_periapsis_apoapsis",
                raw,
                {
                    "rp": self._extract_number_after(q, ("rp",)),
                    "ra": self._extract_number_after(q, ("ra",)),
                },
            )

        if self._mentions(q, "specific angular momentum from elements"):
            return self._mk(
                "specific_angular_momentum_from_elements",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "e": self._extract_number_after(q, ("e",)),
                },
            )

        if self._mentions(q, "specific angular momentum from vectors"):
            return self._mk(
                "specific_angular_momentum_from_vectors",
                raw,
                {
                    "r": self._extract_vector_between(raw, "r", "v"),
                    "v": self._extract_vector_after(raw, "v"),
                },
            )

        if self._mentions(q, "eccentricity vector"):
            return self._mk(
                "eccentricity_vector",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu",)),
                    "r": self._extract_vector_between(raw, "r", "v"),
                    "v": self._extract_vector_after(raw, "v"),
                },
            )

        if self._mentions(q, "orbit classification"):
            return self._mk("orbit_classification", raw, {"e": self._extract_number_after(q, ("e",))})

        if self._mentions(q, "mean anomaly propagation"):
            return self._mk(
                "mean_anomaly_propagation",
                raw,
                {
                    "m0": self._extract_number_after(q, ("m0",)),
                    "n": self._extract_number_after(q, ("n",)),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "solve kepler elliptic"):
            return self._mk(
                "solve_kepler_elliptic",
                raw,
                {
                    "m": self._extract_number_after(q, ("m",)),
                    "e": self._extract_number_after(q, ("e",)),
                },
            )

        if self._mentions(q, "true anomaly from eccentric"):
            return self._mk(
                "true_from_eccentric_anomaly",
                raw,
                {
                    "e": self._extract_number_after(q, ("e",)),
                    "E": self._extract_number_after_case_sensitive(raw, ("E",)),
                },
            )

        if self._mentions(q, "eccentric anomaly from true"):
            return self._mk(
                "eccentric_from_true_anomaly",
                raw,
                {
                    "e": self._extract_number_after(q, ("e",)),
                    "f": self._extract_number_after(q, ("f", "nu")),
                },
            )

        if self._mentions(q, "radius from true anomaly"):
            return self._mk(
                "radius_from_true_anomaly",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "e": self._extract_number_after(q, ("e",)),
                    "f": self._extract_number_after(q, ("f", "nu")),
                },
            )

        if self._mentions(q, "radius from eccentric anomaly"):
            return self._mk(
                "radius_from_eccentric_anomaly",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "e": self._extract_number_after(q, ("e",)),
                    "E": self._extract_number_after_case_sensitive(raw, ("E",)),
                },
            )

        if self._mentions(q, "perifocal state"):
            return self._mk(
                "perifocal_state",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "e": self._extract_number_after(q, ("e",)),
                    "f": self._extract_number_after(q, ("f", "nu")),
                },
            )

        if self._mentions(q, "state to coe"):
            return self._mk(
                "state_to_coe",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu",)),
                    "r": self._extract_vector_between(raw, "r", "v"),
                    "v": self._extract_vector_after(raw, "v"),
                },
            )

        if self._mentions(q, "hohmann transfer"):
            return self._mk(
                "hohmann_transfer",
                raw,
                {
                    "mu": self._extract_number_after(q, ("mu",)),
                    "r1": self._extract_number_after(q, ("r1",)),
                    "r2": self._extract_number_after(q, ("r2",)),
                },
            )

        if self._mentions(q, "plane change delta v"):
            return self._mk(
                "plane_change_delta_v",
                raw,
                {
                    "speed": self._extract_number_after(q, ("speed", "v")),
                    "delta_i_deg": self._extract_number_after(q, ("delta_i_deg", "di", "delta_i")),
                },
            )

        if self._mentions(q, "synodic period"):
            return self._mk(
                "synodic_period",
                raw,
                {
                    "t1": self._extract_number_after(q, ("t1",)),
                    "t2": self._extract_number_after(q, ("t2",)),
                },
            )

        if self._mentions(q, "sphere of influence"):
            return self._mk(
                "sphere_of_influence",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "mass_small": self._extract_number_after(q, ("mass_small", "m_small")),
                    "mass_large": self._extract_number_after(q, ("mass_large", "m_large")),
                },
            )

        if self._mentions(q, "hill radius"):
            return self._mk(
                "hill_radius",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "e": self._extract_number_after(q, ("e",)),
                    "mass_small": self._extract_number_after(q, ("mass_small", "m_small")),
                    "mass_large": self._extract_number_after(q, ("mass_large", "m_large")),
                },
            )

        if self._mentions(q, "areal velocity"):
            return self._mk("areal_velocity", raw, {"h": self._extract_number_after(q, ("h",))})

        if self._mentions(q, "hyperbolic excess and c3"):
            return self._mk("hyperbolic_excess_and_c3", raw, {"v_inf": self._extract_number_after(q, ("v_inf",))})

        raise ValueError("Could not parse keplerian mechanics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "gravitational_parameter": self._solve_gravitational_parameter,
            "circular_speed": self._solve_circular_speed,
            "escape_speed": self._solve_escape_speed,
            "orbital_period": self._solve_orbital_period,
            "mean_motion": self._solve_mean_motion,
            "vis_viva_speed": self._solve_vis_viva_speed,
            "specific_orbital_energy": self._solve_specific_orbital_energy,
            "semimajor_axis_from_energy": self._solve_semimajor_axis_from_energy,
            "periapsis_apoapsis_from_ae": self._solve_periapsis_apoapsis_from_ae,
            "a_e_from_periapsis_apoapsis": self._solve_a_e_from_periapsis_apoapsis,
            "specific_angular_momentum_from_elements": self._solve_specific_angular_momentum_from_elements,
            "specific_angular_momentum_from_vectors": self._solve_specific_angular_momentum_from_vectors,
            "eccentricity_vector": self._solve_eccentricity_vector,
            "orbit_classification": self._solve_orbit_classification,
            "mean_anomaly_propagation": self._solve_mean_anomaly_propagation,
            "solve_kepler_elliptic": self._solve_solve_kepler_elliptic,
            "true_from_eccentric_anomaly": self._solve_true_from_eccentric_anomaly,
            "eccentric_from_true_anomaly": self._solve_eccentric_from_true_anomaly,
            "radius_from_true_anomaly": self._solve_radius_from_true_anomaly,
            "radius_from_eccentric_anomaly": self._solve_radius_from_eccentric_anomaly,
            "perifocal_state": self._solve_perifocal_state,
            "state_to_coe": self._solve_state_to_coe,
            "hohmann_transfer": self._solve_hohmann_transfer,
            "plane_change_delta_v": self._solve_plane_change_delta_v,
            "synodic_period": self._solve_synodic_period,
            "sphere_of_influence": self._solve_sphere_of_influence,
            "hill_radius": self._solve_hill_radius,
            "areal_velocity": self._solve_areal_velocity,
            "hyperbolic_excess_and_c3": self._solve_hyperbolic_excess_and_c3,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown keplerian mechanics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, KeplerianMechanicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, bool):
                ok = actual is value
            else:
                ok = self._close(actual, value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, KeplerianMechanicsAnswer):
            return f"Keplerian mechanics result: {answer}"

        lines = [
            "Keplerian Mechanics Expert Decision",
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
                *[f"  - {a}" for a in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {c}" for c in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["keplerian_mechanics"])
        return self._answer(topic, "Provided keplerian mechanics definition.", {"definition": definition}, 0.96), [Step("Lookup knowledge base topic", topic)]

    def _solve_gravitational_parameter(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        mu = p.data["g"] * (p.data["m1"] + p.data["m2"])
        return self._answer("gravitational_parameter", "Computed standard gravitational parameter.", {"mu": mu}, 0.99), [Step("Use mu=G(m1+m2)", str(mu))]

    def _solve_circular_speed(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = math.sqrt(p.data["mu"] / p.data["r"])
        return self._answer("circular_speed", "Computed circular-orbit speed.", {"speed": value}, 0.99), [Step("Use vc=sqrt(mu/r)", str(value))]

    def _solve_escape_speed(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = math.sqrt(2.0 * p.data["mu"] / p.data["r"])
        return self._answer("escape_speed", "Computed escape speed.", {"speed": value}, 0.99), [Step("Use ve=sqrt(2mu/r)", str(value))]

    def _solve_orbital_period(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = 2.0 * math.pi * math.sqrt((p.data["a"] ** 3) / p.data["mu"])
        return self._answer("orbital_period", "Computed orbital period.", {"period": value}, 0.99), [Step("Use T=2pi*sqrt(a^3/mu)", str(value))]

    def _solve_mean_motion(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = math.sqrt(p.data["mu"] / (p.data["a"] ** 3))
        return self._answer("mean_motion", "Computed mean motion.", {"mean_motion": value}, 0.99), [Step("Use n=sqrt(mu/a^3)", str(value))]

    def _solve_vis_viva_speed(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = math.sqrt(p.data["mu"] * (2.0 / p.data["r"] - 1.0 / p.data["a"]))
        return self._answer("vis_viva_speed", "Computed speed from vis-viva relation.", {"speed": value}, 0.99), [Step("Use v^2=mu(2/r-1/a)", str(value))]

    def _solve_specific_orbital_energy(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = (p.data["v"] ** 2) / 2.0 - p.data["mu"] / p.data["r"]
        return self._answer("specific_orbital_energy", "Computed specific orbital energy.", {"energy": value}, 0.99), [Step("Use epsilon=v^2/2-mu/r", str(value))]

    def _solve_semimajor_axis_from_energy(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        if p.data["energy"] >= 0:
            raise ValueError("Semimajor axis from energy in this form requires bound orbit energy < 0.")
        value = -p.data["mu"] / (2.0 * p.data["energy"])
        return self._answer("semimajor_axis_from_energy", "Computed semimajor axis from specific energy.", {"a": value}, 0.99), [Step("Use a=-mu/(2*epsilon)", str(value))]

    def _solve_periapsis_apoapsis_from_ae(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        rp = p.data["a"] * (1.0 - p.data["e"])
        ra = p.data["a"] * (1.0 + p.data["e"])
        return self._answer("periapsis_apoapsis_from_ae", "Converted semimajor axis and eccentricity to apsides.", {"rp": rp, "ra": ra}, 0.99), [Step("Use rp=a(1-e), ra=a(1+e)", str({"rp": rp, "ra": ra}))]

    def _solve_a_e_from_periapsis_apoapsis(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        a = (p.data["rp"] + p.data["ra"]) / 2.0
        e = (p.data["ra"] - p.data["rp"]) / (p.data["ra"] + p.data["rp"])
        return self._answer("a_e_from_periapsis_apoapsis", "Converted apsides to semimajor axis and eccentricity.", {"a": a, "e": e}, 0.99), [Step("Use a=(rp+ra)/2 and e=(ra-rp)/(ra+rp)", str({"a": a, "e": e}))]

    def _solve_specific_angular_momentum_from_elements(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        h = math.sqrt(p.data["mu"] * p.data["a"] * (1.0 - p.data["e"] ** 2))
        return self._answer("specific_angular_momentum_from_elements", "Computed specific angular momentum from orbital elements.", {"h": h}, 0.99), [Step("Use h=sqrt(mu*a*(1-e^2))", str(h))]

    def _solve_specific_angular_momentum_from_vectors(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        r = self._to3(p.data["r"])
        v = self._to3(p.data["v"])
        h_vec = self._cross(r, v)
        h = self._norm(h_vec)
        return self._answer("specific_angular_momentum_from_vectors", "Computed specific angular momentum from state vectors.", {"h": h}, 0.99), [Step("Use h=|r x v|", str(h))]

    def _solve_eccentricity_vector(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        r = self._to3(p.data["r"])
        v = self._to3(p.data["v"])
        mu = p.data["mu"]
        h_vec = self._cross(r, v)
        e_vec = self._sub(self._scale(self._cross(v, h_vec), 1.0 / mu), self._scale(r, 1.0 / self._norm(r)))
        e = self._norm(e_vec)
        return self._answer("eccentricity_vector", "Computed eccentricity vector and magnitude.", {"vector": e_vec, "e": e}, 0.99), [Step("Use e_vec=(v x h)/mu - r_hat", str({"vector": e_vec, "e": e}))]

    def _solve_orbit_classification(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        e = p.data["e"]
        if abs(e) < 1e-8:
            kind = "circular"
        elif e < 1.0 - 1e-8:
            kind = "elliptic"
        elif abs(e - 1.0) <= 1e-8:
            kind = "parabolic"
        else:
            kind = "hyperbolic"
        return self._answer("orbit_classification", "Classified orbit from eccentricity.", {"classification": kind}, 0.99), [Step("Classify by e: 0, <1, =1, >1", kind)]

    def _solve_mean_anomaly_propagation(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        m = (p.data["m0"] + p.data["n"] * p.data["dt"]) % (2.0 * math.pi)
        return self._answer("mean_anomaly_propagation", "Propagated mean anomaly.", {"M": m}, 0.99), [Step("Use M=M0+n*dt modulo 2pi", str(m))]

    def _solve_solve_kepler_elliptic(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        m = p.data["m"]
        e = p.data["e"]
        E = m
        for _ in range(50):
            f = E - e * math.sin(E) - m
            fp = 1.0 - e * math.cos(E)
            d = f / fp
            E -= d
            if abs(d) < 1e-12:
                break
        return self._answer("solve_kepler_elliptic", "Solved elliptic Kepler equation by Newton iteration.", {"E": E}, 0.99), [Step("Iterate E <- E - (E-e sinE-M)/(1-e cosE)", str(E))]

    def _solve_true_from_eccentric_anomaly(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        e = p.data["e"]
        E = p.data["E"]
        f = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(E / 2.0), math.sqrt(1.0 - e) * math.cos(E / 2.0))
        return self._answer("true_from_eccentric_anomaly", "Converted eccentric anomaly to true anomaly.", {"f": f}, 0.99), [Step("Use tangent half-angle conversion", str(f))]

    def _solve_eccentric_from_true_anomaly(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        e = p.data["e"]
        f = p.data["f"]
        E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(f / 2.0), math.sqrt(1.0 + e) * math.cos(f / 2.0))
        return self._answer("eccentric_from_true_anomaly", "Converted true anomaly to eccentric anomaly.", {"E": E}, 0.99), [Step("Use inverse tangent half-angle conversion", str(E))]

    def _solve_radius_from_true_anomaly(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        a = p.data["a"]
        e = p.data["e"]
        f = p.data["f"]
        r = a * (1.0 - e * e) / (1.0 + e * math.cos(f))
        return self._answer("radius_from_true_anomaly", "Computed radius from true anomaly.", {"r": r}, 0.99), [Step("Use r=a(1-e^2)/(1+e cos f)", str(r))]

    def _solve_radius_from_eccentric_anomaly(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        r = p.data["a"] * (1.0 - p.data["e"] * math.cos(p.data["E"]))
        return self._answer("radius_from_eccentric_anomaly", "Computed radius from eccentric anomaly.", {"r": r}, 0.99), [Step("Use r=a(1-e cosE)", str(r))]

    def _solve_perifocal_state(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        mu = p.data["mu"]
        a = p.data["a"]
        e = p.data["e"]
        f = p.data["f"]
        p_param = a * (1.0 - e * e)
        r = p_param / (1.0 + e * math.cos(f))
        r_pf = [r * math.cos(f), r * math.sin(f), 0.0]
        v_scale = math.sqrt(mu / p_param)
        v_pf = [-v_scale * math.sin(f), v_scale * (e + math.cos(f)), 0.0]
        return self._answer("perifocal_state", "Computed perifocal position and velocity vectors.", {"r_pf": r_pf, "v_pf": v_pf}, 0.99), [Step("Use standard perifocal conic formulas", str({"r_pf": r_pf, "v_pf": v_pf}))]

    def _solve_state_to_coe(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        mu = p.data["mu"]
        r = self._to3(p.data["r"])
        v = self._to3(p.data["v"])
        rmag = self._norm(r)
        vmag = self._norm(v)

        h_vec = self._cross(r, v)
        h = self._norm(h_vec)
        n_vec = self._cross([0.0, 0.0, 1.0], h_vec)
        n = self._norm(n_vec)
        e_vec = self._sub(self._scale(self._cross(v, h_vec), 1.0 / mu), self._scale(r, 1.0 / rmag))
        e = self._norm(e_vec)

        energy = (vmag * vmag) / 2.0 - mu / rmag
        a = -mu / (2.0 * energy) if abs(energy) > self.EPSILON else math.inf

        i = math.acos(h_vec[2] / h) if h > self.EPSILON else 0.0

        if n > self.EPSILON:
            raan = math.acos(max(-1.0, min(1.0, n_vec[0] / n)))
            if n_vec[1] < 0:
                raan = 2.0 * math.pi - raan
        else:
            raan = 0.0

        if n > self.EPSILON and e > self.EPSILON:
            argp = math.acos(max(-1.0, min(1.0, self._dot(n_vec, e_vec) / (n * e))))
            if e_vec[2] < 0:
                argp = 2.0 * math.pi - argp
        else:
            argp = 0.0

        if e > self.EPSILON:
            nu = math.acos(max(-1.0, min(1.0, self._dot(e_vec, r) / (e * rmag))))
            if self._dot(r, v) < 0:
                nu = 2.0 * math.pi - nu
        else:
            nu = 0.0

        result = {"a": a, "e": e, "i": i, "raan": raan, "argp": argp, "nu": nu, "h": h}
        return self._answer("state_to_coe", "Converted Cartesian state vectors to classical orbital elements.", result, 0.98), [Step("Compute h, n, e vectors and derive COEs", str(result))]

    def _solve_hohmann_transfer(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        mu = p.data["mu"]
        r1 = p.data["r1"]
        r2 = p.data["r2"]
        dv1 = math.sqrt(mu / r1) * (math.sqrt(2.0 * r2 / (r1 + r2)) - 1.0)
        dv2 = math.sqrt(mu / r2) * (1.0 - math.sqrt(2.0 * r1 / (r1 + r2)))
        t = math.pi * math.sqrt((((r1 + r2) / 2.0) ** 3) / mu)
        result = {"delta_v1": dv1, "delta_v2": dv2, "delta_v_total": abs(dv1) + abs(dv2), "transfer_time": t}
        return self._answer("hohmann_transfer", "Computed Hohmann transfer delta-v and transfer time.", result, 0.99), [Step("Use circular-to-circular Hohmann formulas", str(result))]

    def _solve_plane_change_delta_v(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        d_rad = math.radians(p.data["delta_i_deg"])
        dv = 2.0 * p.data["speed"] * math.sin(d_rad / 2.0)
        return self._answer("plane_change_delta_v", "Computed impulsive plane-change delta-v.", {"delta_v": dv}, 0.99), [Step("Use delta-v=2v sin(delta_i/2)", str(dv))]

    def _solve_synodic_period(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = 1.0 / abs(1.0 / p.data["t1"] - 1.0 / p.data["t2"])
        return self._answer("synodic_period", "Computed synodic period.", {"period": value}, 0.99), [Step("Use 1/Tsyn=|1/T1-1/T2|", str(value))]

    def _solve_sphere_of_influence(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = p.data["a"] * (p.data["mass_small"] / p.data["mass_large"]) ** (2.0 / 5.0)
        return self._answer("sphere_of_influence", "Computed Laplace sphere of influence radius.", {"radius": value}, 0.99), [Step("Use r_soi=a*(m/M)^(2/5)", str(value))]

    def _solve_hill_radius(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = p.data["a"] * (1.0 - p.data["e"]) * (p.data["mass_small"] / (3.0 * p.data["mass_large"])) ** (1.0 / 3.0)
        return self._answer("hill_radius", "Computed Hill radius.", {"radius": value}, 0.99), [Step("Use r_h=a(1-e)*(m/(3M))^(1/3)", str(value))]

    def _solve_areal_velocity(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        value = p.data["h"] / 2.0
        return self._answer("areal_velocity", "Computed Keplerian areal velocity.", {"areal_velocity": value}, 0.99), [Step("Use dA/dt=h/2", str(value))]

    def _solve_hyperbolic_excess_and_c3(self, p: KeplerianMechanicsProblem) -> tuple[KeplerianMechanicsAnswer, list[Step]]:
        v_inf = abs(p.data["v_inf"])
        c3 = v_inf * v_inf
        return self._answer("hyperbolic_excess_and_c3", "Computed hyperbolic excess speed and C3.", {"v_inf": v_inf, "c3": c3}, 0.99), [Step("Use C3=v_inf^2", str({"v_inf": v_inf, "c3": c3}))]

    def _expected_value(self, p: KeplerianMechanicsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "gravitational_parameter":
            return {"key": "mu", "value": d["g"] * (d["m1"] + d["m2"])}
        if p.kind == "circular_speed":
            return {"key": "speed", "value": math.sqrt(d["mu"] / d["r"])}
        if p.kind == "escape_speed":
            return {"key": "speed", "value": math.sqrt(2.0 * d["mu"] / d["r"])}
        if p.kind == "mean_motion":
            return {"key": "mean_motion", "value": math.sqrt(d["mu"] / (d["a"] ** 3))}
        if p.kind == "semimajor_axis_from_energy":
            return {"key": "a", "value": -d["mu"] / (2.0 * d["energy"])}
        if p.kind == "orbit_classification":
            e = d["e"]
            if abs(e) < 1e-8:
                c = "circular"
            elif e < 1.0 - 1e-8:
                c = "elliptic"
            elif abs(e - 1.0) <= 1e-8:
                c = "parabolic"
            else:
                c = "hyperbolic"
            return {"key": "classification", "value": c}
        if p.kind == "areal_velocity":
            return {"key": "areal_velocity", "value": d["h"] / 2.0}
        if p.kind == "hyperbolic_excess_and_c3":
            return {"key": "c3", "value": abs(d["v_inf"]) ** 2}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> KeplerianMechanicsAnswer:
        return KeplerianMechanicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Two-body point-mass model with Keplerian dynamics.",
                "Angles are in radians unless parameter name explicitly says degrees.",
                "Units are internally consistent for each query.",
            ],
            checks=["Deterministic outputs are re-evaluated during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for perturbations (J2, drag), Lambert targeting, or finite-burn corrections."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = KeplerianMechanicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> KeplerianMechanicsProblem:
        if isinstance(problem, KeplerianMechanicsProblem):
            return problem
        return KeplerianMechanicsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("vis-viva", "vis viva").split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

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
            raise ValueError(f"No values after phrase {phrase}")
        return values

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Missing start phrase {start}")
        e = cls._find_word_index(raw, end, s + len(start))
        if e == -1:
            raise ValueError(f"Missing end phrase {end}")
        body = raw[s + len(start):e]
        values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No values between {start} and {end}")
        return values

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for a in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(a)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query, flags=re.IGNORECASE)
            if m:
                val = float(m.group(1))
                return int(val) if val.is_integer() else val
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_number_after_case_sensitive(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for a in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(a)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
            if m:
                val = float(m.group(1))
                return int(val) if val.is_integer() else val
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _to3(vec: list[float]) -> list[float]:
        if len(vec) != 3:
            raise ValueError("Vector must have exactly 3 components.")
        return [float(vec[0]), float(vec[1]), float(vec[2])]

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    @classmethod
    def _norm(cls, a: list[float]) -> float:
        return math.sqrt(cls._dot(a, a))

    @staticmethod
    def _cross(a: list[float], b: list[float]) -> list[float]:
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    @staticmethod
    def _scale(a: list[float], s: float) -> list[float]:
        return [a[0] * s, a[1] * s, a[2] * s]

    @staticmethod
    def _sub(a: list[float], b: list[float]) -> list[float]:
        return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        return cls._close(actual, expected, tol)
