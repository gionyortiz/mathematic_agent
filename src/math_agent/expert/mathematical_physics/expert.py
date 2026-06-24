"""Mathematical Physics Expert Module"""

import math
import re
from dataclasses import dataclass
from typing import Any

from src.math_agent.expert.base import ExpertModule, Step
from .knowledge import KNOWLEDGE, RELATED, notes_for


@dataclass(frozen=True)
class MathematicalPhysicsProblem:
    """Physics problem dataclass."""

    kind: str
    raw: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MathematicalPhysicsAnswer:
    """Physics answer dataclass."""

    topic: str
    conclusion: str
    result: dict[str, Any]


class MathematicalPhysicsExpert(ExpertModule):
    """Expert for mathematical physics problems."""

    name = "mathematical_physics"
    description = (
        "Expert for classical mechanics, thermodynamics, electromagnetism, "
        "waves, quantum mechanics, relativity, and optics."
    )

    def _build_knowledge(self) -> dict[str, str]:
        """Return knowledge base."""
        return KNOWLEDGE

    def examples(self) -> list[str]:
        """Return example queries."""
        return [
            "newtons second law with m=2, a=5",
            "kinetic energy m=4, v=3",
            "gravitational force m1=100, m2=50, r=10",
            "coulomb law q1=2e-6, q2=3e-6, r=0.5",
            "doppler effect frequency=1000, source velocity=50",
            "thermodynamics first law q=500, w=200",
            "mass energy equivalence m=1",
            "wave speed frequency=5, wavelength=2",
            "snell law n1=1, theta1=30, n2=1.5",
            "simple harmonic motion m=2, k=100",
        ]

    def can_handle(self, query: str) -> float:
        """Return confidence that this expert can handle query."""
        q = self._normalize(query)
        if "define" in q or "what is" in q or "explain" in q:
            return 0.95
        physics_terms = [
            "physics",
            "newton",
            "force",
            "energy",
            "momentum",
            "gravity",
            "electric",
            "magnetic",
            "wave",
            "thermodynamics",
            "quantum",
            "photon",
            "relativity",
            "optics",
            "snell",
            "doppler",
            "harmonic",
        ]
        if any(term in q for term in physics_terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        """Parse physics query into structured problem."""
        q = self._normalize(query)
        raw = query

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "mathematical_physics"})

        # Newton's Second Law
        if self._mentions(q, "newtons second law", "newton's second law", "f ma"):
            f = self._extract_optional_number_after(q, ("f",))
            m = self._extract_optional_number_after(q, ("m",))
            a = self._extract_optional_number_after(q, ("a",))
            return self._mk("newtons_second_law", raw, {"f": f, "m": m, "a": a})

        # Kinetic Energy
        if self._mentions(q, "kinetic energy", "ke"):
            try:
                m = self._extract_number_after(q, ("m",), None)
                v = self._extract_number_after(q, ("v",), None)
                return self._mk("kinetic_energy", raw, {"m": m, "v": v})
            except Exception:
                pass

        # Potential Energy Gravity
        if self._mentions(q, "potential energy", "gravitational potential", "pe gravity"):
            try:
                m = self._extract_number_after(q, ("m",), None)
                h = self._extract_number_after(q, ("h",), None)
                g = self._extract_number_after(q, ("g",), 9.8)
                return self._mk("potential_energy_gravity", raw, {"m": m, "h": h, "g": g})
            except Exception:
                pass

        # Work-Energy
        if self._mentions(q, "work energy", "work done"):
            try:
                f = self._extract_number_after(q, ("f",), None)
                d = self._extract_number_after(q, ("d",), None)
                theta = self._extract_number_after(q, ("theta", "angle"), 0)
                return self._mk("work_energy", raw, {"f": f, "d": d, "theta": theta})
            except Exception:
                pass

        # Power Physics
        if self._mentions(q, "power", "watt"):
            try:
                w = self._extract_number_after(q, ("w", "work"), None)
                t = self._extract_number_after(q, ("t", "time"), None)
                return self._mk("power_physics", raw, {"w": w, "t": t})
            except Exception:
                pass

        # Momentum
        if self._mentions(q, "momentum"):
            try:
                m = self._extract_number_after(q, ("m",), None)
                v = self._extract_number_after(q, ("v",), None)
                return self._mk("momentum", raw, {"m": m, "v": v})
            except Exception:
                pass

        # Gravitational Force
        if self._mentions(q, "gravitational force", "gravity force", "newtons universal"):
            try:
                m1 = self._extract_number_after(q, ("m1",), None)
                m2 = self._extract_number_after(q, ("m2",), None)
                r = self._extract_number_after(q, ("r",), None)
                return self._mk("gravitational_force", raw, {"m1": m1, "m2": m2, "r": r})
            except Exception:
                pass

        # Coulomb's Law
        if self._mentions(q, "coulomb law", "coulomb's law", "electrostatic force"):
            try:
                q1 = self._extract_number_after(q, ("q1",), None)
                q2 = self._extract_number_after(q, ("q2",), None)
                r = self._extract_number_after(q, ("r",), None)
                return self._mk("coulomb_law", raw, {"q1": q1, "q2": q2, "r": r})
            except Exception:
                pass

        # Electric Field
        if self._mentions(q, "electric field", "e field"):
            try:
                force = self._extract_number_after(q, ("f",), None)
                charge = self._extract_number_after(q, ("q", "charge"), None)
                return self._mk("electric_field", raw, {"f": force, "q": charge})
            except Exception:
                pass

        # Magnetic Force
        if self._mentions(q, "magnetic force", "lorentz force"):
            try:
                charge = self._extract_number_after(q, ("q",), None)
                v = self._extract_number_after(q, ("v",), None)
                b = self._extract_number_after(q, ("b",), None)
                theta = self._extract_number_after(q, ("theta",), 90)
                return self._mk("magnetic_force", raw, {"q": charge, "v": v, "b": b, "theta": theta})
            except Exception:
                pass

        # Wave Speed
        if self._mentions(q, "wave speed", "frequency wavelength"):
            try:
                f = self._extract_number_after(q, ("f", "frequency"), None)
                wavelength = self._extract_number_after(q, ("wavelength", "lambda"), None)
                return self._mk("wave_speed", raw, {"f": f, "wavelength": wavelength})
            except Exception:
                pass

        # Doppler Effect
        if self._mentions(q, "doppler"):
            try:
                f = self._extract_number_after(q, ("f",), None)
                v_source = self._extract_number_after(q, ("v_source",), None)
                v_observer = self._extract_number_after(q, ("v_observer",), 0)
                v_sound = self._extract_number_after(q, ("v_sound",), 343)
                return self._mk("doppler_effect", raw, {"f": f, "v_source": v_source, "v_observer": v_observer, "v_sound": v_sound})
            except Exception:
                pass

        # First Law of Thermodynamics
        if self._mentions(q, "first law", "thermodynamics", "internal energy"):
            try:
                heat = self._extract_number_after(q, ("q",), None)
                work = self._extract_number_after(q, ("w",), None)
                return self._mk("thermodynamics_first_law", raw, {"q": heat, "w": work})
            except Exception:
                pass

        # Entropy Change
        if self._mentions(q, "entropy"):
            try:
                heat = self._extract_number_after(q, ("q",), None)
                temp = self._extract_number_after(q, ("t",), None)
                return self._mk("entropy_change", raw, {"q": heat, "t": temp})
            except Exception:
                pass

        # Ideal Gas Law
        if self._mentions(q, "ideal gas law", "pv nrt"):
            p = self._extract_optional_number_after(q, ("p",))
            v = self._extract_optional_number_after(q, ("v",))
            n = self._extract_optional_number_after(q, ("n",))
            t = self._extract_optional_number_after(q, ("t",))
            return self._mk("ideal_gas_law", raw, {"p": p, "v": v, "n": n, "t": t})

        # De Broglie Wavelength
        if self._mentions(q, "de broglie", "broglie wavelength"):
            try:
                p = self._extract_number_after(q, ("p",), None)
                return self._mk("de_broglie_wavelength", raw, {"p": p})
            except Exception:
                pass

        # Photon Energy
        if self._mentions(q, "photon energy"):
            try:
                f = self._extract_number_after(q, ("f",), None)
                return self._mk("photon_energy", raw, {"f": f})
            except Exception:
                pass

        # Mass-Energy Equivalence
        if self._mentions(q, "mass energy", "e mc2", "equivalence"):
            try:
                m = self._extract_number_after(q, ("m",), None)
                return self._mk("mass_energy_equivalence", raw, {"m": m})
            except Exception:
                pass

        # Snell's Law
        if self._mentions(q, "snell law", "refraction"):
            try:
                n1 = self._extract_number_after(q, ("n1",), None)
                theta1 = self._extract_number_after(q, ("theta1",), None)
                n2 = self._extract_number_after(q, ("n2",), None)
                theta2 = self._extract_number_after(q, ("theta2",), None)
                return self._mk("snell_law", raw, {"n1": n1, "theta1": theta1, "n2": n2, "theta2": theta2})
            except Exception:
                pass

        # Simple Harmonic Motion Period
        if self._mentions(q, "simple harmonic", "shm period", "harmonic motion"):
            try:
                m = self._extract_number_after(q, ("m",), None)
                k = self._extract_number_after(q, ("k",), None)
                return self._mk("simple_harmonic_motion_period", raw, {"m": m, "k": k})
            except Exception:
                pass

        return self._mk("unknown", raw, {})

    def solve(self, problem: dict[str, Any]) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """Solve physics problem based on kind."""
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "newtons_second_law": self._solve_newtons_second_law,
            "kinetic_energy": self._solve_kinetic_energy,
            "potential_energy_gravity": self._solve_potential_energy_gravity,
            "work_energy": self._solve_work_energy,
            "power_physics": self._solve_power_physics,
            "momentum": self._solve_momentum,
            "gravitational_force": self._solve_gravitational_force,
            "coulomb_law": self._solve_coulomb_law,
            "electric_field": self._solve_electric_field,
            "magnetic_force": self._solve_magnetic_force,
            "wave_speed": self._solve_wave_speed,
            "doppler_effect": self._solve_doppler_effect,
            "thermodynamics_first_law": self._solve_thermodynamics_first_law,
            "entropy_change": self._solve_entropy_change,
            "ideal_gas_law": self._solve_ideal_gas_law,
            "de_broglie_wavelength": self._solve_de_broglie_wavelength,
            "photon_energy": self._solve_photon_energy,
            "mass_energy_equivalence": self._solve_mass_energy_equivalence,
            "snell_law": self._solve_snell_law,
            "simple_harmonic_motion_period": self._solve_simple_harmonic_motion_period,
        }
        if p.kind not in handlers:
            steps = [Step("Unrecognized problem type", f"Kind: {p.kind}")]
            ans = self._answer("unknown", "Could not classify physics problem", {"error": "Unknown problem kind"}, 0.0)
            return ans, steps
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        """Verify physics answer."""
        p = self._coerce(problem)
        if not isinstance(answer, MathematicalPhysicsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            if key not in answer.result:
                return False, 0.0
            return self._close(answer.result[key], expected["value"]), 0.95
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        """Generate explanation for physics solution."""
        p = self._coerce(problem)
        if not isinstance(answer, MathematicalPhysicsAnswer):
            return "Invalid answer format"
        notes = notes_for(f"{p.kind}_solve")
        formula = KNOWLEDGE.get(p.kind, "")
        step_text = "\n".join(f"- {s.description}: {s.expression}" if s.expression else f"- {s.description}" for s in steps)
        return f"{formula}\n\nSteps:\n{step_text}\n\nResult: {answer.conclusion}"

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        """Return relevant knowledge."""
        p = self._coerce(problem)
        domain = RELATED.get(p.kind, [])
        return [KNOWLEDGE.get(k, "") for k in domain[:3]]

    # ========== Helper Methods ==========

    def _coerce(self, problem: dict[str, Any]) -> MathematicalPhysicsProblem:
        """Coerce dict to MathematicalPhysicsProblem."""
        if isinstance(problem, MathematicalPhysicsProblem):
            return problem
        return MathematicalPhysicsProblem(
            kind=problem.get("kind", ""),
            raw=problem.get("raw", ""),
            data=problem.get("data", {}),
        )

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
        assumptions: list[str] | None = None,
        checks: list[str] | None = None,
        next_steps: list[str] | None = None,
    ) -> MathematicalPhysicsAnswer:
        """Create answer dataclass."""
        return MathematicalPhysicsAnswer(topic=topic, conclusion=conclusion, result=result)

    def _expected_value(self, p: MathematicalPhysicsProblem) -> dict[str, Any]:
        """Return expected value for verification."""
        if p.kind == "definition":
            return {"key": "topic", "value": "mathematical_physics"}
        elif p.kind == "newtons_second_law":
            m = p.data.get("m")
            a = p.data.get("a")
            if m and a:
                return {"key": "f", "value": m * a}
        elif p.kind == "kinetic_energy":
            m = p.data.get("m")
            v = p.data.get("v")
            if m and v:
                return {"key": "kinetic_energy", "value": 0.5 * m * v**2}
        elif p.kind == "potential_energy_gravity":
            m = p.data.get("m")
            h = p.data.get("h")
            g = p.data.get("g", 9.8)
            if m and h:
                return {"key": "potential_energy", "value": m * g * h}
        elif p.kind == "work_energy":
            f = p.data.get("f")
            d = p.data.get("d")
            if f and d:
                return {"key": "work", "value": f * d}
        elif p.kind == "power_physics":
            w = p.data.get("w")
            t = p.data.get("t")
            if w and t:
                return {"key": "power", "value": w / t}
        elif p.kind == "momentum":
            m = p.data.get("m")
            v = p.data.get("v")
            if m and v:
                return {"key": "momentum", "value": m * v}
        elif p.kind == "gravitational_force":
            m1 = p.data.get("m1")
            m2 = p.data.get("m2")
            r = p.data.get("r")
            if m1 and m2 and r:
                G = 6.674e-11
                return {"key": "force", "value": G * (m1 * m2) / (r**2)}
        elif p.kind == "coulomb_law":
            q1 = p.data.get("q1")
            q2 = p.data.get("q2")
            r = p.data.get("r")
            if q1 and q2 and r:
                k = 8.9875e9
                return {"key": "force", "value": k * abs(q1 * q2) / (r**2)}
        elif p.kind == "electric_field":
            f = p.data.get("f")
            q = p.data.get("q")
            if f and q:
                return {"key": "electric_field", "value": f / q}
        elif p.kind == "magnetic_force":
            q = p.data.get("q")
            v = p.data.get("v")
            b = p.data.get("b")
            if q and v and b:
                return {"key": "force", "value": q * v * b}
        elif p.kind == "wave_speed":
            f = p.data.get("f")
            wavelength = p.data.get("wavelength")
            if f and wavelength:
                return {"key": "speed", "value": f * wavelength}
        elif p.kind == "doppler_effect":
            f = p.data.get("f")
            v_source = p.data.get("v_source")
            v_sound = p.data.get("v_sound", 343)
            if f and v_source:
                return {"key": "observed_frequency", "value": f * v_source / v_sound}
        elif p.kind == "thermodynamics_first_law":
            q = p.data.get("q")
            w = p.data.get("w")
            if q is not None and w is not None:
                return {"key": "internal_energy_change", "value": q - w}
        elif p.kind == "entropy_change":
            q = p.data.get("q")
            t = p.data.get("t")
            if q and t:
                return {"key": "entropy_change", "value": q / t}
        elif p.kind == "ideal_gas_law":
            p_val = p.data.get("p")
            v_val = p.data.get("v")
            n = p.data.get("n")
            t = p.data.get("t")
            R = 8.314
            if p_val and v_val and n and (t is None):
                return {"key": "temperature", "value": (p_val * v_val) / (n * R)}
            if p_val and v_val and n and t:
                return {"key": "temperature", "value": (p_val * v_val) / (n * R)}
        elif p.kind == "de_broglie_wavelength":
            momentum = p.data.get("p")
            if momentum:
                h = 6.626e-34
                return {"key": "wavelength", "value": h / momentum}
        elif p.kind == "photon_energy":
            f = p.data.get("f")
            if f:
                h = 6.626e-34
                return {"key": "energy", "value": h * f}
        elif p.kind == "mass_energy_equivalence":
            m = p.data.get("m")
            if m:
                c = 3e8
                return {"key": "energy", "value": m * c**2}
        elif p.kind == "snell_law":
            n1 = p.data.get("n1")
            theta1 = p.data.get("theta1")
            n2 = p.data.get("n2")
            if n1 and theta1 and n2:
                theta1_rad = math.radians(theta1)
                return {"key": "theta2", "value": math.degrees(math.asin((n1 * math.sin(theta1_rad)) / n2))}
        elif p.kind == "simple_harmonic_motion_period":
            m = p.data.get("m")
            k = p.data.get("k")
            if m and k:
                return {"key": "period", "value": 2 * math.pi * math.sqrt(m / k)}
        return {"key": "result", "value": 0}

    # ========== Solver Methods ==========

    def _solve_definition(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """Definition lookup."""
        steps = [Step("Lookup physics definition", "Retrieved from knowledge base")]
        ans = self._answer("definition", "Retrieved physics definition", {"topic": "mathematical_physics"}, 0.95)
        return ans, steps

    def _solve_newtons_second_law(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """F = ma"""
        f = p.data.get("f")
        m = p.data.get("m")
        a = p.data.get("a")
        if m and a:
            f_calc = m * a
            steps = [Step("Apply F=ma", f"F = {m} × {a} = {f_calc}")]
            result = {"m": m, "a": a, "f": f_calc}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("mechanics", "Calculated force", result, 0.95)
        return ans, steps

    def _solve_kinetic_energy(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """KE = 0.5 * m * v^2"""
        m = p.data.get("m")
        v = p.data.get("v")
        if m and v:
            ke = 0.5 * m * v**2
            steps = [Step("Apply KE formula", f"KE = 0.5 × {m} × {v}² = {ke}")]
            result = {"m": m, "v": v, "kinetic_energy": ke}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("energy", "Calculated kinetic energy", result, 0.95)
        return ans, steps

    def _solve_potential_energy_gravity(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """PE = mgh"""
        m = p.data.get("m")
        h = p.data.get("h")
        g = p.data.get("g", 9.8)
        if m and h:
            pe = m * g * h
            steps = [Step("Apply PE formula", f"PE = {m} × {g} × {h} = {pe}")]
            result = {"m": m, "h": h, "g": g, "potential_energy": pe}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("energy", "Calculated potential energy", result, 0.95)
        return ans, steps

    def _solve_work_energy(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """W = F * d * cos(theta)"""
        f = p.data.get("f")
        d = p.data.get("d")
        theta = p.data.get("theta", 0)
        if f and d:
            theta_rad = math.radians(theta)
            w = f * d * math.cos(theta_rad)
            steps = [Step("Apply work formula", f"W = {f} × {d} × cos({theta}°) = {w}")]
            result = {"f": f, "d": d, "theta": theta, "work": w}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("energy", "Calculated work", result, 0.95)
        return ans, steps

    def _solve_power_physics(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """P = W / t"""
        w = p.data.get("w")
        t = p.data.get("t")
        if w and t and t != 0:
            power = w / t
            steps = [Step("Apply power formula", f"P = {w} / {t} = {power}")]
            result = {"work": w, "time": t, "power": power}
        else:
            steps = [Step("Cannot compute", "Missing or zero time")]
            result = {"error": "Insufficient data"}
        ans = self._answer("energy", "Calculated power", result, 0.95)
        return ans, steps

    def _solve_momentum(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """p = m * v"""
        m = p.data.get("m")
        v = p.data.get("v")
        if m and v:
            momentum = m * v
            steps = [Step("Apply momentum formula", f"p = {m} × {v} = {momentum}")]
            result = {"m": m, "v": v, "momentum": momentum}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("mechanics", "Calculated momentum", result, 0.95)
        return ans, steps

    def _solve_gravitational_force(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """F = G * (m1 * m2) / r^2"""
        m1 = p.data.get("m1")
        m2 = p.data.get("m2")
        r = p.data.get("r")
        G = 6.674e-11
        if m1 and m2 and r and r != 0:
            f = G * (m1 * m2) / (r**2)
            steps = [Step("Apply gravitational force", f"F = {G:.3e} × {m1} × {m2} / {r}² = {f:.3e}")]
            result = {"m1": m1, "m2": m2, "r": r, "force": f}
        else:
            steps = [Step("Cannot compute", "Missing or zero distance")]
            result = {"error": "Insufficient data"}
        ans = self._answer("gravity", "Calculated gravitational force", result, 0.95)
        return ans, steps

    def _solve_coulomb_law(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """F = k * |q1 * q2| / r^2"""
        q1 = p.data.get("q1")
        q2 = p.data.get("q2")
        r = p.data.get("r")
        k = 8.9875e9
        if q1 and q2 and r and r != 0:
            f = k * abs(q1 * q2) / (r**2)
            steps = [Step("Apply Coulomb's law", f"F = {k:.4e} × |{q1} × {q2}| / {r}² = {f:.4e}")]
            result = {"q1": q1, "q2": q2, "r": r, "force": f}
        else:
            steps = [Step("Cannot compute", "Missing or zero distance")]
            result = {"error": "Insufficient data"}
        ans = self._answer("electromagnetism", "Calculated Coulomb force", result, 0.95)
        return ans, steps

    def _solve_electric_field(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """E = F / q"""
        f = p.data.get("f")
        q = p.data.get("q")
        if f and q and q != 0:
            e = f / q
            steps = [Step("Apply electric field formula", f"E = {f} / {q} = {e}")]
            result = {"force": f, "charge": q, "electric_field": e}
        else:
            steps = [Step("Cannot compute", "Missing or zero charge")]
            result = {"error": "Insufficient data"}
        ans = self._answer("electromagnetism", "Calculated electric field", result, 0.95)
        return ans, steps

    def _solve_magnetic_force(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """F = q * v * B * sin(theta)"""
        q = p.data.get("q")
        v = p.data.get("v")
        b = p.data.get("b")
        theta = p.data.get("theta", 90)
        if q and v and b:
            theta_rad = math.radians(theta)
            f = q * v * b * math.sin(theta_rad)
            steps = [Step("Apply Lorentz force", f"F = {q} × {v} × {b} × sin({theta}°) = {f}")]
            result = {"q": q, "v": v, "b": b, "theta": theta, "force": f}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("electromagnetism", "Calculated magnetic force", result, 0.95)
        return ans, steps

    def _solve_wave_speed(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """v = f * λ"""
        f = p.data.get("f")
        wavelength = p.data.get("wavelength")
        if f and wavelength:
            v = f * wavelength
            steps = [Step("Apply wave equation", f"v = {f} × {wavelength} = {v}")]
            result = {"frequency": f, "wavelength": wavelength, "speed": v}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("waves", "Calculated wave speed", result, 0.95)
        return ans, steps

    def _solve_doppler_effect(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """f' = f * v_sound / (v_sound - v_source)"""
        f = p.data.get("f")
        v_source = p.data.get("v_source")
        v_observer = p.data.get("v_observer", 0)
        v_sound = p.data.get("v_sound", 343)
        if f and v_source:
            numerator = v_observer + v_source
            if v_sound != 0:
                f_prime = f * numerator / v_sound
                steps = [Step("Apply Doppler formula", f"f' = {f} × ({v_observer} + {v_source}) / {v_sound} = {f_prime}")]
                result = {"frequency": f, "v_source": v_source, "v_sound": v_sound, "observed_frequency": f_prime}
            else:
                steps = [Step("Cannot compute", "Zero sound velocity")]
                result = {"error": "Invalid parameters"}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("waves", "Calculated observed frequency", result, 0.95)
        return ans, steps

    def _solve_thermodynamics_first_law(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """ΔU = Q - W"""
        q = p.data.get("q")
        w = p.data.get("w")
        if q is not None and w is not None:
            delta_u = q - w
            steps = [Step("Apply first law", f"ΔU = {q} - {w} = {delta_u}")]
            result = {"heat": q, "work": w, "internal_energy_change": delta_u}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("thermodynamics", "Calculated internal energy change", result, 0.95)
        return ans, steps

    def _solve_entropy_change(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """ΔS = Q / T"""
        q = p.data.get("q")
        t = p.data.get("t")
        if q and t and t != 0:
            delta_s = q / t
            steps = [Step("Apply entropy formula", f"ΔS = {q} / {t} = {delta_s}")]
            result = {"heat": q, "temperature": t, "entropy_change": delta_s}
        else:
            steps = [Step("Cannot compute", "Missing or zero temperature")]
            result = {"error": "Insufficient data"}
        ans = self._answer("thermodynamics", "Calculated entropy change", result, 0.95)
        return ans, steps

    def _solve_ideal_gas_law(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """PV = nRT"""
        p_val = p.data.get("p")
        v_val = p.data.get("v")
        n = p.data.get("n")
        t = p.data.get("t")
        R = 8.314
        if p_val and v_val and n and (t is None):
            t = (p_val * v_val) / (n * R)
            steps = [Step("Solve ideal gas law for temperature", f"T = PV/(nR) = ({p_val} × {v_val}) / ({n} × {R}) = {t}")]
            result = {"pressure": p_val, "volume": v_val, "moles": n, "temperature": t, "R": R}
        elif p_val and v_val and n and t:
            steps = [Step("Apply ideal gas law", f"PV = nRT ({p_val} × {v_val} = {n} × {R} × {t})")]
            result = {"pressure": p_val, "volume": v_val, "moles": n, "temperature": t, "R": R}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("thermodynamics", "Verified ideal gas law", result, 0.95)
        return ans, steps

    def _solve_de_broglie_wavelength(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """λ = h / p"""
        momentum = p.data.get("p")
        h = 6.626e-34
        if momentum and momentum != 0:
            wavelength = h / momentum
            steps = [Step("Apply de Broglie relation", f"λ = {h:.3e} / {momentum} = {wavelength:.3e}")]
            result = {"momentum": momentum, "h": h, "wavelength": wavelength}
        else:
            steps = [Step("Cannot compute", "Missing or zero momentum")]
            result = {"error": "Insufficient data"}
        ans = self._answer("quantum", "Calculated de Broglie wavelength", result, 0.95)
        return ans, steps

    def _solve_photon_energy(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """E = h * f"""
        f = p.data.get("f")
        h = 6.626e-34
        if f:
            e = h * f
            steps = [Step("Apply photon energy formula", f"E = {h:.3e} × {f} = {e:.3e}")]
            result = {"frequency": f, "h": h, "energy": e}
        else:
            steps = [Step("Cannot compute", "Missing frequency")]
            result = {"error": "Insufficient data"}
        ans = self._answer("quantum", "Calculated photon energy", result, 0.95)
        return ans, steps

    def _solve_mass_energy_equivalence(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """E = m * c^2"""
        m = p.data.get("m")
        c = 3e8
        if m:
            e = m * c**2
            steps = [Step("Apply E=mc²", f"E = {m} × ({c:.0e})² = {e:.3e}")]
            result = {"mass": m, "c": c, "energy": e}
        else:
            steps = [Step("Cannot compute", "Missing mass")]
            result = {"error": "Insufficient data"}
        ans = self._answer("relativity", "Calculated mass-energy equivalence", result, 0.95)
        return ans, steps

    def _solve_snell_law(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """n1 * sin(θ1) = n2 * sin(θ2)"""
        n1 = p.data.get("n1")
        theta1 = p.data.get("theta1")
        n2 = p.data.get("n2")
        theta2 = p.data.get("theta2")
        if n1 and theta1 and n2:
            theta1_rad = math.radians(theta1)
            theta2_rad = math.asin((n1 * math.sin(theta1_rad)) / n2)
            theta2_deg = math.degrees(theta2_rad)
            steps = [Step("Apply Snell's law", f"n1×sin(θ1) = n2×sin(θ2): {n1}×sin({theta1}°) = {n2}×sin({theta2_deg:.2f}°)")]
            result = {"n1": n1, "theta1": theta1, "n2": n2, "theta2": theta2_deg}
        else:
            steps = [Step("Cannot compute", "Missing data")]
            result = {"error": "Insufficient data"}
        ans = self._answer("optics", "Calculated refraction angle", result, 0.95)
        return ans, steps

    def _solve_simple_harmonic_motion_period(self, p: MathematicalPhysicsProblem) -> tuple[MathematicalPhysicsAnswer, list[Step]]:
        """T = 2π * sqrt(m / k)"""
        m = p.data.get("m")
        k = p.data.get("k")
        if m and k and k != 0:
            period = 2 * math.pi * math.sqrt(m / k)
            steps = [Step("Apply SHM period formula", f"T = 2π√({m}/{k}) = {period}")]
            result = {"mass": m, "spring_constant": k, "period": period}
        else:
            steps = [Step("Cannot compute", "Missing or zero spring constant")]
            result = {"error": "Insufficient data"}
        ans = self._answer("oscillations", "Calculated period", result, 0.95)
        return ans, steps

    # ========== Static Helper Methods ==========

    @staticmethod
    def _normalize(query: str) -> str:
        """Normalize query by lowercasing and removing extra whitespace."""
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        """Check if any of the phrases appear in the text."""
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        """Extract a number after one of the given anchor words."""
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_optional_number_after(query: str, anchors: tuple[str, ...]) -> float | None:
        """Extract a number after anchors, returning None when absent."""
        try:
            return MathematicalPhysicsExpert._extract_number_after(query, anchors, None)
        except Exception:
            return None

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        """Check if two values are close within tolerance."""
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @staticmethod
    def _mk(kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        """Create a problem dict."""
        return {"kind": kind, "raw": raw, "data": data}
