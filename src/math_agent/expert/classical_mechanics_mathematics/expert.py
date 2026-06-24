"""Classical Mechanics Mathematics Expert Agent.

Complete classical-mechanics mathematics reasoning subsystem.

Handles:
- Newton's laws
- force, mass, acceleration
- kinematics
- projectile motion
- work, power, energy
- kinetic and potential energy
- conservation of energy
- momentum and impulse
- elastic collision in 1D
- torque
- angular velocity
- angular acceleration
- rotational kinetic energy
- moment of inertia basics
- centripetal acceleration and force
- Hooke's law
- simple harmonic oscillator
- pendulum period
- universal gravitation
- Lagrangian basics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ClassicalMechanicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ClassicalMechanicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ClassicalMechanicsMathematicsExpert(ExpertModule):
    name = "classical_mechanics_mathematics"
    description = (
        "Classical mechanics mathematics expert for Newtonian motion, force, energy, "
        "momentum, impulse, collisions, torque, rotational motion, oscillations, "
        "gravity, projectile motion, and Lagrangian mechanics basics."
    )

    G = 6.67430e-11
    G0 = 9.80665

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "force mass 10 acceleration 9.8",
            "acceleration force 100 mass 20",
            "kinematic position x0 0 v0 10 acceleration 2 time 5",
            "kinematic velocity v0 10 acceleration 2 time 5",
            "projectile range velocity 50 angle 45 gravity 9.8",
            "projectile max height velocity 50 angle 45 gravity 9.8",
            "work force 100 distance 20 angle 0",
            "power work 2000 time 10",
            "kinetic energy mass 5 velocity 12",
            "potential energy mass 10 gravity 9.8 height 20",
            "momentum mass 5 velocity 12",
            "impulse force 100 time 0.5",
            "elastic collision m1 2 v1 5 m2 3 v2 -1",
            "torque force 50 lever arm 2 angle 90",
            "angular velocity angle 6.283185 time 2",
            "rotational kinetic energy inertia 10 angular velocity 5",
            "moment inertia solid disk mass 10 radius 2",
            "centripetal acceleration velocity 20 radius 50",
            "centripetal force mass 5 velocity 20 radius 50",
            "hooke force spring 100 displacement 0.2",
            "spring energy spring 100 displacement 0.2",
            "sho period mass 2 spring 50",
            "pendulum period length 2 gravity 9.8",
            "gravity force m1 5.972e24 m2 1000 distance 7000000",
            "lagrangian kinetic 100 potential 40",
            "define classical mechanics",
            "define newton laws",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "classical mechanics",
            "newton",
            "force",
            "mass",
            "acceleration",
            "kinematic",
            "projectile",
            "work",
            "power",
            "kinetic energy",
            "potential energy",
            "conservation of energy",
            "momentum",
            "impulse",
            "collision",
            "torque",
            "angular",
            "rotational",
            "moment inertia",
            "centripetal",
            "hooke",
            "spring",
            "sho",
            "harmonic oscillator",
            "pendulum",
            "gravity force",
            "lagrangian",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ClassicalMechanicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "acceleration force"):
            return ClassicalMechanicsProblem(
                kind="acceleration_from_force",
                raw_query=raw,
                data={
                    "force": self._extract_number_after(q, ("force", "f")),
                    "mass": self._extract_number_after(q, ("mass", "m")),
                },
            ).__dict__

        if self._mentions(q, "force mass", "newton force"):
            return ClassicalMechanicsProblem(
                kind="force",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "acceleration": self._extract_number_after(q, ("acceleration", "a")),
                },
            ).__dict__

        if self._mentions(q, "kinematic position"):
            return ClassicalMechanicsProblem(
                kind="kinematic_position",
                raw_query=raw,
                data={
                    "x0": self._extract_number_after(q, ("x0", "initial position"), default=0.0),
                    "v0": self._extract_number_after(q, ("v0", "initial velocity")),
                    "acceleration": self._extract_number_after(q, ("acceleration", "a")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "kinematic velocity"):
            return ClassicalMechanicsProblem(
                kind="kinematic_velocity",
                raw_query=raw,
                data={
                    "v0": self._extract_number_after(q, ("v0", "initial velocity")),
                    "acceleration": self._extract_number_after(q, ("acceleration", "a")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "projectile range"):
            return ClassicalMechanicsProblem(
                kind="projectile_range",
                raw_query=raw,
                data={
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                    "angle": self._extract_number_after(q, ("angle", "theta")),
                    "gravity": self._extract_number_after(q, ("gravity", "g"), default=self.G0),
                },
            ).__dict__

        if self._mentions(q, "projectile max height", "projectile maximum height"):
            return ClassicalMechanicsProblem(
                kind="projectile_max_height",
                raw_query=raw,
                data={
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                    "angle": self._extract_number_after(q, ("angle", "theta")),
                    "gravity": self._extract_number_after(q, ("gravity", "g"), default=self.G0),
                },
            ).__dict__

        if self._mentions(q, "power"):
            return ClassicalMechanicsProblem(
                kind="power",
                raw_query=raw,
                data={
                    "work": self._extract_number_after(q, ("work", "energy", "w")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "work"):
            return ClassicalMechanicsProblem(
                kind="work",
                raw_query=raw,
                data={
                    "force": self._extract_number_after(q, ("force", "f")),
                    "distance": self._extract_number_after(q, ("distance", "d")),
                    "angle": self._extract_number_after(q, ("angle", "theta"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "potential energy"):
            return ClassicalMechanicsProblem(
                kind="potential_energy",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "gravity": self._extract_number_after(q, ("gravity", "g"), default=self.G0),
                    "height": self._extract_number_after(q, ("height", "h")),
                },
            ).__dict__

        if self._mentions(q, "momentum"):
            return ClassicalMechanicsProblem(
                kind="momentum",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "impulse"):
            return ClassicalMechanicsProblem(
                kind="impulse",
                raw_query=raw,
                data={
                    "force": self._extract_number_after(q, ("force", "f")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "elastic collision"):
            return ClassicalMechanicsProblem(
                kind="elastic_collision_1d",
                raw_query=raw,
                data={
                    "m1": self._extract_number_after(q, ("m1",)),
                    "v1": self._extract_number_after(q, ("v1",)),
                    "m2": self._extract_number_after(q, ("m2",)),
                    "v2": self._extract_number_after(q, ("v2",)),
                },
            ).__dict__

        if self._mentions(q, "torque"):
            return ClassicalMechanicsProblem(
                kind="torque",
                raw_query=raw,
                data={
                    "force": self._extract_number_after(q, ("force", "f")),
                    "lever_arm": self._extract_number_after(q, ("lever arm", "radius", "r")),
                    "angle": self._extract_number_after(q, ("angle", "theta"), default=90.0),
                },
            ).__dict__

        if self._mentions(q, "rotational kinetic energy"):
            return ClassicalMechanicsProblem(
                kind="rotational_kinetic_energy",
                raw_query=raw,
                data={
                    "inertia": self._extract_number_after(q, ("inertia", "i")),
                    "angular_velocity": self._extract_number_after(q, ("angular velocity", "omega")),
                },
            ).__dict__

        if self._mentions(q, "angular velocity"):
            return ClassicalMechanicsProblem(
                kind="angular_velocity",
                raw_query=raw,
                data={
                    "angle": self._extract_number_after(q, ("angle", "theta")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "kinetic energy"):
            return ClassicalMechanicsProblem(
                kind="kinetic_energy",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                },
            ).__dict__

        if self._mentions(q, "moment inertia solid disk"):
            return ClassicalMechanicsProblem(
                kind="moment_inertia_solid_disk",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "radius": self._extract_number_after(q, ("radius", "r")),
                },
            ).__dict__

        if self._mentions(q, "centripetal acceleration"):
            return ClassicalMechanicsProblem(
                kind="centripetal_acceleration",
                raw_query=raw,
                data={
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                    "radius": self._extract_number_after(q, ("radius", "r")),
                },
            ).__dict__

        if self._mentions(q, "centripetal force"):
            return ClassicalMechanicsProblem(
                kind="centripetal_force",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                    "radius": self._extract_number_after(q, ("radius", "r")),
                },
            ).__dict__

        if self._mentions(q, "hooke force"):
            return ClassicalMechanicsProblem(
                kind="hooke_force",
                raw_query=raw,
                data={
                    "spring": self._extract_number_after(q, ("spring", "k")),
                    "displacement": self._extract_number_after(q, ("displacement", "x")),
                },
            ).__dict__

        if self._mentions(q, "spring energy"):
            return ClassicalMechanicsProblem(
                kind="spring_energy",
                raw_query=raw,
                data={
                    "spring": self._extract_number_after(q, ("spring", "k")),
                    "displacement": self._extract_number_after(q, ("displacement", "x")),
                },
            ).__dict__

        if self._mentions(q, "sho period", "harmonic oscillator period"):
            return ClassicalMechanicsProblem(
                kind="sho_period",
                raw_query=raw,
                data={
                    "mass": self._extract_number_after(q, ("mass", "m")),
                    "spring": self._extract_number_after(q, ("spring", "k")),
                },
            ).__dict__

        if self._mentions(q, "pendulum period"):
            return ClassicalMechanicsProblem(
                kind="pendulum_period",
                raw_query=raw,
                data={
                    "length": self._extract_number_after(q, ("length", "l")),
                    "gravity": self._extract_number_after(q, ("gravity", "g"), default=self.G0),
                },
            ).__dict__

        if self._mentions(q, "gravity force"):
            return ClassicalMechanicsProblem(
                kind="gravity_force",
                raw_query=raw,
                data={
                    "m1": self._extract_number_after(q, ("m1",)),
                    "m2": self._extract_number_after(q, ("m2",)),
                    "distance": self._extract_number_after(q, ("distance", "r")),
                },
            ).__dict__

        if self._mentions(q, "lagrangian"):
            return ClassicalMechanicsProblem(
                kind="lagrangian",
                raw_query=raw,
                data={
                    "kinetic": self._extract_number_after(q, ("kinetic", "t")),
                    "potential": self._extract_number_after(q, ("potential", "v")),
                },
            ).__dict__

        raise ValueError("Could not parse classical mechanics mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "force": self._solve_force,
            "acceleration_from_force": self._solve_acceleration,
            "kinematic_position": self._solve_kinematic_position,
            "kinematic_velocity": self._solve_kinematic_velocity,
            "projectile_range": self._solve_projectile_range,
            "projectile_max_height": self._solve_projectile_max_height,
            "work": self._solve_work,
            "power": self._solve_power,
            "kinetic_energy": self._solve_kinetic_energy,
            "potential_energy": self._solve_potential_energy,
            "momentum": self._solve_momentum,
            "impulse": self._solve_impulse,
            "elastic_collision_1d": self._solve_elastic_collision,
            "torque": self._solve_torque,
            "angular_velocity": self._solve_angular_velocity,
            "rotational_kinetic_energy": self._solve_rotational_kinetic_energy,
            "moment_inertia_solid_disk": self._solve_moment_inertia_solid_disk,
            "centripetal_acceleration": self._solve_centripetal_acceleration,
            "centripetal_force": self._solve_centripetal_force,
            "hooke_force": self._solve_hooke_force,
            "spring_energy": self._solve_spring_energy,
            "sho_period": self._solve_sho_period,
            "pendulum_period": self._solve_pendulum_period,
            "gravity_force": self._solve_gravity_force,
            "lagrangian": self._solve_lagrangian,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown classical mechanics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ClassicalMechanicsAnswer):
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
        if not isinstance(answer, ClassicalMechanicsAnswer):
            return f"Classical mechanics mathematics result: {answer}"

        lines = [
            "Classical Mechanics Mathematics Expert Decision",
            "----------------------------------------------",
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

    def _solve_definition(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("classical_mechanics_mathematics"))

        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_force(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        force = p.data["mass"] * p.data["acceleration"]
        answer = self._answer("force", "Computed force using Newton's second law.", {"force": force, "unit": "N"}, 0.99)
        return answer, [Step("Apply F=ma", str(force))]

    def _solve_acceleration(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        mass = self._positive(p.data["mass"], "mass")
        acceleration = p.data["force"] / mass
        answer = self._answer(
            "acceleration",
            "Computed acceleration from force and mass.",
            {"acceleration": acceleration, "unit": "m/s^2"},
            0.99,
        )
        return answer, [Step("Apply a=F/m", str(acceleration))]

    def _solve_kinematic_position(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        d = p.data
        position = d["x0"] + d["v0"] * d["time"] + 0.5 * d["acceleration"] * d["time"] ** 2
        answer = self._answer(
            "kinematic_position",
            "Computed constant-acceleration position.",
            {"position": position},
            0.99,
        )
        return answer, [Step("Apply x=x0+v0t+0.5at^2", str(position))]

    def _solve_kinematic_velocity(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        d = p.data
        velocity = d["v0"] + d["acceleration"] * d["time"]
        answer = self._answer(
            "kinematic_velocity",
            "Computed constant-acceleration velocity.",
            {"velocity": velocity},
            0.99,
        )
        return answer, [Step("Apply v=v0+at", str(velocity))]

    def _solve_projectile_range(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        velocity = self._nonnegative(p.data["velocity"], "velocity")
        angle = math.radians(p.data["angle"])
        gravity = self._positive(p.data["gravity"], "gravity")
        range_value = velocity**2 * math.sin(2 * angle) / gravity
        answer = self._answer("projectile_range", "Computed ideal projectile range.", {"range": range_value}, 0.97)
        return answer, [Step("Apply R=v^2 sin(2theta)/g", str(range_value))]

    def _solve_projectile_max_height(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        velocity = self._nonnegative(p.data["velocity"], "velocity")
        angle = math.radians(p.data["angle"])
        gravity = self._positive(p.data["gravity"], "gravity")
        height = (velocity * math.sin(angle)) ** 2 / (2 * gravity)
        answer = self._answer(
            "projectile_max_height",
            "Computed ideal projectile maximum height.",
            {"max_height": height},
            0.97,
        )
        return answer, [Step("Apply H=(v sin theta)^2/(2g)", str(height))]

    def _solve_work(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        angle = math.radians(p.data["angle"])
        work = p.data["force"] * p.data["distance"] * math.cos(angle)
        answer = self._answer(
            "work",
            "Computed work from force, displacement, and angle.",
            {"work": work, "unit": "J"},
            0.99,
        )
        return answer, [Step("Apply W=Fd cos(theta)", str(work))]

    def _solve_power(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        time = self._positive(p.data["time"], "time")
        power = p.data["work"] / time
        answer = self._answer("power", "Computed power as work per time.", {"power": power, "unit": "W"}, 0.99)
        return answer, [Step("Apply P=W/t", str(power))]

    def _solve_kinetic_energy(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        energy = 0.5 * p.data["mass"] * p.data["velocity"] ** 2
        answer = self._answer(
            "kinetic_energy",
            "Computed translational kinetic energy.",
            {"kinetic_energy": energy, "unit": "J"},
            0.99,
        )
        return answer, [Step("Apply KE=0.5mv^2", str(energy))]

    def _solve_potential_energy(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        energy = p.data["mass"] * p.data["gravity"] * p.data["height"]
        answer = self._answer(
            "potential_energy",
            "Computed gravitational potential energy near a surface.",
            {"potential_energy": energy, "unit": "J"},
            0.99,
        )
        return answer, [Step("Apply PE=mgh", str(energy))]

    def _solve_momentum(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        momentum = p.data["mass"] * p.data["velocity"]
        answer = self._answer("momentum", "Computed linear momentum.", {"momentum": momentum, "unit": "kg*m/s"}, 0.99)
        return answer, [Step("Apply p=mv", str(momentum))]

    def _solve_impulse(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        impulse = p.data["force"] * p.data["time"]
        answer = self._answer("impulse", "Computed impulse from force and time.", {"impulse": impulse, "unit": "N*s"}, 0.99)
        return answer, [Step("Apply J=F*delta_t", str(impulse))]

    def _solve_elastic_collision(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        m1 = self._positive(p.data["m1"], "m1")
        m2 = self._positive(p.data["m2"], "m2")
        v1 = p.data["v1"]
        v2 = p.data["v2"]

        v1_final = ((m1 - m2) / (m1 + m2)) * v1 + (2 * m2 / (m1 + m2)) * v2
        v2_final = (2 * m1 / (m1 + m2)) * v1 + ((m2 - m1) / (m1 + m2)) * v2

        answer = self._answer(
            "elastic_collision_1d",
            "Computed final velocities for a 1D elastic collision.",
            {"v1_final": v1_final, "v2_final": v2_final},
            0.98,
        )
        return answer, [Step("Apply 1D elastic collision equations", f"v1'={v1_final}, v2'={v2_final}")]

    def _solve_torque(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        torque = p.data["lever_arm"] * p.data["force"] * math.sin(math.radians(p.data["angle"]))
        answer = self._answer("torque", "Computed torque magnitude.", {"torque": torque, "unit": "N*m"}, 0.99)
        return answer, [Step("Apply tau=rFsin(theta)", str(torque))]

    def _solve_angular_velocity(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        time = self._positive(p.data["time"], "time")
        omega = p.data["angle"] / time
        answer = self._answer(
            "angular_velocity",
            "Computed angular velocity.",
            {"angular_velocity": omega, "unit": "rad/s"},
            0.99,
        )
        return answer, [Step("Apply omega=theta/t", str(omega))]

    def _solve_rotational_kinetic_energy(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        energy = 0.5 * p.data["inertia"] * p.data["angular_velocity"] ** 2
        answer = self._answer(
            "rotational_kinetic_energy",
            "Computed rotational kinetic energy.",
            {"rotational_kinetic_energy": energy, "unit": "J"},
            0.99,
        )
        return answer, [Step("Apply KE_rot=0.5Iomega^2", str(energy))]

    def _solve_moment_inertia_solid_disk(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        inertia = 0.5 * p.data["mass"] * p.data["radius"] ** 2
        answer = self._answer(
            "moment_of_inertia",
            "Computed solid disk moment of inertia about central axis.",
            {"moment_of_inertia": inertia, "unit": "kg*m^2"},
            0.99,
        )
        return answer, [Step("Apply I=0.5MR^2", str(inertia))]

    def _solve_centripetal_acceleration(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        radius = self._positive(p.data["radius"], "radius")
        acceleration = p.data["velocity"] ** 2 / radius
        answer = self._answer(
            "centripetal_acceleration",
            "Computed centripetal acceleration.",
            {"centripetal_acceleration": acceleration, "unit": "m/s^2"},
            0.99,
        )
        return answer, [Step("Apply a_c=v^2/r", str(acceleration))]

    def _solve_centripetal_force(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        radius = self._positive(p.data["radius"], "radius")
        force = p.data["mass"] * p.data["velocity"] ** 2 / radius
        answer = self._answer(
            "centripetal_force",
            "Computed centripetal force.",
            {"centripetal_force": force, "unit": "N"},
            0.99,
        )
        return answer, [Step("Apply F_c=mv^2/r", str(force))]

    def _solve_hooke_force(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        force = -p.data["spring"] * p.data["displacement"]
        answer = self._answer("hooke_force", "Computed Hooke's law restoring force.", {"force": force, "unit": "N"}, 0.99)
        return answer, [Step("Apply F=-kx", str(force))]

    def _solve_spring_energy(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        energy = 0.5 * p.data["spring"] * p.data["displacement"] ** 2
        answer = self._answer(
            "spring_energy",
            "Computed elastic spring potential energy.",
            {"spring_energy": energy, "unit": "J"},
            0.99,
        )
        return answer, [Step("Apply U=0.5kx^2", str(energy))]

    def _solve_sho_period(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        mass = self._positive(p.data["mass"], "mass")
        spring = self._positive(p.data["spring"], "spring")
        period = 2 * math.pi * math.sqrt(mass / spring)
        answer = self._answer(
            "sho_period",
            "Computed mass-spring simple harmonic oscillator period.",
            {"period": period, "unit": "s"},
            0.99,
        )
        return answer, [Step("Apply T=2*pi*sqrt(m/k)", str(period))]

    def _solve_pendulum_period(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        length = self._positive(p.data["length"], "length")
        gravity = self._positive(p.data["gravity"], "gravity")
        period = 2 * math.pi * math.sqrt(length / gravity)
        answer = self._answer("pendulum_period", "Computed small-angle pendulum period.", {"period": period, "unit": "s"}, 0.98)
        return answer, [Step("Apply T=2*pi*sqrt(L/g)", str(period))]

    def _solve_gravity_force(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        distance = self._positive(p.data["distance"], "distance")
        force = self.G * p.data["m1"] * p.data["m2"] / distance**2
        answer = self._answer(
            "universal_gravitation",
            "Computed Newtonian gravitational force.",
            {"gravity_force": force, "unit": "N"},
            0.99,
        )
        return answer, [Step("Apply F=Gm1m2/r^2", str(force))]

    def _solve_lagrangian(self, p: ClassicalMechanicsProblem) -> tuple[ClassicalMechanicsAnswer, list[Step]]:
        lagrangian = p.data["kinetic"] - p.data["potential"]
        answer = self._answer("lagrangian", "Computed Lagrangian L=T-V.", {"lagrangian": lagrangian}, 0.99)
        return answer, [Step("Apply L=T-V", str(lagrangian))]

    def _expected_value(self, p: ClassicalMechanicsProblem) -> dict[str, float]:
        d = p.data

        formulas = {
            "force": ("force", d.get("mass", 0) * d.get("acceleration", 0)),
            "acceleration_from_force": ("acceleration", d.get("force", 0) / d.get("mass", 1)),
            "kinematic_position": (
                "position",
                d.get("x0", 0) + d.get("v0", 0) * d.get("time", 0) + 0.5 * d.get("acceleration", 0) * d.get("time", 0) ** 2,
            ),
            "kinematic_velocity": ("velocity", d.get("v0", 0) + d.get("acceleration", 0) * d.get("time", 0)),
            "work": ("work", d.get("force", 0) * d.get("distance", 0) * math.cos(math.radians(d.get("angle", 0)))),
            "power": ("power", d.get("work", 0) / d.get("time", 1)),
            "kinetic_energy": ("kinetic_energy", 0.5 * d.get("mass", 0) * d.get("velocity", 0) ** 2),
            "potential_energy": ("potential_energy", d.get("mass", 0) * d.get("gravity", self.G0) * d.get("height", 0)),
            "momentum": ("momentum", d.get("mass", 0) * d.get("velocity", 0)),
            "impulse": ("impulse", d.get("force", 0) * d.get("time", 0)),
            "torque": (
                "torque",
                d.get("lever_arm", 0) * d.get("force", 0) * math.sin(math.radians(d.get("angle", 90))),
            ),
            "angular_velocity": ("angular_velocity", d.get("angle", 0) / d.get("time", 1)),
            "rotational_kinetic_energy": (
                "rotational_kinetic_energy",
                0.5 * d.get("inertia", 0) * d.get("angular_velocity", 0) ** 2,
            ),
            "moment_inertia_solid_disk": ("moment_of_inertia", 0.5 * d.get("mass", 0) * d.get("radius", 0) ** 2),
            "centripetal_acceleration": ("centripetal_acceleration", d.get("velocity", 0) ** 2 / d.get("radius", 1)),
            "centripetal_force": ("centripetal_force", d.get("mass", 0) * d.get("velocity", 0) ** 2 / d.get("radius", 1)),
            "hooke_force": ("force", -d.get("spring", 0) * d.get("displacement", 0)),
            "spring_energy": ("spring_energy", 0.5 * d.get("spring", 0) * d.get("displacement", 0) ** 2),
            "sho_period": ("period", 2 * math.pi * math.sqrt(d.get("mass", 1) / d.get("spring", 1))),
            "pendulum_period": ("period", 2 * math.pi * math.sqrt(d.get("length", 1) / d.get("gravity", self.G0))),
            "gravity_force": ("gravity_force", self.G * d.get("m1", 0) * d.get("m2", 0) / d.get("distance", 1) ** 2),
            "lagrangian": ("lagrangian", d.get("kinetic", 0) - d.get("potential", 0)),
        }

        if p.kind == "projectile_range":
            value = d["velocity"] ** 2 * math.sin(2 * math.radians(d["angle"])) / d["gravity"]
            return {"key": "range", "value": value}

        if p.kind == "projectile_max_height":
            value = (d["velocity"] * math.sin(math.radians(d["angle"]))) ** 2 / (2 * d["gravity"])
            return {"key": "max_height", "value": value}

        if p.kind == "elastic_collision_1d":
            m1, m2, v1, v2 = d["m1"], d["m2"], d["v1"], d["v2"]
            value = ((m1 - m2) / (m1 + m2)) * v1 + (2 * m2 / (m1 + m2)) * v2
            return {"key": "v1_final", "value": value}

        if p.kind in formulas:
            key, value = formulas[p.kind]
            return {"key": key, "value": value}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ClassicalMechanicsAnswer:
        return ClassicalMechanicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Classical Newtonian mechanics is assumed.",
                "Relativistic and quantum effects are ignored.",
                "SI units are assumed unless the query states otherwise.",
                "Idealized conditions are used unless drag, friction, or losses are explicitly supplied.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for free-body diagrams, energy conservation, rotational dynamics, or Lagrangian equations."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ClassicalMechanicsProblem:
        if isinstance(problem, ClassicalMechanicsProblem):
            return problem
        return ClassicalMechanicsProblem(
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
    def _nonnegative(value: float, name: str) -> float:
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("hooke's", "hooke")
            .replace("newton's", "newton")
            .replace("simple harmonic oscillator", "sho")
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

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "classical mechanics": "classical_mechanics_mathematics",
            "newton laws": "newtons_laws",
            "newton": "newtons_laws",
            "force": "force",
            "kinematic": "kinematics",
            "projectile": "projectile_motion",
            "work": "work",
            "power": "power",
            "kinetic energy": "kinetic_energy",
            "potential energy": "potential_energy",
            "momentum": "momentum",
            "impulse": "impulse",
            "collision": "collision",
            "torque": "torque",
            "rotational": "rotational_dynamics",
            "hooke": "hookes_law",
            "pendulum": "pendulum",
            "lagrangian": "lagrangian_mechanics",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "classical_mechanics_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
