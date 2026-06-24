"""Docking Mathematics Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DockingMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DockingMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DockingMathematicsExpert(ExpertModule):
    name = "docking_mathematics"
    description = (
        "Docking mathematics expert for spacecraft rendezvous final approach, relative "
        "position/velocity, range, range rate, closing speed, approach cone checks, "
        "alignment error, quaternion attitude error, capture envelopes, contact impulse, "
        "docking kinetic energy, keep-out zones, and capture corridor validation."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define docking mathematics",
            "relative position target 0 0 0 chaser 10 0 0",
            "range vector 10 0 0",
            "closing speed position 10 0 0 velocity -0.1 0 0",
            "time to contact range 10 closing_speed 0.1",
            "approach cone position 10 1 0 axis 1 0 0 angle 10",
            "soft capture check range 0.15 lateral 0.02 angle 2 speed 0.03 "
            "max_range 0.2 max_lateral 0.05 max_angle 5 max_speed 0.05",
            "keepout sphere range 30 radius 25",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "docking mathematics", "relative position", "relative velocity",
            "range rate", "closing speed", "time to contact", "line of sight",
            "lateral offset", "axial distance", "approach cone", "alignment angle",
            "quaternion error", "soft capture", "hard capture", "contact impulse",
            "docking kinetic energy", "safe approach speed", "keepout sphere",
            "capture corridor", "range vector",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Most-specific phrases first.
        if "relative position" in q:
            return self._mk("relative_position", raw, {
                "target": self._vec(q, "target", 3),
                "chaser": self._vec(q, "chaser", 3),
            })
        if "relative velocity" in q:
            return self._mk("relative_velocity", raw, {
                "target": self._vec(q, "target", 3),
                "chaser": self._vec(q, "chaser", 3),
            })
        if "range vector" in q:
            return self._mk("range_from_vector", raw, {"vector": self._vec(q, "vector", 3)})
        if "range rate" in q:
            return self._mk("range_rate", raw, {
                "position": self._vec(q, "position", 3),
                "velocity": self._vec(q, "velocity", 3),
            })
        if "closing speed" in q and "position" in q:
            return self._mk("closing_speed", raw, {
                "position": self._vec(q, "position", 3),
                "velocity": self._vec(q, "velocity", 3),
            })
        if "time to contact" in q:
            return self._mk("time_to_contact", raw, {
                "range": self._pos(q, ("range",)),
                "closing_speed": self._pos(q, ("closing_speed", "closing speed", "speed")),
            })
        if "line of sight" in q:
            return self._mk("line_of_sight", raw, {"vector": self._vec(q, "vector", 3)})
        if "lateral offset" in q:
            return self._mk("lateral_offset", raw, {
                "position": self._vec(q, "position", 3),
                "axis": self._vec(q, "axis", 3),
            })
        if "axial distance" in q:
            return self._mk("axial_distance", raw, {
                "position": self._vec(q, "position", 3),
                "axis": self._vec(q, "axis", 3),
            })
        if "approach cone" in q:
            return self._mk("approach_cone_check", raw, {
                "position": self._vec(q, "position", 3),
                "axis": self._vec(q, "axis", 3),
                "angle": self._pos(q, ("angle", "max_angle")),
            })
        if "alignment angle" in q:
            return self._mk("alignment_angle", raw, {
                "axis1": self._vec(q, "axis1", 3),
                "axis2": self._vec(q, "axis2", 3),
            })
        if "quaternion error" in q:
            return self._mk("quaternion_error_angle", raw, {
                "q1": self._vec(q, "q1", 4),
                "q2": self._vec(q, "q2", 4),
            })
        if "soft capture check" in q:
            return self._mk("soft_capture_check", raw, self._capture_data(q))
        if "hard capture check" in q:
            return self._mk("hard_capture_check", raw, self._capture_data(q))
        if "contact impulse" in q:
            return self._mk("contact_impulse", raw, {
                "mass": self._pos(q, ("mass",)),
                "velocity": self._num(q, ("velocity", "speed")),
                "restitution": self._nonneg(q, ("restitution", "e"), default=0.0),
            })
        if "docking kinetic energy" in q:
            return self._mk("docking_kinetic_energy", raw, {
                "mass": self._pos(q, ("mass",)),
                "speed": self._nonneg(q, ("speed", "velocity")),
            })
        if "safe approach speed" in q:
            return self._mk("safe_approach_speed", raw, {
                "speed": self._nonneg(q, ("speed",)),
                "max_speed": self._pos(q, ("max_speed",)),
            })
        if "keepout sphere" in q:
            return self._mk("keepout_sphere_check", raw, {
                "range": self._nonneg(q, ("range",)),
                "radius": self._pos(q, ("radius",)),
            })
        if "capture corridor" in q:
            return self._mk("capture_corridor_check", raw, {
                "position": self._vec(q, "position", 3),
                "axis": self._vec(q, "axis", 3),
                "max_lateral": self._pos(q, ("max_lateral",)),
                "min_axial": self._num(q, ("min_axial",)),
                "max_axial": self._num(q, ("max_axial",)),
            })
        if any(t in q for t in ("define", "what is", "explain")) or "docking mathematics" in q:
            return self._mk("definition", raw, {"topic": self._topic(q)})

        raise ValueError("Could not parse docking mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "relative_position": self._solve_relative_position,
            "relative_velocity": self._solve_relative_velocity,
            "range_from_vector": self._solve_range_from_vector,
            "range_rate": self._solve_range_rate,
            "closing_speed": self._solve_closing_speed,
            "time_to_contact": self._solve_time_to_contact,
            "line_of_sight": self._solve_line_of_sight,
            "lateral_offset": self._solve_lateral_offset,
            "axial_distance": self._solve_axial_distance,
            "approach_cone_check": self._solve_approach_cone_check,
            "alignment_angle": self._solve_alignment_angle,
            "quaternion_error_angle": self._solve_quaternion_error_angle,
            "soft_capture_check": self._solve_soft_capture_check,
            "hard_capture_check": self._solve_hard_capture_check,
            "contact_impulse": self._solve_contact_impulse,
            "docking_kinetic_energy": self._solve_docking_kinetic_energy,
            "safe_approach_speed": self._solve_safe_approach_speed,
            "keepout_sphere_check": self._solve_keepout_sphere_check,
            "capture_corridor_check": self._solve_capture_corridor_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown docking mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DockingMathematicsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            actual = answer.result[expected["key"]]
            value = expected["value"]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DockingMathematicsAnswer):
            return f"Docking mathematics result: {answer}"
        lines = [
            "Docking Mathematics Expert Decision",
            "-----------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")
        lines.extend([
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
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    # ----- solvers ----------------------------------------------------

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("docking_mathematics"))
        return self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96), [Step("Retrieve definition", topic)]

    def _solve_relative_position(self, p):
        rel = self._sub(p.data["chaser"], p.data["target"])
        return self._answer("relative_position", "Computed chaser position relative to target.", {"relative_position": rel}, 0.99), [Step("r_rel = r_chaser - r_target", str(rel))]

    def _solve_relative_velocity(self, p):
        rel = self._sub(p.data["chaser"], p.data["target"])
        return self._answer("relative_velocity", "Computed chaser velocity relative to target.", {"relative_velocity": rel}, 0.99), [Step("v_rel = v_chaser - v_target", str(rel))]

    def _solve_range_from_vector(self, p):
        value = self._norm(p.data["vector"])
        return self._answer("range", "Computed range magnitude.", {"range": value}, 0.99), [Step("|r_rel|", str(value))]

    def _solve_range_rate(self, p):
        los = self._unit(p.data["position"])
        rate = self._dot(p.data["velocity"], los)
        return self._answer("range_rate", "Computed signed range rate along line of sight.", {"range_rate": rate}, 0.99), [Step("v · r̂", str(rate))]

    def _solve_closing_speed(self, p):
        los = self._unit(p.data["position"])
        rate = self._dot(p.data["velocity"], los)
        closing = max(0.0, -rate)
        return self._answer("closing_speed", "Computed positive closing speed toward target.", {"closing_speed": closing, "range_rate": rate}, 0.99), [Step("max(0, -range_rate)", str(closing))]

    def _solve_time_to_contact(self, p):
        time = p.data["range"] / p.data["closing_speed"]
        return self._answer("time_to_contact", "Computed ideal time to contact.", {"time": time}, 0.99), [Step("range / closing_speed", str(time))]

    def _solve_line_of_sight(self, p):
        los = self._unit(p.data["vector"])
        return self._answer("line_of_sight", "Computed line-of-sight unit vector.", {"unit_vector": los}, 0.99), [Step("normalize(r_rel)", str(los))]

    def _solve_lateral_offset(self, p):
        axis = self._unit(p.data["axis"])
        axial = self._dot(p.data["position"], axis)
        lateral_vec = self._sub(p.data["position"], self._scale(axis, axial))
        lateral = self._norm(lateral_vec)
        return self._answer("lateral_offset", "Computed lateral offset.", {"lateral_offset": lateral, "lateral_vector": lateral_vec}, 0.99), [Step("|r - (r·â)â|", str(lateral))]

    def _solve_axial_distance(self, p):
        axis = self._unit(p.data["axis"])
        axial = self._dot(p.data["position"], axis)
        return self._answer("axial_distance", "Computed signed axial distance.", {"axial_distance": axial}, 0.99), [Step("r · â", str(axial))]

    def _solve_approach_cone_check(self, p):
        angle = self._angle_between(p.data["position"], p.data["axis"])
        inside = angle <= p.data["angle"]
        return self._answer("approach_cone_check", "Checked approach cone.", {"inside_cone": inside, "angle": angle, "limit": p.data["angle"]}, 0.99), [Step("angle <= limit", str(inside))]

    def _solve_alignment_angle(self, p):
        angle = self._angle_between(p.data["axis1"], p.data["axis2"])
        return self._answer("alignment_angle", "Computed angular alignment error.", {"angle": angle}, 0.99), [Step("acos(â1 · â2)", str(angle))]

    def _solve_quaternion_error_angle(self, p):
        q1 = self._unit(p.data["q1"])
        q2 = self._unit(p.data["q2"])
        dot = abs(self._dot(q1, q2))
        dot = min(max(dot, -1.0), 1.0)
        angle = math.degrees(2 * math.acos(dot))
        return self._answer("quaternion_error_angle", "Computed quaternion attitude error.", {"angle": angle}, 0.98), [Step("2 acos(|q1·q2|)", str(angle))]

    def _solve_soft_capture_check(self, p):
        return self._capture_check(p, "soft_capture_check")

    def _solve_hard_capture_check(self, p):
        return self._capture_check(p, "hard_capture_check")

    def _capture_check(self, p, topic):
        d = p.data
        checks = {
            "range_ok": d["range"] <= d["max_range"],
            "lateral_ok": d["lateral"] <= d["max_lateral"],
            "angle_ok": d["angle"] <= d["max_angle"],
            "speed_ok": d["speed"] <= d["max_speed"],
        }
        captured = all(checks.values())
        return self._answer(topic, "Validated capture envelope.", {"captured": captured, **checks}, 0.98), [Step("All limits satisfied", str(captured))]

    def _solve_contact_impulse(self, p):
        impulse = p.data["mass"] * abs(p.data["velocity"]) * (1 + p.data["restitution"])
        return self._answer("contact_impulse", "Estimated contact impulse.", {"impulse": impulse}, 0.95), [Step("J ≈ m|v|(1+e)", str(impulse))]

    def _solve_docking_kinetic_energy(self, p):
        energy = 0.5 * p.data["mass"] * p.data["speed"] ** 2
        return self._answer("docking_kinetic_energy", "Computed docking kinetic energy.", {"energy": energy}, 0.99), [Step("KE = 0.5 m v²", str(energy))]

    def _solve_safe_approach_speed(self, p):
        safe = p.data["speed"] <= p.data["max_speed"]
        margin = p.data["max_speed"] - p.data["speed"]
        return self._answer("safe_approach_speed", "Checked safe approach speed.", {"safe": safe, "margin": margin}, 0.99), [Step("speed <= max_speed", str(safe))]

    def _solve_keepout_sphere_check(self, p):
        outside = p.data["range"] >= p.data["radius"]
        margin = p.data["range"] - p.data["radius"]
        return self._answer("keepout_sphere_check", "Checked keep-out sphere.", {"outside": outside, "margin": margin}, 0.99), [Step("range >= radius", str(outside))]

    def _solve_capture_corridor_check(self, p):
        axis = self._unit(p.data["axis"])
        axial = self._dot(p.data["position"], axis)
        lateral_vec = self._sub(p.data["position"], self._scale(axis, axial))
        lateral = self._norm(lateral_vec)
        in_corridor = (
            lateral <= p.data["max_lateral"]
            and p.data["min_axial"] <= axial <= p.data["max_axial"]
        )
        return self._answer(
            "capture_corridor_check",
            "Checked capture corridor.",
            {"in_corridor": in_corridor, "lateral": lateral, "axial": axial},
            0.98,
        ), [Step("lateral and axial within limits", str(in_corridor))]

    # ----- verification ----------------------------------------------

    def _expected_value(self, p):
        d = p.data
        if p.kind == "relative_position":
            return {"key": "relative_position", "value": self._sub(d["chaser"], d["target"])}
        if p.kind == "relative_velocity":
            return {"key": "relative_velocity", "value": self._sub(d["chaser"], d["target"])}
        if p.kind == "range_from_vector":
            return {"key": "range", "value": float(self._norm(d["vector"]))}
        if p.kind == "time_to_contact":
            return {"key": "time", "value": float(d["range"] / d["closing_speed"])}
        if p.kind == "docking_kinetic_energy":
            return {"key": "energy", "value": float(0.5 * d["mass"] * d["speed"] ** 2)}
        if p.kind == "safe_approach_speed":
            return {"key": "safe", "value": d["speed"] <= d["max_speed"]}
        if p.kind == "keepout_sphere_check":
            return {"key": "outside", "value": d["range"] >= d["radius"]}
        return None

    # ----- helpers ---------------------------------------------------

    def _answer(self, topic, conclusion, result, confidence):
        return DockingMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Vectors are interpreted in a common target-relative docking frame.",
                "Positions in meters, velocities in m/s, angles in degrees.",
                "Docking axis points along the desired approach direction.",
                "Capture envelope checks are mathematical, not full flight certification.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Clohessy-Wiltshire rendezvous equations, 6-DOF docking simulation, "
                "Kalman-filter relative navigation, capture-ring contact dynamics, or control-loop integration."
            ],
        )

    def _coerce(self, problem):
        if isinstance(problem, DockingMathematicsProblem):
            return problem
        return DockingMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind, raw, data):
        return DockingMathematicsProblem(kind=kind, raw_query=raw, data=data).__dict__

    @staticmethod
    def _dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _sub(a, b):
        return [x - y for x, y in zip(a, b)]

    @staticmethod
    def _scale(a, scalar):
        return [scalar * x for x in a]

    @classmethod
    def _norm(cls, a):
        return math.sqrt(cls._dot(a, a))

    @classmethod
    def _unit(cls, a):
        norm = cls._norm(a)
        if norm < cls.EPSILON:
            raise ValueError("Cannot normalize a near-zero vector.")
        return [x / norm for x in a]

    @classmethod
    def _angle_between(cls, a, b):
        ua = cls._unit(a)
        ub = cls._unit(b)
        value = min(max(cls._dot(ua, ub), -1.0), 1.0)
        return math.degrees(math.acos(value))

    @staticmethod
    def _normalize(query):
        return " ".join(
            query.lower()
            .strip()
            .replace("docking-mathematics", "docking mathematics")
            .replace("line-of-sight", "line of sight")
            .replace("keep-out", "keepout")
            .replace("soft-capture", "soft capture")
            .replace("hard-capture", "hard capture")
            .split()
        )

    @staticmethod
    def _num(query, anchors, default=None):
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
    def _pos(cls, query, anchors, default=None):
        value = cls._num(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Value after {anchors} must be positive.")
        return value

    @classmethod
    def _nonneg(cls, query, anchors, default=None):
        value = cls._num(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Value after {anchors} must be non-negative.")
        return value

    @staticmethod
    def _vec(query, phrase, count):
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = query[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if len(values) < count:
            raise ValueError(f"Expected at least {count} numbers after {phrase}.")
        return values[:count]

    @classmethod
    def _capture_data(cls, query):
        return {
            "range": cls._nonneg(query, ("range",)),
            "lateral": cls._nonneg(query, ("lateral",)),
            "angle": cls._nonneg(query, ("angle",)),
            "speed": cls._nonneg(query, ("speed",)),
            "max_range": cls._pos(query, ("max_range",)),
            "max_lateral": cls._pos(query, ("max_lateral",)),
            "max_angle": cls._pos(query, ("max_angle",)),
            "max_speed": cls._pos(query, ("max_speed",)),
        }

    @staticmethod
    def _topic(query):
        mapping = {
            "docking mathematics": "docking_mathematics",
            "relative position": "relative_position",
            "relative velocity": "relative_velocity",
            "range rate": "range_rate",
            "closing speed": "closing_speed",
            "line of sight": "line_of_sight",
            "approach cone": "approach_cone",
            "alignment": "alignment_error",
            "quaternion": "quaternion_attitude_error",
            "soft capture": "soft_capture",
            "hard capture": "hard_capture",
            "contact impulse": "contact_impulse",
            "kinetic energy": "docking_kinetic_energy",
            "keepout": "keepout_zone",
            "capture corridor": "capture_corridor",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "docking_mathematics"

    @staticmethod
    def _close(actual, expected, tol=1e-8):
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual, expected, tol=1e-8):
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
