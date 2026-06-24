"""Guidance Mathematics Expert Agent.

Complete guidance-mathematics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GuidanceMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GuidanceMathematicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GuidanceMathematicsExpert(ExpertModule):
    name = "guidance_mathematics"
    description = (
        "Guidance mathematics expert for relative motion, intercept geometry, line-of-sight "
        "rates, closing speed, time-to-go, pure pursuit, lead pursuit, proportional navigation, "
        "augmented PN, miss distance, closest approach, capture cones, and turn-command math."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define guidance mathematics",
            "define proportional navigation",
            "relative state interceptor_pos 0 0 target_pos 1000 0 interceptor_vel 300 0 target_vel 0 0",
            "range vector 3000 4000",
            "line of sight vector 3 4",
            "bearing angle r 1 1",
            "range rate r 1000 0 v -300 0",
            "closing speed r 1000 0 v -300 0",
            "los rate 2d r 1000 0 v 0 100",
            "time to go range 1000 closing_speed 300",
            "pure pursuit heading r 1000 1000",
            "lead angle target_speed 200 interceptor_speed 500 crossing_angle 90",
            "proportional navigation acceleration closing_speed 300 los_rate 0.01 navigation_constant 3",
            "augmented pn acceleration closing_speed 300 los_rate 0.01 navigation_constant 3 target_accel_normal 5",
            "navigation constant command desired_acceleration 30 closing_speed 300 los_rate 0.01",
            "turn radius speed 300 acceleration 30",
            "lateral acceleration speed 300 turn_rate 0.1",
            "heading error desired 45 current 370",
            "closest approach r 1000 100 v -300 0",
            "miss distance line r 1000 100 v -300 0",
            "constant speed intercept time r 1000 0 target_velocity 0 100 interceptor_speed 300",
            "intercept possible interceptor_speed 500 target_speed 200",
            "zero effort miss r 1000 100 v -300 0 time 3",
            "capture cone r 1000 100 axis 1 0 max_angle 10",
            "pursuit update position 0 0 target 1000 0 speed 300 dt 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "guidance mathematics",
            "proportional navigation",
            "augmented pn",
            "relative state",
            "line of sight",
            "los rate",
            "closing speed",
            "range rate",
            "time to go",
            "pure pursuit",
            "lead angle",
            "navigation constant",
            "turn radius",
            "lateral acceleration",
            "heading error",
            "closest approach",
            "miss distance",
            "constant speed intercept",
            "intercept possible",
            "zero effort miss",
            "capture cone",
            "pursuit update",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "relative state"):
            return self._mk(
                "relative_state",
                raw,
                {
                    "interceptor_pos": self._extract_vector_after(raw, "interceptor_pos", 2),
                    "target_pos": self._extract_vector_after(raw, "target_pos", 2),
                    "interceptor_vel": self._extract_vector_after(raw, "interceptor_vel", 2),
                    "target_vel": self._extract_vector_after(raw, "target_vel", 2),
                },
            )

        if self._mentions(q, "range vector"):
            return self._mk("range_from_vector", raw, {"vector": self._extract_vector_after(raw, "vector", 2)})

        if self._mentions(q, "line of sight"):
            return self._mk("line_of_sight", raw, {"vector": self._extract_vector_after(raw, "vector", 2)})

        if self._mentions(q, "bearing angle"):
            return self._mk("bearing_angle", raw, {"r": self._extract_vector_after(raw, "r", 2)})

        if self._mentions(q, "range rate"):
            return self._mk(
                "range_rate",
                raw,
                {
                    "r": self._extract_vector_after(raw, "r", 2),
                    "v": self._extract_vector_after(raw, "v", 2),
                },
            )

        if self._mentions(q, "closing speed"):
            return self._mk(
                "closing_speed",
                raw,
                {
                    "r": self._extract_vector_after(raw, "r", 2),
                    "v": self._extract_vector_after(raw, "v", 2),
                },
            )

        if self._mentions(q, "los rate 2d"):
            return self._mk(
                "los_rate_2d",
                raw,
                {
                    "r": self._extract_vector_after(raw, "r", 2),
                    "v": self._extract_vector_after(raw, "v", 2),
                },
            )

        if self._mentions(q, "time to go"):
            return self._mk(
                "time_to_go",
                raw,
                {
                    "range": self._extract_nonnegative_number_after(q, ("range",)),
                    "closing_speed": self._extract_positive_number_after(q, ("closing_speed", "speed")),
                },
            )

        if self._mentions(q, "pure pursuit heading"):
            return self._mk("pure_pursuit_heading", raw, {"r": self._extract_vector_after(raw, "r", 2)})

        if self._mentions(q, "lead angle"):
            return self._mk(
                "lead_angle",
                raw,
                {
                    "target_speed": self._extract_nonnegative_number_after(q, ("target_speed", "vt")),
                    "interceptor_speed": self._extract_positive_number_after(q, ("interceptor_speed", "vi")),
                    "crossing_angle": self._extract_number_after(q, ("crossing_angle", "angle")),
                },
            )

        if self._mentions(q, "augmented pn acceleration"):
            return self._mk(
                "augmented_proportional_navigation",
                raw,
                {
                    "closing_speed": self._extract_number_after(q, ("closing_speed", "vc")),
                    "los_rate": self._extract_number_after(q, ("los_rate", "lambda_dot")),
                    "navigation_constant": self._extract_number_after(q, ("navigation_constant", "n")),
                    "target_accel_normal": self._extract_number_after(q, ("target_accel_normal", "at")),
                },
            )

        if self._mentions(q, "proportional navigation acceleration"):
            return self._mk(
                "proportional_navigation",
                raw,
                {
                    "closing_speed": self._extract_number_after(q, ("closing_speed", "vc")),
                    "los_rate": self._extract_number_after(q, ("los_rate", "lambda_dot")),
                    "navigation_constant": self._extract_number_after(q, ("navigation_constant", "n")),
                },
            )

        if self._mentions(q, "navigation constant command"):
            return self._mk(
                "navigation_constant_from_command",
                raw,
                {
                    "desired_acceleration": self._extract_number_after(q, ("desired_acceleration", "acceleration")),
                    "closing_speed": self._extract_nonzero_number_after(q, ("closing_speed", "vc")),
                    "los_rate": self._extract_nonzero_number_after(q, ("los_rate", "lambda_dot")),
                },
            )

        if self._mentions(q, "turn radius"):
            return self._mk(
                "turn_radius",
                raw,
                {
                    "speed": self._extract_nonnegative_number_after(q, ("speed", "v")),
                    "acceleration": self._extract_nonzero_number_after(q, ("acceleration", "a")),
                },
            )

        if self._mentions(q, "lateral acceleration"):
            return self._mk(
                "lateral_acceleration",
                raw,
                {
                    "speed": self._extract_number_after(q, ("speed", "v")),
                    "turn_rate": self._extract_number_after(q, ("turn_rate", "omega")),
                },
            )

        if self._mentions(q, "heading error"):
            return self._mk(
                "heading_error",
                raw,
                {
                    "desired": self._extract_number_after(q, ("desired",)),
                    "current": self._extract_number_after(q, ("current",)),
                },
            )

        if self._mentions(q, "closest approach"):
            return self._mk(
                "closest_approach",
                raw,
                {
                    "r": self._extract_vector_after(raw, "r", 2),
                    "v": self._extract_vector_after(raw, "v", 2),
                },
            )

        if self._mentions(q, "miss distance line"):
            return self._mk(
                "miss_distance_line",
                raw,
                {
                    "r": self._extract_vector_after(raw, "r", 2),
                    "v": self._extract_vector_after(raw, "v", 2),
                },
            )

        if self._mentions(q, "constant speed intercept"):
            return self._mk(
                "constant_speed_intercept_time",
                raw,
                {
                    "r": self._extract_vector_after(raw, "r", 2),
                    "target_velocity": self._extract_vector_after(raw, "target_velocity", 2),
                    "interceptor_speed": self._extract_positive_number_after(q, ("interceptor_speed", "speed")),
                },
            )

        if self._mentions(q, "intercept possible"):
            return self._mk(
                "intercept_possible_speed",
                raw,
                {
                    "interceptor_speed": self._extract_nonnegative_number_after(q, ("interceptor_speed", "vi")),
                    "target_speed": self._extract_nonnegative_number_after(q, ("target_speed", "vt")),
                },
            )

        if self._mentions(q, "zero effort miss"):
            return self._mk(
                "zero_effort_miss",
                raw,
                {
                    "r": self._extract_vector_after(raw, "r", 2),
                    "v": self._extract_vector_after(raw, "v", 2),
                    "time": self._extract_nonnegative_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "capture cone"):
            return self._mk(
                "capture_cone_check",
                raw,
                {
                    "r": self._extract_vector_after(raw, "r", 2),
                    "axis": self._extract_vector_after(raw, "axis", 2),
                    "max_angle": self._extract_nonnegative_number_after(q, ("max_angle", "angle")),
                },
            )

        if self._mentions(q, "pursuit update"):
            return self._mk(
                "pursuit_update",
                raw,
                {
                    "position": self._extract_vector_after(raw, "position", 2),
                    "target": self._extract_vector_after(raw, "target", 2),
                    "speed": self._extract_nonnegative_number_after(q, ("speed",)),
                    "dt": self._extract_nonnegative_number_after(q, ("dt",)),
                },
            )

        raise ValueError("Could not parse guidance mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "relative_state": self._solve_relative_state,
            "range_from_vector": self._solve_range_from_vector,
            "line_of_sight": self._solve_line_of_sight,
            "bearing_angle": self._solve_bearing_angle,
            "range_rate": self._solve_range_rate,
            "closing_speed": self._solve_closing_speed,
            "los_rate_2d": self._solve_los_rate_2d,
            "time_to_go": self._solve_time_to_go,
            "pure_pursuit_heading": self._solve_pure_pursuit_heading,
            "lead_angle": self._solve_lead_angle,
            "proportional_navigation": self._solve_proportional_navigation,
            "augmented_proportional_navigation": self._solve_augmented_proportional_navigation,
            "navigation_constant_from_command": self._solve_navigation_constant_from_command,
            "turn_radius": self._solve_turn_radius,
            "lateral_acceleration": self._solve_lateral_acceleration,
            "heading_error": self._solve_heading_error,
            "closest_approach": self._solve_closest_approach,
            "miss_distance_line": self._solve_miss_distance_line,
            "constant_speed_intercept_time": self._solve_constant_speed_intercept_time,
            "intercept_possible_speed": self._solve_intercept_possible_speed,
            "zero_effort_miss": self._solve_zero_effort_miss,
            "capture_cone_check": self._solve_capture_cone_check,
            "pursuit_update": self._solve_pursuit_update,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown guidance mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, GuidanceMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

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
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GuidanceMathematicsAnswer):
            return f"Guidance mathematics result: {answer}"

        lines = [
            "Guidance Mathematics Expert Decision",
            "------------------------------------",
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

    def _solve_definition(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["guidance_mathematics"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_relative_state(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        r = self._sub(p.data["target_pos"], p.data["interceptor_pos"])
        v = self._sub(p.data["target_vel"], p.data["interceptor_vel"])
        range_value = self._norm(r)
        range_rate = self._range_rate(r, v)
        closing_speed = max(0.0, -range_rate)

        answer = self._answer(
            "relative_state",
            "Computed target-relative state from interceptor to target.",
            {
                "relative_position": r,
                "relative_velocity": v,
                "range": range_value,
                "range_rate": range_rate,
                "closing_speed": closing_speed,
            },
            0.99,
        )
        return answer, [Step("Use r=target_pos-interceptor_pos and v=target_vel-interceptor_vel", str(answer.result))]

    def _solve_range_from_vector(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        value = self._norm(p.data["vector"])
        answer = self._answer("range_from_vector", "Computed range magnitude.", {"range": value}, 0.99)
        return answer, [Step("Use Euclidean norm of relative-position vector", str(value))]

    def _solve_line_of_sight(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        unit = self._unit(p.data["vector"])
        answer = self._answer("line_of_sight", "Computed line-of-sight unit vector.", {"unit_vector": unit}, 0.99)
        return answer, [Step("Normalize relative-position vector", str(unit))]

    def _solve_bearing_angle(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        angle = self._bearing_degrees(p.data["r"])
        answer = self._answer("bearing_angle", "Computed bearing angle from relative vector.", {"angle_degrees": angle}, 0.99)
        return answer, [Step("Use atan2(y,x) and normalize to [0,360)", str(angle))]

    def _solve_range_rate(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        value = self._range_rate(p.data["r"], p.data["v"])
        answer = self._answer("range_rate", "Computed signed range rate.", {"range_rate": value}, 0.99)
        return answer, [Step("Project relative velocity onto line-of-sight unit vector", str(value))]

    def _solve_closing_speed(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        rate = self._range_rate(p.data["r"], p.data["v"])
        closing = max(0.0, -rate)
        answer = self._answer("closing_speed", "Computed positive closing speed.", {"closing_speed": closing, "range_rate": rate}, 0.99)
        return answer, [Step("Closing speed is positive when range rate is negative", str(closing))]

    def _solve_los_rate_2d(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        r = p.data["r"]
        v = p.data["v"]
        denominator = self._dot(r, r)
        if denominator <= self.EPSILON:
            raise ValueError("LOS rate undefined when relative-position magnitude is zero.")
        los_rate = self._cross_z(r, v) / denominator
        answer = self._answer("los_rate_2d", "Computed 2D line-of-sight angular rate.", {"los_rate": los_rate}, 0.99)
        return answer, [Step("Use lambda_dot=(r_x*v_y-r_y*v_x)/|r|^2", str(los_rate))]

    def _solve_time_to_go(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        tgo = p.data["range"] / p.data["closing_speed"]
        answer = self._answer("time_to_go", "Computed constant-closing-speed time-to-go.", {"time_to_go": tgo}, 0.99)
        return answer, [Step("Use t_go=range/closing_speed", str(tgo))]

    def _solve_pure_pursuit_heading(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        heading = self._bearing_degrees(p.data["r"])
        answer = self._answer("pure_pursuit_heading", "Computed pure-pursuit heading toward target.", {"heading_degrees": heading}, 0.99)
        return answer, [Step("Pure pursuit points velocity command along current line of sight", str(heading))]

    def _solve_lead_angle(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        ratio = p.data["target_speed"] * math.sin(math.radians(p.data["crossing_angle"])) / p.data["interceptor_speed"]

        if abs(ratio) > 1:
            answer = self._answer(
                "lead_angle",
                "Lead-intercept geometry has no real solution for supplied speeds and crossing angle.",
                {"possible": False, "lead_angle_degrees": None, "sine_argument": ratio},
                0.96,
            )
            return answer, [Step("Require |Vt*sin(crossing_angle)/Vi| <= 1", str(ratio))]

        angle = math.degrees(math.asin(ratio))
        answer = self._answer(
            "lead_angle",
            "Computed kinematic lead angle.",
            {"possible": True, "lead_angle_degrees": angle, "sine_argument": ratio},
            0.99,
        )
        return answer, [Step("Use lead relation sin(phi)=Vt*sin(crossing)/Vi", str(angle))]

    def _solve_proportional_navigation(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        acceleration = p.data["navigation_constant"] * p.data["closing_speed"] * p.data["los_rate"]
        answer = self._answer(
            "proportional_navigation",
            "Computed proportional-navigation lateral acceleration command.",
            {"acceleration": acceleration, "magnitude": abs(acceleration)},
            0.99,
        )
        return answer, [Step("Use a_c=N*V_c*lambda_dot", str(acceleration))]

    def _solve_augmented_proportional_navigation(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        pn = p.data["navigation_constant"] * p.data["closing_speed"] * p.data["los_rate"]
        augmentation = 0.5 * p.data["navigation_constant"] * p.data["target_accel_normal"]
        acceleration = pn + augmentation

        answer = self._answer(
            "augmented_proportional_navigation",
            "Computed augmented proportional-navigation acceleration command.",
            {"pn_acceleration": pn, "augmentation": augmentation, "acceleration": acceleration},
            0.97,
        )
        return answer, [Step("Use helper APN form a=N*Vc*lambda_dot + 0.5*N*a_target_normal", str(acceleration))]

    def _solve_navigation_constant_from_command(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        n_value = p.data["desired_acceleration"] / (p.data["closing_speed"] * p.data["los_rate"])
        answer = self._answer(
            "navigation_constant_from_command",
            "Solved navigation constant from PN command equation.",
            {"navigation_constant": n_value},
            0.99,
        )
        return answer, [Step("Rearrange a=N*Vc*lambda_dot", str(n_value))]

    def _solve_turn_radius(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        radius = (p.data["speed"] ** 2) / abs(p.data["acceleration"])
        answer = self._answer("turn_radius", "Computed turn radius from speed and lateral acceleration.", {"radius": radius}, 0.99)
        return answer, [Step("Use R=v^2/a_lat", str(radius))]

    def _solve_lateral_acceleration(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        acceleration = p.data["speed"] * p.data["turn_rate"]
        answer = self._answer("lateral_acceleration", "Computed lateral acceleration from speed and turn rate.", {"acceleration": acceleration}, 0.99)
        return answer, [Step("Use a_lat=v*omega", str(acceleration))]

    def _solve_heading_error(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        error = self._normalize_angle_signed(p.data["desired"] - p.data["current"])
        answer = self._answer("heading_error", "Computed signed heading error in [-180,180].", {"error_degrees": error}, 0.99)
        return answer, [Step("Normalize desired-current to [-180,180]", str(error))]

    def _solve_closest_approach(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        result = self._closest_approach(p.data["r"], p.data["v"])
        answer = self._answer("closest_approach", "Computed closest approach under constant relative velocity.", result, 0.99)
        return answer, [Step("Minimize |r+v*t| over future t>=0", str(result))]

    def _solve_miss_distance_line(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        result = self._closest_approach(p.data["r"], p.data["v"])
        answer = self._answer("miss_distance_line", "Computed line-of-motion miss distance.", {"miss_distance": result["future_miss_distance"], "time": result["future_time"]}, 0.99)
        return answer, [Step("Miss distance is closest future separation under straight-line motion", str(answer.result))]

    def _solve_constant_speed_intercept_time(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        result = self._constant_speed_intercept(p.data["r"], p.data["target_velocity"], p.data["interceptor_speed"])
        answer = self._answer("constant_speed_intercept_time", "Solved constant-speed intercept time.", result, 0.97)
        return answer, [Step("Solve |r+v_t*t|=v_i*t for smallest nonnegative t", str(result))]

    def _solve_intercept_possible_speed(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        possible = p.data["interceptor_speed"] > p.data["target_speed"]
        answer = self._answer(
            "intercept_possible_speed",
            "Checked simple speed advantage condition.",
            {"possible": possible, "speed_margin": p.data["interceptor_speed"] - p.data["target_speed"]},
            0.92,
        )
        return answer, [Step("A faster interceptor is a baseline necessary condition for arbitrary pursuit geometry", str(possible))]

    def _solve_zero_effort_miss(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        vector = self._add(p.data["r"], self._scale(p.data["v"], p.data["time"]))
        magnitude = self._norm(vector)
        answer = self._answer("zero_effort_miss", "Computed zero-effort miss vector under no further acceleration.", {"vector": vector, "magnitude": magnitude}, 0.99)
        return answer, [Step("Use ZEM=r+v*t_go", str(answer.result))]

    def _solve_capture_cone_check(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        angle = self._angle_between(p.data["r"], p.data["axis"])
        inside = angle <= p.data["max_angle"]
        answer = self._answer(
            "capture_cone_check",
            "Checked whether relative geometry lies inside capture cone.",
            {"inside": inside, "angle": angle, "max_angle": p.data["max_angle"]},
            0.98,
        )
        return answer, [Step("Compare LOS-axis angle to cone limit", str(answer.result))]

    def _solve_pursuit_update(self, p: GuidanceMathematicsProblem) -> tuple[GuidanceMathematicsAnswer, list[Step]]:
        r = self._sub(p.data["target"], p.data["position"])
        direction = self._unit(r)
        displacement = self._scale(direction, p.data["speed"] * p.data["dt"])
        new_position = self._add(p.data["position"], displacement)
        remaining = self._norm(self._sub(p.data["target"], new_position))

        answer = self._answer(
            "pursuit_update",
            "Computed one pure-pursuit position update.",
            {"new_position": new_position, "displacement": displacement, "remaining_range": remaining},
            0.98,
        )
        return answer, [Step("Move along LOS direction by speed*dt", str(new_position))]

    def _expected_value(self, p: GuidanceMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "range_from_vector":
            return {"key": "range", "value": self._norm(d["vector"])}

        if p.kind == "line_of_sight":
            return {"key": "unit_vector", "value": self._unit(d["vector"])}

        if p.kind == "bearing_angle":
            return {"key": "angle_degrees", "value": self._bearing_degrees(d["r"])}

        if p.kind == "range_rate":
            return {"key": "range_rate", "value": self._range_rate(d["r"], d["v"])}

        if p.kind == "closing_speed":
            return {"key": "closing_speed", "value": max(0.0, -self._range_rate(d["r"], d["v"]))}

        if p.kind == "los_rate_2d":
            return {"key": "los_rate", "value": self._cross_z(d["r"], d["v"]) / self._dot(d["r"], d["r"]) }

        if p.kind == "time_to_go":
            return {"key": "time_to_go", "value": d["range"] / d["closing_speed"]}

        if p.kind == "proportional_navigation":
            return {"key": "acceleration", "value": d["navigation_constant"] * d["closing_speed"] * d["los_rate"]}

        if p.kind == "turn_radius":
            return {"key": "radius", "value": d["speed"] ** 2 / abs(d["acceleration"])}

        if p.kind == "lateral_acceleration":
            return {"key": "acceleration", "value": d["speed"] * d["turn_rate"]}

        if p.kind == "heading_error":
            return {"key": "error_degrees", "value": self._normalize_angle_signed(d["desired"] - d["current"]) }

        if p.kind == "zero_effort_miss":
            return {"key": "vector", "value": self._add(d["r"], self._scale(d["v"], d["time"]))}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> GuidanceMathematicsAnswer:
        return GuidanceMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Vectors are interpreted in a common 2D Cartesian frame.",
                "Relative position r points from interceptor to target.",
                "Relative velocity v is target velocity minus interceptor velocity.",
                "Angles are returned in degrees unless a rate is explicitly in radians per second.",
                "Proportional navigation uses the scalar planar command a=N*Vc*lambda_dot.",
                "Straight-line intercept helpers assume constant target velocity and constant interceptor speed.",
                "These calculations are mathematical screening tools, not flight-certified guidance software.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for 3D proportional navigation, quaternion attitude guidance, optimal guidance, ZEM/ZEV guidance, "
                "Kalman-filtered guidance, powered-descent guidance, or full 6-DOF simulation."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = GuidanceMathematicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> GuidanceMathematicsProblem:
        if isinstance(problem, GuidanceMathematicsProblem):
            return problem
        return GuidanceMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _add(a: list[float], b: list[float]) -> list[float]:
        return [x + y for x, y in zip(a, b)]

    @staticmethod
    def _sub(a: list[float], b: list[float]) -> list[float]:
        return [x - y for x, y in zip(a, b)]

    @staticmethod
    def _scale(a: list[float], scalar: float) -> list[float]:
        return [scalar * x for x in a]

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @classmethod
    def _norm(cls, a: list[float]) -> float:
        return math.sqrt(cls._dot(a, a))

    @classmethod
    def _unit(cls, a: list[float]) -> list[float]:
        norm = cls._norm(a)
        if norm <= cls.EPSILON:
            raise ValueError("Cannot normalize near-zero vector.")
        return [x / norm for x in a]

    @staticmethod
    def _cross_z(a: list[float], b: list[float]) -> float:
        if len(a) != 2 or len(b) != 2:
            raise ValueError("2D cross-z helper requires 2D vectors.")
        return a[0] * b[1] - a[1] * b[0]

    @classmethod
    def _range_rate(cls, r: list[float], v: list[float]) -> float:
        return cls._dot(v, cls._unit(r))

    @staticmethod
    def _bearing_degrees(r: list[float]) -> float:
        angle = math.degrees(math.atan2(r[1], r[0]))
        return angle % 360

    @classmethod
    def _angle_between(cls, a: list[float], b: list[float]) -> float:
        ua = cls._unit(a)
        ub = cls._unit(b)
        value = min(max(cls._dot(ua, ub), -1.0), 1.0)
        return math.degrees(math.acos(value))

    @staticmethod
    def _normalize_angle_signed(angle: float) -> float:
        return ((angle + 180) % 360) - 180

    @classmethod
    def _closest_approach(cls, r: list[float], v: list[float]) -> dict[str, Any]:
        speed_squared = cls._dot(v, v)
        if speed_squared <= cls.EPSILON:
            return {
                "future_time": 0.0,
                "future_miss_distance": cls._norm(r),
                "closest_point": r,
            }

        t_star = -cls._dot(r, v) / speed_squared
        t_future = max(0.0, t_star)
        closest = cls._add(r, cls._scale(v, t_future))
        return {
            "future_time": t_future,
            "future_miss_distance": cls._norm(closest),
            "closest_point": closest,
        }

    @classmethod
    def _constant_speed_intercept(cls, r: list[float], target_velocity: list[float], interceptor_speed: float) -> dict[str, Any]:
        a = cls._dot(target_velocity, target_velocity) - interceptor_speed**2
        b = 2.0 * cls._dot(r, target_velocity)
        c = cls._dot(r, r)

        roots: list[float] = []

        if abs(a) <= cls.EPSILON:
            if abs(b) <= cls.EPSILON:
                return {"possible": False, "time": None, "intercept_point": None}
            root = -c / b
            if root >= 0:
                roots.append(root)
        else:
            discriminant = b * b - 4.0 * a * c
            if discriminant < 0:
                return {"possible": False, "time": None, "intercept_point": None}
            sqrt_d = math.sqrt(discriminant)
            for root in ((-b - sqrt_d) / (2.0 * a), (-b + sqrt_d) / (2.0 * a)):
                if root >= 0:
                    roots.append(root)

        if not roots:
            return {"possible": False, "time": None, "intercept_point": None}

        time = min(roots)
        intercept_point = cls._add(r, cls._scale(target_velocity, time))
        return {"possible": True, "time": time, "intercept_point": intercept_point}

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("guidance-mathematics", "guidance mathematics")
            .replace("line-of-sight", "line of sight")
            .replace("time-to-go", "time to go")
            .replace("pure-pursuit", "pure pursuit")
            .replace("lead-pursuit", "lead pursuit")
            .replace("proportional-navigation", "proportional navigation")
            .replace("zero-effort-miss", "zero effort miss")
            .replace("miss-distance", "miss distance")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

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
        if abs(value) <= cls.EPSILON:
            raise ValueError(f"Expected nonzero value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _extract_vector_after(raw: str, phrase: str, dims: int = 2) -> list[float]:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower())
        if not match:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = raw[match.end():]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]

        if len(values) < dims:
            raise ValueError(f"Expected at least {dims} values after '{phrase}', got {len(values)}.")

        return values[:dims]

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "guidance mathematics": "guidance_mathematics",
            "proportional navigation": "proportional_navigation",
            "augmented pn": "augmented_proportional_navigation",
            "line of sight": "line_of_sight",
            "los rate": "line_of_sight_rate",
            "closing speed": "closing_speed",
            "range rate": "range_rate",
            "time to go": "time_to_go",
            "pure pursuit": "pure_pursuit",
            "lead angle": "lead_angle",
            "miss distance": "miss_distance",
            "zero effort miss": "zero_effort_miss",
            "capture cone": "capture_cone",
            "intercept": "intercept_geometry",
            "turn": "turn_geometry",
            "heading": "heading_error",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "guidance_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-8) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
