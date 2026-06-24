"""Control Theory Expert Agent.

Complete control-theory reasoning subsystem.

Handles:
- open-loop and closed-loop systems
- transfer functions
- feedback gain
- closed-loop transfer function
- first-order system response
- second-order system metrics
- damping ratio
- natural frequency
- percent overshoot
- settling time
- rise time approximation
- steady-state error basics
- PID controller equation
- proportional control
- controllability
- observability
- state-space dimensions
- pole stability checks
- Routh-Hurwitz basics for low-order polynomials
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ControlTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ControlTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ControlTheoryExpert(ExpertModule):
    name = "control_theory"
    description = (
        "Control theory expert for feedback systems, closed-loop transfer functions, "
        "first-order and second-order dynamics, PID control, stability, poles, "
        "steady-state error, controllability, observability, and state-space basics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define control theory",
            "define feedback control",
            "closed loop gain plant 10 feedback 0.1",
            "closed loop transfer plant 5 controller 2 feedback 1",
            "open loop gain plant 5 controller 2",
            "first order final value gain 2 input 3",
            "first order time constant resistance 10 capacitance 0.01",
            "first order response gain 2 input 1 tau 0.5 time 1",
            "second order metrics damping 0.5 natural frequency 10",
            "percent overshoot damping 0.5",
            "settling time damping 0.5 natural frequency 10",
            "rise time natural frequency 10 damping 0.5",
            "steady state error position gain 9",
            "pid output kp 2 ki 1 kd 0.5 error 3 integral 4 derivative 0.2",
            "proportional control kp 4 error 2",
            "pole stability poles -1 -2 -3",
            "pole stability poles -1 0.5 -3",
            "routh second order a2 1 a1 3 a0 2",
            "routh third order a3 1 a2 6 a1 11 a0 6",
            "controllability 2x2 A 0 1;-2 -3 B 0;1",
            "observability 2x2 A 0 1;-2 -3 C 1 0",
            "state space dimensions states 4 inputs 2 outputs 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "control theory",
            "feedback control",
            "closed loop",
            "open loop",
            "transfer function",
            "first order",
            "second order",
            "time constant",
            "damping",
            "natural frequency",
            "percent overshoot",
            "settling time",
            "rise time",
            "steady state error",
            "pid",
            "proportional control",
            "pole stability",
            "routh",
            "controllability",
            "observability",
            "state space",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ControlTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "closed loop gain"):
            return ControlTheoryProblem(
                kind="closed_loop_gain",
                raw_query=raw,
                data={
                    "plant": self._extract_number_after(q, ("plant", "g")),
                    "feedback": self._extract_number_after(q, ("feedback", "h")),
                },
            ).__dict__

        if self._mentions(q, "closed loop transfer"):
            return ControlTheoryProblem(
                kind="closed_loop_transfer_gain",
                raw_query=raw,
                data={
                    "plant": self._extract_number_after(q, ("plant", "g")),
                    "controller": self._extract_number_after(q, ("controller", "c")),
                    "feedback": self._extract_number_after(q, ("feedback", "h"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "open loop gain"):
            return ControlTheoryProblem(
                kind="open_loop_gain",
                raw_query=raw,
                data={
                    "plant": self._extract_number_after(q, ("plant", "g")),
                    "controller": self._extract_number_after(q, ("controller", "c")),
                },
            ).__dict__

        if self._mentions(q, "first order final value"):
            return ControlTheoryProblem(
                kind="first_order_final_value",
                raw_query=raw,
                data={
                    "gain": self._extract_number_after(q, ("gain", "k")),
                    "input": self._extract_number_after(q, ("input", "u")),
                },
            ).__dict__

        if self._mentions(q, "first order time constant"):
            return ControlTheoryProblem(
                kind="first_order_time_constant_rc",
                raw_query=raw,
                data={
                    "resistance": self._extract_positive_number_after(q, ("resistance", "r")),
                    "capacitance": self._extract_positive_number_after(q, ("capacitance", "c")),
                },
            ).__dict__

        if self._mentions(q, "first order response"):
            return ControlTheoryProblem(
                kind="first_order_step_response",
                raw_query=raw,
                data={
                    "gain": self._extract_number_after(q, ("gain", "k")),
                    "input": self._extract_number_after(q, ("input", "u")),
                    "tau": self._extract_positive_number_after(q, ("tau", "time constant")),
                    "time": self._extract_nonnegative_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "second order metrics"):
            return ControlTheoryProblem(
                kind="second_order_metrics",
                raw_query=raw,
                data={
                    "damping": self._extract_nonnegative_number_after(q, ("damping", "zeta")),
                    "natural_frequency": self._extract_positive_number_after(q, ("natural frequency", "wn")),
                },
            ).__dict__

        if self._mentions(q, "percent overshoot"):
            return ControlTheoryProblem(
                kind="percent_overshoot",
                raw_query=raw,
                data={"damping": self._extract_nonnegative_number_after(q, ("damping", "zeta"))},
            ).__dict__

        if self._mentions(q, "settling time"):
            return ControlTheoryProblem(
                kind="settling_time_2_percent",
                raw_query=raw,
                data={
                    "damping": self._extract_positive_number_after(q, ("damping", "zeta")),
                    "natural_frequency": self._extract_positive_number_after(q, ("natural frequency", "wn")),
                },
            ).__dict__

        if self._mentions(q, "rise time"):
            return ControlTheoryProblem(
                kind="rise_time_approx",
                raw_query=raw,
                data={
                    "natural_frequency": self._extract_positive_number_after(q, ("natural frequency", "wn")),
                    "damping": self._extract_nonnegative_number_after(q, ("damping", "zeta"), default=0.5),
                },
            ).__dict__

        if self._mentions(q, "steady state error"):
            return ControlTheoryProblem(
                kind="steady_state_error_step_type0",
                raw_query=raw,
                data={"position_gain": self._extract_nonnegative_number_after(q, ("position gain", "kp"))},
            ).__dict__

        if self._mentions(q, "pid output"):
            return ControlTheoryProblem(
                kind="pid_output",
                raw_query=raw,
                data={
                    "kp": self._extract_number_after(q, ("kp",)),
                    "ki": self._extract_number_after(q, ("ki",)),
                    "kd": self._extract_number_after(q, ("kd",)),
                    "error": self._extract_number_after(q, ("error", "e")),
                    "integral": self._extract_number_after(q, ("integral",)),
                    "derivative": self._extract_number_after(q, ("derivative",)),
                },
            ).__dict__

        if self._mentions(q, "proportional control"):
            return ControlTheoryProblem(
                kind="proportional_control",
                raw_query=raw,
                data={
                    "kp": self._extract_number_after(q, ("kp",)),
                    "error": self._extract_number_after(q, ("error", "e")),
                },
            ).__dict__

        if self._mentions(q, "pole stability"):
            return ControlTheoryProblem(
                kind="pole_stability",
                raw_query=raw,
                data={"poles": self._extract_numbers_after_phrase(q, "poles")},
            ).__dict__

        if self._mentions(q, "routh second order"):
            return ControlTheoryProblem(
                kind="routh_second_order",
                raw_query=raw,
                data={
                    "a2": self._extract_number_after(q, ("a2",)),
                    "a1": self._extract_number_after(q, ("a1",)),
                    "a0": self._extract_number_after(q, ("a0",)),
                },
            ).__dict__

        if self._mentions(q, "routh third order"):
            return ControlTheoryProblem(
                kind="routh_third_order",
                raw_query=raw,
                data={
                    "a3": self._extract_number_after(q, ("a3",)),
                    "a2": self._extract_number_after(q, ("a2",)),
                    "a1": self._extract_number_after(q, ("a1",)),
                    "a0": self._extract_number_after(q, ("a0",)),
                },
            ).__dict__

        if self._mentions(q, "controllability"):
            return ControlTheoryProblem(
                kind="controllability_2x2",
                raw_query=raw,
                data={
                    "A": self._extract_matrix_after(raw, "A"),
                    "B": self._extract_matrix_after(raw, "B"),
                },
            ).__dict__

        if self._mentions(q, "observability"):
            return ControlTheoryProblem(
                kind="observability_2x2",
                raw_query=raw,
                data={
                    "A": self._extract_matrix_after(raw, "A"),
                    "C": self._extract_matrix_after(raw, "C"),
                },
            ).__dict__

        if self._mentions(q, "state space dimensions"):
            return ControlTheoryProblem(
                kind="state_space_dimensions",
                raw_query=raw,
                data={
                    "states": int(self._extract_number_after(q, ("states", "n"))),
                    "inputs": int(self._extract_number_after(q, ("inputs", "m"))),
                    "outputs": int(self._extract_number_after(q, ("outputs", "p"))),
                },
            ).__dict__

        raise ValueError("Could not parse control theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "closed_loop_gain": self._solve_closed_loop_gain,
            "closed_loop_transfer_gain": self._solve_closed_loop_transfer_gain,
            "open_loop_gain": self._solve_open_loop_gain,
            "first_order_final_value": self._solve_first_order_final_value,
            "first_order_time_constant_rc": self._solve_first_order_time_constant_rc,
            "first_order_step_response": self._solve_first_order_step_response,
            "second_order_metrics": self._solve_second_order_metrics,
            "percent_overshoot": self._solve_percent_overshoot,
            "settling_time_2_percent": self._solve_settling_time,
            "rise_time_approx": self._solve_rise_time,
            "steady_state_error_step_type0": self._solve_steady_state_error,
            "pid_output": self._solve_pid_output,
            "proportional_control": self._solve_proportional_control,
            "pole_stability": self._solve_pole_stability,
            "routh_second_order": self._solve_routh_second_order,
            "routh_third_order": self._solve_routh_third_order,
            "controllability_2x2": self._solve_controllability_2x2,
            "observability_2x2": self._solve_observability_2x2,
            "state_space_dimensions": self._solve_state_space_dimensions,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown control theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ControlTheoryAnswer):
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
            elif isinstance(value, (int, float)):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ControlTheoryAnswer):
            return f"Control theory result: {answer}"

        lines = [
            "Control Theory Expert Decision",
            "------------------------------",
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

    def _solve_definition(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("control_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_closed_loop_gain(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        g = p.data["plant"]
        h = p.data["feedback"]
        gain = g / (1 + g * h)
        answer = self._answer("closed_loop_gain", "Computed negative-feedback closed-loop gain.", {"closed_loop_gain": gain}, 0.99)
        return answer, [Step("Use G/(1+GH)", str(gain))]

    def _solve_closed_loop_transfer_gain(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        g = p.data["plant"]
        c = p.data["controller"]
        h = p.data["feedback"]
        loop = c * g
        closed = loop / (1 + loop * h)
        answer = self._answer(
            "closed_loop_transfer_gain",
            "Computed closed-loop gain with controller, plant, and feedback.",
            {"open_loop_gain": loop, "closed_loop_gain": closed},
            0.99,
        )
        return answer, [Step("Use CG/(1+CGH)", str(closed))]

    def _solve_open_loop_gain(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        gain = p.data["plant"] * p.data["controller"]
        answer = self._answer("open_loop_gain", "Computed open-loop gain.", {"open_loop_gain": gain}, 0.99)
        return answer, [Step("Multiply controller by plant", str(gain))]

    def _solve_first_order_final_value(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        final = p.data["gain"] * p.data["input"]
        answer = self._answer("first_order_final_value", "Computed final value for first-order gain system.", {"final_value": final}, 0.99)
        return answer, [Step("Use y(inf)=K*u", str(final))]

    def _solve_first_order_time_constant_rc(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        tau = p.data["resistance"] * p.data["capacitance"]
        answer = self._answer("time_constant", "Computed RC first-order time constant.", {"tau": tau}, 0.99)
        return answer, [Step("Use tau=R*C", str(tau))]

    def _solve_first_order_step_response(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        k = p.data["gain"]
        u = p.data["input"]
        tau = p.data["tau"]
        t = p.data["time"]
        y = k * u * (1 - math.exp(-t / tau))
        answer = self._answer("first_order_step_response", "Computed first-order step response.", {"response": y}, 0.99)
        return answer, [Step("Use y(t)=Ku(1-exp(-t/tau))", str(y))]

    def _solve_second_order_metrics(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        zeta = p.data["damping"]
        wn = p.data["natural_frequency"]

        overshoot = self._percent_overshoot(zeta)
        settling = 4 / (zeta * wn) if zeta > 0 else math.inf
        damped_frequency = wn * math.sqrt(max(0.0, 1 - zeta**2))

        answer = self._answer(
            "second_order_metrics",
            "Computed standard underdamped second-order metrics.",
            {
                "percent_overshoot": overshoot,
                "settling_time_2_percent": settling,
                "damped_frequency": damped_frequency,
            },
            0.96,
        )
        return answer, [Step("Compute overshoot, settling time, and damped natural frequency", str(answer.result))]

    def _solve_percent_overshoot(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        zeta = p.data["damping"]
        overshoot = self._percent_overshoot(zeta)
        answer = self._answer("percent_overshoot", "Computed percent overshoot.", {"percent_overshoot": overshoot}, 0.98)
        return answer, [Step("Use exp(-zeta*pi/sqrt(1-zeta^2))*100 for 0<=zeta<1", str(overshoot))]

    def _solve_settling_time(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        settling = 4 / (p.data["damping"] * p.data["natural_frequency"])
        answer = self._answer("settling_time", "Computed 2 percent settling-time approximation.", {"settling_time": settling}, 0.97)
        return answer, [Step("Use Ts~4/(zeta*omega_n)", str(settling))]

    def _solve_rise_time(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        wn = p.data["natural_frequency"]
        zeta = p.data["damping"]

        if zeta < 1:
            root = math.sqrt(max(0.0, 1 - zeta**2))
            if zeta <= self.EPSILON:
                rise = math.pi / (2 * wn)
            else:
                theta = math.atan(root / zeta)
                rise = (math.pi - theta) / (wn * root)
        else:
            rise = 2.2 / wn

        answer = self._answer("rise_time", "Computed rise-time approximation.", {"rise_time": rise}, 0.95)
        return answer, [Step("Use standard second-order rise-time approximation", str(rise))]

    def _solve_steady_state_error(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        kp = p.data["position_gain"]
        ess = 1 / (1 + kp)
        answer = self._answer("steady_state_error", "Computed unit-step steady-state error for type-0 system.", {"steady_state_error": ess}, 0.98)
        return answer, [Step("Use e_ss=1/(1+Kp)", str(ess))]

    def _solve_pid_output(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        output = p.data["kp"] * p.data["error"] + p.data["ki"] * p.data["integral"] + p.data["kd"] * p.data["derivative"]
        answer = self._answer("pid_output", "Computed PID controller output.", {"output": output}, 0.99)
        return answer, [Step("Use u=Kp*e+Ki*integral+Kd*derivative", str(output))]

    def _solve_proportional_control(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        output = p.data["kp"] * p.data["error"]
        answer = self._answer("proportional_control", "Computed proportional controller output.", {"output": output}, 0.99)
        return answer, [Step("Use u=Kp*e", str(output))]

    def _solve_pole_stability(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        poles = p.data["poles"]
        stable = all(pole < 0 for pole in poles)
        marginal = (not stable) and all(pole <= 0 for pole in poles) and any(abs(pole) <= self.EPSILON for pole in poles)

        if stable:
            classification = "asymptotically stable"
        elif marginal:
            classification = "marginal / non-asymptotic"
        else:
            classification = "unstable"

        answer = self._answer(
            "pole_stability",
            "Classified continuous-time pole stability from real pole locations.",
            {"stable": stable, "classification": classification},
            0.96,
        )
        return answer, [Step("All real poles must be negative for asymptotic stability", classification)]

    def _solve_routh_second_order(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        a2, a1, a0 = p.data["a2"], p.data["a1"], p.data["a0"]
        stable = a2 > 0 and a1 > 0 and a0 > 0
        answer = self._answer("routh_second_order", "Applied second-order Routh-Hurwitz stability condition.", {"stable": stable}, 0.98)
        return answer, [Step("For a2*s^2+a1*s+a0, all coefficients positive", str(stable))]

    def _solve_routh_third_order(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        a3, a2, a1, a0 = p.data["a3"], p.data["a2"], p.data["a1"], p.data["a0"]
        stable = all(value > 0 for value in (a3, a2, a1, a0)) and (a2 * a1 > a3 * a0)
        answer = self._answer("routh_third_order", "Applied third-order Routh-Hurwitz stability condition.", {"stable": stable}, 0.98)
        return answer, [Step("Use positive coefficients and a2*a1 > a3*a0", str(stable))]

    def _solve_controllability_2x2(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        A = p.data["A"]
        B = p.data["B"]

        if len(A) != 2 or any(len(row) != 2 for row in A):
            raise ValueError("This baseline controllability check expects A 2x2.")
        if len(B) != 2 or any(len(row) != 1 for row in B):
            raise ValueError("This baseline controllability check expects B 2x1.")

        ab = [
            A[0][0] * B[0][0] + A[0][1] * B[1][0],
            A[1][0] * B[0][0] + A[1][1] * B[1][0],
        ]
        matrix = [[B[0][0], ab[0]], [B[1][0], ab[1]]]
        determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
        controllable = abs(determinant) > self.EPSILON

        answer = self._answer(
            "controllability",
            "Checked 2x2 controllability using [B AB].",
            {"controllability_matrix": matrix, "determinant": determinant, "controllable": controllable},
            0.98,
        )
        return answer, [Step("Compute rank of controllability matrix [B AB]", str(controllable))]

    def _solve_observability_2x2(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        A = p.data["A"]
        C = p.data["C"]

        if len(A) != 2 or any(len(row) != 2 for row in A):
            raise ValueError("This baseline observability check expects A 2x2.")
        if len(C) != 1 or len(C[0]) != 2:
            raise ValueError("This baseline observability check expects C 1x2.")

        ca = [
            C[0][0] * A[0][0] + C[0][1] * A[1][0],
            C[0][0] * A[0][1] + C[0][1] * A[1][1],
        ]
        matrix = [C[0], ca]
        determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
        observable = abs(determinant) > self.EPSILON

        answer = self._answer(
            "observability",
            "Checked 2x2 observability using [C; CA].",
            {"observability_matrix": matrix, "determinant": determinant, "observable": observable},
            0.98,
        )
        return answer, [Step("Compute rank of observability matrix [C; CA]", str(observable))]

    def _solve_state_space_dimensions(self, p: ControlTheoryProblem) -> tuple[ControlTheoryAnswer, list[Step]]:
        n, m, outputs = p.data["states"], p.data["inputs"], p.data["outputs"]
        result = {
            "A": [n, n],
            "B": [n, m],
            "C": [outputs, n],
            "D": [outputs, m],
        }
        answer = self._answer("state_space_dimensions", "Returned standard state-space matrix dimensions.", result, 0.99)
        return answer, [Step("Use xdot=Ax+Bu, y=Cx+Du", str(result))]

    def _expected_value(self, p: ControlTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["control_theory"])}

        if p.kind == "closed_loop_gain":
            return {"key": "closed_loop_gain", "value": d["plant"] / (1 + d["plant"] * d["feedback"])}

        if p.kind == "closed_loop_transfer_gain":
            loop = d["controller"] * d["plant"]
            return {"key": "closed_loop_gain", "value": loop / (1 + loop * d["feedback"])}

        if p.kind == "open_loop_gain":
            return {"key": "open_loop_gain", "value": d["plant"] * d["controller"]}

        if p.kind == "first_order_final_value":
            return {"key": "final_value", "value": d["gain"] * d["input"]}

        if p.kind == "first_order_time_constant_rc":
            return {"key": "tau", "value": d["resistance"] * d["capacitance"]}

        if p.kind == "first_order_step_response":
            return {"key": "response", "value": d["gain"] * d["input"] * (1 - math.exp(-d["time"] / d["tau"]))}

        if p.kind == "second_order_metrics":
            return {"key": "percent_overshoot", "value": self._percent_overshoot(d["damping"])}

        if p.kind == "percent_overshoot":
            return {"key": "percent_overshoot", "value": self._percent_overshoot(d["damping"])}

        if p.kind == "settling_time_2_percent":
            return {"key": "settling_time", "value": 4 / (d["damping"] * d["natural_frequency"])}

        if p.kind == "rise_time_approx":
            return {"key": "rise_time", "value": self._solve_rise_time(self._coerce(p.__dict__))[0].result["rise_time"]}

        if p.kind == "steady_state_error_step_type0":
            return {"key": "steady_state_error", "value": 1 / (1 + d["position_gain"])}

        if p.kind == "pid_output":
            value = d["kp"] * d["error"] + d["ki"] * d["integral"] + d["kd"] * d["derivative"]
            return {"key": "output", "value": value}

        if p.kind == "proportional_control":
            return {"key": "output", "value": d["kp"] * d["error"]}

        if p.kind == "pole_stability":
            return {"key": "stable", "value": all(pole < 0 for pole in d["poles"]) }

        if p.kind == "routh_second_order":
            return {"key": "stable", "value": d["a2"] > 0 and d["a1"] > 0 and d["a0"] > 0}

        if p.kind == "routh_third_order":
            stable = all(d[key] > 0 for key in ("a3", "a2", "a1", "a0")) and (d["a2"] * d["a1"] > d["a3"] * d["a0"])
            return {"key": "stable", "value": stable}

        if p.kind == "controllability_2x2":
            A = d["A"]
            B = d["B"]
            ab = [
                A[0][0] * B[0][0] + A[0][1] * B[1][0],
                A[1][0] * B[0][0] + A[1][1] * B[1][0],
            ]
            matrix = [[B[0][0], ab[0]], [B[1][0], ab[1]]]
            determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
            return {"key": "controllable", "value": abs(determinant) > self.EPSILON}

        if p.kind == "observability_2x2":
            A = d["A"]
            C = d["C"]
            ca = [
                C[0][0] * A[0][0] + C[0][1] * A[1][0],
                C[0][0] * A[0][1] + C[0][1] * A[1][1],
            ]
            matrix = [C[0], ca]
            determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
            return {"key": "observable", "value": abs(determinant) > self.EPSILON}

        if p.kind == "state_space_dimensions":
            return {"key": "A", "value": [d["states"], d["states"]]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ControlTheoryAnswer:
        return ControlTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Continuous-time control systems are assumed unless stated otherwise.",
                "Negative feedback is assumed for closed-loop formulas.",
                "Scalar gain formulas are used where transfer functions are not explicitly supplied.",
                "Second-order metrics use standard underdamped approximations where applicable.",
                "State-space controllability/observability checks are baseline 2x2 implementations.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for full transfer-function algebra, root locus, Bode plots, Nyquist stability, LQR, Kalman filtering, or discrete-time control."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ControlTheoryProblem:
        if isinstance(problem, ControlTheoryProblem):
            return problem
        return ControlTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _percent_overshoot(zeta: float) -> float:
        if zeta >= 1:
            return 0.0
        return math.exp((-zeta * math.pi) / math.sqrt(1 - zeta**2)) * 100

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("control-theory", "control theory")
            .replace("closed-loop", "closed loop")
            .replace("open-loop", "open loop")
            .replace("state-space", "state space")
            .replace("steady-state", "steady state")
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

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value for anchors {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected non-negative value for anchors {anchors}, got {value}.")
        return value

    @staticmethod
    def _extract_numbers_after_phrase(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find phrase: {phrase}")
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query[idx + len(phrase) :])]
        if not values:
            raise ValueError(f"No numbers found after {phrase}.")
        return values

    @staticmethod
    def _extract_matrix_after(raw: str, phrase: str) -> list[list[float]]:
        match = re.search(rf"\b{re.escape(phrase)}\b", raw, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Could not find matrix phrase: {phrase}")

        tail = raw[match.end() :].strip()
        stop_match = re.search(r"\s+[ABC]\s+", tail)
        if stop_match:
            tail = tail[: stop_match.start()].strip()

        rows = [row.strip() for row in tail.split(";") if row.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)

        if not matrix:
            raise ValueError(f"No matrix values found for {phrase}.")

        return matrix

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "control theory": "control_theory",
            "feedback control": "feedback_control",
            "closed loop": "closed_loop_system",
            "open loop": "open_loop_system",
            "transfer function": "transfer_function",
            "first order": "first_order_system",
            "second order": "second_order_system",
            "time constant": "time_constant",
            "damping": "damping_ratio",
            "natural frequency": "natural_frequency",
            "pid": "pid_controller",
            "proportional": "proportional_control",
            "steady state": "steady_state_error",
            "pole": "pole_stability",
            "routh": "routh_hurwitz",
            "controllability": "controllability",
            "observability": "observability",
            "state space": "state_space",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "control_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        if actual == math.inf or expected == math.inf:
            return actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
