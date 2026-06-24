"""Delay Differential Equations Expert Agent.

Complete delay-differential-equations reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DelayDifferentialEquationsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DelayDifferentialEquationsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DelayDifferentialEquationsExpert(ExpertModule):
    name = "delay_differential_equations"
    description = (
        "Delay differential equations expert for DDE concepts, constant delays, "
        "history functions, method of steps, Euler stepping, delayed logistic models, "
        "delay-feedback equations, equilibria, and stability heuristics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define delay differential equations",
            "define method of steps",
            "define history function",
            "classify dde equation retarded",
            "delay state time 5 delay 2",
            "dde euler linear a -1 b 0.5 delay 1 history 1 t_end 2 h 0.1",
            "dde euler feedback gain -2 delay 0.5 history 1 t_end 1 h 0.1",
            "delayed logistic step r 1 k 10 y 2 y_delay 3 h 0.1",
            "linear dde derivative a -1 y 2 b 0.5 y_delay 3",
            "linear equilibrium a -1 b 0.5",
            "characteristic equation linear dde a -1 b 0.5 delay 2",
            "stability heuristic linear dde a -2 b 0.5 delay 1",
            "stability heuristic linear dde a -0.5 b 2 delay 1",
            "history constant value 5 from -2 to 0 step 1",
            "interpolate history times 0 1 2 values 10 20 30 query 1.5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "delay differential equations",
            "delay differential equation",
            "dde",
            "method of steps",
            "history function",
            "constant delay",
            "retarded dde",
            "neutral dde",
            "distributed delay",
            "delay state",
            "delayed logistic",
            "linear dde",
            "characteristic equation",
            "delay feedback",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DelayDifferentialEquationsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "classify dde"):
            return DelayDifferentialEquationsProblem(
                kind="classify_dde",
                raw_query=raw,
                data={"classification": self._detect_dde_class(q)},
            ).__dict__

        if self._mentions(q, "delay state"):
            return DelayDifferentialEquationsProblem(
                kind="delay_state_time",
                raw_query=raw,
                data={
                    "time": self._extract_number_after(q, ("time", "t")),
                    "delay": self._extract_positive_number_after(q, ("delay", "tau")),
                },
            ).__dict__

        if self._mentions(q, "dde euler linear"):
            return DelayDifferentialEquationsProblem(
                kind="euler_linear_dde",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "delay": self._extract_positive_number_after(q, ("delay", "tau")),
                    "history": self._extract_number_after(q, ("history",)),
                    "t_end": self._extract_positive_number_after(q, ("t_end", "end")),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "dde euler feedback"):
            return DelayDifferentialEquationsProblem(
                kind="euler_feedback_dde",
                raw_query=raw,
                data={
                    "gain": self._extract_number_after(q, ("gain",)),
                    "delay": self._extract_positive_number_after(q, ("delay", "tau")),
                    "history": self._extract_number_after(q, ("history",)),
                    "t_end": self._extract_positive_number_after(q, ("t_end", "end")),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "delayed logistic step"):
            return DelayDifferentialEquationsProblem(
                kind="delayed_logistic_step",
                raw_query=raw,
                data={
                    "r": self._extract_number_after(q, ("r",)),
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "y": self._extract_number_after(q, ("y",)),
                    "y_delay": self._extract_number_after(q, ("y_delay", "delay_value")),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "linear dde derivative"):
            return DelayDifferentialEquationsProblem(
                kind="linear_dde_derivative",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "y": self._extract_number_after(q, ("y",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "y_delay": self._extract_number_after(q, ("y_delay", "delay_value")),
                },
            ).__dict__

        if self._mentions(q, "linear equilibrium"):
            return DelayDifferentialEquationsProblem(
                kind="linear_equilibrium",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            ).__dict__

        if self._mentions(q, "characteristic equation"):
            return DelayDifferentialEquationsProblem(
                kind="linear_characteristic_equation",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "delay": self._extract_positive_number_after(q, ("delay", "tau")),
                },
            ).__dict__

        if self._mentions(q, "stability heuristic"):
            return DelayDifferentialEquationsProblem(
                kind="linear_stability_heuristic",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "delay": self._extract_positive_number_after(q, ("delay", "tau")),
                },
            ).__dict__

        if self._mentions(q, "history constant"):
            return DelayDifferentialEquationsProblem(
                kind="constant_history_table",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value",)),
                    "start": self._extract_number_after(q, ("from", "start")),
                    "end": self._extract_number_after(q, ("to", "end")),
                    "step": self._extract_positive_number_after(q, ("step", "h")),
                },
            ).__dict__

        if self._mentions(q, "interpolate history"):
            return DelayDifferentialEquationsProblem(
                kind="linear_interpolate_history",
                raw_query=raw,
                data={
                    "times": self._extract_vector_after(q, "times"),
                    "values": self._extract_vector_after(q, "values"),
                    "query": self._extract_number_after(q, ("query", "time", "t")),
                },
            ).__dict__

        raise ValueError("Could not parse delay differential equations query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "classify_dde": self._solve_classify_dde,
            "delay_state_time": self._solve_delay_state_time,
            "euler_linear_dde": self._solve_euler_linear_dde,
            "euler_feedback_dde": self._solve_euler_feedback_dde,
            "delayed_logistic_step": self._solve_delayed_logistic_step,
            "linear_dde_derivative": self._solve_linear_dde_derivative,
            "linear_equilibrium": self._solve_linear_equilibrium,
            "linear_characteristic_equation": self._solve_characteristic_equation,
            "linear_stability_heuristic": self._solve_stability_heuristic,
            "constant_history_table": self._solve_constant_history_table,
            "linear_interpolate_history": self._solve_linear_interpolate_history,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown delay differential equations kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, DelayDifferentialEquationsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DelayDifferentialEquationsAnswer):
            return f"Delay differential equations result: {answer}"

        lines = [
            "Delay Differential Equations Expert Decision",
            "-------------------------------------------",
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

    def _solve_definition(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("delay_differential_equations"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_classify_dde(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        classification = p.data["classification"]
        answer = self._answer(
            "classify_dde",
            "Classified the delay differential equation type from wording.",
            {"classification": classification},
            0.90,
        )
        return answer, [Step("Detect DDE class from query terms", classification)]

    def _solve_delay_state_time(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        delayed_time = p.data["time"] - p.data["delay"]
        answer = self._answer("delay_state_time", "Computed delayed evaluation time t-tau.", {"delayed_time": delayed_time}, 0.99)
        return answer, [Step("Subtract delay from current time", str(delayed_time))]

    def _solve_euler_linear_dde(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        trace = self._simulate_scalar_dde(
            derivative=lambda _t, y, y_delay: p.data["a"] * y + p.data["b"] * y_delay,
            history=p.data["history"],
            delay=p.data["delay"],
            t_end=p.data["t_end"],
            h=p.data["h"],
        )
        answer = self._answer(
            "euler_linear_dde",
            "Simulated scalar linear DDE y'(t)=a*y(t)+b*y(t-tau) with Euler method.",
            {"final_time": trace[-1]["t"], "final_value": trace[-1]["y"], "trace": trace},
            0.94,
        )
        return answer, [Step("Euler-step scalar delayed linear model", f"final={trace[-1]}")]

    def _solve_euler_feedback_dde(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        trace = self._simulate_scalar_dde(
            derivative=lambda _t, _y, y_delay: p.data["gain"] * y_delay,
            history=p.data["history"],
            delay=p.data["delay"],
            t_end=p.data["t_end"],
            h=p.data["h"],
        )
        answer = self._answer(
            "euler_feedback_dde",
            "Simulated delayed feedback DDE y'(t)=gain*y(t-tau) with Euler method.",
            {"final_time": trace[-1]["t"], "final_value": trace[-1]["y"], "trace": trace},
            0.93,
        )
        return answer, [Step("Euler-step delayed feedback model", f"final={trace[-1]}")]

    def _solve_delayed_logistic_step(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        derivative = p.data["r"] * p.data["y"] * (1 - p.data["y_delay"] / p.data["k"])
        next_y = p.data["y"] + p.data["h"] * derivative
        answer = self._answer(
            "delayed_logistic_step",
            "Computed one Euler step for delayed logistic equation y'=r*y(t)*(1-y(t-tau)/K).",
            {"derivative": derivative, "next_y": next_y},
            0.98,
        )
        return answer, [Step("Evaluate delayed logistic derivative then Euler update", str(next_y))]

    def _solve_linear_dde_derivative(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        derivative = p.data["a"] * p.data["y"] + p.data["b"] * p.data["y_delay"]
        answer = self._answer("linear_dde_derivative", "Computed derivative for y'=a*y(t)+b*y(t-tau).", {"derivative": derivative}, 0.99)
        return answer, [Step("Use a*y + b*y_delay", str(derivative))]

    def _solve_linear_equilibrium(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        if abs(p.data["a"] + p.data["b"]) <= self.EPSILON:
            eq = "any constant"
        else:
            eq = 0.0
        answer = self._answer("linear_equilibrium", "Computed equilibrium condition for linear homogeneous DDE.", {"equilibrium": eq}, 0.97)
        return answer, [Step("Set y'=0 and solve (a+b)*y*=0", str(eq))]

    def _solve_characteristic_equation(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        equation = f"lambda - ({p.data['a']}) - ({p.data['b']})*exp(-lambda*{p.data['delay']}) = 0"
        answer = self._answer("linear_characteristic_equation", "Built characteristic equation for y'=a*y(t)+b*y(t-tau).", {"equation": equation}, 0.97)
        return answer, [Step("Substitute y=e^(lambda*t)", equation)]

    def _solve_stability_heuristic(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        tau = p.data["delay"]
        margin = -a - abs(b)

        if margin > 0:
            risk = "low"
        elif -a > 0 and tau * abs(b) < 1:
            risk = "moderate"
        else:
            risk = "high"

        answer = self._answer(
            "linear_stability_heuristic",
            "Estimated qualitative stability risk from linear DDE coefficients and delay.",
            {"risk": risk, "margin": margin, "delay": tau},
            0.78,
        )
        return answer, [Step("Apply conservative coefficient-based heuristic", risk)]

    def _solve_constant_history_table(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        start = p.data["start"]
        end = p.data["end"]
        step = p.data["step"]
        value = p.data["value"]

        if end < start:
            raise ValueError("history end must be >= start.")

        times: list[float] = []
        current = start
        while current <= end + 1e-12:
            times.append(round(current, 12))
            current += step
        values = [value for _ in times]

        answer = self._answer(
            "constant_history_table",
            "Built constant history table over requested interval.",
            {"times": times, "values": values},
            0.99,
        )
        return answer, [Step("Sample constant function on uniform grid", f"{len(times)} samples")]

    def _solve_linear_interpolate_history(self, p: DelayDifferentialEquationsProblem) -> tuple[DelayDifferentialEquationsAnswer, list[Step]]:
        interpolated = self._interpolate(p.data["times"], p.data["values"], p.data["query"])
        answer = self._answer(
            "linear_interpolate_history",
            "Interpolated delayed/history state using linear interpolation.",
            {"interpolated": interpolated},
            0.98,
        )
        return answer, [Step("Locate bracketing time samples and interpolate linearly", str(interpolated))]

    def _expected_value(self, p: DelayDifferentialEquationsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["delay_differential_equations"])}

        if p.kind == "classify_dde":
            return {"key": "classification", "value": d["classification"]}

        if p.kind == "delay_state_time":
            return {"key": "delayed_time", "value": d["time"] - d["delay"]}

        if p.kind == "delayed_logistic_step":
            derivative = d["r"] * d["y"] * (1 - d["y_delay"] / d["k"])
            return {"key": "next_y", "value": d["y"] + d["h"] * derivative}

        if p.kind == "linear_dde_derivative":
            return {"key": "derivative", "value": d["a"] * d["y"] + d["b"] * d["y_delay"]}

        if p.kind == "linear_equilibrium":
            value = "any constant" if abs(d["a"] + d["b"]) <= self.EPSILON else 0.0
            return {"key": "equilibrium", "value": value}

        if p.kind == "linear_characteristic_equation":
            eq = f"lambda - ({d['a']}) - ({d['b']})*exp(-lambda*{d['delay']}) = 0"
            return {"key": "equation", "value": eq}

        if p.kind == "linear_stability_heuristic":
            margin = -d["a"] - abs(d["b"])
            if margin > 0:
                risk = "low"
            elif -d["a"] > 0 and d["delay"] * abs(d["b"]) < 1:
                risk = "moderate"
            else:
                risk = "high"
            return {"key": "risk", "value": risk}

        if p.kind == "constant_history_table":
            start = d["start"]
            end = d["end"]
            step = d["step"]
            times: list[float] = []
            current = start
            while current <= end + 1e-12:
                times.append(round(current, 12))
                current += step
            return {"key": "times", "value": times}

        if p.kind == "linear_interpolate_history":
            return {"key": "interpolated", "value": self._interpolate(d["times"], d["values"], d["query"]) }

        if p.kind == "euler_linear_dde":
            trace = self._simulate_scalar_dde(
                derivative=lambda _t, y, y_delay: d["a"] * y + d["b"] * y_delay,
                history=d["history"],
                delay=d["delay"],
                t_end=d["t_end"],
                h=d["h"],
            )
            return {"key": "final_value", "value": trace[-1]["y"]}

        if p.kind == "euler_feedback_dde":
            trace = self._simulate_scalar_dde(
                derivative=lambda _t, _y, y_delay: d["gain"] * y_delay,
                history=d["history"],
                delay=d["delay"],
                t_end=d["t_end"],
                h=d["h"],
            )
            return {"key": "final_value", "value": trace[-1]["y"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DelayDifferentialEquationsAnswer:
        return DelayDifferentialEquationsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Scalar real-valued DDEs are assumed unless stated otherwise.",
                "Delay is constant and positive unless stated otherwise.",
                "History function is defined for times before the initial time.",
                "Euler simulations are educational baseline approximations, not high-accuracy solvers.",
                "Stability heuristics do not replace characteristic-root or Lyapunov analysis.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Runge-Kutta DDE integration, method-of-steps implementation, state-dependent delays, neutral DDEs, distributed delays, or characteristic-root solvers."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DelayDifferentialEquationsProblem:
        if isinstance(problem, DelayDifferentialEquationsProblem):
            return problem
        return DelayDifferentialEquationsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _simulate_scalar_dde(
        self,
        derivative: Callable[[float, float, float], float],
        history: float,
        delay: float,
        t_end: float,
        h: float,
    ) -> list[dict[str, float]]:
        if t_end <= 0 or h <= 0:
            raise ValueError("t_end and h must be positive.")

        times = [0.0]
        values = [history]
        trace: list[dict[str, float]] = [{"t": 0.0, "y": history}]

        n_steps = int(round(t_end / h))
        for step in range(n_steps):
            t = times[-1]
            y = values[-1]
            delayed_t = t - delay

            if delayed_t <= 0:
                y_delay = history
            else:
                y_delay = self._interpolate(times, values, delayed_t)

            dydt = derivative(t, y, y_delay)
            y_next = y + h * dydt
            t_next = round((step + 1) * h, 12)

            times.append(t_next)
            values.append(y_next)
            trace.append({"t": t_next, "y": y_next})

        return trace

    @staticmethod
    def _interpolate(times: list[float], values: list[float], query: float) -> float:
        if len(times) != len(values):
            raise ValueError("times and values must have the same length.")
        if not times:
            raise ValueError("times and values cannot be empty.")
        if query < times[0] - 1e-12 or query > times[-1] + 1e-12:
            raise ValueError("query is outside interpolation range.")

        if math.isclose(query, times[0], rel_tol=1e-12, abs_tol=1e-12):
            return values[0]

        for i in range(len(times) - 1):
            t0, t1 = times[i], times[i + 1]
            if t0 - 1e-12 <= query <= t1 + 1e-12:
                if math.isclose(t1, t0, rel_tol=1e-12, abs_tol=1e-12):
                    return values[i]
                frac = (query - t0) / (t1 - t0)
                return values[i] + frac * (values[i + 1] - values[i])

        return values[-1]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("delay-differential", "delay differential")
            .replace("state-dependent", "state dependent")
            .replace("method-of-steps", "method of steps")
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
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        pattern = rf"\b{re.escape(phrase)}\b\s+(.*?)(?=(\b(?:times|values|query)\b\s|$))"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = match.group(1)
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No vector values found after {phrase}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "delay differential equations": "delay_differential_equations",
            "delay differential equation": "delay_differential_equations",
            "method of steps": "method_of_steps",
            "history function": "history_function",
            "constant delay": "constant_delay",
            "retarded": "retarded_dde",
            "neutral": "neutral_dde",
            "distributed": "distributed_delay",
            "characteristic": "characteristic_equation",
            "stability": "dde_stability",
            "delayed logistic": "delayed_logistic_equation",
            "delay feedback": "delay_feedback",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "delay_differential_equations"

    @staticmethod
    def _detect_dde_class(query: str) -> str:
        if "neutral" in query:
            return "neutral DDE"
        if "distributed" in query:
            return "distributed-delay DDE"
        if "state dependent" in query:
            return "state-dependent delay DDE"
        if "retarded" in query:
            return "retarded DDE"
        return "constant-delay retarded DDE"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-9) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        return cls._close(actual, expected, tol)
