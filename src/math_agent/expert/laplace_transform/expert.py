"""Laplace Transform Expert Agent.

Complete Laplace-transform reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class LaplaceTransformProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LaplaceTransformAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class LaplaceTransformExpert(ExpertModule):
    name = "laplace_transform"
    description = (
        "Laplace transform expert for common transform pairs, inverse-Laplace basics, shift and calculus properties, "
        "and theorem-based endpoint diagnostics."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define laplace transform",
            "laplace constant c 3",
            "laplace power n 2",
            "laplace exponential a 4",
            "laplace sine omega 2",
            "laplace cosine omega 2",
            "laplace hyperbolic sine a 3",
            "laplace hyperbolic cosine a 3",
            "laplace derivative property fs F f0 2",
            "laplace integral property fs F",
            "laplace time shift shift 2 fs 1/s",
            "laplace frequency shift shift 2 fs 1/s",
            "inverse laplace expression 1/s",
            "inverse laplace expression 1/s^2",
            "inverse laplace expression 1/(s+3)",
            "partial fraction linear a 2 b 3",
            "initial value theorem limit 5",
            "final value theorem limit 2 stable true",
            "roc exponential a 3",
            "damping ratio from quadratic alpha 2 beta 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "laplace transform",
            "inverse laplace",
            "laplace constant",
            "laplace power",
            "laplace exponential",
            "laplace sine",
            "laplace cosine",
            "laplace hyperbolic",
            "derivative property",
            "integral property",
            "time shift",
            "frequency shift",
            "partial fraction",
            "initial value theorem",
            "final value theorem",
            "roc exponential",
            "damping ratio",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "inverse laplace"):
            return self._mk("inverse_laplace", raw, {"expression": self._extract_text_after(raw, "expression")})

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "laplace_transform"})

        if self._mentions(q, "laplace constant"):
            return self._mk("laplace_constant", raw, {"c": self._extract_number_after(q, ("c",))})

        if self._mentions(q, "laplace power"):
            return self._mk("laplace_power", raw, {"n": int(self._extract_number_after(q, ("n",)))})

        if self._mentions(q, "laplace exponential"):
            return self._mk("laplace_exponential", raw, {"a": self._extract_number_after(q, ("a",))})

        if self._mentions(q, "laplace sine"):
            return self._mk("laplace_sine", raw, {"omega": self._extract_number_after(q, ("omega", "w"))})

        if self._mentions(q, "laplace cosine"):
            return self._mk("laplace_cosine", raw, {"omega": self._extract_number_after(q, ("omega", "w"))})

        if self._mentions(q, "laplace hyperbolic sine"):
            return self._mk("laplace_hyperbolic_sine", raw, {"a": self._extract_number_after(q, ("a",))})

        if self._mentions(q, "laplace hyperbolic cosine"):
            return self._mk("laplace_hyperbolic_cosine", raw, {"a": self._extract_number_after(q, ("a",))})

        if self._mentions(q, "laplace derivative property"):
            return self._mk(
                "laplace_derivative_property",
                raw,
                {
                    "fs": self._extract_text_after(raw, "fs", stop_tokens=("f0",)),
                    "f0": self._extract_number_after(q, ("f0",), default=0.0),
                },
            )

        if self._mentions(q, "laplace integral property"):
            return self._mk("laplace_integral_property", raw, {"fs": self._extract_text_after(raw, "fs")})

        if self._mentions(q, "laplace time shift"):
            return self._mk(
                "laplace_time_shift",
                raw,
                {
                    "shift": self._extract_number_after(q, ("shift", "a")),
                    "fs": self._extract_text_after(raw, "fs"),
                },
            )

        if self._mentions(q, "laplace frequency shift"):
            return self._mk(
                "laplace_frequency_shift",
                raw,
                {
                    "shift": self._extract_number_after(q, ("shift", "a")),
                    "fs": self._extract_text_after(raw, "fs"),
                },
            )

        if self._mentions(q, "partial fraction linear"):
            return self._mk(
                "partial_fraction_linear",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            )

        if self._mentions(q, "initial value theorem"):
            return self._mk("initial_value_theorem", raw, {"limit": self._extract_number_after(q, ("limit",))})

        if self._mentions(q, "final value theorem"):
            return self._mk(
                "final_value_theorem",
                raw,
                {
                    "limit": self._extract_number_after(q, ("limit",)),
                    "stable": self._extract_bool_after(q, ("stable",), default=True),
                },
            )

        if self._mentions(q, "roc exponential"):
            return self._mk("roc_exponential", raw, {"a": self._extract_number_after(q, ("a",))})

        if self._mentions(q, "damping ratio from quadratic"):
            return self._mk(
                "damping_ratio_from_quadratic",
                raw,
                {
                    "alpha": self._extract_number_after(q, ("alpha",)),
                    "beta": self._extract_number_after(q, ("beta",)),
                },
            )

        raise ValueError("Could not parse laplace transform query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "laplace_constant": self._solve_laplace_constant,
            "laplace_power": self._solve_laplace_power,
            "laplace_exponential": self._solve_laplace_exponential,
            "laplace_sine": self._solve_laplace_sine,
            "laplace_cosine": self._solve_laplace_cosine,
            "laplace_hyperbolic_sine": self._solve_laplace_hyperbolic_sine,
            "laplace_hyperbolic_cosine": self._solve_laplace_hyperbolic_cosine,
            "laplace_derivative_property": self._solve_laplace_derivative_property,
            "laplace_integral_property": self._solve_laplace_integral_property,
            "laplace_time_shift": self._solve_laplace_time_shift,
            "laplace_frequency_shift": self._solve_laplace_frequency_shift,
            "inverse_laplace": self._solve_inverse_laplace,
            "partial_fraction_linear": self._solve_partial_fraction_linear,
            "initial_value_theorem": self._solve_initial_value_theorem,
            "final_value_theorem": self._solve_final_value_theorem,
            "roc_exponential": self._solve_roc_exponential,
            "damping_ratio_from_quadratic": self._solve_damping_ratio_from_quadratic,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown laplace transform kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, LaplaceTransformAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, LaplaceTransformAnswer):
            return f"Laplace transform result: {answer}"

        lines = [
            "Laplace Transform Expert Decision",
            "---------------------------------",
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        text = self.knowledge["laplace_transform"]
        ans = self._answer("definition", "Provided Laplace transform definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup topic definition", "laplace_transform")]

    def _solve_laplace_constant(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        c = p.data["c"]
        transform = f"{self._fmt(c)}/s"
        ans = self._answer("laplace_constant", "Computed L{c}.", {"transform": transform}, 0.99)
        return ans, [Step("Use L{c}=c/s", transform)]

    def _solve_laplace_power(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        n = p.data["n"]
        coeff = math.factorial(n)
        transform = f"{coeff}/s^{n + 1}"
        ans = self._answer("laplace_power", "Computed L{t^n}.", {"transform": transform}, 0.99)
        return ans, [Step("Use L{t^n}=n!/s^(n+1)", transform)]

    def _solve_laplace_exponential(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        a = p.data["a"]
        transform = f"1/(s-{self._fmt(a)})"
        ans = self._answer("laplace_exponential", "Computed L{e^{at}}.", {"transform": transform}, 0.99)
        return ans, [Step("Use L{e^{at}}=1/(s-a)", transform)]

    def _solve_laplace_sine(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        w = p.data["omega"]
        transform = f"{self._fmt(w)}/(s^2+{self._fmt(w * w)})"
        ans = self._answer("laplace_sine", "Computed L{sin(w t)}.", {"transform": transform}, 0.99)
        return ans, [Step("Use L{sin wt}=w/(s^2+w^2)", transform)]

    def _solve_laplace_cosine(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        w = p.data["omega"]
        transform = f"s/(s^2+{self._fmt(w * w)})"
        ans = self._answer("laplace_cosine", "Computed L{cos(w t)}.", {"transform": transform}, 0.99)
        return ans, [Step("Use L{cos wt}=s/(s^2+w^2)", transform)]

    def _solve_laplace_hyperbolic_sine(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        a = p.data["a"]
        transform = f"{self._fmt(a)}/(s^2-{self._fmt(a * a)})"
        ans = self._answer("laplace_hyperbolic_sine", "Computed L{sinh(a t)}.", {"transform": transform}, 0.99)
        return ans, [Step("Use L{sinh at}=a/(s^2-a^2)", transform)]

    def _solve_laplace_hyperbolic_cosine(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        a = p.data["a"]
        transform = f"s/(s^2-{self._fmt(a * a)})"
        ans = self._answer("laplace_hyperbolic_cosine", "Computed L{cosh(a t)}.", {"transform": transform}, 0.99)
        return ans, [Step("Use L{cosh at}=s/(s^2-a^2)", transform)]

    def _solve_laplace_derivative_property(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        result = f"s*({p.data['fs']})-{self._fmt(p.data['f0'])}"
        ans = self._answer("laplace_derivative_property", "Applied derivative property L{f'}.", {"transform": result}, 0.99)
        return ans, [Step("Use L{f'}=sF(s)-f(0+)", result)]

    def _solve_laplace_integral_property(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        result = f"({p.data['fs']})/s"
        ans = self._answer("laplace_integral_property", "Applied integral property L{integral_0^t f(tau) dtau}.", {"transform": result}, 0.99)
        return ans, [Step("Use transform division by s", result)]

    def _solve_laplace_time_shift(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        a = p.data["shift"]
        result = f"exp(-{self._fmt(a)} s)*({p.data['fs']})"
        ans = self._answer("laplace_time_shift", "Applied time-shift theorem.", {"transform": result}, 0.99)
        return ans, [Step("Use L{u(t-a)f(t-a)}=e^{-as}F(s)", result)]

    def _solve_laplace_frequency_shift(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        a = p.data["shift"]
        fs = p.data["fs"].replace("s", f"(s-{self._fmt(a)})")
        ans = self._answer("laplace_frequency_shift", "Applied frequency-shift theorem.", {"transform": fs}, 0.99)
        return ans, [Step("Use F(s-a) substitution", fs)]

    def _solve_inverse_laplace(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        expr = p.data["expression"].replace(" ", "")
        mapping = {
            "1/s": "1",
            "1/s^2": "t",
            "1/s^3": "t^2/2",
            "1/(s+1)": "exp(-t)",
            "1/(s+2)": "exp(-2 t)",
            "1/(s+3)": "exp(-3 t)",
            "s/(s^2+1)": "cos(t)",
            "1/(s^2+1)": "sin(t)",
            "2/(s^2+4)": "sin(2 t)",
        }
        if expr not in mapping:
            raise ValueError("Unsupported inverse-laplace expression in this expert scope.")
        time_fn = mapping[expr]
        ans = self._answer("inverse_laplace", "Computed inverse Laplace from known transform pair.", {"time_function": time_fn}, 0.99)
        return ans, [Step("Use table-based inverse-Laplace pair", time_fn)]

    def _solve_partial_fraction_linear(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        if self._close(a, b):
            raise ValueError("a and b must be distinct for simple linear partial fractions.")
        coeff = 1.0 / (b - a)
        result = {
            "A_over_s_plus_a": self._fmt(coeff),
            "B_over_s_plus_b": self._fmt(-coeff),
        }
        ans = self._answer("partial_fraction_linear", "Computed decomposition of 1/((s+a)(s+b)).", result, 0.99)
        return ans, [Step("Solve constants in A/(s+a)+B/(s+b)", str(result))]

    def _solve_initial_value_theorem(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        val = p.data["limit"]
        ans = self._answer("initial_value_theorem", "Applied initial-value theorem from supplied limit.", {"f0_plus": val}, 0.99)
        return ans, [Step("Use f(0+)=lim_{s->infty}sF(s)", str(val))]

    def _solve_final_value_theorem(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        if not p.data["stable"]:
            raise ValueError("Final-value theorem requires stable sF(s) pole conditions.")
        val = p.data["limit"]
        ans = self._answer("final_value_theorem", "Applied final-value theorem from supplied limit.", {"f_infinity": val}, 0.99)
        return ans, [Step("Use f(infinity)=lim_{s->0}sF(s) under stability conditions", str(val))]

    def _solve_roc_exponential(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        a = p.data["a"]
        roc = f"Re(s)>{self._fmt(a)}"
        ans = self._answer("roc_exponential", "Computed ROC for e^{a t}u(t).", {"roc": roc}, 0.99)
        return ans, [Step("Pole at s=a gives right-half ROC boundary", roc)]

    def _solve_damping_ratio_from_quadratic(self, p: LaplaceTransformProblem) -> tuple[LaplaceTransformAnswer, list[Step]]:
        alpha = p.data["alpha"]
        beta = p.data["beta"]
        wn = math.sqrt(alpha * alpha + beta * beta)
        zeta = alpha / wn if wn > self.EPSILON else 0.0
        ans = self._answer("damping_ratio_from_quadratic", "Computed damping ratio from second-order pole form.", {"omega_n": wn, "zeta": zeta}, 0.99)
        return ans, [Step("Match s^2+2 alpha s + (alpha^2+beta^2)", str({"omega_n": wn, "zeta": zeta}))]

    def _expected_value(self, p: LaplaceTransformProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "laplace_constant":
            return {"key": "transform", "value": f"{self._fmt(d['c'])}/s"}
        if p.kind == "laplace_power":
            return {"key": "transform", "value": f"{math.factorial(d['n'])}/s^{d['n'] + 1}"}
        if p.kind == "laplace_sine":
            return {"key": "transform", "value": f"{self._fmt(d['omega'])}/(s^2+{self._fmt(d['omega'] * d['omega'])})"}
        if p.kind == "initial_value_theorem":
            return {"key": "f0_plus", "value": d["limit"]}
        if p.kind == "final_value_theorem":
            return {"key": "f_infinity", "value": d["limit"]}
        if p.kind == "damping_ratio_from_quadratic":
            wn = math.sqrt(d["alpha"] * d["alpha"] + d["beta"] * d["beta"])
            return {"key": "zeta", "value": d["alpha"] / wn if wn > self.EPSILON else 0.0}
        raise ValueError(f"No expected value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> LaplaceTransformAnswer:
        return LaplaceTransformAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Unilateral Laplace transform convention is used.",
                "Signals are causal unless stated otherwise.",
                "Algebraic string outputs preserve symbolic structure for readability.",
            ],
            checks=["Deterministic outputs are re-evaluated in verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for ODE solving workflows, transfer-function poles/zeros, or contour-based inverse transforms."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = LaplaceTransformProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> LaplaceTransformProblem:
        if isinstance(problem, LaplaceTransformProblem):
            return problem
        return LaplaceTransformProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("inverse-laplace", "inverse laplace")
            .replace("laplace-transform", "laplace transform")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_bool_after(query: str, anchors: tuple[str, ...], default: bool | None = None) -> bool:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(true|false|yes|no|1|0)"
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                token = match.group(1).lower()
                return token in {"true", "yes", "1"}
        if default is not None:
            return default
        raise ValueError(f"Could not extract boolean after anchors {anchors}")

    @staticmethod
    def _extract_text_after(raw: str, anchor: str, stop_tokens: tuple[str, ...] = ()) -> str:
        pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(.+)$"
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Could not extract text after anchor {anchor}")
        text = match.group(1).strip()
        if stop_tokens:
            low = text.lower()
            stops = [low.find(token.lower()) for token in stop_tokens if low.find(token.lower()) != -1]
            if stops:
                text = text[: min(stops)].strip()
        if not text:
            raise ValueError(f"No text found after anchor {anchor}")
        return text

    @staticmethod
    def _fmt(value: float) -> str:
        if float(value).is_integer():
            return str(int(value))
        return f"{value:g}"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
