"""Complex Analysis Expert Agent.

Complete complex-analysis reasoning subsystem.

Handles:
- complex numbers
- modulus and argument
- polar form
- Euler form
- complex conjugates
- powers and roots
- Cauchy-Riemann checks
- holomorphic concept checks
- complex derivatives
- contour integral basics
- Cauchy integral formula basics
- residues
- poles
- removable singularities
- Laurent series basics
- Taylor series basics
- conformal map concepts
"""

from __future__ import annotations

import cmath
import math
import re
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ComplexAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ComplexAnalysisAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ComplexAnalysisExpert(ExpertModule):
    name = "complex_analysis"
    description = (
        "Complex analysis expert for complex numbers, modulus, argument, polar form, "
        "Euler form, conjugates, roots, Cauchy-Riemann equations, holomorphic functions, "
        "complex derivatives, contour integrals, residues, poles, singularities, "
        "Taylor/Laurent series, and conformal maps."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define complex analysis",
            "define holomorphic",
            "define residue",
            "modulus real 3 imag 4",
            "argument real 1 imag 1",
            "polar form real 3 imag 4",
            "euler form real 0 imag 1",
            "conjugate real 3 imag -4",
            "complex multiply z1 1 2 z2 3 4",
            "complex divide z1 1 2 z2 3 4",
            "complex power real 1 imag 1 n 3",
            "roots real 1 imag 0 n 3",
            "cauchy riemann u x^2-y^2 v 2*x*y",
            "complex derivative z^3",
            "residue function 1/(z-2) point 2",
            "residue function sin(z)/z point 0",
            "pole order function 1/(z-2)^3 point 2",
            "singularity type function sin(z)/z point 0",
            "taylor series exp(z) around 0 order 4",
            "laurent series 1/(z*(z-1)) around 0 order 3",
            "cauchy integral value function 1 point 0 radius 1",
            "conformal map derivative z^2 point 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "complex analysis",
            "complex number",
            "modulus",
            "argument",
            "polar form",
            "euler form",
            "conjugate",
            "complex multiply",
            "complex divide",
            "complex power",
            "roots",
            "cauchy riemann",
            "holomorphic",
            "analytic function",
            "complex derivative",
            "contour integral",
            "cauchy integral",
            "residue",
            "pole",
            "singularity",
            "removable",
            "laurent",
            "taylor series",
            "conformal",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ComplexAnalysisProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "modulus"):
            return ComplexAnalysisProblem(
                kind="modulus",
                raw_query=raw,
                data=self._extract_complex_parts(q),
            ).__dict__

        if self._mentions(q, "argument"):
            return ComplexAnalysisProblem(
                kind="argument",
                raw_query=raw,
                data=self._extract_complex_parts(q),
            ).__dict__

        if self._mentions(q, "polar form"):
            return ComplexAnalysisProblem(
                kind="polar_form",
                raw_query=raw,
                data=self._extract_complex_parts(q),
            ).__dict__

        if self._mentions(q, "euler form"):
            return ComplexAnalysisProblem(
                kind="euler_form",
                raw_query=raw,
                data=self._extract_complex_parts(q),
            ).__dict__

        if self._mentions(q, "conjugate"):
            return ComplexAnalysisProblem(
                kind="conjugate",
                raw_query=raw,
                data=self._extract_complex_parts(q),
            ).__dict__

        if self._mentions(q, "complex multiply"):
            return ComplexAnalysisProblem(
                kind="complex_multiply",
                raw_query=raw,
                data=self._extract_two_complex_numbers(q),
            ).__dict__

        if self._mentions(q, "complex divide"):
            return ComplexAnalysisProblem(
                kind="complex_divide",
                raw_query=raw,
                data=self._extract_two_complex_numbers(q),
            ).__dict__

        if self._mentions(q, "complex power"):
            return ComplexAnalysisProblem(
                kind="complex_power",
                raw_query=raw,
                data={**self._extract_complex_parts(q), "n": int(self._extract_number_after(q, ("n", "power")))},
            ).__dict__

        if self._mentions(q, "roots"):
            return ComplexAnalysisProblem(
                kind="complex_roots",
                raw_query=raw,
                data={**self._extract_complex_parts(q), "n": int(self._extract_number_after(q, ("n", "roots")))},
            ).__dict__

        if self._mentions(q, "cauchy riemann"):
            return ComplexAnalysisProblem(
                kind="cauchy_riemann_check",
                raw_query=raw,
                data={
                    "u": self._extract_expression_between(raw, "u", "v"),
                    "v": self._extract_expression_after(raw, ("v",)),
                },
            ).__dict__

        if self._mentions(q, "complex derivative"):
            expr = self._extract_expression_after(raw, ("complex derivative",))
            return ComplexAnalysisProblem(
                kind="complex_derivative",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "residue"):
            return ComplexAnalysisProblem(
                kind="residue",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "function", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        if self._mentions(q, "pole order"):
            return ComplexAnalysisProblem(
                kind="pole_order",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "function", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        if self._mentions(q, "singularity type"):
            return ComplexAnalysisProblem(
                kind="singularity_type",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "function", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        if self._mentions(q, "taylor series"):
            return ComplexAnalysisProblem(
                kind="taylor_series",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "taylor series", "around"),
                    "center": self._extract_number_after(q, ("around", "center"), default=0.0),
                    "order": int(self._extract_number_after(q, ("order",), default=4)),
                },
            ).__dict__

        if self._mentions(q, "laurent series"):
            return ComplexAnalysisProblem(
                kind="laurent_series",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "laurent series", "around"),
                    "center": self._extract_number_after(q, ("around", "center"), default=0.0),
                    "order": int(self._extract_number_after(q, ("order",), default=4)),
                },
            ).__dict__

        if self._mentions(q, "cauchy integral value"):
            return ComplexAnalysisProblem(
                kind="cauchy_integral_basic",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "function", "point"),
                    "point": self._extract_number_after(q, ("point",), default=0.0),
                    "radius": self._extract_number_after(q, ("radius",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "conformal map"):
            return ComplexAnalysisProblem(
                kind="conformal_map_derivative",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "derivative", "point"),
                    "point": self._extract_number_after(q, ("point", "at")),
                },
            ).__dict__

        raise ValueError("Could not parse complex analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "modulus": self._solve_modulus,
            "argument": self._solve_argument,
            "polar_form": self._solve_polar_form,
            "euler_form": self._solve_euler_form,
            "conjugate": self._solve_conjugate,
            "complex_multiply": self._solve_complex_multiply,
            "complex_divide": self._solve_complex_divide,
            "complex_power": self._solve_complex_power,
            "complex_roots": self._solve_complex_roots,
            "cauchy_riemann_check": self._solve_cauchy_riemann,
            "complex_derivative": self._solve_complex_derivative,
            "residue": self._solve_residue,
            "pole_order": self._solve_pole_order,
            "singularity_type": self._solve_singularity_type,
            "taylor_series": self._solve_taylor_series,
            "laurent_series": self._solve_laurent_series,
            "cauchy_integral_basic": self._solve_cauchy_integral_basic,
            "conformal_map_derivative": self._solve_conformal_map_derivative,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown complex analysis kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ComplexAnalysisAnswer):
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
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ComplexAnalysisAnswer):
            return f"Complex analysis result: {answer}"

        lines = [
            "Complex Analysis Expert Decision",
            "--------------------------------",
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

    def _solve_definition(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("complex_analysis"))

        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_modulus(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        value = abs(z)

        answer = self._answer(
            "modulus",
            "Computed complex modulus.",
            {"z": self._format_complex(z), "modulus": value},
            0.99,
        )
        return answer, [Step("Use |z|=sqrt(a^2+b^2)", str(value))]

    def _solve_argument(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        value = cmath.phase(z)

        answer = self._answer(
            "argument",
            "Computed principal argument in radians.",
            {"z": self._format_complex(z), "argument": value},
            0.99,
        )
        return answer, [Step("Use atan2(imag, real)", str(value))]

    def _solve_polar_form(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        r = abs(z)
        theta = cmath.phase(z)

        answer = self._answer(
            "polar_form",
            "Computed polar form z = r(cos theta + i sin theta).",
            {
                "z": self._format_complex(z),
                "r": r,
                "theta": theta,
                "polar_form": f"{r}*(cos({theta}) + i*sin({theta}))",
            },
            0.99,
        )
        return answer, [Step("Compute radius and angle", f"r={r}, theta={theta}")]

    def _solve_euler_form(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        r = abs(z)
        theta = cmath.phase(z)

        answer = self._answer(
            "euler_form",
            "Computed Euler form z = r*e^(i*theta).",
            {
                "z": self._format_complex(z),
                "r": r,
                "theta": theta,
                "euler_form": f"{r}*e^(i*{theta})",
            },
            0.99,
        )
        return answer, [Step("Use Euler formula", f"{r}*e^(i*{theta})")]

    def _solve_conjugate(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        conjugate = z.conjugate()

        answer = self._answer(
            "conjugate",
            "Computed complex conjugate.",
            {"z": self._format_complex(z), "conjugate": self._format_complex(conjugate)},
            0.99,
        )
        return answer, [Step("Flip sign of imaginary part", str(self._format_complex(conjugate)))]

    def _solve_complex_multiply(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z1 = complex(p.data["z1_real"], p.data["z1_imag"])
        z2 = complex(p.data["z2_real"], p.data["z2_imag"])
        product = z1 * z2

        answer = self._answer(
            "complex_multiply",
            "Multiplied two complex numbers.",
            {
                "z1": self._format_complex(z1),
                "z2": self._format_complex(z2),
                "product": self._format_complex(product),
            },
            0.99,
        )
        return answer, [Step("Use distributive multiplication", str(self._format_complex(product)))]

    def _solve_complex_divide(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z1 = complex(p.data["z1_real"], p.data["z1_imag"])
        z2 = complex(p.data["z2_real"], p.data["z2_imag"])
        if z2 == 0:
            raise ZeroDivisionError("Cannot divide by zero complex number.")
        quotient = z1 / z2

        answer = self._answer(
            "complex_divide",
            "Divided two complex numbers.",
            {
                "z1": self._format_complex(z1),
                "z2": self._format_complex(z2),
                "quotient": self._format_complex(quotient),
            },
            0.99,
        )
        return answer, [Step("Multiply by conjugate / use complex division", str(self._format_complex(quotient)))]

    def _solve_complex_power(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        n = int(p.data["n"])
        value = z ** n

        answer = self._answer(
            "complex_power",
            "Raised complex number to integer power.",
            {"z": self._format_complex(z), "n": n, "power": self._format_complex(value)},
            0.99,
        )
        return answer, [Step("Apply complex exponentiation", str(self._format_complex(value)))]

    def _solve_complex_roots(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        n = int(p.data["n"])
        if n <= 0:
            raise ValueError("Root index n must be positive.")

        r = abs(z)
        theta = cmath.phase(z)
        roots = []
        for k in range(n):
            root_r = r ** (1 / n)
            root_theta = (theta + 2 * math.pi * k) / n
            root = root_r * complex(math.cos(root_theta), math.sin(root_theta))
            roots.append(self._format_complex(root))

        answer = self._answer(
            "complex_roots",
            "Computed all nth roots using polar form.",
            {"z": self._format_complex(z), "n": n, "roots": roots},
            0.99,
        )
        return answer, [Step("Use De Moivre root formula", str(roots))]

    def _solve_cauchy_riemann(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        x, y = sp.symbols("x y")
        u = self._to_expr_xy(p.data["u"])
        v = self._to_expr_xy(p.data["v"])

        ux = sp.diff(u, x)
        uy = sp.diff(u, y)
        vx = sp.diff(v, x)
        vy = sp.diff(v, y)

        cr1 = sp.simplify(ux - vy)
        cr2 = sp.simplify(uy + vx)
        satisfies = cr1 == 0 and cr2 == 0

        answer = self._answer(
            "cauchy_riemann",
            "Checked Cauchy-Riemann equations u_x=v_y and u_y=-v_x.",
            {
                "u": str(u),
                "v": str(v),
                "u_x": str(ux),
                "u_y": str(uy),
                "v_x": str(vx),
                "v_y": str(vy),
                "satisfies_cauchy_riemann": satisfies,
            },
            0.97,
        )
        return answer, [Step("Compute partial derivatives", f"CR satisfied={satisfies}")]

    def _solve_complex_derivative(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = sp.Symbol("z")
        expr = self._to_expr_z(p.data["expr"])
        derivative = sp.diff(expr, z)

        answer = self._answer(
            "complex_derivative",
            "Computed symbolic complex derivative with respect to z.",
            {"expression": str(expr), "derivative": str(derivative)},
            0.99,
        )
        return answer, [Step("Differentiate with respect to z", str(derivative))]

    def _solve_residue(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = sp.Symbol("z")
        expr = self._to_expr_z(p.data["expr"])
        point = p.data["point"]
        residue = sp.residue(expr, z, point)

        answer = self._answer(
            "residue",
            "Computed residue at the specified point.",
            {"expression": str(expr), "point": point, "residue": str(residue)},
            0.97,
        )
        return answer, [Step("Extract coefficient of (z-z0)^-1", str(residue))]

    def _solve_pole_order(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = sp.Symbol("z")
        expr = self._to_expr_z(p.data["expr"])
        point = p.data["point"]
        order = self._pole_order(expr, z, point)

        answer = self._answer(
            "pole_order",
            "Estimated pole order at the specified point.",
            {"expression": str(expr), "point": point, "pole_order": order},
            0.92,
        )
        return answer, [Step("Find smallest k where (z-z0)^k f(z) has finite nonzero limit", str(order))]

    def _solve_singularity_type(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = sp.Symbol("z")
        expr = self._to_expr_z(p.data["expr"])
        point = p.data["point"]
        order = self._pole_order(expr, z, point)

        if order == 0:
            singularity = "removable or regular"
        elif order > 0:
            singularity = f"pole of order {order}"
        else:
            singularity = "essential or not classified by this finite-order test"

        answer = self._answer(
            "singularity_type",
            "Classified singularity using finite pole-order/removable test.",
            {"expression": str(expr), "point": point, "singularity_type": singularity, "pole_order": order},
            0.90,
        )
        return answer, [Step("Classify by pole-order test", singularity)]

    def _solve_taylor_series(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = sp.Symbol("z")
        expr = self._to_expr_z(p.data["expr"])
        center = p.data["center"]
        order = int(p.data["order"])
        series = sp.series(expr, z, center, order + 1).removeO()

        answer = self._answer(
            "taylor_series",
            "Computed Taylor series polynomial around center.",
            {"expression": str(expr), "center": center, "order": order, "series": str(series)},
            0.97,
        )
        return answer, [Step("Expand analytic function around center", str(series))]

    def _solve_laurent_series(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = sp.Symbol("z")
        expr = self._to_expr_z(p.data["expr"])
        center = p.data["center"]
        order = int(p.data["order"])
        series = sp.series(expr, z, center, order).removeO()

        answer = self._answer(
            "laurent_series",
            "Computed local Laurent/Taylor-style series around center.",
            {"expression": str(expr), "center": center, "order": order, "series": str(series)},
            0.93,
        )
        return answer, [Step("Compute local series expansion", str(series))]

    def _solve_cauchy_integral_basic(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = sp.Symbol("z")
        expr = self._to_expr_z(p.data["expr"])
        point = p.data["point"]
        value = 2 * sp.pi * sp.I * expr.subs(z, point)

        answer = self._answer(
            "cauchy_integral_formula",
            "Computed contour integral using Cauchy integral formula for f(z)/(z-a).",
            {"function": str(expr), "point": point, "integral_value": str(value)},
            0.93,
        )
        return answer, [Step("Apply Cauchy integral formula", str(value))]

    def _solve_conformal_map_derivative(self, p: ComplexAnalysisProblem) -> tuple[ComplexAnalysisAnswer, list[Step]]:
        z = sp.Symbol("z")
        expr = self._to_expr_z(p.data["expr"])
        point = p.data["point"]
        derivative = sp.diff(expr, z)
        derivative_value = sp.simplify(derivative.subs(z, point))
        locally_conformal = derivative_value != 0

        answer = self._answer(
            "conformal_map",
            "Checked local conformality using nonzero complex derivative.",
            {
                "function": str(expr),
                "point": point,
                "derivative": str(derivative),
                "derivative_at_point": str(derivative_value),
                "locally_conformal": bool(locally_conformal),
            },
            0.94,
        )
        return answer, [Step("Check f'(z0) != 0", str(locally_conformal))]

    def _expected_value(self, p: ComplexAnalysisProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "modulus":
            return {"key": "modulus", "value": abs(complex(d["real"], d["imag"]))}

        if p.kind == "argument":
            return {"key": "argument", "value": cmath.phase(complex(d["real"], d["imag"]))}

        if p.kind == "conjugate":
            return {"key": "conjugate", "value": self._format_complex(complex(d["real"], d["imag"]).conjugate())}

        if p.kind == "complex_multiply":
            z1 = complex(d["z1_real"], d["z1_imag"])
            z2 = complex(d["z2_real"], d["z2_imag"])
            return {"key": "product", "value": self._format_complex(z1 * z2)}

        if p.kind == "complex_divide":
            z1 = complex(d["z1_real"], d["z1_imag"])
            z2 = complex(d["z2_real"], d["z2_imag"])
            return {"key": "quotient", "value": self._format_complex(z1 / z2)}

        if p.kind == "complex_power":
            z = complex(d["real"], d["imag"])
            return {"key": "power", "value": self._format_complex(z ** d["n"])}

        if p.kind == "complex_derivative":
            z = sp.Symbol("z")
            return {"key": "derivative", "value": str(sp.diff(self._to_expr_z(d["expr"]), z))}

        if p.kind == "residue":
            z = sp.Symbol("z")
            return {"key": "residue", "value": str(sp.residue(self._to_expr_z(d["expr"]), z, d["point"]))}

        if p.kind == "taylor_series":
            z = sp.Symbol("z")
            value = sp.series(self._to_expr_z(d["expr"]), z, d["center"], d["order"] + 1).removeO()
            return {"key": "series", "value": str(value)}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ComplexAnalysisAnswer:
        return ComplexAnalysisAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Complex variable is z unless real coordinates x,y are explicitly used.",
                "Symbolic computations use SymPy.",
                "Contour orientation is assumed positive/counterclockwise when using Cauchy integral formula.",
                "Series calculations are local expansions around the requested center.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for contour integration, residue theorem, conformal mapping, branch cuts, or analytic continuation."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ComplexAnalysisProblem:
        if isinstance(problem, ComplexAnalysisProblem):
            return problem
        return ComplexAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr_z(self, expression: str) -> sp.Expr:
        z = sp.Symbol("z")
        local_dict = {"z": z, "i": sp.I, "I": sp.I}
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _to_expr_xy(self, expression: str) -> sp.Expr:
        x, y = sp.symbols("x y")
        local_dict = {"x": x, "y": y, "i": sp.I, "I": sp.I}
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _pole_order(expr: sp.Expr, z: sp.Symbol, point: float, max_order: int = 12) -> int:
        finite_limit = sp.limit(expr, z, point)
        if finite_limit not in (sp.oo, -sp.oo, sp.zoo):
            return 0

        for order in range(1, max_order + 1):
            test = sp.limit((z - point) ** order * expr, z, point)
            if test not in (0, sp.oo, -sp.oo, sp.zoo):
                return order

        return -1

    @staticmethod
    def _format_complex(z: complex) -> dict[str, float]:
        real = 0.0 if abs(z.real) < 1e-12 else z.real
        imag = 0.0 if abs(z.imag) < 1e-12 else z.imag
        return {"real": real, "imag": imag}

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("cauchy-riemann", "cauchy riemann")
            .replace("complex-analysis", "complex analysis")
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

    def _extract_complex_parts(self, query: str) -> dict[str, float]:
        return {
            "real": self._extract_number_after(query, ("real", "re"), default=0.0),
            "imag": self._extract_number_after(query, ("imag", "imaginary", "im"), default=0.0),
        }

    def _extract_two_complex_numbers(self, query: str) -> dict[str, float]:
        z1 = re.search(
            r"\bz1\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
            query,
        )
        z2 = re.search(
            r"\bz2\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
            query,
        )

        if not z1 or not z2:
            raise ValueError("Expected complex numbers as 'z1 real imag z2 real imag'.")

        return {
            "z1_real": float(z1.group(1)),
            "z1_imag": float(z1.group(2)),
            "z2_real": float(z2.group(1)),
            "z2_imag": float(z2.group(2)),
        }

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        low = raw.lower()
        for phrase in sorted(phrases, key=len, reverse=True):
            idx = low.find(phrase.lower())
            if idx != -1:
                result = raw[idx + len(phrase) :]
                break

        result = re.split(
            r"\s+point\s+|\s+around\s+|\s+order\s+|\s+radius\s+",
            result,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        return result.strip(" :")

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        pattern = rf"\b{re.escape(start)}\b\s*(.*?)\s*\b{re.escape(end)}\b"
        match = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            raise ValueError(f"Could not extract expression between {start!r} and {end!r}.")

        return match.group(1).strip(" :")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "complex analysis": "complex_analysis",
            "complex number": "complex_number",
            "modulus": "modulus",
            "argument": "argument",
            "polar form": "polar_form",
            "euler form": "euler_form",
            "cauchy riemann": "cauchy_riemann",
            "holomorphic": "holomorphic",
            "analytic function": "analytic_function",
            "complex derivative": "complex_derivative",
            "contour integral": "contour_integral",
            "cauchy integral": "cauchy_integral_formula",
            "residue": "residue",
            "pole": "pole",
            "singularity": "singularity",
            "laurent": "laurent_series",
            "taylor": "taylor_series",
            "conformal": "conformal_map",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "complex_analysis"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
