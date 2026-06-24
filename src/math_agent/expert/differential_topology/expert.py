"""Differential Topology Expert Agent.

Complete differential-topology reasoning subsystem.
"""

from __future__ import annotations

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
class DifferentialTopologyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DifferentialTopologyAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DifferentialTopologyExpert(ExpertModule):
    name = "differential_topology"
    description = (
        "Differential topology expert for smooth manifolds, smooth maps, tangent spaces, "
        "Jacobians, immersions, submersions, diffeomorphisms, regular values, transversality, "
        "vector fields, Lie brackets, differential forms, and orientation."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define differential topology",
            "define smooth manifold",
            "define tangent space",
            "define transversality",
            "manifold dimension coordinates 3 constraints 1",
            "level set dimension ambient 3 rank 1",
            "jacobian map functions x^2+y, x-y variables x y",
            "jacobian rank functions x^2+y, x-y variables x y point 1 2",
            "immersion check domain 1 target 2 rank 1",
            "submersion check domain 3 target 2 rank 2",
            "local diffeomorphism check dimension 2 determinant -3",
            "regular value check target_dim 1 rank 1",
            "implicit function dimension variables 3 equations 1 rank 1",
            "preimage dimension manifold_dim 4 target_dim 2 rank 2",
            "transversality dimension dim_a 2 dim_b 2 ambient 3",
            "orientation determinant -2",
            "tangent vector curve x t^2 y t^3 at 2",
            "vector field value p x^2 q x*y point 2 3",
            "lie bracket p1 x q1 y p2 y q2 x variables x y",
            "pullback one form form dx map x u^2 y v variables u v",
            "degree circle map k 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "differential topology",
            "smooth manifold",
            "tangent space",
            "transversality",
            "manifold dimension",
            "level set dimension",
            "jacobian map",
            "jacobian rank",
            "immersion check",
            "submersion check",
            "local diffeomorphism",
            "regular value",
            "implicit function",
            "preimage dimension",
            "orientation determinant",
            "tangent vector curve",
            "vector field value",
            "lie bracket",
            "pullback one form",
            "degree circle map",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DifferentialTopologyProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "manifold dimension"):
            return DifferentialTopologyProblem(
                kind="manifold_dimension_from_constraints",
                raw_query=raw,
                data={
                    "coordinates": int(self._extract_number_after(q, ("coordinates", "ambient"))),
                    "constraints": int(self._extract_number_after(q, ("constraints",))),
                },
            ).__dict__

        if self._mentions(q, "level set dimension"):
            return DifferentialTopologyProblem(
                kind="level_set_dimension",
                raw_query=raw,
                data={
                    "ambient": int(self._extract_number_after(q, ("ambient",))),
                    "rank": int(self._extract_number_after(q, ("rank",))),
                },
            ).__dict__

        if self._mentions(q, "jacobian rank"):
            return DifferentialTopologyProblem(
                kind="jacobian_rank_at_point",
                raw_query=raw,
                data={
                    "functions": self._extract_function_list_between(raw, "functions", "variables"),
                    "variables": self._extract_symbols_after(q, "variables"),
                    "point": self._extract_vector_after(q, "point"),
                },
            ).__dict__

        if self._mentions(q, "jacobian map"):
            return DifferentialTopologyProblem(
                kind="jacobian_matrix",
                raw_query=raw,
                data={
                    "functions": self._extract_function_list_between(raw, "functions", "variables"),
                    "variables": self._extract_symbols_after(q, "variables"),
                },
            ).__dict__

        if self._mentions(q, "immersion check"):
            return DifferentialTopologyProblem(
                kind="immersion_check",
                raw_query=raw,
                data={
                    "domain": int(self._extract_number_after(q, ("domain",))),
                    "target": int(self._extract_number_after(q, ("target",))),
                    "rank": int(self._extract_number_after(q, ("rank",))),
                },
            ).__dict__

        if self._mentions(q, "submersion check"):
            return DifferentialTopologyProblem(
                kind="submersion_check",
                raw_query=raw,
                data={
                    "domain": int(self._extract_number_after(q, ("domain",))),
                    "target": int(self._extract_number_after(q, ("target",))),
                    "rank": int(self._extract_number_after(q, ("rank",))),
                },
            ).__dict__

        if self._mentions(q, "local diffeomorphism check"):
            return DifferentialTopologyProblem(
                kind="local_diffeomorphism_check",
                raw_query=raw,
                data={
                    "dimension": int(self._extract_number_after(q, ("dimension", "dim"))),
                    "determinant": self._extract_number_after(q, ("determinant", "det")),
                },
            ).__dict__

        if self._mentions(q, "regular value check"):
            return DifferentialTopologyProblem(
                kind="regular_value_check",
                raw_query=raw,
                data={
                    "target_dim": int(self._extract_number_after(q, ("target_dim", "target"))),
                    "rank": int(self._extract_number_after(q, ("rank",))),
                },
            ).__dict__

        if self._mentions(q, "implicit function dimension"):
            return DifferentialTopologyProblem(
                kind="implicit_function_dimension",
                raw_query=raw,
                data={
                    "variables": int(self._extract_number_after(q, ("variables",))),
                    "equations": int(self._extract_number_after(q, ("equations",))),
                    "rank": int(self._extract_number_after(q, ("rank",))),
                },
            ).__dict__

        if self._mentions(q, "preimage dimension"):
            return DifferentialTopologyProblem(
                kind="preimage_dimension_regular_value",
                raw_query=raw,
                data={
                    "manifold_dim": int(self._extract_number_after(q, ("manifold_dim", "manifold"))),
                    "target_dim": int(self._extract_number_after(q, ("target_dim", "target"))),
                    "rank": int(self._extract_number_after(q, ("rank",))),
                },
            ).__dict__

        if self._mentions(q, "transversality dimension"):
            return DifferentialTopologyProblem(
                kind="transverse_intersection_dimension",
                raw_query=raw,
                data={
                    "dim_a": int(self._extract_number_after(q, ("dim_a",))),
                    "dim_b": int(self._extract_number_after(q, ("dim_b",))),
                    "ambient": int(self._extract_number_after(q, ("ambient",))),
                },
            ).__dict__

        if self._mentions(q, "orientation determinant"):
            return DifferentialTopologyProblem(
                kind="orientation_from_determinant",
                raw_query=raw,
                data={"determinant": self._extract_number_after(q, ("determinant", "det"))},
            ).__dict__

        if self._mentions(q, "tangent vector curve"):
            return DifferentialTopologyProblem(
                kind="tangent_vector_curve",
                raw_query=raw,
                data={
                    "x_expr": self._extract_expression_between(raw, "x", "y"),
                    "y_expr": self._extract_expression_between(raw, "y", "at"),
                    "at": self._extract_number_after(q, ("at", "t")),
                },
            ).__dict__

        if self._mentions(q, "vector field value"):
            return DifferentialTopologyProblem(
                kind="vector_field_value_2d",
                raw_query=raw,
                data={
                    "p": self._extract_expression_between(raw, "p", "q"),
                    "q": self._extract_expression_between(raw, "q", "point"),
                    "point": self._extract_vector_after(q, "point"),
                },
            ).__dict__

        if self._mentions(q, "lie bracket"):
            return DifferentialTopologyProblem(
                kind="lie_bracket_2d",
                raw_query=raw,
                data={
                    "p1": self._extract_expression_between(raw, "p1", "q1"),
                    "q1": self._extract_expression_between(raw, "q1", "p2"),
                    "p2": self._extract_expression_between(raw, "p2", "q2"),
                    "q2": self._extract_expression_between(raw, "q2", "variables"),
                    "variables": self._extract_symbols_after(q, "variables"),
                },
            ).__dict__

        if self._mentions(q, "pullback one form"):
            return DifferentialTopologyProblem(
                kind="pullback_basic_one_form",
                raw_query=raw,
                data={
                    "form": self._extract_basic_one_form(q),
                    "x_map": self._extract_expression_between(raw, "map x", "y"),
                    "y_map": self._extract_expression_between(raw, "y", "variables"),
                    "variables": self._extract_symbols_after(q, "variables"),
                },
            ).__dict__

        if self._mentions(q, "degree circle map"):
            return DifferentialTopologyProblem(
                kind="degree_circle_map",
                raw_query=raw,
                data={"k": int(self._extract_number_after(q, ("k", "degree")))},
            ).__dict__

        raise ValueError("Could not parse differential topology query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "manifold_dimension_from_constraints": self._solve_manifold_dimension,
            "level_set_dimension": self._solve_level_set_dimension,
            "jacobian_matrix": self._solve_jacobian_matrix,
            "jacobian_rank_at_point": self._solve_jacobian_rank,
            "immersion_check": self._solve_immersion_check,
            "submersion_check": self._solve_submersion_check,
            "local_diffeomorphism_check": self._solve_local_diffeomorphism,
            "regular_value_check": self._solve_regular_value_check,
            "implicit_function_dimension": self._solve_implicit_function_dimension,
            "preimage_dimension_regular_value": self._solve_preimage_dimension,
            "transverse_intersection_dimension": self._solve_transverse_intersection_dimension,
            "orientation_from_determinant": self._solve_orientation_from_determinant,
            "tangent_vector_curve": self._solve_tangent_vector_curve,
            "vector_field_value_2d": self._solve_vector_field_value,
            "lie_bracket_2d": self._solve_lie_bracket,
            "pullback_basic_one_form": self._solve_pullback_one_form,
            "degree_circle_map": self._solve_degree_circle_map,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown differential topology kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DifferentialTopologyAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DifferentialTopologyAnswer):
            return f"Differential topology result: {answer}"
        lines = [
            "Differential Topology Expert Decision",
            "-------------------------------------",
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

    def _solve_definition(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("differential_topology"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_manifold_dimension(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        dim = p.data["coordinates"] - p.data["constraints"]
        answer = self._answer(
            "manifold_dimension_from_constraints",
            "Estimated manifold dimension as coordinates minus independent constraints.",
            {"dimension": dim},
            0.95,
        )
        return answer, [Step("Use dim = ambient coordinates - independent constraints", str(dim))]

    def _solve_level_set_dimension(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        dim = p.data["ambient"] - p.data["rank"]
        answer = self._answer(
            "level_set_dimension",
            "Computed regular level-set dimension using rank theorem.",
            {"dimension": dim},
            0.96,
        )
        return answer, [Step("Use dim(level set)=ambient dimension-rank", str(dim))]

    def _solve_jacobian_matrix(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        variables = [sp.Symbol(name) for name in p.data["variables"]]
        functions = [self._to_expr(expr, variables) for expr in p.data["functions"]]
        jacobian = sp.Matrix(functions).jacobian(variables)
        answer = self._answer(
            "jacobian_matrix",
            "Computed Jacobian matrix of smooth map.",
            {"jacobian": [[str(item) for item in row] for row in jacobian.tolist()]},
            0.99,
        )
        return answer, [Step("Differentiate each component with respect to each variable", str(jacobian))]

    def _solve_jacobian_rank(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        variables = [sp.Symbol(name) for name in p.data["variables"]]
        functions = [self._to_expr(expr, variables) for expr in p.data["functions"]]
        jacobian = sp.Matrix(functions).jacobian(variables)
        if len(p.data["point"]) != len(variables):
            raise ValueError("Point dimension must match number of variables.")
        substitutions = {var: value for var, value in zip(variables, p.data["point"])}
        evaluated = jacobian.subs(substitutions)
        rank = int(evaluated.rank())
        answer = self._answer(
            "jacobian_rank_at_point",
            "Computed Jacobian rank at a point.",
            {
                "rank": rank,
                "jacobian_at_point": [[str(item) for item in row] for row in evaluated.tolist()],
            },
            0.99,
        )
        return answer, [Step("Evaluate Jacobian then compute rank", str(rank))]

    def _solve_immersion_check(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        required = p.data["domain"]
        rank = p.data["rank"]
        is_immersion = rank == required and p.data["domain"] <= p.data["target"]
        answer = self._answer(
            "immersion_check",
            "Checked immersion condition: differential injective, rank equals domain dimension.",
            {"is_immersion": is_immersion, "required_rank": required},
            0.98,
        )
        return answer, [Step("Immersion requires rank = dim(domain)", str(is_immersion))]

    def _solve_submersion_check(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        required = p.data["target"]
        rank = p.data["rank"]
        is_submersion = rank == required and p.data["domain"] >= p.data["target"]
        answer = self._answer(
            "submersion_check",
            "Checked submersion condition: differential surjective, rank equals target dimension.",
            {"is_submersion": is_submersion, "required_rank": required},
            0.98,
        )
        return answer, [Step("Submersion requires rank = dim(target)", str(is_submersion))]

    def _solve_local_diffeomorphism(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        det = p.data["determinant"]
        is_local = abs(det) > self.EPSILON
        answer = self._answer(
            "local_diffeomorphism_check",
            "Checked inverse-function-theorem condition using nonzero determinant.",
            {"is_local_diffeomorphism": is_local},
            0.98,
        )
        return answer, [Step("Local diffeomorphism requires invertible derivative", str(is_local))]

    def _solve_regular_value_check(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        is_regular = p.data["rank"] == p.data["target_dim"]
        answer = self._answer(
            "regular_value_check",
            "Checked regular value condition using surjective differential rank.",
            {"is_regular": is_regular},
            0.97,
        )
        return answer, [Step("Regular value requires rank equal target dimension at preimage points", str(is_regular))]

    def _solve_implicit_function_dimension(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        dim = p.data["variables"] - p.data["rank"]
        valid = p.data["rank"] == p.data["equations"]
        answer = self._answer(
            "implicit_function_dimension",
            "Computed solution-manifold dimension under implicit function theorem rank condition.",
            {"dimension": dim, "full_rank_condition": valid},
            0.96,
        )
        return answer, [Step("Use variables-rank; full equation rank gives regular solution set", str(dim))]

    def _solve_preimage_dimension(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        dim = p.data["manifold_dim"] - p.data["rank"]
        regular = p.data["rank"] == p.data["target_dim"]
        answer = self._answer(
            "preimage_dimension_regular_value",
            "Computed preimage dimension under regular value theorem.",
            {"dimension": dim, "regular": regular},
            0.96,
        )
        return answer, [Step("Use dim preimage = dim M - rank", str(dim))]

    def _solve_transverse_intersection_dimension(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        dim = p.data["dim_a"] + p.data["dim_b"] - p.data["ambient"]
        empty_expected = dim < 0
        answer = self._answer(
            "transverse_intersection_dimension",
            "Computed expected transverse intersection dimension.",
            {"expected_dimension": dim, "generically_empty": empty_expected},
            0.96,
        )
        return answer, [Step("Use dim(A∩B)=dim(A)+dim(B)-ambient under transversality", str(dim))]

    def _solve_orientation_from_determinant(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        det = p.data["determinant"]
        if det > self.EPSILON:
            orientation = "orientation-preserving"
        elif det < -self.EPSILON:
            orientation = "orientation-reversing"
        else:
            orientation = "orientation-singular"
        answer = self._answer(
            "orientation_from_determinant",
            "Classified local orientation behavior from determinant sign.",
            {"orientation": orientation},
            0.99,
        )
        return answer, [Step("Use sign of determinant", orientation)]

    def _solve_tangent_vector_curve(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        t = sp.Symbol("t")
        x_expr = self._to_expr(p.data["x_expr"], [t])
        y_expr = self._to_expr(p.data["y_expr"], [t])
        t0 = p.data["at"]
        tangent = [
            float(sp.N(sp.diff(x_expr, t).subs(t, t0))),
            float(sp.N(sp.diff(y_expr, t).subs(t, t0))),
        ]
        point = [
            float(sp.N(x_expr.subs(t, t0))),
            float(sp.N(y_expr.subs(t, t0))),
        ]
        answer = self._answer(
            "tangent_vector_curve",
            "Computed curve point and tangent vector at parameter value.",
            {"point": point, "tangent": tangent},
            0.99,
        )
        return answer, [Step("Differentiate coordinate functions with respect to parameter", str(tangent))]

    def _solve_vector_field_value(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        x, y = sp.symbols("x y")
        p_expr = self._to_expr(p.data["p"], [x, y])
        q_expr = self._to_expr(p.data["q"], [x, y])
        px, py = p.data["point"]
        value = [
            float(sp.N(p_expr.subs({x: px, y: py}))),
            float(sp.N(q_expr.subs({x: px, y: py}))),
        ]
        answer = self._answer(
            "vector_field_value_2d",
            "Evaluated 2D vector field at point.",
            {"value": value},
            0.99,
        )
        return answer, [Step("Substitute point into vector field components", str(value))]

    def _solve_lie_bracket(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        if len(p.data["variables"]) != 2:
            raise ValueError("Lie bracket helper expects exactly two variables.")
        x, y = [sp.Symbol(name) for name in p.data["variables"]]
        p1 = self._to_expr(p.data["p1"], [x, y])
        q1 = self._to_expr(p.data["q1"], [x, y])
        p2 = self._to_expr(p.data["p2"], [x, y])
        q2 = self._to_expr(p.data["q2"], [x, y])

        bx = sp.expand((p1 * sp.diff(p2, x) + q1 * sp.diff(p2, y)) - (p2 * sp.diff(p1, x) + q2 * sp.diff(p1, y)))
        by = sp.expand((p1 * sp.diff(q2, x) + q1 * sp.diff(q2, y)) - (p2 * sp.diff(q1, x) + q2 * sp.diff(q1, y)))

        answer = self._answer(
            "lie_bracket_2d",
            "Computed 2D Lie bracket [X,Y].",
            {"bracket": [str(sp.simplify(bx)), str(sp.simplify(by))]},
            0.99,
        )
        return answer, [Step("Apply [X,Y]=X(Y)-Y(X) component-wise", f"[{bx}, {by}]")]

    def _solve_pullback_one_form(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        variables = [sp.Symbol(name) for name in p.data["variables"]]
        if len(variables) != 2:
            raise ValueError("Pullback helper expects exactly two source variables.")
        u, v = variables
        x_map = self._to_expr(p.data["x_map"], [u, v])
        y_map = self._to_expr(p.data["y_map"], [u, v])

        form = p.data["form"]
        if form == "dx":
            components = [sp.diff(x_map, u), sp.diff(x_map, v)]
        elif form == "dy":
            components = [sp.diff(y_map, u), sp.diff(y_map, v)]
        else:
            raise ValueError("Only basic one-forms dx or dy are supported in this helper.")

        answer = self._answer(
            "pullback_basic_one_form",
            "Computed pullback of basic one-form under coordinate map.",
            {"components": [str(sp.simplify(item)) for item in components]},
            0.98,
        )
        return answer, [Step("Differentiate mapped coordinate for pullback", str(components))]

    def _solve_degree_circle_map(self, p: DifferentialTopologyProblem) -> tuple[DifferentialTopologyAnswer, list[Step]]:
        k = p.data["k"]
        answer = self._answer(
            "degree_circle_map",
            "Returned degree of standard circle map z -> z^k.",
            {
                "degree": k,
                "orientation": "preserving" if k > 0 else "reversing" if k < 0 else "degenerate",
            },
            0.99,
        )
        return answer, [Step("Use winding number/degree parameter k", str(k))]

    def _expected_value(self, p: DifferentialTopologyProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "manifold_dimension_from_constraints":
            return {"key": "dimension", "value": d["coordinates"] - d["constraints"]}
        if p.kind == "level_set_dimension":
            return {"key": "dimension", "value": d["ambient"] - d["rank"]}
        if p.kind == "immersion_check":
            return {"key": "is_immersion", "value": d["rank"] == d["domain"] and d["domain"] <= d["target"]}
        if p.kind == "submersion_check":
            return {"key": "is_submersion", "value": d["rank"] == d["target"] and d["domain"] >= d["target"]}
        if p.kind == "local_diffeomorphism_check":
            return {"key": "is_local_diffeomorphism", "value": abs(d["determinant"]) > self.EPSILON}
        if p.kind == "regular_value_check":
            return {"key": "is_regular", "value": d["rank"] == d["target_dim"]}
        if p.kind == "transverse_intersection_dimension":
            return {"key": "expected_dimension", "value": d["dim_a"] + d["dim_b"] - d["ambient"]}
        if p.kind == "degree_circle_map":
            return {"key": "degree", "value": d["k"]}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DifferentialTopologyAnswer:
        return DifferentialTopologyAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Smooth objects are assumed C-infinity unless stated otherwise.",
                "Finite-dimensional real smooth manifolds are assumed.",
                "Rank-based checks assume the supplied rank is the rank of the differential at the point of interest.",
                "Regular value and transversality calculations are local baseline checks.",
                "Symbolic Jacobian calculations use SymPy.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Sard theorem, degree theory, cobordism, Morse theory, vector bundles, de Rham cohomology, transversality proofs, or manifold atlas validation."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DifferentialTopologyProblem:
        if isinstance(problem, DifferentialTopologyProblem):
            return problem
        return DifferentialTopologyProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str, variables: list[sp.Symbol]) -> sp.Expr:
        local_dict: dict[str, Any] = {str(var): var for var in variables}
        local_dict.update(
            {
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "exp": sp.exp,
                "log": sp.log,
                "sqrt": sp.sqrt,
                "pi": sp.pi,
                "e": sp.E,
            }
        )
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("differential-topology", "differential topology")
            .replace("regular-value", "regular value")
            .replace("local-diffeomorphism", "local diffeomorphism")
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

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = query[idx + len(phrase) :]
        body = re.split(r"\s+variables\s+|\s+point\s+|\s+at\s+", body, maxsplit=1)[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No vector values found after {phrase}.")
        return values

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))
        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract expression between {start} and {end}.")
        expr = raw[start_index + len(start) : end_index].strip(" :")
        if not expr:
            raise ValueError(f"Expression between {start} and {end} is empty.")
        return expr

    @staticmethod
    def _extract_function_list_between(raw: str, start: str, end: str) -> list[str]:
        body = DifferentialTopologyExpert._extract_expression_between(raw, start, end)
        functions = [item.strip() for item in body.split(",") if item.strip()]
        if not functions:
            raise ValueError("At least one function is required.")
        return functions

    @staticmethod
    def _extract_symbols_after(query: str, phrase: str) -> list[str]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find symbol phrase: {phrase}")
        body = query[idx + len(phrase) :]
        symbols = re.findall(r"\b[a-zA-Z]\w*\b", body)
        stop = {"point", "at", "rank", "domain", "target"}
        symbols = [s for s in symbols if s not in stop]
        if not symbols:
            raise ValueError(f"No symbols found after {phrase}.")
        return symbols

    @staticmethod
    def _extract_word_after(query: str, phrase: str, default: str = "") -> str:
        matches = re.findall(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z]\w*)", query)
        return matches[-1] if matches else default

    @staticmethod
    def _extract_basic_one_form(query: str) -> str:
        matches = re.findall(r"\bform\b\s+(dx|dy)\b", query)
        return matches[-1] if matches else "dx"

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "differential topology": "differential_topology",
            "smooth manifold": "smooth_manifold",
            "chart": "chart",
            "atlas": "atlas",
            "tangent space": "tangent_space",
            "smooth map": "smooth_map",
            "immersion": "immersion",
            "submersion": "submersion",
            "diffeomorphism": "diffeomorphism",
            "regular value": "regular_value",
            "transversality": "transversality",
            "implicit": "implicit_function_theorem",
            "inverse": "inverse_function_theorem",
            "orientation": "orientation",
            "vector field": "vector_field",
            "lie bracket": "lie_bracket",
            "differential form": "differential_form",
            "degree": "degree",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "differential_topology"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
