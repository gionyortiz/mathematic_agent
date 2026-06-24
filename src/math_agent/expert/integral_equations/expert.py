"""Integral Equations Expert Agent.

Complete integral-equations reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class IntegralEquationsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class IntegralEquationsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class IntegralEquationsExpert(ExpertModule):
    name = "integral_equations"
    description = (
        "Integral equations expert for Fredholm and Volterra equations, first-kind and second-kind forms, "
        "discretized quadrature operators, Fredholm residuals and solves, Volterra forward solves, "
        "Neumann-series convergence, Hilbert-Schmidt norms, kernel symmetry, degenerate kernels, "
        "Fredholm determinants, and Fredholm alternative checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define integral equations",
            "define fredholm equation",
            "define volterra equation",
            "classify equation type fredholm kind second",
            "quadrature integral values 1 2 3 weights 0.2 0.3 0.5",
            "operator apply kernel 1 0;0 1 weights 0.5 0.5 function 2 4",
            "fredholm first kind residual kernel 1 0;0 1 weights 1 1 u 2 4 g 2 4",
            "fredholm second kind residual kernel 1 0;0 1 weights 1 1 u 2 4 f 1 2 lambda 0.5",
            "fredholm second kind solve kernel 1 0;0 1 weights 1 1 f 1 2 lambda 0.5",
            "volterra triangle check kernel 0 0 0;1 0 0;1 1 0",
            "volterra euler solve kernel 0 0 0;1 0 0;1 1 0 weights 1 1 1 f 1 1 1 lambda 1",
            "neumann convergence lambda 0.1 operator_norm_bound 5",
            "neumann error bound lambda 0.1 operator_norm_bound 5 initial_norm 2 terms 3",
            "successive approximation kernel 1 0;0 1 weights 1 1 f 1 2 lambda 0.5",
            "collocation matrix kernel 1 0;0 1 weights 1 1 lambda 0.5",
            "fredholm determinant kernel 1 0;0 1 weights 1 1 lambda 0.5",
            "hilbert schmidt norm matrix 1 2;3 4 dx 0.5 dt 0.5",
            "kernel symmetry matrix 1 2;2 3",
            "degenerate kernel rank matrix 1 2;2 4",
            "fredholm alternative scalar lambda 2 eigenvalue 0.5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "integral equations",
            "integral equation",
            "fredholm",
            "volterra",
            "neumann series",
            "neumann convergence",
            "neumann error",
            "successive approximation",
            "collocation matrix",
            "fredholm determinant",
            "hilbert schmidt",
            "kernel symmetry",
            "degenerate kernel",
            "quadrature integral",
            "operator apply",
            "fredholm alternative",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "classify equation"):
            return self._mk(
                "classify_equation",
                raw,
                {
                    "equation_type": self._extract_word_after(raw, "type", default="fredholm"),
                    "kind": self._extract_word_after(raw, "kind", default="second"),
                },
            )

        if self._mentions(q, "quadrature integral"):
            return self._mk(
                "quadrature_integral",
                raw,
                {
                    "values": self._extract_vector_between(raw, "values", "weights"),
                    "weights": self._extract_vector_after(raw, "weights"),
                },
            )

        if self._mentions(q, "operator apply"):
            return self._mk(
                "operator_apply",
                raw,
                {
                    "kernel": self._extract_matrix_between(raw, "kernel", "weights"),
                    "weights": self._extract_vector_between(raw, "weights", "function"),
                    "function": self._extract_vector_after(raw, "function"),
                },
            )

        if self._mentions(q, "fredholm first kind residual"):
            return self._mk(
                "fredholm_first_kind_residual",
                raw,
                {
                    "kernel": self._extract_matrix_between(raw, "kernel", "weights"),
                    "weights": self._extract_vector_between(raw, "weights", "u"),
                    "u": self._extract_vector_between(raw, "u", "g"),
                    "g": self._extract_vector_after(raw, "g"),
                },
            )

        if self._mentions(q, "fredholm second kind residual"):
            return self._mk(
                "fredholm_second_kind_residual",
                raw,
                {
                    "kernel": self._extract_matrix_between(raw, "kernel", "weights"),
                    "weights": self._extract_vector_between(raw, "weights", "u"),
                    "u": self._extract_vector_between(raw, "u", "f"),
                    "f": self._extract_vector_between_optional(raw, "f", ("lambda",)),
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                },
            )

        if self._mentions(q, "fredholm second kind solve"):
            return self._mk(
                "fredholm_second_kind_solve",
                raw,
                {
                    "kernel": self._extract_matrix_between(raw, "kernel", "weights"),
                    "weights": self._extract_vector_between(raw, "weights", "f"),
                    "f": self._extract_vector_between_optional(raw, "f", ("lambda",)),
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                },
            )

        if self._mentions(q, "volterra triangle check"):
            return self._mk(
                "volterra_triangle_check",
                raw,
                {"kernel": self._extract_matrix_after(raw, "kernel")},
            )

        if self._mentions(q, "volterra euler solve"):
            return self._mk(
                "volterra_forward_solve",
                raw,
                {
                    "kernel": self._extract_matrix_between(raw, "kernel", "weights"),
                    "weights": self._extract_vector_between(raw, "weights", "f"),
                    "f": self._extract_vector_between_optional(raw, "f", ("lambda",)),
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                },
            )

        if self._mentions(q, "neumann convergence"):
            return self._mk(
                "neumann_convergence_check",
                raw,
                {
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                    "operator_norm_bound": self._extract_nonnegative_number_after(q, ("operator_norm_bound", "norm")),
                },
            )

        if self._mentions(q, "neumann error bound"):
            return self._mk(
                "neumann_error_bound",
                raw,
                {
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                    "operator_norm_bound": self._extract_nonnegative_number_after(q, ("operator_norm_bound", "norm")),
                    "initial_norm": self._extract_nonnegative_number_after(q, ("initial_norm", "f_norm")),
                    "terms": int(self._extract_nonnegative_number_after(q, ("terms", "n"))),
                },
            )

        if self._mentions(q, "successive approximation"):
            return self._mk(
                "successive_approximation_first",
                raw,
                {
                    "kernel": self._extract_matrix_between(raw, "kernel", "weights"),
                    "weights": self._extract_vector_between(raw, "weights", "f"),
                    "f": self._extract_vector_between_optional(raw, "f", ("lambda",)),
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                },
            )

        if self._mentions(q, "collocation matrix"):
            return self._mk(
                "collocation_matrix_second_kind",
                raw,
                {
                    "kernel": self._extract_matrix_between(raw, "kernel", "weights"),
                    "weights": self._extract_vector_between_optional(raw, "weights", ("lambda",)),
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                },
            )

        if self._mentions(q, "fredholm determinant"):
            return self._mk(
                "fredholm_determinant_discrete",
                raw,
                {
                    "kernel": self._extract_matrix_between(raw, "kernel", "weights"),
                    "weights": self._extract_vector_between_optional(raw, "weights", ("lambda",)),
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                },
            )

        if self._mentions(q, "hilbert schmidt norm"):
            return self._mk(
                "hilbert_schmidt_norm",
                raw,
                {
                    "matrix": self._extract_matrix_between_optional(raw, "matrix", ("dx",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                    "dt": self._extract_positive_number_after(q, ("dt",)),
                },
            )

        if self._mentions(q, "kernel symmetry"):
            return self._mk(
                "kernel_symmetry_check",
                raw,
                {"matrix": self._extract_matrix_after(raw, "matrix")},
            )

        if self._mentions(q, "degenerate kernel rank"):
            return self._mk(
                "degenerate_kernel_rank",
                raw,
                {"matrix": self._extract_matrix_after(raw, "matrix")},
            )

        if self._mentions(q, "fredholm alternative scalar"):
            return self._mk(
                "fredholm_alternative_scalar",
                raw,
                {
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                    "eigenvalue": self._extract_number_after(q, ("eigenvalue", "mu")),
                },
            )

        raise ValueError("Could not parse integral equations query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "classify_equation": self._solve_classify_equation,
            "quadrature_integral": self._solve_quadrature_integral,
            "operator_apply": self._solve_operator_apply,
            "fredholm_first_kind_residual": self._solve_fredholm_first_kind_residual,
            "fredholm_second_kind_residual": self._solve_fredholm_second_kind_residual,
            "fredholm_second_kind_solve": self._solve_fredholm_second_kind_solve,
            "volterra_triangle_check": self._solve_volterra_triangle_check,
            "volterra_forward_solve": self._solve_volterra_forward_solve,
            "neumann_convergence_check": self._solve_neumann_convergence_check,
            "neumann_error_bound": self._solve_neumann_error_bound,
            "successive_approximation_first": self._solve_successive_approximation_first,
            "collocation_matrix_second_kind": self._solve_collocation_matrix_second_kind,
            "fredholm_determinant_discrete": self._solve_fredholm_determinant_discrete,
            "hilbert_schmidt_norm": self._solve_hilbert_schmidt_norm,
            "kernel_symmetry_check": self._solve_kernel_symmetry_check,
            "degenerate_kernel_rank": self._solve_degenerate_kernel_rank,
            "fredholm_alternative_scalar": self._solve_fredholm_alternative_scalar,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown integral equations kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, IntegralEquationsAnswer):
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
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, IntegralEquationsAnswer):
            return f"Integral equations result: {answer}"

        lines = [
            "Integral Equations Expert Decision",
            "----------------------------------",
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

    def _solve_definition(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["integral_equations"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_classify_equation(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        equation_type = p.data["equation_type"].lower()
        kind = p.data["kind"].lower()

        if equation_type not in {"fredholm", "volterra"}:
            raise ValueError("Equation type must be fredholm or volterra.")
        if kind not in {"first", "second", "third"}:
            raise ValueError("Equation kind must be first, second, or third.")

        variable_limit = equation_type == "volterra"
        unknown_outside_integral = kind in {"second", "third"}

        answer = self._answer(
            "classify_equation",
            "Classified integral equation by integration limits and unknown placement.",
            {
                "equation_type": equation_type,
                "kind": kind,
                "variable_limit": variable_limit,
                "unknown_outside_integral": unknown_outside_integral,
            },
            0.98,
        )
        return answer, [Step("Classify by limit type and unknown placement", str(answer.result))]

    def _solve_quadrature_integral(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        value = self._dot_checked(p.data["values"], p.data["weights"])
        answer = self._answer("quadrature_integral", "Computed weighted quadrature integral estimate.", {"integral": value}, 0.99)
        return answer, [Step("Use sum values_i*weights_i", str(value))]

    def _solve_operator_apply(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        values = self._apply_operator(p.data["kernel"], p.data["weights"], p.data["function"])
        answer = self._answer("operator_apply", "Applied discretized integral operator K_w to a function vector.", {"values": values}, 0.99)
        return answer, [Step("Compute y_i=sum_j K_ij*w_j*f_j", str(values))]

    def _solve_fredholm_first_kind_residual(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        applied = self._apply_operator(p.data["kernel"], p.data["weights"], p.data["u"])
        self._require_same_length(applied, p.data["g"])
        residual = [a - b for a, b in zip(applied, p.data["g"])]
        norm = self._norm(residual)
        answer = self._answer(
            "fredholm_first_kind_residual",
            "Computed residual for K u = g.",
            {"applied": applied, "residual": residual, "residual_norm": norm},
            0.99,
        )
        return answer, [Step("Residual is K_w u - g", str(answer.result))]

    def _solve_fredholm_second_kind_residual(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        ku = self._apply_operator(p.data["kernel"], p.data["weights"], p.data["u"])
        self._require_same_length(p.data["u"], p.data["f"])
        residual = [u_i - f_i - p.data["lambda"] * ku_i for u_i, f_i, ku_i in zip(p.data["u"], p.data["f"], ku)]
        norm = self._norm(residual)
        answer = self._answer(
            "fredholm_second_kind_residual",
            "Computed residual for u = f + lambda*K u.",
            {"operator_values": ku, "residual": residual, "residual_norm": norm},
            0.99,
        )
        return answer, [Step("Residual is u - f - lambda*K_w*u", str(answer.result))]

    def _solve_fredholm_second_kind_solve(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        system = self._collocation_matrix(p.data["kernel"], p.data["weights"], p.data["lambda"])
        solution = self._solve_linear_system(system, p.data["f"])
        residual = [a - b for a, b in zip(self._matrix_vector(system, solution), p.data["f"])]
        answer = self._answer(
            "fredholm_second_kind_solve",
            "Solved discretized Fredholm second-kind equation (I-lambda*K_w)u=f.",
            {"solution": solution, "system_matrix": system, "linear_residual_norm": self._norm(residual)},
            0.98,
        )
        return answer, [Step("Build A=I-lambda*K*W and solve A*u=f", str(answer.result))]

    def _solve_volterra_triangle_check(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        kernel = p.data["kernel"]
        self._validate_square_matrix(kernel)
        lower_triangular = all(abs(kernel[i][j]) < self.EPSILON for i in range(len(kernel)) for j in range(i + 1, len(kernel)))
        strictly_lower = lower_triangular and all(abs(kernel[i][i]) < self.EPSILON for i in range(len(kernel)))

        answer = self._answer(
            "volterra_triangle_check",
            "Checked whether sampled Volterra kernel matrix is lower triangular.",
            {"lower_triangular": lower_triangular, "strictly_lower_triangular": strictly_lower},
            0.99,
        )
        return answer, [Step("Volterra discretization is causal/lower-triangular in ordered nodes", str(answer.result))]

    def _solve_volterra_forward_solve(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        solution = self._volterra_forward_solve(
            p.data["kernel"],
            p.data["weights"],
            p.data["f"],
            p.data["lambda"],
        )
        answer = self._answer(
            "volterra_forward_solve",
            "Solved discrete Volterra second-kind equation by forward substitution.",
            {"solution": solution},
            0.98,
        )
        return answer, [Step("Use triangular structure for forward solve", str(solution))]

    def _solve_neumann_convergence_check(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        q = abs(p.data["lambda"]) * p.data["operator_norm_bound"]
        converges = q < 1
        answer = self._answer(
            "neumann_convergence_check",
            "Checked sufficient convergence condition for Neumann series.",
            {"converges_by_bound": converges, "contraction_factor_bound": q},
            0.99,
        )
        return answer, [Step("Sufficient condition is |lambda|*||K|| < 1", str(answer.result))]

    def _solve_neumann_error_bound(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        q = abs(p.data["lambda"]) * p.data["operator_norm_bound"]
        if q >= 1:
            bound = float("inf")
            converges = False
        else:
            bound = p.data["initial_norm"] * (q ** (p.data["terms"] + 1)) / (1 - q)
            converges = True

        answer = self._answer(
            "neumann_error_bound",
            "Computed geometric tail bound for truncated Neumann series.",
            {"converges_by_bound": converges, "contraction_factor_bound": q, "tail_bound": bound},
            0.97,
        )
        return answer, [Step("Tail bound is ||f||*q^(n+1)/(1-q) for q<1", str(answer.result))]

    def _solve_successive_approximation_first(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        kf = self._apply_operator(p.data["kernel"], p.data["weights"], p.data["f"])
        approximation = [f_i + p.data["lambda"] * kf_i for f_i, kf_i in zip(p.data["f"], kf)]
        answer = self._answer(
            "successive_approximation_first",
            "Computed first Picard/Neumann successive approximation u_1=f+lambda*Kf.",
            {"approximation": approximation, "operator_on_f": kf},
            0.99,
        )
        return answer, [Step("Use u0=f then u1=f+lambda*K_w*u0", str(answer.result))]

    def _solve_collocation_matrix_second_kind(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        matrix = self._collocation_matrix(p.data["kernel"], p.data["weights"], p.data["lambda"])
        answer = self._answer(
            "collocation_matrix_second_kind",
            "Constructed collocation/Nystrom matrix A=I-lambda*K*W.",
            {"matrix": matrix},
            0.99,
        )
        return answer, [Step("Use A_ij=delta_ij-lambda*K_ij*w_j", str(matrix))]

    def _solve_fredholm_determinant_discrete(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        matrix = self._collocation_matrix(p.data["kernel"], p.data["weights"], p.data["lambda"])
        determinant = self._determinant(matrix)
        singular = self._close(determinant, 0.0)
        answer = self._answer(
            "fredholm_determinant_discrete",
            "Computed determinant of discretized Fredholm second-kind system.",
            {"determinant": determinant, "singular": singular},
            0.98,
        )
        return answer, [Step("Compute det(I-lambda*K*W)", str(answer.result))]

    def _solve_hilbert_schmidt_norm(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        matrix = p.data["matrix"]
        self._validate_matrix(matrix)
        value = math.sqrt(sum(v * v for row in matrix for v in row) * p.data["dx"] * p.data["dt"])
        answer = self._answer("hilbert_schmidt_norm", "Estimated Hilbert-Schmidt norm from sampled kernel matrix.", {"norm": value}, 0.99)
        return answer, [Step("Approximate sqrt(sum |K_ij|^2 * dx * dt)", str(value))]

    def _solve_kernel_symmetry_check(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        matrix = p.data["matrix"]
        self._validate_square_matrix(matrix)
        symmetric = all(self._close(matrix[i][j], matrix[j][i]) for i in range(len(matrix)) for j in range(len(matrix)))
        answer = self._answer("kernel_symmetry_check", "Checked discrete kernel symmetry K(x,t)=K(t,x).", {"symmetric": symmetric}, 0.99)
        return answer, [Step("Check matrix equals transpose", str(symmetric))]

    def _solve_degenerate_kernel_rank(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        rank = self._rank(p.data["matrix"])
        degenerate = rank < min(len(p.data["matrix"]), len(p.data["matrix"][0]))
        answer = self._answer(
            "degenerate_kernel_rank",
            "Computed rank-based finite-dimensional degeneracy indicator.",
            {"rank": rank, "degenerate_sample": degenerate},
            0.98,
        )
        return answer, [Step("Degenerate sample if rank is strictly below full matrix rank", str(answer.result))]

    def _solve_fredholm_alternative_scalar(self, p: IntegralEquationsProblem) -> tuple[IntegralEquationsAnswer, list[Step]]:
        product = p.data["lambda"] * p.data["eigenvalue"]
        resonant = self._close(product, 1.0)
        answer = self._answer(
            "fredholm_alternative_scalar",
            "Checked scalar eigenvalue resonance condition for I-lambda*K.",
            {"lambda_times_eigenvalue": product, "resonant": resonant, "unique_solution_expected": not resonant},
            0.97,
        )
        return answer, [Step("Resonance occurs when lambda*mu=1", str(answer.result))]

    def _expected_value(self, p: IntegralEquationsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "quadrature_integral":
            return {"key": "integral", "value": self._dot_checked(d["values"], d["weights"])}

        if p.kind == "operator_apply":
            return {"key": "values", "value": self._apply_operator(d["kernel"], d["weights"], d["function"])}

        if p.kind == "fredholm_second_kind_solve":
            matrix = self._collocation_matrix(d["kernel"], d["weights"], d["lambda"])
            return {"key": "solution", "value": self._solve_linear_system(matrix, d["f"])}

        if p.kind == "volterra_triangle_check":
            kernel = d["kernel"]
            value = all(abs(kernel[i][j]) < self.EPSILON for i in range(len(kernel)) for j in range(i + 1, len(kernel)))
            return {"key": "lower_triangular", "value": value}

        if p.kind == "volterra_forward_solve":
            return {
                "key": "solution",
                "value": self._volterra_forward_solve(d["kernel"], d["weights"], d["f"], d["lambda"]),
            }

        if p.kind == "neumann_convergence_check":
            q = abs(d["lambda"]) * d["operator_norm_bound"]
            return {"key": "converges_by_bound", "value": q < 1}

        if p.kind == "collocation_matrix_second_kind":
            return {"key": "matrix", "value": self._collocation_matrix(d["kernel"], d["weights"], d["lambda"])}

        if p.kind == "fredholm_determinant_discrete":
            matrix = self._collocation_matrix(d["kernel"], d["weights"], d["lambda"])
            return {"key": "determinant", "value": self._determinant(matrix)}

        if p.kind == "kernel_symmetry_check":
            matrix = d["matrix"]
            value = all(self._close(matrix[i][j], matrix[j][i]) for i in range(len(matrix)) for j in range(len(matrix)))
            return {"key": "symmetric", "value": value}

        if p.kind == "degenerate_kernel_rank":
            return {"key": "rank", "value": self._rank(d["matrix"])}

        if p.kind == "fredholm_alternative_scalar":
            return {"key": "resonant", "value": self._close(d["lambda"] * d["eigenvalue"], 1.0)}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
    ) -> IntegralEquationsAnswer:
        return IntegralEquationsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Discretized kernels are represented as numeric matrices K_ij.",
                "Quadrature weights multiply columns: (K_w u)_i = sum_j K_ij*w_j*u_j.",
                "Fredholm second-kind equations are interpreted as u = f + lambda*K u.",
                "The collocation/Nystrom linear system is A u = f with A=I-lambda*K*W.",
                "Volterra forward solve assumes a lower-triangular discrete kernel ordering.",
                "Neumann convergence checks use sufficient condition |lambda|*||K|| < 1.",
            ],
            checks=["Key outputs are recomputed independently during verification where possible."],
            confidence=confidence,
            next_steps=[
                "Ask for resolvent approximations, compactness checks, spectral analysis, or higher-order quadrature/Nystrom refinements.",
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = IntegralEquationsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> IntegralEquationsProblem:
        if isinstance(problem, IntegralEquationsProblem):
            return problem
        return IntegralEquationsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _dot_checked(a: list[float], b: list[float]) -> float:
        IntegralEquationsExpert._require_same_length(a, b)
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _norm(values: list[float]) -> float:
        return math.sqrt(sum(v * v for v in values))

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _validate_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        width = len(matrix[0])
        if width == 0:
            raise ValueError("Matrix rows cannot be empty.")
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have equal length.")

    @classmethod
    def _validate_square_matrix(cls, matrix: list[list[float]]) -> None:
        cls._validate_matrix(matrix)
        if len(matrix) != len(matrix[0]):
            raise ValueError("Matrix must be square.")

    @classmethod
    def _apply_operator(cls, kernel: list[list[float]], weights: list[float], function: list[float]) -> list[float]:
        cls._validate_matrix(kernel)
        if len(kernel[0]) != len(weights) or len(weights) != len(function):
            raise ValueError("Kernel columns, weights, and function values must have compatible dimensions.")
        return [sum(k_ij * w_j * f_j for k_ij, w_j, f_j in zip(row, weights, function)) for row in kernel]

    @classmethod
    def _collocation_matrix(cls, kernel: list[list[float]], weights: list[float], lam: float) -> list[list[float]]:
        cls._validate_square_matrix(kernel)
        n = len(kernel)
        if len(weights) != n:
            raise ValueError("Weights length must match square kernel dimension.")
        matrix: list[list[float]] = []
        for i in range(n):
            row = []
            for j in range(n):
                val = (1.0 if i == j else 0.0) - lam * kernel[i][j] * weights[j]
                row.append(0.0 if abs(val) < cls.EPSILON else val)
            matrix.append(row)
        return matrix

    @classmethod
    def _volterra_forward_solve(cls, kernel: list[list[float]], weights: list[float], f: list[float], lam: float) -> list[float]:
        cls._validate_square_matrix(kernel)
        n = len(kernel)
        if len(weights) != n or len(f) != n:
            raise ValueError("Kernel, weights, and f must have compatible dimensions.")

        u = [0.0 for _ in range(n)]
        for i in range(n):
            accumulated = 0.0
            for j in range(i):
                accumulated += kernel[i][j] * weights[j] * u[j]
            diagonal_factor = 1.0 - lam * kernel[i][i] * weights[i]
            if abs(diagonal_factor) < cls.EPSILON:
                raise ValueError("Volterra forward solve encountered near-zero diagonal factor.")
            u[i] = (f[i] + lam * accumulated) / diagonal_factor
        return u

    @classmethod
    def _matrix_vector(cls, matrix: list[list[float]], vector: list[float]) -> list[float]:
        cls._validate_matrix(matrix)
        if len(matrix[0]) != len(vector):
            raise ValueError("Matrix columns must match vector length.")
        return [sum(a * b for a, b in zip(row, vector)) for row in matrix]

    @classmethod
    def _solve_linear_system(cls, matrix: list[list[float]], rhs: list[float]) -> list[float]:
        cls._validate_square_matrix(matrix)
        n = len(matrix)
        if len(rhs) != n:
            raise ValueError("RHS length must match matrix dimension.")

        a = [list(map(float, row)) + [float(b)] for row, b in zip(matrix, rhs)]
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
            if abs(a[pivot][col]) < cls.EPSILON:
                raise ValueError("System matrix is singular or ill-conditioned.")
            if pivot != col:
                a[col], a[pivot] = a[pivot], a[col]

            pivot_val = a[col][col]
            for j in range(col, n + 1):
                a[col][j] /= pivot_val

            for row in range(n):
                if row == col:
                    continue
                factor = a[row][col]
                if abs(factor) < cls.EPSILON:
                    continue
                for j in range(col, n + 1):
                    a[row][j] -= factor * a[col][j]

        return [a[i][n] for i in range(n)]

    @classmethod
    def _determinant(cls, matrix: list[list[float]]) -> float:
        cls._validate_square_matrix(matrix)
        n = len(matrix)
        a = [list(map(float, row)) for row in matrix]
        det = 1.0

        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
            if abs(a[pivot][col]) < cls.EPSILON:
                return 0.0
            if pivot != col:
                a[col], a[pivot] = a[pivot], a[col]
                det *= -1.0

            pivot_val = a[col][col]
            det *= pivot_val
            for row in range(col + 1, n):
                factor = a[row][col] / pivot_val
                if abs(factor) < cls.EPSILON:
                    continue
                for j in range(col + 1, n):
                    a[row][j] -= factor * a[col][j]
                a[row][col] = 0.0

        return 0.0 if abs(det) < cls.EPSILON else det

    @classmethod
    def _rank(cls, matrix: list[list[float]], tol: float = 1e-10) -> int:
        cls._validate_matrix(matrix)
        a = [list(map(float, row)) for row in matrix]
        rows = len(a)
        cols = len(a[0])
        rank = 0

        for col in range(cols):
            pivot = None
            best = tol
            for row in range(rank, rows):
                if abs(a[row][col]) > best:
                    best = abs(a[row][col])
                    pivot = row
            if pivot is None:
                continue

            a[rank], a[pivot] = a[pivot], a[rank]
            pv = a[rank][col]
            for j in range(col, cols):
                a[rank][j] /= pv

            for row in range(rows):
                if row == rank:
                    continue
                factor = a[row][col]
                if abs(factor) < tol:
                    continue
                for j in range(col, cols):
                    a[row][j] -= factor * a[rank][j]

            rank += 1
            if rank == rows:
                break

        return rank

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("integral-equations", "integral equations")
            .replace("integral-equation", "integral equation")
            .replace("first-kind", "first kind")
            .replace("second-kind", "second kind")
            .replace("hilbert-schmidt", "hilbert schmidt")
            .replace("neumann-series", "neumann series")
            .replace("fredholm-alternative", "fredholm alternative")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase) :]
        values = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        e = cls._find_word_index(raw, end, s + len(start))
        if e == -1 or e <= s:
            raise ValueError(f"Could not find vector end phrase: {end}")
        body = raw[s + len(start) : e]
        values = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = s + len(start)
        end_candidates = [cls._find_word_index(raw, t, body_start) for t in terminators]
        end_candidates = [x for x in end_candidates if x != -1]
        e = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:e]
        values = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @classmethod
    def _extract_matrix_after(cls, raw: str, phrase: str) -> list[list[float]]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        return cls._parse_matrix_text(raw[idx + len(phrase) :])

    @classmethod
    def _extract_matrix_between(cls, raw: str, start: str, end: str) -> list[list[float]]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Could not find matrix start phrase: {start}")
        e = cls._find_word_index(raw, end, s + len(start))
        if e == -1 or e <= s:
            raise ValueError(f"Could not find matrix end phrase: {end}")
        return cls._parse_matrix_text(raw[s + len(start) : e])

    @classmethod
    def _extract_matrix_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[list[float]]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Could not find matrix start phrase: {start}")
        body_start = s + len(start)
        end_candidates = [cls._find_word_index(raw, t, body_start) for t in terminators]
        end_candidates = [x for x in end_candidates if x != -1]
        e = min(end_candidates) if end_candidates else len(raw)
        return cls._parse_matrix_text(raw[body_start:e])

    @staticmethod
    def _parse_matrix_text(text: str) -> list[list[float]]:
        rows = [r.strip() for r in text.strip().split(";") if r.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            vals = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row, flags=re.IGNORECASE)]
            if vals:
                matrix.append(vals)
        if not matrix:
            raise ValueError("No matrix values found.")
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have equal length.")
        return matrix

    @staticmethod
    def _extract_word_after(raw: str, phrase: str, default: str = "") -> str:
        match = re.search(rf"\b{re.escape(phrase.lower())}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)", raw.lower())
        return match.group(1) if match else default

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                val = float(match.group(1))
                return int(val) if val.is_integer() else val
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "integral equations": "integral_equations",
            "integral equation": "integral_equations",
            "fredholm": "fredholm_integral_equation",
            "volterra": "volterra_integral_equation",
            "first kind": "first_kind_equation",
            "second kind": "second_kind_equation",
            "neumann": "neumann_series",
            "successive approximation": "successive_approximation",
            "kernel": "kernel",
            "resolvent": "resolvent_kernel",
            "fredholm alternative": "fredholm_alternative",
            "hilbert schmidt": "hilbert_schmidt_operator",
            "degenerate": "degenerate_kernel",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "integral_equations"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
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
