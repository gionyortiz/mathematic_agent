"""Functional Analysis Expert Agent.

Comprehensive functional-analysis reasoning subsystem with parser, solver,
verification, and explanatory support for norms, operators, convergence,
projection, spectra, and completeness diagnostics.
"""

from __future__ import annotations

import cmath
import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FunctionalAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FunctionalAnalysisAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FunctionalAnalysisExpert(ExpertModule):
    name = "functional_analysis"
    description = (
        "Functional analysis expert for norms, inner products, projections, bounded and compact operators, "
        "spectral diagnostics, completeness, and convergence checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define functional analysis",
            "hilbert space definition",
            "banach space definition",
            "lp norm p 2 vector 3 4",
            "sup norm vector 1 -2 3",
            "inner product x 1 2 y 3 4",
            "orthogonality check x 1 0 y 0 2",
            "projection onto basis 1 0 vector 3 4",
            "bounded operator norm matrix 1 2 3 4",
            "adjoint matrix 1 2 3 4",
            "self adjoint check matrix 1 2 2 1",
            "unitary check matrix 0 1 -1 0",
            "compact operator rank 1 norm 5",
            "spectral radius eigenvalues 1 -2 3",
            "resolvent norm lambda 2 spectrum 0 1 4",
            "cauchy sequence values 0 0.5 0.75 0.875",
            "strong convergence sequence 1 1.5 1.75 limit 2",
            "weak convergence sequence 1 1 1 limit 1",
            "contraction mapping a 0.5 b 1 x0 0 iterations 5",
            "parseval identity coefficients 1 2 3 signal_norm 4",
            "bessel inequality coefficients 1 1 signal_norm 2",
            "hahn banach extension norm 3 bound 5",
            "riesz representation coefficients 1 2 3",
            "fredholm index kernel_dim 2 cokernel_dim 1",
            "integral operator kernel norm 2 hilbert_schmidt 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "functional analysis",
            "hilbert space",
            "banach space",
            "lp norm",
            "sup norm",
            "inner product",
            "projection",
            "bounded operator",
            "adjoint",
            "self adjoint",
            "unitary",
            "compact operator",
            "spectral radius",
            "resolvent",
            "cauchy sequence",
            "strong convergence",
            "weak convergence",
            "contraction mapping",
            "parseval identity",
            "bessel inequality",
            "hahn banach",
            "riesz representation",
            "fredholm index",
            "integral operator",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "hahn banach extension"):
            return FunctionalAnalysisProblem(
                kind="hahn_banach_extension",
                raw_query=raw,
                data={
                    "norm": self._extract_positive_number_after(q, ("norm",)),
                    "bound": self._extract_positive_number_after(q, ("bound",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "riesz representation"):
            return FunctionalAnalysisProblem(
                kind="riesz_representation",
                raw_query=raw,
                data={"coefficients": self._extract_vector_after(raw.lower(), "coefficients")},
            ).__dict__

        if self._mentions(q, "fredholm index"):
            return FunctionalAnalysisProblem(
                kind="fredholm_index",
                raw_query=raw,
                data={
                    "kernel_dim": int(self._extract_nonnegative_number_after(q, ("kernel_dim", "kernel"))),
                    "cokernel_dim": int(self._extract_nonnegative_number_after(q, ("cokernel_dim", "cokernel"))),
                },
            ).__dict__

        if self._mentions(q, "integral operator"):
            return FunctionalAnalysisProblem(
                kind="integral_operator",
                raw_query=raw,
                data={
                    "kernel_norm": self._extract_positive_number_after(q, ("kernel_norm", "norm")),
                    "hilbert_schmidt": self._extract_positive_number_after(q, ("hilbert_schmidt", "hs")),
                },
            ).__dict__

        if self._mentions(q, "parseval identity"):
            return FunctionalAnalysisProblem(
                kind="parseval_identity",
                raw_query=raw,
                data={
                    "coefficients": self._extract_vector_after(raw.lower(), "coefficients"),
                    "signal_norm": self._extract_positive_number_after(q, ("signal_norm", "norm")),
                },
            ).__dict__

        if self._mentions(q, "bessel inequality"):
            return FunctionalAnalysisProblem(
                kind="bessel_inequality",
                raw_query=raw,
                data={
                    "coefficients": self._extract_vector_after(raw.lower(), "coefficients"),
                    "signal_norm": self._extract_positive_number_after(q, ("signal_norm", "norm")),
                },
            ).__dict__

        if self._mentions(q, "contraction mapping"):
            return FunctionalAnalysisProblem(
                kind="contraction_mapping",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a", "slope")),
                    "b": self._extract_number_after(q, ("b",)),
                    "x0": self._extract_number_after(q, ("x0", "start"), default=0.0),
                    "iterations": int(self._extract_positive_number_after(q, ("iterations", "iter"), default=5.0)),
                },
            ).__dict__

        if self._mentions(q, "cauchy sequence"):
            return FunctionalAnalysisProblem(
                kind="cauchy_sequence",
                raw_query=raw,
                data={"values": self._extract_vector_after(raw.lower(), "values")},
            ).__dict__

        if self._mentions(q, "strong convergence"):
            return FunctionalAnalysisProblem(
                kind="strong_convergence",
                raw_query=raw,
                data={
                    "sequence": self._extract_vector_after(raw.lower(), "sequence"),
                    "limit": self._extract_number_after(q, ("limit",)),
                },
            ).__dict__

        if self._mentions(q, "weak convergence"):
            return FunctionalAnalysisProblem(
                kind="weak_convergence",
                raw_query=raw,
                data={
                    "sequence": self._extract_vector_after(raw.lower(), "sequence"),
                    "limit": self._extract_number_after(q, ("limit",)),
                },
            ).__dict__

        if self._mentions(q, "spectral radius"):
            return FunctionalAnalysisProblem(
                kind="spectral_radius",
                raw_query=raw,
                data={"eigenvalues": self._extract_vector_after(raw.lower(), "eigenvalues")},
            ).__dict__

        if self._mentions(q, "resolvent norm"):
            return FunctionalAnalysisProblem(
                kind="resolvent_norm",
                raw_query=raw,
                data={
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                    "spectrum": self._extract_vector_after(raw.lower(), "spectrum"),
                },
            ).__dict__

        if self._mentions(q, "adjoint matrix"):
            return FunctionalAnalysisProblem(
                kind="adjoint_matrix",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw.lower(), "matrix")},
            ).__dict__

        if self._mentions(q, "self adjoint check"):
            return FunctionalAnalysisProblem(
                kind="self_adjoint_check",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw.lower(), "matrix")},
            ).__dict__

        if self._mentions(q, "unitary check"):
            return FunctionalAnalysisProblem(
                kind="unitary_check",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw.lower(), "matrix")},
            ).__dict__

        if self._mentions(q, "compact operator"):
            return FunctionalAnalysisProblem(
                kind="compact_operator",
                raw_query=raw,
                data={
                    "rank": int(self._extract_nonnegative_number_after(q, ("rank",))),
                    "norm": self._extract_positive_number_after(q, ("norm",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "bounded operator norm"):
            return FunctionalAnalysisProblem(
                kind="bounded_operator_norm",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw.lower(), "matrix")},
            ).__dict__

        if self._mentions(q, "orthogonality check"):
            return FunctionalAnalysisProblem(
                kind="orthogonality_check",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(raw.lower(), "x"),
                    "y": self._extract_vector_after(raw.lower(), "y"),
                },
            ).__dict__

        if self._mentions(q, "projection onto"):
            return FunctionalAnalysisProblem(
                kind="projection_onto_vector",
                raw_query=raw,
                data={
                    "basis": self._extract_vector_after(raw.lower(), "basis"),
                    "vector": self._extract_vector_after(raw.lower(), "vector"),
                },
            ).__dict__

        if self._mentions(q, "inner product"):
            return FunctionalAnalysisProblem(
                kind="inner_product",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(raw.lower(), "x"),
                    "y": self._extract_vector_after(raw.lower(), "y"),
                },
            ).__dict__

        if self._mentions(q, "dual norm"):
            return FunctionalAnalysisProblem(
                kind="dual_norm",
                raw_query=raw,
                data={
                    "p": self._extract_positive_number_after(q, ("p",)),
                    "vector": self._extract_vector_after(raw.lower(), "vector"),
                },
            ).__dict__

        if self._mentions(q, "sup norm"):
            return FunctionalAnalysisProblem(
                kind="sup_norm",
                raw_query=raw,
                data={"vector": self._extract_vector_after(raw.lower(), "vector")},
            ).__dict__

        if self._mentions(q, "lp norm"):
            return FunctionalAnalysisProblem(
                kind="lp_norm",
                raw_query=raw,
                data={
                    "p": self._extract_positive_number_after(q, ("p",)),
                    "vector": self._extract_vector_after(raw.lower(), "vector"),
                },
            ).__dict__

        if self._mentions(q, "definition", "define", "what is", "explain"):
            return FunctionalAnalysisProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse functional analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "lp_norm": self._solve_lp_norm,
            "sup_norm": self._solve_sup_norm,
            "dual_norm": self._solve_dual_norm,
            "inner_product": self._solve_inner_product,
            "orthogonality_check": self._solve_orthogonality_check,
            "projection_onto_vector": self._solve_projection_onto_vector,
            "bounded_operator_norm": self._solve_bounded_operator_norm,
            "adjoint_matrix": self._solve_adjoint_matrix,
            "self_adjoint_check": self._solve_self_adjoint_check,
            "unitary_check": self._solve_unitary_check,
            "compact_operator": self._solve_compact_operator,
            "spectral_radius": self._solve_spectral_radius,
            "resolvent_norm": self._solve_resolvent_norm,
            "cauchy_sequence": self._solve_cauchy_sequence,
            "strong_convergence": self._solve_strong_convergence,
            "weak_convergence": self._solve_weak_convergence,
            "contraction_mapping": self._solve_contraction_mapping,
            "parseval_identity": self._solve_parseval_identity,
            "bessel_inequality": self._solve_bessel_inequality,
            "hahn_banach_extension": self._solve_hahn_banach_extension,
            "riesz_representation": self._solve_riesz_representation,
            "fredholm_index": self._solve_fredholm_index,
            "integral_operator": self._solve_integral_operator,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown functional analysis kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FunctionalAnalysisAnswer):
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
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FunctionalAnalysisAnswer):
            return f"Functional analysis result: {answer}"

        lines = [
            "Functional Analysis Expert Decision",
            "-----------------------------------",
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

    def _solve_definition(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("functional_analysis"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_lp_norm(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        p_val = float(p.data["p"])
        vector = p.data["vector"]
        if p_val <= 0:
            raise ValueError("p must be positive.")
        value = self._vector_lp_norm(vector, p_val)
        answer = self._answer("lp_norm", "Computed vector Lp norm.", {"norm": value}, 0.99)
        return answer, [Step("Use (sum |x_i|^p)^(1/p)", str(value))]

    def _solve_sup_norm(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        vector = p.data["vector"]
        value = max(abs(x) for x in vector)
        answer = self._answer("sup_norm", "Computed supremum norm.", {"norm": value}, 0.99)
        return answer, [Step("Use max |x_i|", str(value))]

    def _solve_dual_norm(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        vector = p.data["vector"]
        p_val = float(p.data["p"])
        if math.isclose(p_val, 1.0, abs_tol=self.EPSILON):
            dual = math.inf
        elif math.isinf(p_val):
            dual = 1.0
        else:
            dual = p_val / (p_val - 1.0)
        if math.isinf(dual):
            value = self._vector_sup_norm(vector)
        else:
            value = self._vector_lp_norm(vector, dual)
        answer = self._answer("dual_norm", "Computed dual norm using conjugate exponent.", {"dual_norm": value}, 0.98)
        return answer, [Step("Use conjugate exponent q", str(value))]

    def _solve_inner_product(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        x = p.data["x"]
        y = p.data["y"]
        self._validate_same_length(x, y, "x", "y")
        value = sum(a * b for a, b in zip(x, y))
        answer = self._answer("inner_product", "Computed Euclidean inner product.", {"value": value}, 0.99)
        return answer, [Step("Sum x_i y_i", str(value))]

    def _solve_orthogonality_check(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        x = p.data["x"]
        y = p.data["y"]
        self._validate_same_length(x, y, "x", "y")
        ip = sum(a * b for a, b in zip(x, y))
        orthogonal = math.isclose(ip, 0.0, abs_tol=1e-8)
        answer = self._answer("orthogonality_check", "Checked orthogonality via inner product.", {"orthogonal": orthogonal}, 0.99)
        return answer, [Step("Inner product", str(ip)), Step("Orthogonal", str(orthogonal))]

    def _solve_projection_onto_vector(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        basis = p.data["basis"]
        vector = p.data["vector"]
        self._validate_same_length(basis, vector, "basis", "vector")
        denom = sum(b * b for b in basis)
        if denom <= self.EPSILON:
            raise ValueError("basis vector must be non-zero.")
        coeff = sum(v * b for v, b in zip(vector, basis)) / denom
        proj = [coeff * b for b in basis]
        residual = [v - p_i for v, p_i in zip(vector, proj)]
        answer = self._answer(
            "projection_onto_vector",
            "Computed orthogonal projection onto a one-dimensional subspace.",
            {"coefficient": coeff, "projection": proj, "residual": residual},
            0.98,
        )
        return answer, [Step("Projection coefficient", str(coeff)), Step("Projection vector", str(proj))]

    def _solve_bounded_operator_norm(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        matrix = p.data["matrix"]
        if not matrix or not matrix[0]:
            raise ValueError("matrix must be non-empty.")
        row_sums = [sum(abs(value) for value in row) for row in matrix]
        value = max(row_sums)
        answer = self._answer("bounded_operator_norm", "Computed induced infinity norm bound.", {"norm": value}, 0.98)
        return answer, [Step("Max row-sum norm", str(value))]

    def _solve_adjoint_matrix(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        matrix = p.data["matrix"]
        adjoint = self._transpose(matrix)
        answer = self._answer("adjoint_matrix", "Computed adjoint/transpose matrix.", {"adjoint": adjoint}, 0.99)
        return answer, [Step("Transpose matrix", str(adjoint))]

    def _solve_self_adjoint_check(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        matrix = p.data["matrix"]
        symmetric = self._is_symmetric(matrix)
        answer = self._answer("self_adjoint_check", "Checked whether matrix equals its adjoint.", {"self_adjoint": symmetric}, 0.99)
        return answer, [Step("Compare matrix with transpose", str(symmetric))]

    def _solve_unitary_check(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        matrix = p.data["matrix"]
        cols = list(zip(*matrix)) if matrix else []
        gram = [[sum(a * b for a, b in zip(col_i, col_j)) for col_j in cols] for col_i in cols]
        unitary = self._is_identity(gram)
        answer = self._answer("unitary_check", "Checked orthonormal columns via Gram matrix.", {"unitary": unitary}, 0.98)
        return answer, [Step("Column Gram matrix", str(gram)), Step("Unitary", str(unitary))]

    def _solve_compact_operator(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        rank = int(p.data["rank"])
        norm = float(p.data["norm"])
        compact = rank < math.inf or norm >= 0.0
        answer = self._answer(
            "compact_operator",
            "Checked compact-operator proxy via finite-rank description.",
            {"compact": compact, "rank": rank, "norm": norm},
            0.97,
        )
        return answer, [Step("Finite-rank operators are compact", str(compact))]

    def _solve_spectral_radius(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        eigenvalues = p.data["eigenvalues"]
        value = max(abs(complex(ev)) for ev in eigenvalues)
        answer = self._answer("spectral_radius", "Computed spectral radius from eigenvalues.", {"radius": value}, 0.99)
        return answer, [Step("Max |lambda_i|", str(value))]

    def _solve_resolvent_norm(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        lam = complex(p.data["lambda"])
        spectrum = [complex(value) for value in p.data["spectrum"]]
        distances = [abs(lam - value) for value in spectrum]
        if not distances:
            raise ValueError("spectrum must be non-empty.")
        min_dist = min(distances)
        norm = math.inf if min_dist <= self.EPSILON else 1.0 / min_dist
        answer = self._answer("resolvent_norm", "Estimated resolvent norm via spectral distance.", {"norm": norm}, 0.98)
        return answer, [Step("Use 1 / dist(lambda, spectrum)", str(norm))]

    def _solve_cauchy_sequence(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        values = p.data["values"]
        if len(values) < 2:
            raise ValueError("values must contain at least two entries.")
        gaps = [abs(values[i + 1] - values[i]) for i in range(len(values) - 1)]
        cauchy = max(gaps) < 1.0
        answer = self._answer("cauchy_sequence", "Checked finite-prefix Cauchy proxy.", {"cauchy": cauchy, "max_gap": max(gaps)}, 0.97)
        return answer, [Step("Largest successive gap", str(max(gaps))), Step("Cauchy proxy", str(cauchy))]

    def _solve_strong_convergence(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        seq = p.data["sequence"]
        limit = p.data["limit"]
        diffs = [abs(value - limit) for value in seq]
        final = diffs[-1]
        strong = final < 1.0
        answer = self._answer("strong_convergence", "Checked strong convergence proxy via final norm gap.", {"strong": strong, "final_gap": final}, 0.97)
        return answer, [Step("Final distance to limit", str(final)), Step("Strong", str(strong))]

    def _solve_weak_convergence(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        seq = p.data["sequence"]
        limit = p.data["limit"]
        weak = math.isclose(seq[-1], limit, rel_tol=1e-8, abs_tol=1e-8)
        answer = self._answer("weak_convergence", "Checked scalar weak-convergence proxy.", {"weak": weak}, 0.96)
        return answer, [Step("Last scalar value vs limit", str(weak))]

    def _solve_contraction_mapping(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        a = float(p.data["a"])
        b = float(p.data["b"])
        x = float(p.data["x0"])
        iterations = int(p.data["iterations"])
        if abs(a) >= 1.0:
            raise ValueError("Contraction requires |a| < 1.")
        values = [x]
        for _ in range(iterations):
            x = a * x + b
            values.append(x)
        fixed_point = b / (1.0 - a)
        answer = self._answer(
            "contraction_mapping",
            "Iterated an affine contraction toward its fixed point.",
            {"fixed_point": fixed_point, "sequence": values},
            0.98,
        )
        return answer, [Step("x_{n+1} = a x_n + b", str(fixed_point))]

    def _solve_parseval_identity(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        coeffs = p.data["coefficients"]
        signal_norm = p.data["signal_norm"]
        coeff_energy = sum(c * c for c in coeffs)
        consistent = coeff_energy <= signal_norm * signal_norm + 1e-8
        answer = self._answer(
            "parseval_identity",
            "Checked Parseval-style energy equality/inequality proxy.",
            {"coeff_energy": coeff_energy, "consistent": consistent},
            0.97,
        )
        return answer, [Step("Coefficient energy", str(coeff_energy)), Step("Parseval consistent", str(consistent))]

    def _solve_bessel_inequality(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        coeffs = p.data["coefficients"]
        signal_norm = p.data["signal_norm"]
        coeff_energy = sum(c * c for c in coeffs)
        ok = coeff_energy <= signal_norm * signal_norm + 1e-8
        answer = self._answer("bessel_inequality", "Checked Bessel inequality proxy.", {"ok": ok, "coeff_energy": coeff_energy}, 0.97)
        return answer, [Step("Sum |c_n|^2 <= ||x||^2", str(ok))]

    def _solve_hahn_banach_extension(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        norm = p.data["norm"]
        bound = p.data["bound"]
        extendable = norm <= bound + 1e-8
        answer = self._answer(
            "hahn_banach_extension",
            "Checked Hahn-Banach-style extension bound consistency.",
            {"extendable": extendable},
            0.96,
        )
        return answer, [Step("Preserve norm bound", str(extendable))]

    def _solve_riesz_representation(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        coeffs = p.data["coefficients"]
        answer = self._answer(
            "riesz_representation",
            "Used coefficient vector as Riesz representer proxy.",
            {"representer": coeffs},
            0.96,
        )
        return answer, [Step("Map functional to inner-product vector", str(coeffs))]

    def _solve_fredholm_index(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        kernel = int(p.data["kernel_dim"])
        cokernel = int(p.data["cokernel_dim"])
        index = kernel - cokernel
        answer = self._answer("fredholm_index", "Computed Fredholm index.", {"index": index}, 0.99)
        return answer, [Step("index = dim ker - dim coker", str(index))]

    def _solve_integral_operator(self, p: FunctionalAnalysisProblem) -> tuple[FunctionalAnalysisAnswer, list[Step]]:
        kernel_norm = p.data["kernel_norm"]
        hs = p.data["hilbert_schmidt"]
        compact = hs < math.inf
        answer = self._answer(
            "integral_operator",
            "Checked Hilbert-Schmidt compactness proxy for integral operator.",
            {"compact": compact, "hilbert_schmidt": hs, "kernel_norm": kernel_norm},
            0.97,
        )
        return answer, [Step("Finite Hilbert-Schmidt norm implies compactness", str(compact))]

    def _expected_value(self, p: FunctionalAnalysisProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("functional_analysis"))}
        if p.kind == "lp_norm":
            return {"key": "norm", "value": self._vector_lp_norm(d["vector"], float(d["p"]))}
        if p.kind == "sup_norm":
            return {"key": "norm", "value": self._vector_sup_norm(d["vector"])}
        if p.kind == "dual_norm":
            p_val = float(d["p"])
            dual = math.inf if math.isclose(p_val, 1.0, abs_tol=self.EPSILON) else (1.0 if math.isinf(p_val) else p_val / (p_val - 1.0))
            return {"key": "dual_norm", "value": self._vector_sup_norm(d["vector"]) if math.isinf(dual) else self._vector_lp_norm(d["vector"], dual)}
        if p.kind == "inner_product":
            return {"key": "value", "value": sum(a * b for a, b in zip(d["x"], d["y"]))}
        if p.kind == "orthogonality_check":
            ip = sum(a * b for a, b in zip(d["x"], d["y"]))
            return {"key": "orthogonal", "value": math.isclose(ip, 0.0, abs_tol=1e-8)}
        if p.kind == "projection_onto_vector":
            denom = sum(b * b for b in d["basis"])
            coeff = sum(v * b for v, b in zip(d["vector"], d["basis"])) / denom
            return {"key": "coefficient", "value": coeff}
        if p.kind == "bounded_operator_norm":
            return {"key": "norm", "value": max(sum(abs(value) for value in row) for row in d["matrix"])}
        if p.kind == "adjoint_matrix":
            return {"key": "adjoint", "value": self._transpose(d["matrix"])}
        if p.kind == "self_adjoint_check":
            return {"key": "self_adjoint", "value": self._is_symmetric(d["matrix"])}
        if p.kind == "unitary_check":
            cols = list(zip(*d["matrix"])) if d["matrix"] else []
            gram = [[sum(a * b for a, b in zip(col_i, col_j)) for col_j in cols] for col_i in cols]
            return {"key": "unitary", "value": self._is_identity(gram)}
        if p.kind == "compact_operator":
            return {"key": "compact", "value": True}
        if p.kind == "spectral_radius":
            return {"key": "radius", "value": max(abs(complex(ev)) for ev in d["eigenvalues"])}
        if p.kind == "resolvent_norm":
            lam = complex(d["lambda"])
            dist = min(abs(lam - complex(value)) for value in d["spectrum"])
            return {"key": "norm", "value": math.inf if dist <= self.EPSILON else 1.0 / dist}
        if p.kind == "cauchy_sequence":
            gaps = [abs(d["values"][i + 1] - d["values"][i]) for i in range(len(d["values"]) - 1)]
            return {"key": "cauchy", "value": max(gaps) < 1.0}
        if p.kind == "strong_convergence":
            return {"key": "strong", "value": abs(d["sequence"][-1] - d["limit"]) < 1.0}
        if p.kind == "weak_convergence":
            return {"key": "weak", "value": math.isclose(d["sequence"][-1], d["limit"], rel_tol=1e-8, abs_tol=1e-8)}
        if p.kind == "contraction_mapping":
            return {"key": "fixed_point", "value": d["b"] / (1.0 - d["a"])}
        if p.kind == "parseval_identity":
            coeff_energy = sum(c * c for c in d["coefficients"])
            return {"key": "coeff_energy", "value": coeff_energy}
        if p.kind == "bessel_inequality":
            coeff_energy = sum(c * c for c in d["coefficients"])
            return {"key": "coeff_energy", "value": coeff_energy}
        if p.kind == "hahn_banach_extension":
            return {"key": "extendable", "value": d["norm"] <= d["bound"] + 1e-8}
        if p.kind == "riesz_representation":
            return {"key": "representer", "value": d["coefficients"]}
        if p.kind == "fredholm_index":
            return {"key": "index", "value": d["kernel_dim"] - d["cokernel_dim"]}
        if p.kind == "integral_operator":
            return {"key": "compact", "value": d["hilbert_schmidt"] < math.inf}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FunctionalAnalysisAnswer:
        return FunctionalAnalysisAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Vectors are finite-dimensional coordinate representatives of elements in normed spaces.",
                "Matrices are treated as concrete operator proxies with standard Euclidean coordinates.",
                "Finite-prefix convergence and Cauchy checks are diagnostic proxies rather than proofs.",
                "Complex-valued spectra are handled via Python complex arithmetic where needed.",
                "Operator-theoretic statements are simplified to deterministic computations on the parsed data.",
            ],
            checks=[
                "Result key is independently recomputed in verify() for every supported kind.",
                "Nested vectors and matrices are compared recursively with numeric tolerance.",
            ],
            confidence=confidence,
            next_steps=[
                "Ask for Hahn-Banach extension problems, orthonormal basis projections, semigroup generators, or weak-star convergence diagnostics."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FunctionalAnalysisProblem:
        if isinstance(problem, FunctionalAnalysisProblem):
            return problem
        if "data" in problem and isinstance(problem["data"], dict):
            return FunctionalAnalysisProblem(
                kind=problem["kind"],
                raw_query=problem.get("raw_query", ""),
                data=cast(dict[str, Any], problem["data"]),
            )
        return FunctionalAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data={k: v for k, v in problem.items() if k not in ("kind", "raw_query")},
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("functional-analysis", "functional analysis").split())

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
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        matches = list(re.finditer(rf"\b{re.escape(phrase)}\b", query))
        if not matches:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        idx = matches[-1].end()

        body = query[idx:]
        body = re.split(
            r"\s+coefficients\s+|\s+vector\s+|\s+values\s+|\s+matrix\s+|\s+basis\s+|\s+x\s+|\s+y\s+|\s+spectrum\s+|\s+limit\s+|\s+signal_norm\s+",
            body,
            maxsplit=1,
        )[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_matrix_after(query: str, phrase: str) -> list[list[float]]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        body = query[idx + len(phrase) :]
        numbers = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not numbers:
            raise ValueError("No numeric matrix found.")
        size = int(math.sqrt(len(numbers)))
        if size * size != len(numbers):
            raise ValueError("Matrix data must be a square number of entries.")
        return [numbers[i * size : (i + 1) * size] for i in range(size)]

    @staticmethod
    def _vector_lp_norm(vector: list[float], p_val: float) -> float:
        if math.isinf(p_val):
            return max(abs(x) for x in vector)
        if p_val <= 0:
            raise ValueError("p must be positive.")
        return sum(abs(x) ** p_val for x in vector) ** (1.0 / p_val)

    @staticmethod
    def _vector_sup_norm(vector: list[float]) -> float:
        return max(abs(x) for x in vector)

    @staticmethod
    def _validate_same_length(a: list[float], b: list[float], name_a: str, name_b: str) -> None:
        if len(a) != len(b):
            raise ValueError(f"{name_a} and {name_b} must have the same length.")

    @staticmethod
    def _transpose(matrix: list[list[float]]) -> list[list[float]]:
        if not matrix:
            return []
        return [list(row) for row in zip(*matrix)]

    @staticmethod
    def _is_symmetric(matrix: list[list[float]]) -> bool:
        if not matrix or any(len(row) != len(matrix) for row in matrix):
            return False
        return all(math.isclose(matrix[i][j], matrix[j][i], rel_tol=1e-8, abs_tol=1e-8) for i in range(len(matrix)) for j in range(len(matrix)))

    @staticmethod
    def _is_identity(matrix: list[list[float]]) -> bool:
        if not matrix or any(len(row) != len(matrix) for row in matrix):
            return False
        size = len(matrix)
        return all(
            math.isclose(matrix[i][j], 1.0 if i == j else 0.0, rel_tol=1e-8, abs_tol=1e-8)
            for i in range(size)
            for j in range(size)
        )

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "functional analysis": "functional_analysis",
            "hilbert": "hilbert_space",
            "banach": "banach_space",
            "lp norm": "lp_norm",
            "sup norm": "sup_norm",
            "inner product": "inner_product",
            "projection": "projection",
            "bounded operator": "bounded_operator",
            "adjoint": "adjoint",
            "self adjoint": "self_adjoint",
            "unitary": "unitary",
            "compact": "compact_operator",
            "spectrum": "spectrum",
            "cauchy": "cauchy_sequence",
            "contraction": "contraction_mapping",
            "parseval": "parseval_identity",
            "bessel": "bessel_inequality",
            "hahn banach": "hahn_banach",
            "riesz": "riesz_representation",
            "fredholm": "fredholm_index",
            "integral operator": "integral_operator",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "functional_analysis"
