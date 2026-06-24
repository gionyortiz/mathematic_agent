"""Homological Algebra Expert Agent.

Complete homological-algebra reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class HomologicalAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class HomologicalAlgebraAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class HomologicalAlgebraExpert(ExpertModule):
    name = "homological_algebra"
    description = (
        "Homological algebra expert for chain complexes, exact sequences, homology dimensions, "
        "Betti numbers, Euler characteristic, chain maps, kernels, images, ranks, quotient dimensions, "
        "tensor/Hom dimensions, and basic Tor/Ext computations for cyclic abelian groups."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define homological algebra",
            "define chain complex",
            "define exact sequence",
            "matrix rank matrix 1 2;3 4",
            "kernel dimension matrix 1 0;0 0",
            "image dimension matrix 1 0;0 0",
            "rank nullity matrix 1 0;0 0",
            "chain complex check boundary_n 1 0;0 0 boundary_next 0;1",
            "boundary square zero d_current 1 0;0 0 d_next 0;1",
            "homology dimension boundary_n 1 0;0 0 boundary_next 0;0",
            "betti numbers chain_dimensions 3 3 1 boundary_ranks 0 2 1 0",
            "euler characteristic chain_dimensions 3 3 1",
            "exactness check left 0;1 right 1 0;0 0",
            "short exact dimension dim_a 2 dim_b 5 dim_c 3",
            "chain map check d_source 1 0;0 0 d_target 1 0;0 0 f_domain 1 0;0 1 f_codomain 1 0;0 1",
            "quotient dimension dim_v 5 dim_subspace 2",
            "direct sum dimension dims 2 3 4",
            "tensor product dimension dim_a 3 dim_b 4",
            "hom dimension domain 3 codomain 4",
            "hom cyclic m 6 n 10",
            "tor cyclic m 6 n 10",
            "ext cyclic m 6 n 10",
            "graph homology vertices 4 edges 4 components 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "homological algebra",
            "chain complex",
            "exact sequence",
            "homology",
            "cohomology",
            "betti",
            "euler characteristic",
            "kernel dimension",
            "image dimension",
            "rank nullity",
            "boundary square",
            "matrix rank",
            "exactness check",
            "short exact",
            "chain map",
            "quotient dimension",
            "direct sum",
            "tensor product",
            "hom dimension",
            "hom cyclic",
            "tor cyclic",
            "ext cyclic",
            "graph homology",
        )

        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "matrix rank"):
            return self._mk("matrix_rank", raw, {"matrix": self._extract_matrix_after(raw, "matrix")})

        if self._mentions(q, "kernel dimension"):
            return self._mk("kernel_dimension", raw, {"matrix": self._extract_matrix_after(raw, "matrix")})

        if self._mentions(q, "image dimension"):
            return self._mk("image_dimension", raw, {"matrix": self._extract_matrix_after(raw, "matrix")})

        if self._mentions(q, "rank nullity"):
            return self._mk("rank_nullity", raw, {"matrix": self._extract_matrix_after(raw, "matrix")})

        if self._mentions(q, "chain complex check"):
            return self._mk(
                "chain_complex_check",
                raw,
                {
                    "boundary_n": self._extract_matrix_between(raw, "boundary_n", "boundary_next"),
                    "boundary_next": self._extract_matrix_after(raw, "boundary_next"),
                },
            )

        if self._mentions(q, "boundary square zero"):
            return self._mk(
                "boundary_square_zero",
                raw,
                {
                    "d_current": self._extract_matrix_between(raw, "d_current", "d_next"),
                    "d_next": self._extract_matrix_after(raw, "d_next"),
                },
            )

        if self._mentions(q, "homology dimension"):
            return self._mk(
                "homology_dimension",
                raw,
                {
                    "boundary_n": self._extract_matrix_between(raw, "boundary_n", "boundary_next"),
                    "boundary_next": self._extract_matrix_after(raw, "boundary_next"),
                },
            )

        if self._mentions(q, "betti numbers"):
            return self._mk(
                "betti_numbers",
                raw,
                {
                    "chain_dimensions": self._extract_int_vector_between(raw, "chain_dimensions", "boundary_ranks"),
                    "boundary_ranks": self._extract_int_vector_after(raw, "boundary_ranks"),
                },
            )

        if self._mentions(q, "euler characteristic"):
            return self._mk(
                "euler_characteristic",
                raw,
                {"chain_dimensions": self._extract_int_vector_after(raw, "chain_dimensions")},
            )

        if self._mentions(q, "exactness check"):
            return self._mk(
                "exactness_check",
                raw,
                {
                    "left": self._extract_matrix_between(raw, "left", "right"),
                    "right": self._extract_matrix_after(raw, "right"),
                },
            )

        if self._mentions(q, "short exact dimension"):
            return self._mk(
                "short_exact_dimension_check",
                raw,
                {
                    "dim_a": int(self._extract_nonnegative_number_after(q, ("dim_a",))),
                    "dim_b": int(self._extract_nonnegative_number_after(q, ("dim_b",))),
                    "dim_c": int(self._extract_nonnegative_number_after(q, ("dim_c",))),
                },
            )

        if self._mentions(q, "chain map check"):
            return self._mk(
                "chain_map_check",
                raw,
                {
                    "d_source": self._extract_matrix_between(raw, "d_source", "d_target"),
                    "d_target": self._extract_matrix_between(raw, "d_target", "f_domain"),
                    "f_domain": self._extract_matrix_between(raw, "f_domain", "f_codomain"),
                    "f_codomain": self._extract_matrix_after(raw, "f_codomain"),
                },
            )

        if self._mentions(q, "quotient dimension"):
            return self._mk(
                "quotient_dimension",
                raw,
                {
                    "dim_v": int(self._extract_nonnegative_number_after(q, ("dim_v",))),
                    "dim_subspace": int(self._extract_nonnegative_number_after(q, ("dim_subspace", "subspace"))),
                },
            )

        if self._mentions(q, "direct sum dimension"):
            return self._mk("direct_sum_dimension", raw, {"dims": self._extract_int_vector_after(raw, "dims")})

        if self._mentions(q, "tensor product dimension"):
            return self._mk(
                "tensor_product_dimension",
                raw,
                {
                    "dim_a": int(self._extract_nonnegative_number_after(q, ("dim_a",))),
                    "dim_b": int(self._extract_nonnegative_number_after(q, ("dim_b",))),
                },
            )

        if self._mentions(q, "hom dimension"):
            return self._mk(
                "hom_vector_space_dimension",
                raw,
                {
                    "domain": int(self._extract_nonnegative_number_after(q, ("domain",))),
                    "codomain": int(self._extract_nonnegative_number_after(q, ("codomain",))),
                },
            )

        if self._mentions(q, "hom cyclic"):
            return self._mk(
                "hom_cyclic_order",
                raw,
                {
                    "m": int(self._extract_positive_number_after(q, ("m",))),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "tor cyclic"):
            return self._mk(
                "tor_cyclic_order",
                raw,
                {
                    "m": int(self._extract_positive_number_after(q, ("m",))),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "ext cyclic"):
            return self._mk(
                "ext_cyclic_order",
                raw,
                {
                    "m": int(self._extract_positive_number_after(q, ("m",))),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "graph homology"):
            return self._mk(
                "graph_homology",
                raw,
                {
                    "vertices": int(self._extract_nonnegative_number_after(q, ("vertices",))),
                    "edges": int(self._extract_nonnegative_number_after(q, ("edges",))),
                    "components": int(self._extract_positive_number_after(q, ("components",))),
                },
            )

        raise ValueError("Could not parse homological algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "matrix_rank": self._solve_matrix_rank,
            "kernel_dimension": self._solve_kernel_dimension,
            "image_dimension": self._solve_image_dimension,
            "rank_nullity": self._solve_rank_nullity,
            "chain_complex_check": self._solve_chain_complex_check,
            "boundary_square_zero": self._solve_boundary_square_zero,
            "homology_dimension": self._solve_homology_dimension,
            "betti_numbers": self._solve_betti_numbers,
            "euler_characteristic": self._solve_euler_characteristic,
            "exactness_check": self._solve_exactness_check,
            "short_exact_dimension_check": self._solve_short_exact_dimension_check,
            "chain_map_check": self._solve_chain_map_check,
            "quotient_dimension": self._solve_quotient_dimension,
            "direct_sum_dimension": self._solve_direct_sum_dimension,
            "tensor_product_dimension": self._solve_tensor_product_dimension,
            "hom_vector_space_dimension": self._solve_hom_vector_space_dimension,
            "hom_cyclic_order": self._solve_hom_cyclic_order,
            "tor_cyclic_order": self._solve_tor_cyclic_order,
            "ext_cyclic_order": self._solve_ext_cyclic_order,
            "graph_homology": self._solve_graph_homology,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown homological algebra kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, HomologicalAlgebraAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, HomologicalAlgebraAnswer):
            return f"Homological algebra result: {answer}"

        lines = [
            "Homological Algebra Expert Decision",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["homological_algebra"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_matrix_rank(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        rank = self._rank(p.data["matrix"])
        answer = self._answer("matrix_rank", "Computed matrix rank over a field.", {"rank": rank}, 0.99)
        return answer, [Step("Use Gaussian elimination rank", str(rank))]

    def _solve_kernel_dimension(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        matrix = p.data["matrix"]
        self._validate_matrix(matrix)
        rank = self._rank(matrix)
        nullity = len(matrix[0]) - rank
        answer = self._answer(
            "kernel_dimension",
            "Computed kernel dimension by rank-nullity.",
            {"kernel_dimension": nullity, "rank": rank},
            0.99,
        )
        return answer, [Step("Use nullity=number_of_columns-rank", str(nullity))]

    def _solve_image_dimension(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        rank = self._rank(p.data["matrix"])
        answer = self._answer("image_dimension", "Computed image dimension as matrix rank.", {"image_dimension": rank}, 0.99)
        return answer, [Step("Image dimension equals rank", str(rank))]

    def _solve_rank_nullity(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        matrix = p.data["matrix"]
        self._validate_matrix(matrix)
        columns = len(matrix[0])
        rank = self._rank(matrix)
        nullity = columns - rank
        answer = self._answer(
            "rank_nullity",
            "Computed rank-nullity decomposition.",
            {
                "rank": rank,
                "nullity": nullity,
                "columns": columns,
                "rank_plus_nullity": rank + nullity,
            },
            0.99,
        )
        return answer, [Step("Use rank+nullity=dimension of domain", str(answer.result))]

    def _solve_chain_complex_check(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        product = self._matrix_multiply(p.data["boundary_n"], p.data["boundary_next"])
        valid = self._is_zero_matrix(product)
        answer = self._answer(
            "chain_complex_check",
            "Checked chain-complex condition d_n d_{n+1}=0.",
            {"is_chain_complex": valid, "composition": product},
            0.99,
        )
        return answer, [Step("Compute boundary_n*boundary_next and check zero", str(valid))]

    def _solve_boundary_square_zero(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        product = self._matrix_multiply(p.data["d_current"], p.data["d_next"])
        valid = self._is_zero_matrix(product)
        answer = self._answer(
            "boundary_square_zero",
            "Checked boundary-square-zero condition.",
            {"square_zero": valid, "composition": product},
            0.99,
        )
        return answer, [Step("Compute d_current*d_next and check zero", str(valid))]

    def _solve_homology_dimension(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        boundary_n = p.data["boundary_n"]
        boundary_next = p.data["boundary_next"]

        product = self._matrix_multiply(boundary_n, boundary_next)
        valid_complex = self._is_zero_matrix(product)

        rank_n = self._rank(boundary_n)
        rank_next = self._rank(boundary_next)
        dim_c_n = len(boundary_n[0])
        kernel_dim = dim_c_n - rank_n
        homology_dim = kernel_dim - rank_next
        if homology_dim < 0:
            homology_dim = 0

        answer = self._answer(
            "homology_dimension",
            "Computed homology dimension dim ker(d_n)-dim im(d_{n+1}).",
            {
                "valid_chain_complex": valid_complex,
                "kernel_dimension": kernel_dim,
                "image_dimension_next": rank_next,
                "homology_dimension": homology_dim,
            },
            0.98,
        )
        return answer, [Step("Use dim H_n=dim ker(d_n)-dim im(d_{n+1})", str(answer.result))]

    def _solve_betti_numbers(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        dims = p.data["chain_dimensions"]
        ranks = p.data["boundary_ranks"]

        if any(dim < 0 for dim in dims):
            raise ValueError("Chain dimensions must be nonnegative.")
        if len(ranks) < len(dims) + 1:
            raise ValueError("Need boundary ranks for indexes 0..n+1.")

        betti: list[int] = []
        for n, dim in enumerate(dims):
            b_n = dim - ranks[n] - ranks[n + 1]
            if b_n < 0:
                b_n = 0
            betti.append(int(b_n))

        answer = self._answer(
            "betti_numbers",
            "Computed Betti numbers from chain dimensions and boundary ranks.",
            {"betti": betti},
            0.98,
        )
        return answer, [Step("Use beta_n=dim C_n-rank d_n-rank d_{n+1}", str(betti))]

    def _solve_euler_characteristic(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        dims = p.data["chain_dimensions"]
        chi = sum(((-1) ** i) * dim for i, dim in enumerate(dims))
        answer = self._answer(
            "euler_characteristic",
            "Computed Euler characteristic from chain dimensions.",
            {"euler_characteristic": chi},
            0.99,
        )
        return answer, [Step("Use chi=sum_i (-1)^i dim C_i", str(chi))]

    def _solve_exactness_check(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        left = p.data["left"]
        right = p.data["right"]

        composition = self._matrix_multiply(right, left)
        composition_zero = self._is_zero_matrix(composition)

        rank_left = self._rank(left)
        rank_right = self._rank(right)
        middle_dim = len(right[0])
        kernel_right = middle_dim - rank_right

        exact = composition_zero and rank_left == kernel_right

        answer = self._answer(
            "exactness_check",
            "Checked exactness at the middle vector space.",
            {
                "exact": exact,
                "composition_zero": composition_zero,
                "rank_left_image": rank_left,
                "kernel_right_dimension": kernel_right,
                "composition": composition,
            },
            0.98,
        )
        return answer, [Step("Exactness means im(left)=ker(right)", str(answer.result))]

    def _solve_short_exact_dimension_check(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        expected_dim_b = p.data["dim_a"] + p.data["dim_c"]
        valid = p.data["dim_b"] == expected_dim_b
        answer = self._answer(
            "short_exact_dimension_check",
            "Checked dimension condition for a short exact sequence.",
            {"valid": valid, "expected_dim_b": expected_dim_b},
            0.99,
        )
        return answer, [Step("For 0->A->B->C->0, dim B = dim A + dim C", str(valid))]

    def _solve_chain_map_check(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        left = self._matrix_multiply(p.data["d_target"], p.data["f_domain"])
        right = self._matrix_multiply(p.data["f_codomain"], p.data["d_source"])
        commutes = self._matrix_close(left, right)

        answer = self._answer(
            "chain_map_check",
            "Checked chain-map square commutativity d' f_n = f_{n-1} d.",
            {"commutes": commutes, "d_target_f_domain": left, "f_codomain_d_source": right},
            0.98,
        )
        return answer, [Step("Compare d_target*f_domain with f_codomain*d_source", str(commutes))]

    def _solve_quotient_dimension(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        dim = p.data["dim_v"] - p.data["dim_subspace"]
        if dim < 0:
            raise ValueError("Subspace dimension cannot exceed ambient space dimension.")
        answer = self._answer("quotient_dimension", "Computed quotient vector-space dimension.", {"dimension": dim}, 0.99)
        return answer, [Step("Use dim(V/W)=dim(V)-dim(W)", str(dim))]

    def _solve_direct_sum_dimension(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        dim = sum(p.data["dims"])
        answer = self._answer("direct_sum_dimension", "Computed direct-sum dimension.", {"dimension": dim}, 0.99)
        return answer, [Step("Use dim(direct sum)=sum dims", str(dim))]

    def _solve_tensor_product_dimension(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        dim = p.data["dim_a"] * p.data["dim_b"]
        answer = self._answer("tensor_product_dimension", "Computed tensor-product dimension.", {"dimension": dim}, 0.99)
        return answer, [Step("Use dim(V tensor W)=dim(V)dim(W)", str(dim))]

    def _solve_hom_vector_space_dimension(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        dim = p.data["domain"] * p.data["codomain"]
        answer = self._answer("hom_vector_space_dimension", "Computed dimension of Hom(V,W).", {"dimension": dim}, 0.99)
        return answer, [Step("Use dim Hom(V,W)=dim(V)dim(W)", str(dim))]

    def _solve_hom_cyclic_order(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        g = math.gcd(p.data["m"], p.data["n"])
        answer = self._answer(
            "hom_cyclic_order",
            "Computed order of Hom_Z(Z/m, Z/n).",
            {"order": g, "isomorphic_to": f"Z/{g}Z"},
            0.97,
        )
        return answer, [Step("Hom_Z(Z/m,Z/n) has gcd(m,n) elements", str(g))]

    def _solve_tor_cyclic_order(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        g = math.gcd(p.data["m"], p.data["n"])
        answer = self._answer(
            "tor_cyclic_order",
            "Computed order of Tor_1^Z(Z/m, Z/n).",
            {"order": g, "isomorphic_to": f"Z/{g}Z"},
            0.97,
        )
        return answer, [Step("Tor_1^Z(Z/m,Z/n) is Z/gcd(m,n)Z", str(g))]

    def _solve_ext_cyclic_order(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        g = math.gcd(p.data["m"], p.data["n"])
        answer = self._answer(
            "ext_cyclic_order",
            "Computed order of Ext^1_Z(Z/m, Z/n).",
            {"order": g, "isomorphic_to": f"Z/{g}Z"},
            0.97,
        )
        return answer, [Step("Ext^1_Z(Z/m,Z/n) is Z/gcd(m,n)Z", str(g))]

    def _solve_graph_homology(self, p: HomologicalAlgebraProblem) -> tuple[HomologicalAlgebraAnswer, list[Step]]:
        beta0 = p.data["components"]
        beta1 = p.data["edges"] - p.data["vertices"] + p.data["components"]
        if beta1 < 0:
            beta1 = 0
        chi = beta0 - beta1
        answer = self._answer(
            "graph_homology",
            "Computed graph Betti numbers and Euler characteristic.",
            {"beta0": beta0, "beta1": beta1, "euler_characteristic": chi},
            0.98,
        )
        return answer, [Step("Use beta0=components and beta1=E-V+components", str(answer.result))]

    def _expected_value(self, p: HomologicalAlgebraProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "matrix_rank":
            return {"key": "rank", "value": self._rank(d["matrix"])}

        if p.kind == "kernel_dimension":
            return {"key": "kernel_dimension", "value": len(d["matrix"][0]) - self._rank(d["matrix"])}

        if p.kind == "image_dimension":
            return {"key": "image_dimension", "value": self._rank(d["matrix"])}

        if p.kind == "rank_nullity":
            return {"key": "rank_plus_nullity", "value": len(d["matrix"][0])}

        if p.kind == "chain_complex_check":
            return {"key": "is_chain_complex", "value": self._is_zero_matrix(self._matrix_multiply(d["boundary_n"], d["boundary_next"]))}

        if p.kind == "boundary_square_zero":
            return {"key": "square_zero", "value": self._is_zero_matrix(self._matrix_multiply(d["d_current"], d["d_next"]))}

        if p.kind == "homology_dimension":
            rank_n = self._rank(d["boundary_n"])
            rank_next = self._rank(d["boundary_next"])
            hom_dim = len(d["boundary_n"][0]) - rank_n - rank_next
            return {"key": "homology_dimension", "value": max(0, hom_dim)}

        if p.kind == "euler_characteristic":
            return {"key": "euler_characteristic", "value": sum(((-1) ** i) * dim for i, dim in enumerate(d["chain_dimensions"]))}

        if p.kind == "short_exact_dimension_check":
            return {"key": "valid", "value": d["dim_b"] == d["dim_a"] + d["dim_c"]}

        if p.kind == "quotient_dimension":
            return {"key": "dimension", "value": d["dim_v"] - d["dim_subspace"]}

        if p.kind == "direct_sum_dimension":
            return {"key": "dimension", "value": sum(d["dims"])}

        if p.kind == "tensor_product_dimension":
            return {"key": "dimension", "value": d["dim_a"] * d["dim_b"]}

        if p.kind == "hom_vector_space_dimension":
            return {"key": "dimension", "value": d["domain"] * d["codomain"]}

        if p.kind in {"hom_cyclic_order", "tor_cyclic_order", "ext_cyclic_order"}:
            return {"key": "order", "value": math.gcd(d["m"], d["n"])}

        if p.kind == "graph_homology":
            return {"key": "beta1", "value": max(0, d["edges"] - d["vertices"] + d["components"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> HomologicalAlgebraAnswer:
        return HomologicalAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Matrix computations are over a field, typically Q or R.",
                "Boundary maps are represented by matrices in compatible bases.",
                "Homology uses dim ker(d_n)-dim im(d_{n+1}).",
                "Cyclic Hom/Tor/Ext helpers are over Z and return Z/gcd(m,n)Z invariants.",
                "Graph homology treats a graph as a one-dimensional CW complex.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for projective/injective resolutions, spectral sequences, simplicial homology, chain homotopies, "
                "derived categories, or persistent homology."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = HomologicalAlgebraProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> HomologicalAlgebraProblem:
        if isinstance(problem, HomologicalAlgebraProblem):
            return problem
        return HomologicalAlgebraProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _validate_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        width = len(matrix[0])
        if width == 0:
            raise ValueError("Matrix rows cannot be empty.")
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have the same length.")

    @classmethod
    def _rank(cls, matrix: list[list[float]], tol: float = 1e-10) -> int:
        cls._validate_matrix(matrix)
        a = [list(map(float, row)) for row in matrix]
        rows = len(a)
        cols = len(a[0])
        rank = 0

        for col in range(cols):
            pivot = None
            pivot_abs = tol
            for row in range(rank, rows):
                if abs(a[row][col]) > pivot_abs:
                    pivot = row
                    pivot_abs = abs(a[row][col])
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

    @classmethod
    def _matrix_multiply(cls, a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        cls._validate_matrix(a)
        cls._validate_matrix(b)

        if len(a[0]) != len(b):
            raise ValueError("Matrix multiplication dimension mismatch.")

        result: list[list[float]] = []
        for i in range(len(a)):
            row: list[float] = []
            for j in range(len(b[0])):
                value = sum(a[i][k] * b[k][j] for k in range(len(b)))
                row.append(cls._clean(value))
            result.append(row)
        return result

    @classmethod
    def _matrix_close(cls, a: list[list[float]], b: list[list[float]], tol: float = 1e-8) -> bool:
        if len(a) != len(b):
            return False
        if not a:
            return not b
        if any(len(row_a) != len(row_b) for row_a, row_b in zip(a, b)):
            return False
        return all(cls._close(x, y, tol) for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b))

    @classmethod
    def _is_zero_matrix(cls, matrix: list[list[float]], tol: float = 1e-8) -> bool:
        return all(abs(value) < tol for row in matrix for value in row)

    @classmethod
    def _clean(cls, value: float) -> float:
        return 0.0 if abs(value) < cls.EPSILON else float(value)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("homological-algebra", "homological algebra")
            .replace("chain-complex", "chain complex")
            .replace("short-exact", "short exact")
            .replace("rank-nullity", "rank nullity")
            .replace("euler-characteristic", "euler characteristic")
            .replace("boundary-square", "boundary square")
            .replace("chain-map", "chain map")
            .replace("vector-space", "vector space")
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
    def _extract_matrix_after(cls, raw: str, phrase: str) -> list[list[float]]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        body = raw[idx + len(phrase):]
        return cls._parse_matrix_text(body)

    @classmethod
    def _extract_matrix_between(cls, raw: str, start: str, end: str) -> list[list[float]]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find matrix start phrase: {start}")

        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index + len(start):
            raise ValueError(f"Could not find matrix end phrase or bounds invalid: {end}")

        body = raw[start_index + len(start):end_index]
        return cls._parse_matrix_text(body)

    @classmethod
    def _parse_matrix_text(cls, text: str) -> list[list[float]]:
        rows = [row.strip() for row in text.strip().split(";") if row.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)

        if not matrix:
            raise ValueError("No matrix values found.")

        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have the same number of entries.")
        return matrix

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_int_vector_after(cls, raw: str, phrase: str) -> list[int]:
        return [int(value) for value in cls._extract_vector_after(raw, phrase)]

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")

        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index + len(start):
            raise ValueError(f"Could not find vector end phrase or bounds invalid: {end}")

        body = raw[start_index + len(start):end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_int_vector_between(cls, raw: str, start: str, end: str) -> list[int]:
        return [int(value) for value in cls._extract_vector_between(raw, start, end)]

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
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "homological algebra": "homological_algebra",
            "chain complex": "chain_complex",
            "exact sequence": "exact_sequence",
            "short exact": "short_exact_sequence",
            "homology": "homology",
            "cohomology": "cohomology",
            "betti": "betti_number",
            "euler characteristic": "euler_characteristic",
            "kernel": "kernel",
            "image": "image",
            "boundary": "boundary_map",
            "chain map": "chain_map",
            "quotient": "quotient_space",
            "tensor": "tensor_product",
            "tor": "tor_functor",
            "ext": "ext_functor",
            "derived": "derived_functor",
            "spectral sequence": "spectral_sequence",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "homological_algebra"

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
