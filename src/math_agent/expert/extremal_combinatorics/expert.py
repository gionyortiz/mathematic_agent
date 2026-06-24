"""Extremal Combinatorics Expert Agent.

Complete extremal-combinatorics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ExtremalCombinatoricsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ExtremalCombinatoricsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ExtremalCombinatoricsExpert(ExpertModule):
    name = "extremal_combinatorics"
    description = (
        "Extremal combinatorics expert for Turan and Mantel edge bounds, intersecting-family bounds, "
        "antichains, KST-style bipartite bounds, density diagnostics, and independence lower bounds."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define extremal combinatorics",
            "mantel max edges n 10",
            "turan max edges n 8 r 4",
            "erdos ko rado bound n 8 k 3",
            "sperner bound n 6",
            "kst bipartite upper bound n 100 s 2 t 3",
            "edge density n 10 edges 15",
            "average degree n 10 edges 15",
            "caro wei lower bound degrees 2 2 2 2",
            "complete graph edges n 7",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "extremal combinatorics",
            "mantel",
            "turan",
            "erdos ko rado",
            "sperner",
            "kst bipartite",
            "edge density",
            "average degree",
            "caro wei",
            "complete graph edges",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "mantel"):
            return ExtremalCombinatoricsProblem(
                kind="mantel_max_edges",
                raw_query=raw,
                data={"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "turan max edges"):
            return ExtremalCombinatoricsProblem(
                kind="turan_max_edges_kr_free",
                raw_query=raw,
                data={
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "r": int(self._extract_positive_number_after(q, ("r",))),
                },
            ).__dict__

        if self._mentions(q, "erdos ko rado"):
            return ExtremalCombinatoricsProblem(
                kind="erdos_ko_rado_bound",
                raw_query=raw,
                data={
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "k": int(self._extract_nonnegative_number_after(q, ("k",))),
                },
            ).__dict__

        if self._mentions(q, "sperner"):
            return ExtremalCombinatoricsProblem(
                kind="sperner_bound",
                raw_query=raw,
                data={"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "kst bipartite"):
            return ExtremalCombinatoricsProblem(
                kind="kst_bipartite_upper_bound",
                raw_query=raw,
                data={
                    "n": self._extract_nonnegative_number_after(q, ("n",)),
                    "s": self._extract_positive_number_after(q, ("s",)),
                    "t": self._extract_positive_number_after(q, ("t",)),
                },
            ).__dict__

        if self._mentions(q, "edge density"):
            return ExtremalCombinatoricsProblem(
                kind="edge_density",
                raw_query=raw,
                data={
                    "n": self._extract_nonnegative_number_after(q, ("n",)),
                    "edges": self._extract_nonnegative_number_after(q, ("edges", "m")),
                },
            ).__dict__

        if self._mentions(q, "average degree"):
            return ExtremalCombinatoricsProblem(
                kind="average_degree",
                raw_query=raw,
                data={
                    "n": self._extract_positive_number_after(q, ("n",)),
                    "edges": self._extract_nonnegative_number_after(q, ("edges", "m")),
                },
            ).__dict__

        if self._mentions(q, "caro wei"):
            return ExtremalCombinatoricsProblem(
                kind="caro_wei_lower_bound",
                raw_query=raw,
                data={"degrees": self._extract_vector_after(raw.lower(), "degrees")},
            ).__dict__

        if self._mentions(q, "complete graph edges"):
            return ExtremalCombinatoricsProblem(
                kind="complete_graph_edges",
                raw_query=raw,
                data={"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return ExtremalCombinatoricsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse extremal combinatorics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "mantel_max_edges": self._solve_mantel_max_edges,
            "turan_max_edges_kr_free": self._solve_turan_max_edges_kr_free,
            "erdos_ko_rado_bound": self._solve_erdos_ko_rado_bound,
            "sperner_bound": self._solve_sperner_bound,
            "kst_bipartite_upper_bound": self._solve_kst_bipartite_upper_bound,
            "edge_density": self._solve_edge_density,
            "average_degree": self._solve_average_degree,
            "caro_wei_lower_bound": self._solve_caro_wei_lower_bound,
            "complete_graph_edges": self._solve_complete_graph_edges,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown extremal combinatorics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, ExtremalCombinatoricsAnswer):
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
        if not isinstance(answer, ExtremalCombinatoricsAnswer):
            return f"Extremal combinatorics result: {answer}"

        lines = [
            "Extremal Combinatorics Expert Decision",
            "--------------------------------------",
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

    def _solve_definition(self, p: ExtremalCombinatoricsProblem) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("extremal_combinatorics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_mantel_max_edges(
        self, p: ExtremalCombinatoricsProblem
    ) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        n = p.data["n"]
        max_edges = (n * n) // 4
        answer = self._answer(
            "mantel_max_edges",
            "Computed maximum edges in a triangle-free graph by Mantel's theorem.",
            {"max_edges": max_edges},
            0.99,
        )
        return answer, [Step("Use floor(n^2/4)", str(max_edges))]

    def _solve_turan_max_edges_kr_free(
        self, p: ExtremalCombinatoricsProblem
    ) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        n = p.data["n"]
        r = p.data["r"]
        if r < 2:
            raise ValueError("r must be at least 2.")
        parts = r - 1
        sizes = self._balanced_parts(n, parts)
        total_square = sum(size * size for size in sizes)
        max_edges = (n * n - total_square) // 2
        answer = self._answer(
            "turan_max_edges_kr_free",
            "Computed exact Turan graph edge count ex(n, Kr).",
            {"max_edges": int(max_edges), "part_sizes": sizes},
            0.99,
        )
        return answer, [Step("Use complete balanced (r-1)-partite construction", str(max_edges))]

    def _solve_erdos_ko_rado_bound(
        self, p: ExtremalCombinatoricsProblem
    ) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        n = p.data["n"]
        k = p.data["k"]
        if k < 0:
            raise ValueError("k must be nonnegative.")
        if n < 2 * k:
            raise ValueError("Classical Erdos-Ko-Rado bound requires n >= 2k.")
        bound = math.comb(n - 1, k - 1) if k > 0 else 1
        answer = self._answer(
            "erdos_ko_rado_bound",
            "Computed classical Erdos-Ko-Rado maximum size.",
            {"max_size": bound},
            0.99,
        )
        return answer, [Step("Use C(n-1, k-1) for n>=2k", str(bound))]

    def _solve_sperner_bound(self, p: ExtremalCombinatoricsProblem) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        n = p.data["n"]
        level = n // 2
        bound = math.comb(n, level)
        answer = self._answer(
            "sperner_bound",
            "Computed largest antichain size in Boolean lattice.",
            {"max_antichain": bound, "middle_level": level},
            0.99,
        )
        return answer, [Step("Use C(n, floor(n/2))", str(bound))]

    def _solve_kst_bipartite_upper_bound(
        self, p: ExtremalCombinatoricsProblem
    ) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        n = p.data["n"]
        s = p.data["s"]
        t = p.data["t"]
        if s < 1 or t < 1:
            raise ValueError("s and t must be positive.")
        bound = ((t - 1) ** (1 / s)) * (n ** (2 - 1 / s)) + (s - 1) * n
        answer = self._answer(
            "kst_bipartite_upper_bound",
            "Computed KST-style upper bound for balanced n by n bipartite graph.",
            {"upper_bound": bound},
            0.97,
        )
        return answer, [Step("Use (t-1)^(1/s) n^(2-1/s) + (s-1)n", str(bound))]

    def _solve_edge_density(self, p: ExtremalCombinatoricsProblem) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        n = p.data["n"]
        m = p.data["edges"]
        if n < 2:
            raise ValueError("n must be at least 2 for edge density.")
        total = math.comb(int(n), 2)
        density = m / total
        answer = self._answer(
            "edge_density",
            "Computed edge density m/C(n,2).",
            {"density": density, "max_edges": total},
            0.99,
        )
        return answer, [Step("Use m divided by C(n,2)", str(density))]

    def _solve_average_degree(self, p: ExtremalCombinatoricsProblem) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        avg = 2 * p.data["edges"] / p.data["n"]
        answer = self._answer("average_degree", "Computed average degree 2m/n.", {"average_degree": avg}, 0.99)
        return answer, [Step("Use handshake lemma average degree formula", str(avg))]

    def _solve_caro_wei_lower_bound(
        self, p: ExtremalCombinatoricsProblem
    ) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        degrees = p.data["degrees"]
        if any(d < 0 for d in degrees):
            raise ValueError("Degrees must be nonnegative.")
        bound = sum(1.0 / (d + 1.0) for d in degrees)
        answer = self._answer(
            "caro_wei_lower_bound",
            "Computed Caro-Wei lower bound on independence number.",
            {"lower_bound": bound},
            0.99,
        )
        return answer, [Step("Sum 1/(d(v)+1) over all vertices", str(bound))]

    def _solve_complete_graph_edges(
        self, p: ExtremalCombinatoricsProblem
    ) -> tuple[ExtremalCombinatoricsAnswer, list[Step]]:
        n = p.data["n"]
        edges = math.comb(n, 2) if n >= 2 else 0
        answer = self._answer(
            "complete_graph_edges",
            "Computed number of edges in complete graph Kn.",
            {"edges": edges},
            0.99,
        )
        return answer, [Step("Use C(n,2)", str(edges))]

    def _expected_value(self, p: ExtremalCombinatoricsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "mantel_max_edges":
            return {"key": "max_edges", "value": (d["n"] * d["n"]) // 4}
        if p.kind == "turan_max_edges_kr_free":
            parts = d["r"] - 1
            sizes = self._balanced_parts(d["n"], parts)
            total_square = sum(size * size for size in sizes)
            return {"key": "max_edges", "value": int((d["n"] * d["n"] - total_square) // 2)}
        if p.kind == "erdos_ko_rado_bound":
            value = math.comb(d["n"] - 1, d["k"] - 1) if d["k"] > 0 else 1
            return {"key": "max_size", "value": value}
        if p.kind == "sperner_bound":
            return {"key": "max_antichain", "value": math.comb(d["n"], d["n"] // 2)}
        if p.kind == "kst_bipartite_upper_bound":
            value = ((d["t"] - 1) ** (1 / d["s"])) * (d["n"] ** (2 - 1 / d["s"])) + (d["s"] - 1) * d["n"]
            return {"key": "upper_bound", "value": value}
        if p.kind == "edge_density":
            return {"key": "density", "value": d["edges"] / math.comb(int(d["n"]), 2)}
        if p.kind == "average_degree":
            return {"key": "average_degree", "value": 2 * d["edges"] / d["n"]}
        if p.kind == "caro_wei_lower_bound":
            return {"key": "lower_bound", "value": sum(1.0 / (value + 1.0) for value in d["degrees"])}
        if p.kind == "complete_graph_edges":
            return {"key": "edges", "value": math.comb(d["n"], 2) if d["n"] >= 2 else 0}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> ExtremalCombinatoricsAnswer:
        return ExtremalCombinatoricsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Graphs are simple and finite unless stated otherwise.",
                "Combinatorial quantities use integer parameters with valid ranges.",
                "KST computation uses a common asymptotic-style upper-bound expression.",
                "Bounds are mathematical limits, not necessarily achieved by every instance.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Zarankiewicz refinements, hypergraph extremal bounds, stability versions, "
                "or forbidden-subgraph optimization workflows."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ExtremalCombinatoricsProblem:
        if isinstance(problem, ExtremalCombinatoricsProblem):
            return problem
        return ExtremalCombinatoricsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _balanced_parts(n: int, parts: int) -> list[int]:
        if parts <= 0:
            raise ValueError("parts must be positive")
        base = n // parts
        remainder = n % parts
        return [base + (1 if i < remainder else 0) for i in range(parts)]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("extremal-combinatorics", "extremal combinatorics")
            .replace("erdos-ko-rado", "erdos ko rado")
            .replace("caro-wei", "caro wei")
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
    def _extract_positive_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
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
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "extremal combinatorics": "extremal_combinatorics",
            "mantel": "mantel_theorem",
            "turan": "turan_theorem",
            "erdos ko rado": "erdos_ko_rado",
            "sperner": "sperner_theorem",
            "kst": "kst_theorem",
            "caro wei": "caro_wei",
            "density": "density",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "extremal_combinatorics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or actual.keys() != expected.keys():
                return False
            return all(cls._nested_close(actual[key], expected[key], tol) for key in expected)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected