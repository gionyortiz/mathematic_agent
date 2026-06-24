"""Graph Theory Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GraphTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GraphTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GraphTheoryExpert(ExpertModule):
    name = "graph_theory"
    description = "Graph theory expert for core invariants, formulas, and definitions."

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define graph theory",
            "degree sum 14 find number of edges",
            "complete graph edges for n 8",
            "tree with 12 vertices how many edges",
            "is graph eulerian with degrees 2 2 4 6",
            "planar graph with v 8 and e 12 find faces",
            "define bipartite graph",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "graph theory",
            "graph",
            "vertex",
            "edge",
            "degree",
            "complete graph",
            "tree",
            "eulerian",
            "planar",
            "bipartite",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Keep specific formula intents before broad "define" routing.
        if self._mentions(q, "degree sum", "sum of degrees"):
            total = int(self._extract_number_after(q, ("sum", "degrees", "degree")))
            return self._mk("handshaking_edges_from_degree_sum", raw, {"degree_sum": total})

        if self._mentions(q, "complete graph", "k n") and self._mentions(q, "edge", "edges"):
            n = int(self._extract_positive_number_after(q, ("n",)))
            return self._mk("complete_graph_edges", raw, {"n": n})

        if self._mentions(q, "tree") and self._mentions(q, "vertex", "vertices"):
            n = int(self._extract_positive_number_after(q, ("vertex", "vertices", "v")))
            return self._mk("tree_edges", raw, {"vertices": n})

        if self._mentions(q, "eulerian"):
            degs = self._extract_all_integers_after_label(q, "degrees")
            if not degs:
                degs = self._extract_all_integers(q)
            return self._mk("eulerian_check", raw, {"degrees": degs})

        if self._mentions(q, "planar") and self._mentions(q, "face", "faces", "f"):
            v = int(self._extract_positive_number_after(q, ("v", "vertices", "vertex")))
            e = int(self._extract_positive_number_after(q, ("e", "edges", "edge")))
            return self._mk("planar_faces_from_ve", raw, {"v": v, "e": e})

        if self._mentions(q, "bipartite") and self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("bipartite_definition", raw, {})

        if self._mentions(q, "connected") and self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("connected_definition", raw, {})

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse graph theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "handshaking_edges_from_degree_sum": self._solve_handshaking_edges,
            "complete_graph_edges": self._solve_complete_graph_edges,
            "tree_edges": self._solve_tree_edges,
            "eulerian_check": self._solve_eulerian_check,
            "planar_faces_from_ve": self._solve_planar_faces,
            "bipartite_definition": self._solve_bipartite_definition,
            "connected_definition": self._solve_connected_definition,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown graph theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GraphTheoryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, float):
                ok = math.isclose(float(actual), float(value), rel_tol=1e-8, abs_tol=1e-8)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GraphTheoryAnswer):
            return f"Graph theory result: {answer}"

        lines = [
            "Graph Theory Expert Decision",
            "---------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for idx, step in enumerate(steps, 1):
            lines.append(f"  {idx}. {step}")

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

    def _solve_definition(self, p: GraphTheoryProblem) -> tuple[GraphTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["graph_theory"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_handshaking_edges(self, p: GraphTheoryProblem) -> tuple[GraphTheoryAnswer, list[Step]]:
        s = p.data["degree_sum"]
        if s < 0:
            raise ValueError("Degree sum must be nonnegative.")
        if s % 2 != 0:
            raise ValueError("Degree sum must be even in an undirected graph.")
        edges = s // 2
        answer = self._answer(
            "handshaking_lemma",
            "Computed number of edges from degree sum.",
            {"edges": edges},
            0.99,
        )
        return answer, [Step("Use sum(deg(v)) = 2|E|", f"|E| = {s}/2 = {edges}")]

    def _solve_complete_graph_edges(self, p: GraphTheoryProblem) -> tuple[GraphTheoryAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            raise ValueError("n must be nonnegative.")
        edges = n * (n - 1) // 2
        answer = self._answer(
            "complete_graph",
            "Computed number of edges in complete graph K_n.",
            {"edges": edges},
            0.99,
        )
        return answer, [Step("Use |E(K_n)| = n(n-1)/2", f"{n}({n}-1)/2 = {edges}")]

    def _solve_tree_edges(self, p: GraphTheoryProblem) -> tuple[GraphTheoryAnswer, list[Step]]:
        v = p.data["vertices"]
        if v <= 0:
            raise ValueError("Tree must have at least one vertex.")
        edges = v - 1
        answer = self._answer("tree", "Computed number of edges in a tree.", {"edges": edges}, 0.99)
        return answer, [Step("Use tree identity |E| = |V| - 1", f"{v} - 1 = {edges}")]

    def _solve_eulerian_check(self, p: GraphTheoryProblem) -> tuple[GraphTheoryAnswer, list[Step]]:
        degs = p.data["degrees"]
        if not degs:
            raise ValueError("Provide a degree sequence for Eulerian check.")
        all_even = all(d % 2 == 0 for d in degs)
        answer = self._answer(
            "eulerian_graph",
            "Checked Eulerian condition from degree parity.",
            {"is_eulerian": all_even, "degrees": degs},
            0.98,
        )
        return answer, [Step("Check all vertex degrees are even", str(all_even))]

    def _solve_planar_faces(self, p: GraphTheoryProblem) -> tuple[GraphTheoryAnswer, list[Step]]:
        v = p.data["v"]
        e = p.data["e"]
        if v <= 0:
            raise ValueError("Number of vertices must be positive.")
        f = 2 - v + e
        if f <= 0:
            raise ValueError("Computed faces must be positive for a connected planar graph.")
        answer = self._answer(
            "euler_formula",
            "Computed number of faces from Euler's formula.",
            {"faces": f},
            0.98,
        )
        return answer, [Step("Use V - E + F = 2", f"F = 2 - {v} + {e} = {f}")]

    def _solve_bipartite_definition(self, p: GraphTheoryProblem) -> tuple[GraphTheoryAnswer, list[Step]]:
        definition = self.knowledge["bipartite_graph"]
        answer = self._answer("bipartite_graph", "Provided bipartite graph definition.", {"definition": definition}, 0.96)
        return answer, [Step("State standard bipartite partition criterion", "two-set partition")]

    def _solve_connected_definition(self, p: GraphTheoryProblem) -> tuple[GraphTheoryAnswer, list[Step]]:
        definition = self.knowledge["connected_graph"]
        answer = self._answer("connected_graph", "Provided connected graph definition.", {"definition": definition}, 0.96)
        return answer, [Step("State path-based connectedness criterion", "path between every pair")]

    def _expected_value(self, p: GraphTheoryProblem) -> dict[str, Any]:
        if p.kind == "handshaking_edges_from_degree_sum":
            s = p.data["degree_sum"]
            return {"key": "edges", "value": s // 2}
        if p.kind == "complete_graph_edges":
            n = p.data["n"]
            return {"key": "edges", "value": n * (n - 1) // 2}
        if p.kind == "tree_edges":
            v = p.data["vertices"]
            return {"key": "edges", "value": v - 1}
        if p.kind == "eulerian_check":
            degs = p.data["degrees"]
            return {"key": "is_eulerian", "value": all(d % 2 == 0 for d in degs)}
        if p.kind == "planar_faces_from_ve":
            v = p.data["v"]
            e = p.data["e"]
            return {"key": "faces", "value": 2 - v + e}
        if p.kind in {"definition", "bipartite_definition", "connected_definition"}:
            return {"key": "definition", "value": self.solve(self._problem_to_dict(p))[0].result["definition"]}
        raise ValueError(f"No expected value mapping for {p.kind}")

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
        assumptions: list[str] | None = None,
        checks: list[str] | None = None,
        next_steps: list[str] | None = None,
    ) -> GraphTheoryAnswer:
        return GraphTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=assumptions or ["Simple undirected graph unless stated otherwise."],
            checks=checks or ["Result follows standard graph-theory identity."],
            confidence=confidence,
            next_steps=next_steps or ["Provide a concrete graph if structural checks are needed."],
        )

    def _detect_topic(self, q: str) -> str:
        topic_order = [
            "handshaking_lemma",
            "complete_graph",
            "eulerian_graph",
            "bipartite_graph",
            "connected_graph",
            "euler_formula",
            "tree",
            "degree",
            "edge",
            "vertex",
            "graph",
            "graph_theory",
        ]
        for key in topic_order:
            if key.replace("_", " ") in q:
                return key
        return "graph_theory"

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = GraphTheoryProblem(kind=kind, raw_query=raw, data=data)
        return self._problem_to_dict(p)

    @staticmethod
    def _problem_to_dict(p: GraphTheoryProblem) -> dict[str, Any]:
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> GraphTheoryProblem:
        if isinstance(problem, GraphTheoryProblem):
            return problem
        return GraphTheoryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _extract_number_after(text: str, labels: tuple[str, ...]) -> float:
        label_pat = "|".join(re.escape(lbl) for lbl in labels)
        pattern = rf"(?:{label_pat})\s*(?:=|:)?\s*(-?\d+(?:\.\d+)?)"
        m = re.search(pattern, text)
        if not m:
            numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
            if not numbers:
                raise ValueError(f"Could not extract number for labels {labels}.")
            return float(numbers[-1])
        return float(m.group(1))

    @staticmethod
    def _extract_positive_number_after(text: str, labels: tuple[str, ...]) -> float:
        value = GraphTheoryExpert._extract_number_after(text, labels)
        if value <= 0:
            raise ValueError(f"Expected positive number for labels {labels}, got {value}.")
        return value

    @staticmethod
    def _extract_all_integers_after_label(text: str, label: str) -> list[int]:
        m = re.search(rf"{re.escape(label)}\s*(?:=|:)?\s*([\d\s,\-]+)", text)
        if not m:
            return []
        return [int(x) for x in re.findall(r"-?\d+", m.group(1))]

    @staticmethod
    def _extract_all_integers(text: str) -> list[int]:
        return [int(x) for x in re.findall(r"-?\d+", text)]
