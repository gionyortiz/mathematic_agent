"""General Topology Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GeneralTopologyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GeneralTopologyAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GeneralTopologyExpert(ExpertModule):
    name = "general_topology"
    description = (
        "General topology expert for open/closed sets, closure/interior in finite topologies, "
        "continuity, compactness, connectedness, and Hausdorff separation."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define topology",
            "open set definition",
            "closed set definition",
            "closure universe a,b,c topology empty ; a,b ; a,b,c set a",
            "interior universe a,b,c topology empty ; a,b ; a,b,c set a,b",
            "continuous map definition",
            "compactness definition",
            "connectedness definition",
            "hausdorff definition",
            "homeomorphism definition",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "topology",
            "open set",
            "closed set",
            "closure",
            "interior",
            "continuous map",
            "compact",
            "connected",
            "hausdorff",
            "homeomorphism",
            "basis",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "homeomorphism"):
            return self._mk("homeomorphism_definition", raw, {})

        if self._mentions(q, "continuous map", "continuity"):
            return self._mk("continuity_definition", raw, {})

        if self._mentions(q, "closed set"):
            return self._mk("closed_set_definition", raw, {})

        if self._mentions(q, "open set"):
            return self._mk("open_set_definition", raw, {})

        if self._mentions(q, "basis"):
            return self._mk("basis_definition", raw, {})

        if self._mentions(q, "compactness", "compact space", "compact"):
            return self._mk("compactness_definition", raw, {})

        if self._mentions(q, "connectedness", "connected space", "connected"):
            return self._mk("connectedness_definition", raw, {})

        if self._mentions(q, "hausdorff"):
            return self._mk("hausdorff_definition", raw, {})

        if self._mentions(q, "closure"):
            universe = self._extract_named_set(q, "universe", stop_tokens=("topology", "set"))
            topology = self._extract_topology(q)
            target = self._extract_named_set(q, "set", stop_tokens=())
            return self._mk(
                "closure_finite_topology",
                raw,
                {"universe": universe, "topology": topology, "target": target},
            )

        if self._mentions(q, "interior"):
            universe = self._extract_named_set(q, "universe", stop_tokens=("topology", "set"))
            topology = self._extract_topology(q)
            target = self._extract_named_set(q, "set", stop_tokens=())
            return self._mk(
                "interior_finite_topology",
                raw,
                {"universe": universe, "topology": topology, "target": target},
            )

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse general topology query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "open_set_definition": self._solve_open_set_definition,
            "closed_set_definition": self._solve_closed_set_definition,
            "closure_finite_topology": self._solve_closure_finite_topology,
            "interior_finite_topology": self._solve_interior_finite_topology,
            "continuity_definition": self._solve_continuity_definition,
            "compactness_definition": self._solve_compactness_definition,
            "connectedness_definition": self._solve_connectedness_definition,
            "hausdorff_definition": self._solve_hausdorff_definition,
            "basis_definition": self._solve_basis_definition,
            "homeomorphism_definition": self._solve_homeomorphism_definition,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown general topology kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GeneralTopologyAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._set_like_equal(actual, value)
            elif isinstance(value, float):
                ok = math.isclose(float(actual), float(value), rel_tol=1e-8, abs_tol=1e-8)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GeneralTopologyAnswer):
            return f"General topology result: {answer}"

        lines = [
            "General Topology Expert Decision",
            "--------------------------------",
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

    def _solve_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["general_topology"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_open_set_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        definition = self.knowledge["open_set"]
        answer = self._answer("open_set", "Provided definition of open set.", {"definition": definition}, 0.97)
        return answer, [Step("Recall open-set axiom", definition)]

    def _solve_closed_set_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        definition = self.knowledge["closed_set"]
        answer = self._answer("closed_set", "Provided definition of closed set.", {"definition": definition}, 0.97)
        return answer, [Step("Use complement characterization", definition)]

    def _solve_closure_finite_topology(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        universe = p.data["universe"]
        topology = p.data["topology"]
        target = p.data["target"]

        closed_sets = [self._sorted_list(set(universe) - set(open_set)) for open_set in topology]
        containing_closed = [c for c in closed_sets if set(target).issubset(set(c))]
        if not containing_closed:
            raise ValueError("No closed sets contain target. Check topology/universe consistency.")

        closure_set = set(containing_closed[0])
        for closed in containing_closed[1:]:
            closure_set &= set(closed)

        closure_value = self._sorted_list(closure_set)
        answer = self._answer(
            "closure",
            "Computed closure as intersection of all closed supersets.",
            {"closure": closure_value},
            0.98,
        )
        steps = [
            Step("Compute closed sets as complements of opens", str(closed_sets)),
            Step("Filter closed supersets containing target", str(containing_closed)),
            Step("Intersect them to obtain closure", str(closure_value)),
        ]
        return answer, steps

    def _solve_interior_finite_topology(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        topology = p.data["topology"]
        target = p.data["target"]

        contained_open = [u for u in topology if set(u).issubset(set(target))]
        interior_set: set[str] = set()
        for open_set in contained_open:
            interior_set |= set(open_set)

        interior_value = self._sorted_list(interior_set)
        answer = self._answer(
            "interior",
            "Computed interior as union of all open subsets contained in target.",
            {"interior": interior_value},
            0.98,
        )
        steps = [
            Step("Select open subsets of target", str(contained_open)),
            Step("Take union of selected open sets", str(interior_value)),
        ]
        return answer, steps

    def _solve_continuity_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        definition = self.knowledge["continuous_map"]
        answer = self._answer("continuous_map", "Provided topological continuity definition.", {"definition": definition}, 0.96)
        return answer, [Step("Use preimage-of-open criterion", definition)]

    def _solve_compactness_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        definition = self.knowledge["compactness"]
        answer = self._answer("compactness", "Provided compactness definition.", {"definition": definition}, 0.96)
        return answer, [Step("Use open-cover finite-subcover property", definition)]

    def _solve_connectedness_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        definition = self.knowledge["connectedness"]
        answer = self._answer("connectedness", "Provided connectedness definition.", {"definition": definition}, 0.96)
        return answer, [Step("Use no-separation criterion", definition)]

    def _solve_hausdorff_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        definition = self.knowledge["hausdorff"]
        answer = self._answer("hausdorff", "Provided Hausdorff separation axiom definition.", {"definition": definition}, 0.96)
        return answer, [Step("Use disjoint neighborhoods of distinct points", definition)]

    def _solve_basis_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        definition = self.knowledge["basis"]
        answer = self._answer("basis", "Provided basis definition.", {"definition": definition}, 0.96)
        return answer, [Step("Recall basis-generated topology rule", definition)]

    def _solve_homeomorphism_definition(self, p: GeneralTopologyProblem) -> tuple[GeneralTopologyAnswer, list[Step]]:
        definition = self.knowledge["homeomorphism"]
        answer = self._answer("homeomorphism", "Provided homeomorphism definition.", {"definition": definition}, 0.96)
        return answer, [Step("Use continuous bijection with continuous inverse", definition)]

    def _expected_value(self, p: GeneralTopologyProblem) -> dict[str, Any]:
        if p.kind == "definition":
            topic = p.data["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["general_topology"])}
        if p.kind == "open_set_definition":
            return {"key": "definition", "value": self.knowledge["open_set"]}
        if p.kind == "closed_set_definition":
            return {"key": "definition", "value": self.knowledge["closed_set"]}
        if p.kind == "continuity_definition":
            return {"key": "definition", "value": self.knowledge["continuous_map"]}
        if p.kind == "compactness_definition":
            return {"key": "definition", "value": self.knowledge["compactness"]}
        if p.kind == "connectedness_definition":
            return {"key": "definition", "value": self.knowledge["connectedness"]}
        if p.kind == "hausdorff_definition":
            return {"key": "definition", "value": self.knowledge["hausdorff"]}
        if p.kind == "basis_definition":
            return {"key": "definition", "value": self.knowledge["basis"]}
        if p.kind == "homeomorphism_definition":
            return {"key": "definition", "value": self.knowledge["homeomorphism"]}
        if p.kind == "closure_finite_topology":
            universe = p.data["universe"]
            topology = p.data["topology"]
            target = p.data["target"]
            closed_sets = [set(universe) - set(open_set) for open_set in topology]
            containing_closed = [c for c in closed_sets if set(target).issubset(c)]
            value = set(containing_closed[0])
            for c in containing_closed[1:]:
                value &= c
            return {"key": "closure", "value": self._sorted_list(value)}
        if p.kind == "interior_finite_topology":
            topology = p.data["topology"]
            target = p.data["target"]
            value: set[str] = set()
            for open_set in topology:
                if set(open_set).issubset(set(target)):
                    value |= set(open_set)
            return {"key": "interior", "value": self._sorted_list(value)}
        raise ValueError(f"No expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> GeneralTopologyAnswer:
        return GeneralTopologyAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Set notations are interpreted in finite-space form when explicit topology data is supplied.",
                "Topology input is assumed valid (contains empty and whole space, stable under unions/intersections).",
            ],
            checks=["Primary outputs are independently recomputed during verify()."],
            confidence=confidence,
            next_steps=["Ask for subspace/product topology, quotient topology, or separation axiom comparisons."],
        )

    def _coerce(self, problem: dict[str, Any]) -> GeneralTopologyProblem:
        if isinstance(problem, GeneralTopologyProblem):
            return problem
        return GeneralTopologyProblem(problem["kind"], problem.get("raw_query", ""), problem.get("data", {}))

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return GeneralTopologyProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().replace("general-topology", "general topology").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @classmethod
    def _extract_named_set(cls, query: str, anchor: str, stop_tokens: tuple[str, ...]) -> list[str]:
        pattern = rf"\b{re.escape(anchor)}\b\s*(.*)"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Missing '{anchor}' segment.")
        segment = match.group(1)
        if stop_tokens:
            stop_pattern = rf"\b(?:{'|'.join(re.escape(s) for s in stop_tokens)})\b"
            stop = re.search(stop_pattern, segment)
            if stop:
                segment = segment[: stop.start()]

        tokens = [token.strip() for token in segment.split(",") if token.strip()]
        cleaned: list[str] = []
        for token in tokens:
            for part in token.split():
                if part in {"empty", "none", "{}", "set", "topology", "universe", ";"}:
                    continue
                if part not in cleaned:
                    cleaned.append(part)
        return cleaned

    @classmethod
    def _extract_topology(cls, query: str) -> list[list[str]]:
        pattern = r"\btopology\b\s*(.*?)(?=\bset\b|$)"
        match = re.search(pattern, query)
        if not match:
            raise ValueError("Missing topology segment.")
        segment = match.group(1).strip()
        if not segment:
            raise ValueError("Topology segment is empty.")

        rows = [row.strip() for row in segment.split(";") if row.strip()]
        topology: list[list[str]] = []
        for row in rows:
            if row in {"empty", "{}", "none"}:
                topology.append([])
                continue
            items = []
            for part in [p.strip() for p in row.split(",") if p.strip()]:
                for atom in part.split():
                    if atom and atom not in {"set", "topology", "universe"} and atom not in items:
                        items.append(atom)
            topology.append(items)

        if not topology:
            raise ValueError("Failed to parse topology open sets.")
        return topology

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "open": "open_set",
            "closed": "closed_set",
            "continuous": "continuous_map",
            "compact": "compactness",
            "connected": "connectedness",
            "hausdorff": "hausdorff",
            "basis": "basis",
            "homeomorphism": "homeomorphism",
            "topology": "topology",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "general_topology"

    @staticmethod
    def _sorted_list(values: set[str] | list[str]) -> list[str]:
        return sorted(set(values))

    @classmethod
    def _set_like_equal(cls, actual: list[str], expected: list[str]) -> bool:
        return cls._sorted_list(actual) == cls._sorted_list(expected)
