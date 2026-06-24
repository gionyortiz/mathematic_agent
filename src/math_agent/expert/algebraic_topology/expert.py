"""Algebraic Topology Expert Agent.

Complete algebraic-topology reasoning subsystem.

Handles:
- topological spaces
- continuity
- homeomorphism concept
- homotopy concept
- fundamental group basics
- homology group basics
- Betti numbers
- Euler characteristic
- simplicial complexes
- connected components
- graph/cell complex Euler characteristic
- sphere/torus/projective plane/Klein bottle invariants
- covering space basics
- CW complex basics
- classification of compact surfaces
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AlgebraicTopologyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AlgebraicTopologyAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AlgebraicTopologyExpert(ExpertModule):
    name = "algebraic_topology"
    description = (
        "Algebraic topology expert for homotopy, homology, fundamental groups, "
        "Betti numbers, Euler characteristic, simplicial complexes, surfaces, "
        "covering spaces, and CW complexes."
    )

    SURFACE_INVARIANTS: dict[str, dict[str, Any]] = {
        "sphere": {
            "symbol": "S^2",
            "orientable": True,
            "genus": 0,
            "euler_characteristic": 2,
            "fundamental_group": "trivial group",
            "betti_numbers": [1, 0, 1],
        },
        "torus": {
            "symbol": "T^2",
            "orientable": True,
            "genus": 1,
            "euler_characteristic": 0,
            "fundamental_group": "Z x Z",
            "betti_numbers": [1, 2, 1],
        },
        "double torus": {
            "symbol": "Sigma_2",
            "orientable": True,
            "genus": 2,
            "euler_characteristic": -2,
            "fundamental_group": "<a1,b1,a2,b2 | [a1,b1][a2,b2]=1>",
            "betti_numbers": [1, 4, 1],
        },
        "projective plane": {
            "symbol": "RP^2",
            "orientable": False,
            "genus": "nonorientable genus 1",
            "euler_characteristic": 1,
            "fundamental_group": "Z/2Z",
            "betti_numbers": [1, 0, 0],
        },
        "klein bottle": {
            "symbol": "K",
            "orientable": False,
            "genus": "nonorientable genus 2",
            "euler_characteristic": 0,
            "fundamental_group": "<a,b | aba^-1=b^-1>",
            "betti_numbers": [1, 1, 0],
        },
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define algebraic topology",
            "define homotopy",
            "define fundamental group",
            "fundamental group of circle",
            "fundamental group of sphere",
            "fundamental group of torus",
            "homology of sphere",
            "homology of torus",
            "betti numbers sphere",
            "betti numbers torus",
            "euler characteristic vertices 4 edges 6 faces 4",
            "euler characteristic betti 1 2 1",
            "surface invariant torus",
            "surface invariant klein bottle",
            "classification orientable genus 3",
            "classification nonorientable genus 4",
            "simplicial complex vertices 4 edges 5 faces 2",
            "connected components vertices 5 edges 0 1 1 2 3 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "algebraic topology",
            "topological space",
            "continuous map",
            "homeomorphism",
            "homotopy",
            "homology",
            "cohomology",
            "fundamental group",
            "betti",
            "euler characteristic",
            "simplicial complex",
            "cw complex",
            "covering space",
            "manifold",
            "surface invariant",
            "classification",
            "orientable genus",
            "nonorientable genus",
            "sphere",
            "torus",
            "klein bottle",
            "projective plane",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return AlgebraicTopologyProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "fundamental group"):
            space = self._detect_space(q)
            return AlgebraicTopologyProblem(
                kind="fundamental_group_known_space",
                raw_query=raw,
                data={"space": space},
            ).__dict__

        if self._mentions(q, "homology"):
            space = self._detect_space(q)
            return AlgebraicTopologyProblem(
                kind="homology_known_space",
                raw_query=raw,
                data={"space": space},
            ).__dict__

        if self._mentions(q, "euler characteristic") and self._mentions(q, "vertices", "edges", "faces"):
            return AlgebraicTopologyProblem(
                kind="euler_characteristic_cell_counts",
                raw_query=raw,
                data={
                    "vertices": int(self._extract_number_after(q, ("vertices", "v"))),
                    "edges": int(self._extract_number_after(q, ("edges", "e"))),
                    "faces": int(self._extract_number_after(q, ("faces", "f"))),
                },
            ).__dict__

        if self._mentions(q, "euler characteristic") and self._mentions(q, "betti"):
            betti = [int(x) for x in self._extract_numbers(q)]
            return AlgebraicTopologyProblem(
                kind="euler_characteristic_betti",
                raw_query=raw,
                data={"betti": betti},
            ).__dict__

        if self._mentions(q, "betti numbers", "betti"):
            space = self._detect_space(q)
            return AlgebraicTopologyProblem(
                kind="betti_numbers_known_space",
                raw_query=raw,
                data={"space": space},
            ).__dict__

        if self._mentions(q, "surface invariant", "surface invariants"):
            space = self._detect_space(q)
            return AlgebraicTopologyProblem(
                kind="surface_invariants",
                raw_query=raw,
                data={"space": space},
            ).__dict__

        if self._mentions(q, "classification nonorientable genus", "nonorientable genus"):
            genus = int(self._last_number(q))
            return AlgebraicTopologyProblem(
                kind="nonorientable_surface_classification",
                raw_query=raw,
                data={"genus": genus},
            ).__dict__

        if self._mentions(q, "classification orientable genus", "orientable genus"):
            genus = int(self._last_number(q))
            return AlgebraicTopologyProblem(
                kind="orientable_surface_classification",
                raw_query=raw,
                data={"genus": genus},
            ).__dict__

        if self._mentions(q, "simplicial complex"):
            return AlgebraicTopologyProblem(
                kind="simplicial_complex_counts",
                raw_query=raw,
                data={
                    "vertices": int(self._extract_number_after(q, ("vertices", "v"))),
                    "edges": int(self._extract_number_after(q, ("edges", "e"))),
                    "faces": int(self._extract_number_after(q, ("faces", "f"), default=0)),
                },
            ).__dict__

        if self._mentions(q, "connected components"):
            nums = [int(x) for x in self._extract_numbers(q)]
            if not nums:
                raise ValueError("Connected components query needs vertex count and edge pairs.")
            vertices = nums[0]
            edge_values = nums[1:]
            if len(edge_values) % 2 != 0:
                raise ValueError("Edges must be listed as pairs.")
            edges = [(edge_values[i], edge_values[i + 1]) for i in range(0, len(edge_values), 2)]
            return AlgebraicTopologyProblem(
                kind="connected_components_graph",
                raw_query=raw,
                data={"vertices": vertices, "edges": edges},
            ).__dict__

        raise ValueError("Could not parse algebraic topology query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "fundamental_group_known_space": self._solve_fundamental_group,
            "homology_known_space": self._solve_homology,
            "betti_numbers_known_space": self._solve_betti_numbers,
            "euler_characteristic_cell_counts": self._solve_euler_from_cells,
            "euler_characteristic_betti": self._solve_euler_from_betti,
            "surface_invariants": self._solve_surface_invariants,
            "orientable_surface_classification": self._solve_orientable_surface,
            "nonorientable_surface_classification": self._solve_nonorientable_surface,
            "simplicial_complex_counts": self._solve_simplicial_complex_counts,
            "connected_components_graph": self._solve_connected_components,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown algebraic topology kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AlgebraicTopologyAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "euler_characteristic_cell_counts":
                expected = p.data["vertices"] - p.data["edges"] + p.data["faces"]
                ok = result["euler_characteristic"] == expected

            elif p.kind == "euler_characteristic_betti":
                expected = sum(((-1) ** i) * b for i, b in enumerate(p.data["betti"]))
                ok = result["euler_characteristic"] == expected

            elif p.kind == "surface_invariants":
                space = p.data["space"]
                expected = self.SURFACE_INVARIANTS[space]["euler_characteristic"]
                ok = result["euler_characteristic"] == expected

            elif p.kind == "orientable_surface_classification":
                genus = p.data["genus"]
                ok = result["euler_characteristic"] == 2 - 2 * genus

            elif p.kind == "nonorientable_surface_classification":
                genus = p.data["genus"]
                ok = result["euler_characteristic"] == 2 - genus

            elif p.kind == "connected_components_graph":
                ok = result["components"] >= 1 if p.data["vertices"] > 0 else result["components"] == 0

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AlgebraicTopologyAnswer):
            return f"Algebraic topology result: {answer}"

        lines = [
            "Algebraic Topology Expert Decision",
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
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("algebraic_topology"))

        answer = AlgebraicTopologyAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual algebraic-topology query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for a surface invariant, homology group, or Euler characteristic calculation."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_fundamental_group(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        space = p.data["space"]
        invariant = self._surface_or_basic_space(space)
        group = invariant["fundamental_group"]

        answer = AlgebraicTopologyAnswer(
            topic="fundamental_group",
            conclusion=f"Returned known fundamental group for {space}.",
            result={"space": space, "fundamental_group": group},
            assumptions=["Using standard known topological space invariants."],
            checks=["Fundamental group matched from built-in invariant table."],
            confidence=0.94,
            next_steps=["Ask for homology or covering space interpretation."],
        )
        return answer, [Step("Look up known pi1 invariant", f"pi1({space}) = {group}")]

    def _solve_homology(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        space = p.data["space"]
        invariant = self._surface_or_basic_space(space)
        betti = invariant["betti_numbers"]

        groups = []
        for index, value in enumerate(betti):
            if value == 0:
                groups.append(f"H_{index} = 0")
            elif value == 1:
                groups.append(f"H_{index} = Z")
            else:
                groups.append(f"H_{index} = Z^{value}")

        answer = AlgebraicTopologyAnswer(
            topic="homology",
            conclusion=f"Returned free homology summary for {space}.",
            result={"space": space, "homology": groups, "betti_numbers": betti},
            assumptions=["Torsion is omitted except where the known table explicitly requires more detail."],
            checks=["Betti numbers matched from known invariant table."],
            confidence=0.90,
            next_steps=["Ask for cohomology or torsion-aware homology."],
        )
        return answer, [Step("Map Betti numbers to free homology ranks", str(groups))]

    def _solve_betti_numbers(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        space = p.data["space"]
        invariant = self._surface_or_basic_space(space)
        betti = invariant["betti_numbers"]

        answer = AlgebraicTopologyAnswer(
            topic="betti_numbers",
            conclusion=f"Returned Betti numbers for {space}.",
            result={"space": space, "betti_numbers": betti},
            assumptions=["Using standard low-dimensional topological invariants."],
            checks=["Betti numbers pulled from expert invariant registry."],
            confidence=0.94,
            next_steps=["Ask for Euler characteristic from these Betti numbers."],
        )
        return answer, [Step("Retrieve Betti numbers", str(betti))]

    def _solve_euler_from_cells(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        vertices = p.data["vertices"]
        edges = p.data["edges"]
        faces = p.data["faces"]
        chi = vertices - edges + faces

        answer = AlgebraicTopologyAnswer(
            topic="euler_characteristic",
            conclusion="Computed Euler characteristic from cell counts.",
            result={"vertices": vertices, "edges": edges, "faces": faces, "euler_characteristic": chi},
            assumptions=["2D cell complex with vertices, edges, and faces."],
            checks=[f"chi = V - E + F = {vertices} - {edges} + {faces} = {chi}"],
            confidence=0.99,
            next_steps=["Ask for Betti-number interpretation."],
        )
        return answer, [Step("Apply Euler characteristic formula", f"chi = {chi}")]

    def _solve_euler_from_betti(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        betti = p.data["betti"]
        chi = sum(((-1) ** i) * value for i, value in enumerate(betti))

        answer = AlgebraicTopologyAnswer(
            topic="euler_characteristic",
            conclusion="Computed Euler characteristic from Betti numbers.",
            result={"betti_numbers": betti, "euler_characteristic": chi},
            assumptions=["Finite-dimensional homology ranks."],
            checks=[f"chi = sum((-1)^i b_i) = {chi}"],
            confidence=0.99,
            next_steps=["Ask for surface classification using chi."],
        )
        return answer, [Step("Apply alternating Betti sum", f"chi = {chi}")]

    def _solve_surface_invariants(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        space = p.data["space"]
        invariant = self._surface_or_basic_space(space)

        answer = AlgebraicTopologyAnswer(
            topic="surface_invariants",
            conclusion=f"Returned standard algebraic-topology invariants for {space}.",
            result=dict(invariant),
            assumptions=["Closed standard surface unless otherwise stated."],
            checks=["Invariant table includes Euler characteristic and fundamental group."],
            confidence=0.94,
            next_steps=["Ask for classification by genus or homology details."],
        )
        return answer, [Step("Retrieve surface invariant packet", str(invariant))]

    def _solve_orientable_surface(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        genus = p.data["genus"]
        if genus < 0:
            raise ValueError("Genus cannot be negative.")

        chi = 2 - 2 * genus
        betti = [1, 2 * genus, 1] if genus >= 0 else []

        answer = AlgebraicTopologyAnswer(
            topic="orientable_surface_classification",
            conclusion=f"Classified closed orientable surface of genus {genus}.",
            result={
                "surface": f"closed orientable surface genus {genus}",
                "euler_characteristic": chi,
                "betti_numbers": betti,
                "orientable": True,
            },
            assumptions=["Closed connected orientable surface."],
            checks=[f"chi = 2 - 2g = {chi}"],
            confidence=0.96,
            next_steps=["Ask for fundamental group presentation."],
        )
        return answer, [Step("Use orientable surface classification", f"chi = {chi}")]

    def _solve_nonorientable_surface(self, p: AlgebraicTopologyProblem) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        genus = p.data["genus"]
        if genus <= 0:
            raise ValueError("Nonorientable genus must be positive.")

        chi = 2 - genus

        answer = AlgebraicTopologyAnswer(
            topic="nonorientable_surface_classification",
            conclusion=f"Classified closed nonorientable surface of genus {genus}.",
            result={
                "surface": f"closed nonorientable surface genus {genus}",
                "euler_characteristic": chi,
                "orientable": False,
            },
            assumptions=["Closed connected nonorientable surface."],
            checks=[f"chi = 2 - k = {chi}"],
            confidence=0.96,
            next_steps=["Ask for homology with torsion."],
        )
        return answer, [Step("Use nonorientable surface classification", f"chi = {chi}")]

    def _solve_simplicial_complex_counts(
        self, p: AlgebraicTopologyProblem
    ) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        vertices = p.data["vertices"]
        edges = p.data["edges"]
        faces = p.data["faces"]
        chi = vertices - edges + faces

        answer = AlgebraicTopologyAnswer(
            topic="simplicial_complex",
            conclusion="Computed basic simplicial-complex cell-count invariants.",
            result={"vertices": vertices, "edges": edges, "faces_2simplices": faces, "euler_characteristic": chi},
            assumptions=["Counts are for 0-, 1-, and 2-simplices only."],
            checks=[f"chi = V - E + F = {chi}"],
            confidence=0.97,
            next_steps=["Ask for homology if boundary maps are provided."],
        )
        return answer, [Step("Compute simplicial Euler characteristic", f"chi = {chi}")]

    def _solve_connected_components(
        self, p: AlgebraicTopologyProblem
    ) -> tuple[AlgebraicTopologyAnswer, list[Step]]:
        vertices = p.data["vertices"]
        edges = p.data["edges"]
        components = self._connected_components(vertices, edges)

        answer = AlgebraicTopologyAnswer(
            topic="connected_components",
            conclusion="Computed connected components of a graph as a 1-dimensional complex.",
            result={"vertices": vertices, "edges": edges, "components": len(components), "component_sets": components},
            assumptions=["Vertices are labeled 0 through n-1.", "Edges are undirected."],
            checks=["Union-find/component search completed."],
            confidence=0.98,
            next_steps=["Ask for Betti-0 or graph Euler characteristic."],
        )
        return answer, [Step("Run graph component search", str(components))]

    def _surface_or_basic_space(self, space: str) -> dict[str, Any]:
        if space in self.SURFACE_INVARIANTS:
            return self.SURFACE_INVARIANTS[space]

        basic = {
            "circle": {
                "symbol": "S^1",
                "orientable": True,
                "euler_characteristic": 0,
                "fundamental_group": "Z",
                "betti_numbers": [1, 1],
            },
            "disk": {
                "symbol": "D^2",
                "orientable": True,
                "euler_characteristic": 1,
                "fundamental_group": "trivial group",
                "betti_numbers": [1, 0],
            },
            "point": {
                "symbol": "*",
                "orientable": True,
                "euler_characteristic": 1,
                "fundamental_group": "trivial group",
                "betti_numbers": [1],
            },
        }

        if space in basic:
            return basic[space]

        raise ValueError(f"No built-in invariant table for space: {space}")

    @staticmethod
    def _connected_components(vertices: int, edges: list[tuple[int, int]]) -> list[list[int]]:
        adjacency = {i: set() for i in range(vertices)}
        for a, b in edges:
            if a not in adjacency or b not in adjacency:
                raise ValueError("Edge contains vertex outside valid range.")
            adjacency[a].add(b)
            adjacency[b].add(a)

        seen = set()
        components = []

        for vertex in range(vertices):
            if vertex in seen:
                continue
            stack = [vertex]
            component = []
            seen.add(vertex)

            while stack:
                current = stack.pop()
                component.append(current)
                for neighbor in adjacency[current]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        stack.append(neighbor)

            components.append(sorted(component))

        return components

    def _coerce(self, problem: dict[str, Any]) -> AlgebraicTopologyProblem:
        if isinstance(problem, AlgebraicTopologyProblem):
            return problem
        return AlgebraicTopologyProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "algebraic topology": "algebraic_topology",
            "topological space": "topological_space",
            "continuous map": "continuous_map",
            "homeomorphism": "homeomorphism",
            "homotopy": "homotopy",
            "fundamental group": "fundamental_group",
            "homology": "homology",
            "cohomology": "cohomology",
            "betti": "betti_numbers",
            "euler characteristic": "euler_characteristic",
            "simplicial complex": "simplicial_complex",
            "cw complex": "cw_complex",
            "covering space": "covering_space",
            "manifold": "manifold",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "algebraic_topology"

    @staticmethod
    def _detect_space(query: str) -> str:
        mapping = {
            "double torus": "double torus",
            "klein bottle": "klein bottle",
            "projective plane": "projective plane",
            "circle": "circle",
            "sphere": "sphere",
            "torus": "torus",
            "disk": "disk",
            "point": "point",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        raise ValueError("Could not detect known topological space.")
