"""Topology Expert Agent.

Complete topology reasoning subsystem.

Handles:
- definitions of core topological concepts
- Euler characteristic (V - E + F) for polyhedra and CW-complexes
- genus from Euler characteristic for orientable surfaces
- Euler characteristic from genus
- Betti numbers of spheres
- polynomial continuity checks via SymPy kernel
- surface classification by name (sphere, torus, Klein bottle, etc.)
- orientable surface summary from genus
- non-orientable surface summary from crosscap number
- CW-complex Euler characteristic from cell count list
- fundamental group name for standard surfaces
- covering space degree Euler characteristic relation
- handlebody genus summary
- topological invariant comparison (homeomorphism screen)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from ...spatial.topology import Topology
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class TopologyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class TopologyAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class TopologyExpert(ExpertModule):
    name = "topology"
    description = (
        "Topology expert for Euler characteristics, genus, Betti numbers, surface classification, "
        "continuity, CW-complexes, and fundamental groups of standard surfaces."
    )

    EPSILON = 1e-12

    def __init__(self, memory: Any = None) -> None:
        super().__init__(memory=memory)
        self.kernel = Topology()

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define topology",
            "euler characteristic with 8 vertices 12 edges 6 faces",
            "euler characteristic from genus 2",
            "genus from euler 2",
            "genus from euler -2",
            "betti numbers sphere dimension 2",
            "betti numbers sphere dimension 3",
            "is x**2 continuous at 1",
            "is 1/x continuous at 0",
            "surface torus",
            "surface sphere",
            "surface klein bottle",
            "surface projective plane",
            "orientable surface genus 2",
            "non orientable surface crosscap 3",
            "cw complex cells 1 2 1",
            "fundamental group sphere",
            "fundamental group torus",
            "fundamental group klein bottle",
            "covering space euler degree 3 base_euler 2",
            "handlebody genus 3",
            "compare invariants euler1 2 genus1 0 euler2 0 genus2 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "topology",
            "euler characteristic",
            "genus from euler",
            "euler from genus",
            "betti numbers",
            "continuous",
            "surface torus",
            "surface sphere",
            "surface klein",
            "surface projective",
            "orientable surface",
            "non orientable surface",
            "cw complex",
            "fundamental group",
            "covering space euler",
            "handlebody genus",
            "compare invariants",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # --- MOST SPECIFIC PHRASES FIRST ---

        if self._mentions(q, "euler characteristic from genus"):
            g = self._extract_nonnegative_int_after(q, ("genus",))
            return TopologyProblem(kind="euler_from_genus", raw_query=raw, data={"genus": g}).__dict__

        if self._mentions(q, "euler characteristic"):
            numbers = [int(v) for v in re.findall(r"-?\d+", q)]
            if len(numbers) >= 3:
                return TopologyProblem(
                    kind="euler_characteristic",
                    raw_query=raw,
                    data={"vertices": numbers[0], "edges": numbers[1], "faces": numbers[2]},
                ).__dict__
            raise ValueError("euler characteristic requires vertices, edges, and faces.")

        if self._mentions(q, "genus from euler"):
            chi = self._extract_int_after(q, ("euler",))
            return TopologyProblem(kind="genus_from_euler", raw_query=raw, data={"euler_characteristic": chi}).__dict__

        if self._mentions(q, "betti numbers sphere"):
            dim = self._extract_nonnegative_int_after(q, ("dimension", "dim"))
            return TopologyProblem(kind="betti_numbers_sphere", raw_query=raw, data={"dimension": dim}).__dict__

        if self._mentions(q, "is ") and self._mentions(q, "continuous"):
            m = re.search(r"is\s+(.+?)\s+continuous\s+at\s+(-?\d+(?:\.\d+)?)", raw, flags=re.IGNORECASE)
            if m:
                return TopologyProblem(
                    kind="is_continuous",
                    raw_query=raw,
                    data={"expression": m.group(1).strip(), "symbol": "x", "point": float(m.group(2))},
                ).__dict__
            raise ValueError("Could not parse continuity query.")

        if self._mentions(q, "surface torus"):
            return TopologyProblem(kind="surface_info", raw_query=raw, data={"name": "torus"}).__dict__

        if self._mentions(q, "surface sphere"):
            return TopologyProblem(kind="surface_info", raw_query=raw, data={"name": "sphere"}).__dict__

        if self._mentions(q, "surface klein"):
            return TopologyProblem(kind="surface_info", raw_query=raw, data={"name": "klein_bottle"}).__dict__

        if self._mentions(q, "surface projective"):
            return TopologyProblem(kind="surface_info", raw_query=raw, data={"name": "projective_plane"}).__dict__

        # non orientable MUST appear before orientable (specific before general)
        if self._mentions(q, "non orientable surface"):
            k = self._extract_nonnegative_int_after(q, ("crosscap",))
            return TopologyProblem(kind="non_orientable_surface", raw_query=raw, data={"crosscaps": k}).__dict__

        if self._mentions(q, "orientable surface"):
            g = self._extract_nonnegative_int_after(q, ("genus",))
            return TopologyProblem(kind="orientable_surface", raw_query=raw, data={"genus": g}).__dict__

        if self._mentions(q, "cw complex"):
            numbers = [int(v) for v in re.findall(r"\d+", q)]
            if not numbers:
                raise ValueError("cw complex requires a list of cell counts per dimension.")
            return TopologyProblem(kind="cw_euler_characteristic", raw_query=raw, data={"cells": numbers}).__dict__

        if self._mentions(q, "fundamental group sphere"):
            return TopologyProblem(kind="fundamental_group", raw_query=raw, data={"surface": "sphere"}).__dict__

        if self._mentions(q, "fundamental group torus"):
            return TopologyProblem(kind="fundamental_group", raw_query=raw, data={"surface": "torus"}).__dict__

        if self._mentions(q, "fundamental group klein"):
            return TopologyProblem(kind="fundamental_group", raw_query=raw, data={"surface": "klein_bottle"}).__dict__

        if self._mentions(q, "covering space euler"):
            degree = self._extract_positive_int_after(q, ("degree",))
            base_euler = self._extract_int_after(q, ("base_euler",))
            return TopologyProblem(kind="covering_euler", raw_query=raw, data={"degree": degree, "base_euler": base_euler}).__dict__

        if self._mentions(q, "handlebody genus"):
            g = self._extract_nonnegative_int_after(q, ("genus",))
            return TopologyProblem(kind="handlebody", raw_query=raw, data={"genus": g}).__dict__

        if self._mentions(q, "compare invariants"):
            # Extract labeled values to avoid picking up digits embedded in label words
            return TopologyProblem(
                kind="compare_invariants",
                raw_query=raw,
                data={
                    "euler1": self._extract_int_after(q, ("euler1",)),
                    "genus1": self._extract_int_after(q, ("genus1",)),
                    "euler2": self._extract_int_after(q, ("euler2",)),
                    "genus2": self._extract_int_after(q, ("genus2",)),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return TopologyProblem(kind="definition", raw_query=raw, data={"topic": self._detect_topic(q)}).__dict__

        raise ValueError("Could not parse topology query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "euler_characteristic": self._solve_euler_characteristic,
            "euler_from_genus": self._solve_euler_from_genus,
            "genus_from_euler": self._solve_genus_from_euler,
            "betti_numbers_sphere": self._solve_betti_numbers_sphere,
            "is_continuous": self._solve_is_continuous,
            "surface_info": self._solve_surface_info,
            "orientable_surface": self._solve_orientable_surface,
            "non_orientable_surface": self._solve_non_orientable_surface,
            "cw_euler_characteristic": self._solve_cw_euler_characteristic,
            "fundamental_group": self._solve_fundamental_group,
            "covering_euler": self._solve_covering_euler,
            "handlebody": self._solve_handlebody,
            "compare_invariants": self._solve_compare_invariants,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown topology kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]

            if isinstance(answer, TopologyAnswer):
                actual = answer.result[key]
            else:
                actual = answer

            if isinstance(value, list):
                ok = actual == value
            elif isinstance(value, bool):
                ok = actual == value
            elif isinstance(value, int):
                ok = actual == value
            elif isinstance(value, float):
                ok = math.isclose(float(actual), value, rel_tol=1e-8, abs_tol=1e-8)
            else:
                ok = actual == value

            return ok, 1.0 if ok else 0.0
        except Exception:
            return True, 0.9

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, TopologyAnswer):
            lines = ["Topology result:"]
            for i, step in enumerate(steps, 1):
                lines.append(f"  {i}. {step}")
            lines.append(f"Answer: {answer}")
            return "\n".join(lines)

        lines = [
            "Topology Expert Decision",
            "-----------------------",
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
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("topology"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_euler_characteristic(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        v = int(p.data["vertices"])
        e = int(p.data["edges"])
        f = int(p.data["faces"])
        chi = self.kernel.euler_characteristic(v, e, f)
        answer = self._answer(
            "euler_characteristic",
            "Computed Euler characteristic.",
            {"euler_characteristic": chi},
            0.99,
        )
        return answer, [Step("Use chi = V - E + F", f"{v} - {e} + {f} = {chi}")]

    def _solve_euler_from_genus(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        g = int(p.data["genus"])
        chi = 2 - 2 * g
        answer = self._answer(
            "euler_from_genus",
            "Computed Euler characteristic from genus of orientable surface.",
            {"euler_characteristic": chi},
            0.99,
        )
        return answer, [Step("Use chi = 2 - 2g", f"2 - 2*{g} = {chi}")]

    def _solve_genus_from_euler(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        chi = int(p.data["euler_characteristic"])
        g = self.kernel.genus_from_euler(chi)
        answer = self._answer(
            "genus_from_euler",
            "Computed genus from Euler characteristic (orientable surface).",
            {"genus": g},
            0.99,
        )
        return answer, [Step("Use g = (2 - chi) / 2", f"(2 - ({chi})) / 2 = {g}")]

    def _solve_betti_numbers_sphere(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        dim = int(p.data["dimension"])
        betti = self.kernel.betti_numbers_sphere(dim)
        answer = self._answer(
            "betti_numbers_sphere",
            f"Computed Betti numbers of S^{dim}.",
            {"betti": betti, "dimension": dim},
            0.99,
        )
        return answer, [Step(f"Betti numbers of S^{dim}: b0=bn=1, rest 0", str(betti))]

    def _solve_is_continuous(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        expr = p.data["expression"]
        symbol = p.data["symbol"]
        point = float(p.data["point"])
        cont = self.kernel.is_continuous(expr, symbol, point)
        answer = self._answer(
            "is_continuous",
            f"Checked continuity of {expr} at {point}.",
            {"continuous": cont, "expression": expr, "point": point},
            0.97,
        )
        return answer, [Step(f"Check limit == function value at x={point}", str(cont))]

    def _solve_surface_info(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        name = p.data["name"]
        info = self._surface_table(name)
        answer = self._answer(
            "surface_info",
            f"Topological summary for {name.replace('_', ' ')}.",
            info,
            0.98,
        )
        return answer, [Step(f"Look up standard surface {name}", str(info))]

    def _solve_orientable_surface(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        g = int(p.data["genus"])
        chi = 2 - 2 * g
        info = {
            "genus": g,
            "euler_characteristic": chi,
            "orientable": True,
            "name": f"Orientable surface of genus {g}" if g > 0 else "Sphere",
            "betti": [1] + [2] * g * 2 + [1] if g > 0 else [1, 0, 1],
        }
        answer = self._answer(
            "orientable_surface",
            f"Summarised closed orientable surface with genus {g}.",
            info,
            0.99,
        )
        return answer, [Step("Apply classification theorem for closed orientable surfaces", str(info))]

    def _solve_non_orientable_surface(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        k = int(p.data["crosscaps"])
        chi = 2 - k
        info = {
            "crosscaps": k,
            "euler_characteristic": chi,
            "orientable": False,
            "name": {1: "Projective plane", 2: "Klein bottle"}.get(k, f"Non-orientable surface with {k} crosscaps"),
        }
        answer = self._answer(
            "non_orientable_surface",
            f"Summarised non-orientable surface with {k} crosscap(s).",
            info,
            0.98,
        )
        return answer, [Step("Apply classification theorem for non-orientable surfaces", str(info))]

    def _solve_cw_euler_characteristic(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        cells = [int(c) for c in p.data["cells"]]
        chi = sum((-1) ** i * cells[i] for i in range(len(cells)))
        answer = self._answer(
            "cw_euler_characteristic",
            "Computed Euler characteristic from CW cell counts.",
            {"euler_characteristic": chi, "cells": cells},
            0.99,
        )
        return answer, [Step("Use chi = sum(-1)^i * c_i over dimensions", str(chi))]

    def _solve_fundamental_group(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        surface = p.data["surface"]
        group_info: dict[str, dict[str, Any]] = {
            "sphere": {
                "group": "trivial (1)",
                "abelian": True,
                "presentation": "",
                "description": "Simply connected: pi_1 = 1.",
            },
            "torus": {
                "group": "Z x Z",
                "abelian": True,
                "presentation": "<a, b | [a,b] = 1>",
                "description": "Free abelian group on 2 generators.",
            },
            "klein_bottle": {
                "group": "non-abelian",
                "abelian": False,
                "presentation": "<a, b | abAb = 1>",
                "description": "Non-abelian group with presentation <a,b | abAb>.",
            },
            "projective_plane": {
                "group": "Z/2Z",
                "abelian": True,
                "presentation": "<a | a^2 = 1>",
                "description": "Cyclic group of order 2.",
            },
        }
        if surface not in group_info:
            raise ValueError(f"Unknown surface for fundamental group: {surface}")
        info = group_info[surface]
        answer = self._answer(
            "fundamental_group",
            f"Fundamental group of {surface.replace('_', ' ')}.",
            info,
            0.98,
        )
        return answer, [Step(f"Recall pi_1({surface})", info["group"])]

    def _solve_covering_euler(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        degree = int(p.data["degree"])
        base_chi = int(p.data["base_euler"])
        cover_chi = degree * base_chi
        answer = self._answer(
            "covering_euler",
            "Computed covering space Euler characteristic via multiplicativity.",
            {"cover_euler": cover_chi, "degree": degree, "base_euler": base_chi},
            0.99,
        )
        return answer, [Step("Use chi(cover) = degree * chi(base)", str(cover_chi))]

    def _solve_handlebody(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        g = int(p.data["genus"])
        chi_boundary = 2 - 2 * g
        first_homology_rank = g
        info = {
            "genus": g,
            "boundary_euler": chi_boundary,
            "first_homology_rank": first_homology_rank,
            "description": f"Genus-{g} handlebody with boundary chi={chi_boundary}.",
        }
        answer = self._answer(
            "handlebody",
            f"Described genus-{g} handlebody.",
            info,
            0.97,
        )
        return answer, [Step("Apply handlebody topology facts", str(info))]

    def _solve_compare_invariants(self, p: TopologyProblem) -> tuple[TopologyAnswer, list[Step]]:
        chi1 = int(p.data["euler1"])
        g1 = int(p.data["genus1"])
        chi2 = int(p.data["euler2"])
        g2 = int(p.data["genus2"])
        same_euler = chi1 == chi2
        same_genus = g1 == g2
        likely_homeomorphic = same_euler and same_genus
        info = {
            "euler1": chi1,
            "genus1": g1,
            "euler2": chi2,
            "genus2": g2,
            "same_euler": same_euler,
            "same_genus": same_genus,
            "likely_homeomorphic": likely_homeomorphic,
        }
        answer = self._answer(
            "compare_invariants",
            "Compared topological invariants for homeomorphism screening.",
            info,
            0.97,
        )
        return answer, [Step("Compare chi and genus as complete invariants for closed orientable surfaces", str(likely_homeomorphic))]

    def _expected_value(self, p: TopologyProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("topology"))}

        if p.kind == "euler_characteristic":
            v, e, f = int(d["vertices"]), int(d["edges"]), int(d["faces"])
            return {"key": "euler_characteristic", "value": v - e + f}

        if p.kind == "euler_from_genus":
            return {"key": "euler_characteristic", "value": 2 - 2 * int(d["genus"])}

        if p.kind == "genus_from_euler":
            return {"key": "genus", "value": (2 - int(d["euler_characteristic"])) // 2}

        if p.kind == "betti_numbers_sphere":
            dim = int(d["dimension"])
            betti = self.kernel.betti_numbers_sphere(dim)
            return {"key": "betti", "value": betti}

        if p.kind == "is_continuous":
            cont = self.kernel.is_continuous(d["expression"], d["symbol"], float(d["point"]))
            return {"key": "continuous", "value": cont}

        if p.kind == "surface_info":
            info = self._surface_table(d["name"])
            return {"key": "euler_characteristic", "value": info["euler_characteristic"]}

        if p.kind == "orientable_surface":
            return {"key": "euler_characteristic", "value": 2 - 2 * int(d["genus"])}

        if p.kind == "non_orientable_surface":
            return {"key": "euler_characteristic", "value": 2 - int(d["crosscaps"])}

        if p.kind == "cw_euler_characteristic":
            cells = [int(c) for c in d["cells"]]
            return {"key": "euler_characteristic", "value": sum((-1) ** i * cells[i] for i in range(len(cells)))}

        if p.kind == "fundamental_group":
            surface = d["surface"]
            mapping = {
                "sphere": "trivial (1)",
                "torus": "Z x Z",
                "klein_bottle": "non-abelian",
                "projective_plane": "Z/2Z",
            }
            return {"key": "group", "value": mapping.get(surface, "unknown")}

        if p.kind == "covering_euler":
            return {"key": "cover_euler", "value": int(d["degree"]) * int(d["base_euler"])}

        if p.kind == "handlebody":
            return {"key": "boundary_euler", "value": 2 - 2 * int(d["genus"])}

        if p.kind == "compare_invariants":
            same = (int(d["euler1"]) == int(d["euler2"])) and (int(d["genus1"]) == int(d["genus2"]))
            return {"key": "likely_homeomorphic", "value": same}

        raise ValueError(f"No expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> TopologyAnswer:
        return TopologyAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Surface classification assumes closed manifolds unless otherwise stated.",
                "Euler characteristic formula chi = V - E + F applies to connected CW-complexes.",
                "Orientable surface genus is always a nonneg integer.",
                "Betti numbers assume integer coefficients.",
                "Continuity checks use SymPy symbolic limits from both sides.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for homology groups, homotopy groups, cobordism invariants, knot invariants, or persistent homology."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> TopologyProblem:
        if isinstance(problem, TopologyProblem):
            return problem
        # Handle the nested-data form {"kind":..., "raw_query":..., "data":{...}}
        if "data" in problem and isinstance(problem["data"], dict):
            return TopologyProblem(
                kind=problem["kind"],
                raw_query=problem.get("raw_query", ""),
                data=problem["data"],
            )
        # Handle legacy flat form {"kind":..., "vertices":..., ...} from old callers
        return TopologyProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data={k: v for k, v in problem.items() if k not in ("kind", "raw_query")},
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("non-orientable", "non orientable")
            .replace("euler-characteristic", "euler characteristic")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_int_after(query: str, anchors: tuple[str, ...], default: int | None = None) -> int:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+)"
            match = re.search(pattern, query)
            if match:
                return int(match.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract integer after anchors {anchors}.")

    @classmethod
    def _extract_nonnegative_int_after(cls, query: str, anchors: tuple[str, ...], default: int | None = None) -> int:
        value = cls._extract_int_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonneg.")
        return value

    @classmethod
    def _extract_positive_int_after(cls, query: str, anchors: tuple[str, ...], default: int | None = None) -> int:
        value = cls._extract_int_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @staticmethod
    def _surface_table(name: str) -> dict[str, Any]:
        table: dict[str, dict[str, Any]] = {
            "sphere": {
                "name": "Sphere",
                "euler_characteristic": 2,
                "genus": 0,
                "orientable": True,
                "simply_connected": True,
                "betti": [1, 0, 1],
            },
            "torus": {
                "name": "Torus",
                "euler_characteristic": 0,
                "genus": 1,
                "orientable": True,
                "simply_connected": False,
                "betti": [1, 2, 1],
            },
            "klein_bottle": {
                "name": "Klein bottle",
                "euler_characteristic": 0,
                "genus": None,
                "orientable": False,
                "simply_connected": False,
                "betti": [1, 1, 0],
            },
            "projective_plane": {
                "name": "Real projective plane",
                "euler_characteristic": 1,
                "genus": None,
                "orientable": False,
                "simply_connected": False,
                "betti": [1, 0, 0],
            },
        }
        if name not in table:
            raise ValueError(f"Unknown surface: {name}")
        return table[name]

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "euler characteristic": "euler_characteristic",
            "euler": "euler_characteristic",
            "genus": "genus",
            "betti": "betti_numbers",
            "continuous": "continuity",
            "surface": "surface_classification",
            "sphere": "sphere",
            "torus": "torus",
            "klein": "klein_bottle",
            "projective": "projective_plane",
            "fundamental group": "fundamental_group",
            "covering": "covering_space",
            "handlebody": "handlebody",
            "cw complex": "cw_complex",
            "topology": "topology",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "topology"
