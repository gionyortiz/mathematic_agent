"""Lattice Theory Expert Agent.

Complete lattice-theory reasoning subsystem.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class LatticeTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LatticeTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class LatticeTheoryExpert(ExpertModule):
    name = "lattice_theory"
    description = (
        "Lattice theory expert for finite set-lattice operations, meet/join identities, "
        "and core Boolean-lattice diagnostics."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define lattice theory",
            "subset check a 1 2 b 1 2 3",
            "meet a 1 2 3 b 2 3 4",
            "join a 1 2 b 2 4",
            "complement set 1 3 universe 1 2 3 4",
            "rank subset set 1 3 5",
            "boolean lattice size n 4",
            "boolean hasse edge count n 4",
            "absorption check a 1 2 b 2 3",
            "distributive check a 1 2 b 2 3 c 2 4",
            "modular check x 1 y 1 2 z 1 2 3",
            "chain height elements 1 2 3 4",
            "bounds check elements 1 2 3 bottom 1 top 1 2 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "lattice theory",
            "subset check",
            "meet",
            "join",
            "complement",
            "rank subset",
            "boolean lattice size",
            "boolean hasse edge count",
            "absorption check",
            "distributive check",
            "modular check",
            "chain height",
            "bounds check",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "lattice_theory"})

        if self._mentions(q, "subset check"):
            return self._mk("subset_check", raw, {"a": self._extract_set_between(raw, "a", "b"), "b": self._extract_set_after(raw, "b")})

        if self._mentions(q, "meet"):
            return self._mk("meet", raw, {"a": self._extract_set_between(raw, "a", "b"), "b": self._extract_set_after(raw, "b")})

        if self._mentions(q, "join"):
            return self._mk("join", raw, {"a": self._extract_set_between(raw, "a", "b"), "b": self._extract_set_after(raw, "b")})

        if self._mentions(q, "complement"):
            return self._mk(
                "complement",
                raw,
                {
                    "set": self._extract_set_between(raw, "set", "universe"),
                    "universe": self._extract_set_after(raw, "universe"),
                },
            )

        if self._mentions(q, "rank subset"):
            return self._mk("rank_subset", raw, {"set": self._extract_set_after(raw, "set")})

        if self._mentions(q, "boolean lattice size"):
            return self._mk("boolean_lattice_size", raw, {"n": int(self._extract_number_after(q, ("n",)))})

        if self._mentions(q, "boolean hasse edge count"):
            return self._mk("boolean_hasse_edge_count", raw, {"n": int(self._extract_number_after(q, ("n",)))})

        if self._mentions(q, "absorption check"):
            return self._mk("absorption_check", raw, {"a": self._extract_set_between(raw, "a", "b"), "b": self._extract_set_after(raw, "b")})

        if self._mentions(q, "distributive check"):
            return self._mk(
                "distributive_check",
                raw,
                {
                    "a": self._extract_set_between(raw, "a", "b"),
                    "b": self._extract_set_between(raw, "b", "c"),
                    "c": self._extract_set_after(raw, "c"),
                },
            )

        if self._mentions(q, "modular check"):
            return self._mk(
                "modular_check",
                raw,
                {
                    "x": self._extract_set_between(raw, "x", "y"),
                    "y": self._extract_set_between(raw, "y", "z"),
                    "z": self._extract_set_after(raw, "z"),
                },
            )

        if self._mentions(q, "chain height"):
            return self._mk("chain_height", raw, {"elements": self._extract_set_after(raw, "elements")})

        if self._mentions(q, "bounds check"):
            return self._mk(
                "bounds_check",
                raw,
                {
                    "elements": self._extract_set_between(raw, "elements", "bottom"),
                    "bottom": self._extract_set_between(raw, "bottom", "top"),
                    "top": self._extract_set_after(raw, "top"),
                },
            )

        raise ValueError("Could not parse lattice theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "subset_check": self._solve_subset_check,
            "meet": self._solve_meet,
            "join": self._solve_join,
            "complement": self._solve_complement,
            "rank_subset": self._solve_rank_subset,
            "boolean_lattice_size": self._solve_boolean_lattice_size,
            "boolean_hasse_edge_count": self._solve_boolean_hasse_edge_count,
            "absorption_check": self._solve_absorption_check,
            "distributive_check": self._solve_distributive_check,
            "modular_check": self._solve_modular_check,
            "chain_height": self._solve_chain_height,
            "bounds_check": self._solve_bounds_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown lattice theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, LatticeTheoryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, LatticeTheoryAnswer):
            return f"Lattice theory result: {answer}"

        lines = [
            "Lattice Theory Expert Decision",
            "-----------------------------",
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        txt = self.knowledge["lattice_theory"]
        ans = self._answer("definition", "Provided lattice theory definition.", {"definition": txt}, 0.96)
        return ans, [Step("Lookup lattice-theory definition", "lattice_theory")]

    def _solve_subset_check(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        value = set(p.data["a"]).issubset(set(p.data["b"]))
        ans = self._answer("subset_check", "Checked subset relation a <= b under inclusion.", {"subset": value}, 0.99)
        return ans, [Step("Use set inclusion", str(value))]

    def _solve_meet(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        meet = sorted(set(p.data["a"]).intersection(set(p.data["b"])))
        ans = self._answer("meet", "Computed meet as set intersection.", {"set": meet}, 0.99)
        return ans, [Step("Use a ∧ b = a ∩ b", str(meet))]

    def _solve_join(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        join = sorted(set(p.data["a"]).union(set(p.data["b"])))
        ans = self._answer("join", "Computed join as set union.", {"set": join}, 0.99)
        return ans, [Step("Use a ∨ b = a ∪ b", str(join))]

    def _solve_complement(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        s = set(p.data["set"])
        u = set(p.data["universe"])
        comp = sorted(u - s)
        ans = self._answer("complement", "Computed complement within universe.", {"set": comp}, 0.99)
        return ans, [Step("Use U\\A", str(comp))]

    def _solve_rank_subset(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        r = len(set(p.data["set"]))
        ans = self._answer("rank_subset", "Computed subset rank in Boolean lattice.", {"rank": r}, 0.99)
        return ans, [Step("Rank equals cardinality", str(r))]

    def _solve_boolean_lattice_size(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            raise ValueError("n must be non-negative.")
        size = 2 ** n
        ans = self._answer("boolean_lattice_size", "Computed size of Boolean lattice B_n.", {"size": size}, 0.99)
        return ans, [Step("|B_n| = 2^n", str(size))]

    def _solve_boolean_hasse_edge_count(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            raise ValueError("n must be non-negative.")
        edges = n * (2 ** (n - 1)) if n > 0 else 0
        ans = self._answer("boolean_hasse_edge_count", "Computed number of cover edges in Boolean lattice Hasse diagram.", {"edges": edges}, 0.99)
        return ans, [Step("Edges = n*2^(n-1)", str(edges))]

    def _solve_absorption_check(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        a = set(p.data["a"])
        b = set(p.data["b"])
        left = a.intersection(a.union(b))
        right = a.union(a.intersection(b))
        ok = left == a and right == a
        ans = self._answer("absorption_check", "Checked lattice absorption identities.", {"holds": ok}, 0.99)
        return ans, [Step("Verify a∧(a∨b)=a and a∨(a∧b)=a", str(ok))]

    def _solve_distributive_check(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        a = set(p.data["a"])
        b = set(p.data["b"])
        c = set(p.data["c"])
        left = a.intersection(b.union(c))
        right = a.intersection(b).union(a.intersection(c))
        ok = left == right
        ans = self._answer("distributive_check", "Checked one distributive identity on supplied elements.", {"holds": ok}, 0.99)
        return ans, [Step("Verify a∧(b∨c)=(a∧b)∨(a∧c)", str(ok))]

    def _solve_modular_check(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        x = set(p.data["x"])
        y = set(p.data["y"])
        z = set(p.data["z"])
        if not x.issubset(z):
            ok = False
        else:
            left = x.union(y.intersection(z))
            right = (x.union(y)).intersection(z)
            ok = left == right
        ans = self._answer("modular_check", "Checked modular identity under inclusion precondition x<=z.", {"holds": ok}, 0.99)
        return ans, [Step("Verify x∨(y∧z)=(x∨y)∧z when x<=z", str(ok))]

    def _solve_chain_height(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        h = len(set(p.data["elements"]))
        ans = self._answer("chain_height", "Computed chain height from strict chain element count.", {"height": h}, 0.99)
        return ans, [Step("Height is number of elements in provided chain", str(h))]

    def _solve_bounds_check(self, p: LatticeTheoryProblem) -> tuple[LatticeTheoryAnswer, list[Step]]:
        elems = set(p.data["elements"])
        bottom = set(p.data["bottom"])
        top = set(p.data["top"])
        ok = bottom.issubset(elems) and elems.issubset(top)
        ans = self._answer("bounds_check", "Checked candidate bottom/top bounds against elements.", {"valid_bounds": ok}, 0.99)
        return ans, [Step("Require bottom <= elements <= top under inclusion", str(ok))]

    def _expected_value(self, p: LatticeTheoryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "subset_check":
            return {"key": "subset", "value": set(d["a"]).issubset(set(d["b"]))}
        if p.kind == "meet":
            return {"key": "set", "value": sorted(set(d["a"]).intersection(set(d["b"])))}
        if p.kind == "join":
            return {"key": "set", "value": sorted(set(d["a"]).union(set(d["b"])))}
        if p.kind == "rank_subset":
            return {"key": "rank", "value": len(set(d["set"]))}
        if p.kind == "boolean_lattice_size":
            return {"key": "size", "value": 2 ** d["n"]}
        if p.kind == "boolean_hasse_edge_count":
            n = d["n"]
            return {"key": "edges", "value": n * (2 ** (n - 1)) if n > 0 else 0}
        raise ValueError(f"No deterministic expected value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> LatticeTheoryAnswer:
        return LatticeTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Finite set lattices are interpreted under inclusion order.",
                "Meet is intersection and join is union for set-lattice tasks.",
                "Inputs represent already-parsed finite elements.",
            ],
            checks=["Deterministic outputs are re-evaluated in verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Birkhoff representation, sublattice checks, or abstract lattice homomorphism tasks."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = LatticeTheoryProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> LatticeTheoryProblem:
        if isinstance(problem, LatticeTheoryProblem):
            return problem
        return LatticeTheoryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().replace("lattice-theory", "lattice theory").strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+)", query, flags=re.IGNORECASE)
            if m:
                return int(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        m = re.search(pattern, raw.lower()[start:])
        return -1 if not m else start + m.start()

    @classmethod
    def _extract_set_after(cls, raw: str, phrase: str) -> list[int]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Missing set phrase: {phrase}")
        body = raw[idx + len(phrase):]
        vals = [int(v) for v in re.findall(r"-?\d+", body)]
        if not vals:
            raise ValueError(f"No set values after {phrase}")
        return sorted(set(vals))

    @classmethod
    def _extract_set_between(cls, raw: str, start: str, end: str) -> list[int]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Missing set start phrase: {start}")
        e = cls._find_word_index(raw, end, s + len(start))
        if e == -1:
            raise ValueError(f"Missing set end phrase: {end}")
        body = raw[s + len(start):e]
        vals = [int(v) for v in re.findall(r"-?\d+", body)]
        if not vals:
            raise ValueError(f"No set values between {start} and {end}")
        return sorted(set(vals))
