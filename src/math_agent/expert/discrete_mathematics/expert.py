"""Discrete Mathematics Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DiscreteMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DiscreteMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


_SPLIT_TOKENS = (
    "a", "b", "p", "q", "n", "r", "d", "a0", "m", "modulus",
    "domain", "codomain", "vertices", "edges", "set", "path",
    "items", "boxes", "intersection", "pairs",
)


class DiscreteMathematicsExpert(ExpertModule):
    name = "discrete_mathematics"
    description = (
        "Discrete mathematics expert for sets, logic, relations, finite functions, "
        "counting, modular arithmetic, recurrences, graphs, trees, adjacency matrices, "
        "and finite structure reasoning."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define discrete mathematics",
            "set union a 1 2 3 b 3 4 5",
            "set intersection a 1 2 3 b 3 4 5",
            "set difference a 1 2 3 b 3 4 5",
            "cartesian product a 1 2 b x y",
            "power set size n 5",
            "truth not p true",
            "truth and p true q false",
            "truth or p true q false",
            "truth implies p true q false",
            "truth biconditional p true q true",
            "demorgan law p true q false",
            "relation properties pairs 1 1;1 2;2 2 set 1 2",
            "function check pairs 1 a;2 b;3 b domain 1 2 3 codomain a b",
            "permutation n 5 r 2",
            "combination n 5 r 2",
            "inclusion exclusion a 10 b 8 intersection 3",
            "pigeonhole items 10 boxes 3",
            "mod add a 17 b 20 m 7",
            "mod multiply a 6 b 8 m 5",
            "gcd a 48 b 18",
            "lcm a 12 b 18",
            "recurrence arithmetic a0 2 d 3 n 5",
            "recurrence geometric a0 2 r 3 n 4",
            "graph degree edges 1 2;1 3;2 3 vertices 1 2 3",
            "tree edges vertices 10",
            "adjacency matrix edges 1 2;2 3 vertices 1 2 3",
            "path length path 1 2 3 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "discrete mathematics", "set union", "set intersection", "set difference",
            "cartesian product", "power set", "truth not", "truth and", "truth or",
            "truth implies", "truth biconditional", "demorgan", "relation properties",
            "function check", "permutation", "combination", "inclusion exclusion",
            "pigeonhole", "mod add", "mod multiply", "gcd", "lcm",
            "recurrence arithmetic", "recurrence geometric", "graph degree",
            "tree edges", "adjacency matrix", "path length",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # ordered most-specific -> generic
        if "set union" in q:
            return self._mk("set_union", raw, {"a": self._items(q, "a", ("b",)), "b": self._items(q, "b")})
        if "set intersection" in q:
            return self._mk("set_intersection", raw, {"a": self._items(q, "a", ("b",)), "b": self._items(q, "b")})
        if "set difference" in q:
            return self._mk("set_difference", raw, {"a": self._items(q, "a", ("b",)), "b": self._items(q, "b")})
        if "cartesian product" in q:
            return self._mk("cartesian_product", raw, {"a": self._items(q, "a", ("b",)), "b": self._items(q, "b")})
        if "power set size" in q or "power set" in q:
            return self._mk("power_set_size", raw, {"n": int(self._num(q, ("n",)))})
        if "truth not" in q:
            return self._mk("truth_not", raw, {"p": self._bool(q, ("p",))})
        if "truth and" in q:
            return self._mk("truth_and", raw, {"p": self._bool(q, ("p",)), "q": self._bool(q, ("q",))})
        if "truth or" in q:
            return self._mk("truth_or", raw, {"p": self._bool(q, ("p",)), "q": self._bool(q, ("q",))})
        if "truth implies" in q:
            return self._mk("truth_implies", raw, {"p": self._bool(q, ("p",)), "q": self._bool(q, ("q",))})
        if "truth biconditional" in q:
            return self._mk("truth_biconditional", raw, {"p": self._bool(q, ("p",)), "q": self._bool(q, ("q",))})
        if "demorgan" in q:
            return self._mk("demorgan_law", raw, {"p": self._bool(q, ("p",)), "q": self._bool(q, ("q",))})
        if "relation properties" in q:
            return self._mk("relation_properties", raw, {
                "pairs": self._pairs(raw, "pairs"),
                "set": self._items(q, "set"),
            })
        if "function check" in q:
            return self._mk("function_check", raw, {
                "pairs": self._pairs(raw, "pairs"),
                "domain": self._items(q, "domain", ("codomain",)),
                "codomain": self._items(q, "codomain"),
            })
        if "permutation" in q:
            return self._mk("permutation", raw, {
                "n": int(self._num(q, ("n",))),
                "r": int(self._num(q, ("r",))),
            })
        if "combination" in q:
            return self._mk("combination", raw, {
                "n": int(self._num(q, ("n",))),
                "r": int(self._num(q, ("r",))),
            })
        if "inclusion exclusion" in q:
            return self._mk("inclusion_exclusion_two", raw, {
                "a": int(self._num(q, ("a",))),
                "b": int(self._num(q, ("b",))),
                "intersection": int(self._num(q, ("intersection",))),
            })
        if "pigeonhole" in q:
            return self._mk("pigeonhole_minimum_box", raw, {
                "items": int(self._num(q, ("items",))),
                "boxes": int(self._num(q, ("boxes",))),
            })
        if "mod add" in q:
            return self._mk("mod_add", raw, self._abm(q))
        if "mod multiply" in q:
            return self._mk("mod_multiply", raw, self._abm(q))
        if "recurrence arithmetic" in q:
            return self._mk("recurrence_arithmetic", raw, {
                "a0": self._num(q, ("a0",)),
                "d": self._num(q, ("d",)),
                "n": int(self._num(q, ("n",))),
            })
        if "recurrence geometric" in q:
            return self._mk("recurrence_geometric", raw, {
                "a0": self._num(q, ("a0",)),
                "r": self._num(q, ("r",)),
                "n": int(self._num(q, ("n",))),
            })
        if "graph degree" in q:
            return self._mk("graph_degree", raw, {
                "edges": self._pairs(raw, "edges"),
                "vertices": self._items(q, "vertices"),
            })

        if "tree edges" in q:
            return self._mk("tree_edges", raw, {"vertices": int(self._num(q, ("vertices", "n")))})
        if "adjacency matrix" in q:
            return self._mk("adjacency_matrix", raw, {
                "edges": self._pairs(raw, "edges"),
                "vertices": self._items(q, "vertices"),
            })

        if "path length" in q:
            return self._mk("path_length", raw, {"path": self._items(q, "path")})
        if "gcd" in q:
            return self._mk("gcd", raw, {"a": int(self._num(q, ("a",))), "b": int(self._num(q, ("b",)))})
        if "lcm" in q:
            return self._mk("lcm", raw, {"a": int(self._num(q, ("a",))), "b": int(self._num(q, ("b",)))})
        if any(t in q for t in ("define", "what is", "explain")) or "discrete mathematics" in q:
            return self._mk("definition", raw, {"topic": self._topic(q)})

        raise ValueError("Could not parse discrete mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "set_union": self._solve_set_union,
            "set_intersection": self._solve_set_intersection,
            "set_difference": self._solve_set_difference,
            "cartesian_product": self._solve_cartesian_product,
            "power_set_size": self._solve_power_set_size,
            "truth_not": self._solve_truth_not,
            "truth_and": self._solve_truth_and,
            "truth_or": self._solve_truth_or,
            "truth_implies": self._solve_truth_implies,
            "truth_biconditional": self._solve_truth_biconditional,
            "demorgan_law": self._solve_demorgan_law,
            "relation_properties": self._solve_relation_properties,
            "function_check": self._solve_function_check,
            "permutation": self._solve_permutation,
            "combination": self._solve_combination,
            "inclusion_exclusion_two": self._solve_inclusion_exclusion,
            "pigeonhole_minimum_box": self._solve_pigeonhole,
            "mod_add": self._solve_mod_add,
            "mod_multiply": self._solve_mod_multiply,
            "gcd": self._solve_gcd,
            "lcm": self._solve_lcm,
            "recurrence_arithmetic": self._solve_recurrence_arithmetic,
            "recurrence_geometric": self._solve_recurrence_geometric,
            "graph_degree": self._solve_graph_degree,
            "tree_edges": self._solve_tree_edges,
            "adjacency_matrix": self._solve_adjacency_matrix,
            "path_length": self._solve_path_length,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown discrete mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DiscreteMathematicsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            key = expected["key"]
            return answer.result[key] == expected["value"], answer.confidence
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DiscreteMathematicsAnswer):
            return f"Discrete mathematics result: {answer}"
        lines = [
            "Discrete Mathematics Expert Decision",
            "------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")
        lines.extend([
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
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    # ----- solvers ------------------------------------------------------

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("discrete_mathematics", ""))
        return self._answer(topic, f"Defined {topic.replace('_',' ')}.", {"definition": definition}, 0.96), [Step("Retrieve definition", topic)]

    def _solve_set_union(self, p):
        result = sorted(set(p.data["a"]) | set(p.data["b"]))
        return self._answer("set_union", "Computed set union.", {"union": result}, 0.99), [Step("A union B", str(result))]

    def _solve_set_intersection(self, p):
        result = sorted(set(p.data["a"]) & set(p.data["b"]))
        return self._answer("set_intersection", "Computed set intersection.", {"intersection": result}, 0.99), [Step("A intersect B", str(result))]

    def _solve_set_difference(self, p):
        result = sorted(set(p.data["a"]) - set(p.data["b"]))
        return self._answer("set_difference", "Computed set difference A-B.", {"difference": result}, 0.99), [Step("A - B", str(result))]

    def _solve_cartesian_product(self, p):
        result = [[a, b] for a in p.data["a"] for b in p.data["b"]]
        return self._answer("cartesian_product", "Computed Cartesian product.", {"product": result}, 0.99), [Step("A x B", str(result))]

    def _solve_power_set_size(self, p):
        size = 2 ** p.data["n"]
        return self._answer("power_set_size", "Computed power-set size.", {"size": size}, 0.99), [Step("|P(S)|=2^n", str(size))]

    def _solve_truth_not(self, p):
        value = not p.data["p"]
        return self._answer("truth_not", "Computed logical NOT.", {"value": value}, 0.99), [Step("not p", str(value))]

    def _solve_truth_and(self, p):
        value = p.data["p"] and p.data["q"]
        return self._answer("truth_and", "Computed logical AND.", {"value": value}, 0.99), [Step("p and q", str(value))]

    def _solve_truth_or(self, p):
        value = p.data["p"] or p.data["q"]
        return self._answer("truth_or", "Computed logical OR.", {"value": value}, 0.99), [Step("p or q", str(value))]

    def _solve_truth_implies(self, p):
        value = (not p.data["p"]) or p.data["q"]
        return self._answer("truth_implies", "Computed implication p -> q.", {"value": value}, 0.99), [Step("p->q false only if p true and q false", str(value))]

    def _solve_truth_biconditional(self, p):
        value = p.data["p"] == p.data["q"]
        return self._answer("truth_biconditional", "Computed biconditional p <-> q.", {"value": value}, 0.99), [Step("p<->q true when values match", str(value))]

    def _solve_demorgan_law(self, p):
        left = not (p.data["p"] and p.data["q"])
        right = (not p.data["p"]) or (not p.data["q"])
        result = {"not_p_and_q": left, "not_p_or_not_q": right, "equivalent": left == right}
        return self._answer("demorgan_law", "Checked De Morgan law.", result, 0.99), [Step("not(p and q)=not p or not q", str(result))]

    def _solve_relation_properties(self, p):
        elements = set(p.data["set"])
        pairs = {tuple(pair) for pair in p.data["pairs"]}
        reflexive = all((x, x) in pairs for x in elements)
        symmetric = all((b, a) in pairs for a, b in pairs)
        antisymmetric = all(a == b or (b, a) not in pairs for a, b in pairs)
        transitive = all((a, d) in pairs for a, b in pairs for c, d in pairs if b == c)
        result = {
            "reflexive": reflexive,
            "symmetric": symmetric,
            "antisymmetric": antisymmetric,
            "transitive": transitive,
        }
        return self._answer("relation_properties", "Checked finite relation properties.", result, 0.98), [Step("Evaluate relation axioms", str(result))]

    def _solve_function_check(self, p):
        domain = set(p.data["domain"])
        codomain = set(p.data["codomain"])
        pairs = [tuple(pair) for pair in p.data["pairs"]]
        mapping: dict[str, list[str]] = {}
        for a, b in pairs:
            mapping.setdefault(a, []).append(b)
        is_function = all(x in mapping and len(set(mapping[x])) == 1 for x in domain)
        image = {values[0] for key, values in mapping.items() if key in domain and values}
        injective = is_function and len(image) == len(domain)
        surjective = is_function and image == codomain
        bijective = injective and surjective
        result = {
            "is_function": is_function,
            "injective": injective,
            "surjective": surjective,
            "bijective": bijective,
            "image": sorted(image),
        }
        return self._answer("function_check", "Checked finite function properties.", result, 0.98), [Step("Check uniqueness, image, injectivity, surjectivity", str(result))]

    def _solve_permutation(self, p):
        n, r = p.data["n"], p.data["r"]
        value = 0 if r > n else math.factorial(n) // math.factorial(n - r)
        return self._answer("permutation", "Computed nPr.", {"value": value}, 0.99), [Step("nPr=n!/(n-r)!", str(value))]

    def _solve_combination(self, p):
        n, r = p.data["n"], p.data["r"]
        value = math.comb(n, r) if r <= n else 0
        return self._answer("combination", "Computed nCr.", {"value": value}, 0.99), [Step("nCr=n!/(r!(n-r)!)", str(value))]

    def _solve_inclusion_exclusion(self, p):
        value = p.data["a"] + p.data["b"] - p.data["intersection"]
        return self._answer("inclusion_exclusion_two", "Computed |A or B|.", {"union_size": value}, 0.99), [Step("|A or B|=|A|+|B|-|A and B|", str(value))]

    def _solve_pigeonhole(self, p):
        value = math.ceil(p.data["items"] / p.data["boxes"])
        return self._answer("pigeonhole_minimum_box", "Computed guaranteed minimum-maximum box occupancy.", {"minimum_maximum": value}, 0.99), [Step("ceil(items/boxes)", str(value))]

    def _solve_mod_add(self, p):
        value = (p.data["a"] + p.data["b"]) % p.data["m"]
        return self._answer("mod_add", "Computed modular addition.", {"value": value}, 0.99), [Step("(a+b) mod m", str(value))]

    def _solve_mod_multiply(self, p):
        value = (p.data["a"] * p.data["b"]) % p.data["m"]
        return self._answer("mod_multiply", "Computed modular multiplication.", {"value": value}, 0.99), [Step("(a*b) mod m", str(value))]

    def _solve_gcd(self, p):
        value = math.gcd(p.data["a"], p.data["b"])
        return self._answer("gcd", "Computed greatest common divisor.", {"gcd": value}, 0.99), [Step("Euclidean gcd", str(value))]

    def _solve_lcm(self, p):
        a, b = p.data["a"], p.data["b"]
        value = 0 if a == 0 or b == 0 else abs(a * b) // math.gcd(a, b)
        return self._answer("lcm", "Computed least common multiple.", {"lcm": value}, 0.99), [Step("lcm=|ab|/gcd(a,b)", str(value))]

    def _solve_recurrence_arithmetic(self, p):
        value = p.data["a0"] + p.data["n"] * p.data["d"]
        return self._answer("recurrence_arithmetic", "Computed arithmetic recurrence term.", {"x_n": value}, 0.99), [Step("x_n=a0+nd", str(value))]

    def _solve_recurrence_geometric(self, p):
        value = p.data["a0"] * (p.data["r"] ** p.data["n"])
        return self._answer("recurrence_geometric", "Computed geometric recurrence term.", {"x_n": value}, 0.99), [Step("x_n=a0*r^n", str(value))]

    def _solve_graph_degree(self, p):
        vertices = p.data["vertices"]
        degree = {v: 0 for v in vertices}
        for a, b in p.data["edges"]:
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1
        return self._answer("graph_degree", "Computed undirected vertex degrees.", {"degree": degree}, 0.99), [Step("Count incident edges", str(degree))]

    def _solve_tree_edges(self, p):
        edges = p.data["vertices"] - 1
        return self._answer("tree_edges", "Computed number of edges in a tree.", {"edges": edges}, 0.99), [Step("n-1 edges", str(edges))]

    def _solve_adjacency_matrix(self, p):
        vertices = p.data["vertices"]
        index = {v: i for i, v in enumerate(vertices)}
        matrix = [[0 for _ in vertices] for _ in vertices]
        for a, b in p.data["edges"]:
            if a in index and b in index:
                matrix[index[a]][index[b]] = 1
                matrix[index[b]][index[a]] = 1
        return self._answer("adjacency_matrix", "Built undirected adjacency matrix.", {"matrix": matrix, "vertices": vertices}, 0.99), [Step("Fill symmetric entries", str(matrix))]

    def _solve_path_length(self, p):
        length = max(len(p.data["path"]) - 1, 0)
        return self._answer("path_length", "Computed path length by edge count.", {"length": length}, 0.99), [Step("len(path)-1", str(length))]

    # ----- verification expected values --------------------------------

    def _expected_value(self, p: DiscreteMathematicsProblem):
        d = p.data
        if p.kind == "power_set_size":
            return {"key": "size", "value": 2 ** d["n"]}
        if p.kind == "permutation":
            v = 0 if d["r"] > d["n"] else math.factorial(d["n"]) // math.factorial(d["n"] - d["r"])
            return {"key": "value", "value": v}
        if p.kind == "combination":
            v = math.comb(d["n"], d["r"]) if d["r"] <= d["n"] else 0
            return {"key": "value", "value": v}
        if p.kind == "inclusion_exclusion_two":
            return {"key": "union_size", "value": d["a"] + d["b"] - d["intersection"]}
        if p.kind == "pigeonhole_minimum_box":
            return {"key": "minimum_maximum", "value": math.ceil(d["items"] / d["boxes"])}
        if p.kind == "mod_add":
            return {"key": "value", "value": (d["a"] + d["b"]) % d["m"]}
        if p.kind == "mod_multiply":
            return {"key": "value", "value": (d["a"] * d["b"]) % d["m"]}
        if p.kind == "gcd":
            return {"key": "gcd", "value": math.gcd(d["a"], d["b"])}
        if p.kind == "lcm":
            v = 0 if d["a"] == 0 or d["b"] == 0 else abs(d["a"] * d["b"]) // math.gcd(d["a"], d["b"])
            return {"key": "lcm", "value": v}
        if p.kind == "tree_edges":
            return {"key": "edges", "value": d["vertices"] - 1}
        if p.kind == "path_length":
            return {"key": "length", "value": max(len(d["path"]) - 1, 0)}
        if p.kind == "set_union":
            return {"key": "union", "value": sorted(set(d["a"]) | set(d["b"]))}
        if p.kind == "set_intersection":
            return {"key": "intersection", "value": sorted(set(d["a"]) & set(d["b"]))}
        if p.kind == "set_difference":
            return {"key": "difference", "value": sorted(set(d["a"]) - set(d["b"]))}
        if p.kind == "cartesian_product":
            return {"key": "product", "value": [[a, b] for a in d["a"] for b in d["b"]]}
        if p.kind == "recurrence_arithmetic":
            return {"key": "x_n", "value": d["a0"] + d["n"] * d["d"]}
        if p.kind == "recurrence_geometric":
            return {"key": "x_n", "value": d["a0"] * (d["r"] ** d["n"])}
        return None

    # ----- helpers ------------------------------------------------------

    def _answer(self, topic, conclusion, result, confidence):
        return DiscreteMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Finite sets are represented as lists with duplicates ignored for set operations.",
                "Graphs are interpreted as undirected simple graphs unless stated otherwise.",
                "Relations are finite binary relations.",
                "Functions are finite maps from domain to codomain.",
                "Counting formulas assume nonnegative integer inputs.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for graph theory, discrete optimization, combinatorics, automata theory, "
                "proof systems, Boolean algebra, or recurrence solvers."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DiscreteMathematicsProblem:
        if isinstance(problem, DiscreteMathematicsProblem):
            return problem
        return DiscreteMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind, raw, data):
        return DiscreteMathematicsProblem(kind=kind, raw_query=raw, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("discrete-mathematics", "discrete mathematics")
            .replace("de morgan", "demorgan")
            .split()
        )

    @staticmethod
    def _num(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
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
    def _bool(query: str, anchors: tuple[str, ...]) -> bool:
        for anchor in anchors:
            match = re.search(rf"\b{re.escape(anchor)}\b\s+(true|false|yes|no|1|0)\b", query)
            if match:
                return match.group(1) in {"true", "yes", "1"}
        raise ValueError(f"Could not extract bool after {anchors}.")

    @staticmethod
    def _items(query: str, phrase: str, stop_at: tuple[str, ...] = ()) -> list[str]:
        # Use the LAST occurrence of the anchor token to skip duplicated
        # phrases like "path length path 1 2 3" where "path" is both kind
        # and label. Only stop at the explicitly listed downstream anchors
        # so that single-letter values (a, b) are not mistaken for anchors.
        anchor = f" {phrase} "
        padded = f" {query} "
        idx = padded.rfind(anchor)
        if idx == -1:
            raise ValueError(f"Could not find item phrase: {phrase}")
        body = padded[idx + len(anchor):]
        if stop_at:
            split_re = r"\s(?:" + "|".join(re.escape(s) for s in stop_at) + r")\s"
            match = re.search(split_re, " " + body)
            if match:
                body = (" " + body)[: match.start()]
        items = re.findall(r"[a-zA-Z0-9_]+", body)
        if not items:
            raise ValueError(f"No items found after {phrase}.")
        return items

    @staticmethod
    def _pairs(raw: str, phrase: str) -> list[list[str]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find pair-list phrase: {phrase}")
        body = raw[idx + len(phrase):]
        body = re.split(
            r"\s+(?:set|domain|codomain|vertices)\s+",
            body,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        chunks = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        pairs = []
        for chunk in chunks:
            values = re.findall(r"[a-zA-Z0-9_]+", chunk)
            if len(values) >= 2:
                pairs.append([values[0], values[1]])
        if not pairs:
            raise ValueError("No pairs found. Use format: pairs a b;c d")
        return pairs

    @classmethod
    def _abm(cls, query: str) -> dict[str, int]:
        return {
            "a": int(cls._num(query, ("a",))),
            "b": int(cls._num(query, ("b",))),
            "m": int(cls._num(query, ("m", "modulus"))),
        }

    @staticmethod
    def _topic(query: str) -> str:
        mapping = {
            "discrete mathematics": "discrete_mathematics",
            "set": "set_theory",
            "truth": "propositional_logic",
            "logic": "propositional_logic",
            "relation": "relations",
            "function": "finite_functions",
            "permutation": "permutations",
            "combination": "combinations",
            "pigeonhole": "pigeonhole_principle",
            "mod": "modular_arithmetic",
            "gcd": "gcd_lcm",
            "lcm": "gcd_lcm",
            "recurrence": "recurrences",
            "graph": "graph_theory",
            "tree": "trees",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "discrete_mathematics"
