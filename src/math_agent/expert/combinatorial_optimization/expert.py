"""Combinatorial Optimization Expert Agent.

Complete combinatorial-optimization reasoning subsystem.

Handles:
- greedy selection
- 0/1 knapsack
- fractional knapsack
- assignment problem brute force
- traveling salesman brute force
- shortest path using Dijkstra
- minimum spanning tree using Kruskal
- set cover greedy approximation
- vertex cover basics
- maximum independent set brute force
- graph coloring brute force
- branch-and-bound concepts
- integer programming concepts
- NP-hard / NP-complete explanations
"""

from __future__ import annotations

import heapq
import itertools
import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CombinatorialOptimizationProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CombinatorialOptimizationAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CombinatorialOptimizationExpert(ExpertModule):
    name = "combinatorial_optimization"
    description = (
        "Combinatorial optimization expert for discrete optimization, knapsack, "
        "assignment, traveling salesman, shortest path, minimum spanning tree, "
        "set cover, graph coloring, independent set, greedy algorithms, "
        "dynamic programming, branch and bound, and NP-hardness concepts."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define combinatorial optimization",
            "define np hard",
            "knapsack capacity 5 values 10 7 12 weights 3 2 4",
            "fractional knapsack capacity 5 values 10 7 12 weights 3 2 4",
            "assignment matrix 9 2 7;6 4 3;5 8 1",
            "tsp matrix 0 10 15 20;10 0 35 25;15 35 0 30;20 25 30 0",
            "shortest path nodes A B C D edges A B 1 B C 2 A C 5 C D 1 start A target D",
            "minimum spanning tree edges A B 1 B C 2 A C 5 C D 1 B D 4",
            "set cover universe 1 2 3 4 sets A:1 2;B:2 3;C:3 4;D:4",
            "independent set nodes A B C edges A B B C",
            "vertex cover nodes A B C edges A B B C",
            "graph coloring nodes A B C edges A B B C A C colors 3",
            "greedy activity selection starts 1 3 0 5 8 5 finishes 2 4 6 7 9 9",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "combinatorial optimization",
            "discrete optimization",
            "knapsack",
            "fractional knapsack",
            "assignment",
            "traveling salesman",
            "tsp",
            "shortest path",
            "dijkstra",
            "minimum spanning tree",
            "mst",
            "kruskal",
            "set cover",
            "vertex cover",
            "independent set",
            "graph coloring",
            "activity selection",
            "greedy",
            "dynamic programming",
            "branch and bound",
            "integer programming",
            "np hard",
            "np-hard",
            "np complete",
            "np-complete",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CombinatorialOptimizationProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "fractional knapsack"):
            return CombinatorialOptimizationProblem(
                kind="fractional_knapsack",
                raw_query=raw,
                data={
                    "capacity": self._extract_number_after(q, ("capacity", "cap")),
                    "values": self._extract_vector_after(q, "values"),
                    "weights": self._extract_vector_after(q, "weights"),
                },
            ).__dict__

        if self._mentions(q, "knapsack"):
            return CombinatorialOptimizationProblem(
                kind="zero_one_knapsack",
                raw_query=raw,
                data={
                    "capacity": int(self._extract_number_after(q, ("capacity", "cap"))),
                    "values": [int(x) for x in self._extract_vector_after(q, "values")],
                    "weights": [int(x) for x in self._extract_vector_after(q, "weights")],
                },
            ).__dict__

        if self._mentions(q, "assignment matrix"):
            return CombinatorialOptimizationProblem(
                kind="assignment_bruteforce",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw, "matrix")},
            ).__dict__

        if self._mentions(q, "tsp matrix", "traveling salesman matrix"):
            return CombinatorialOptimizationProblem(
                kind="tsp_bruteforce",
                raw_query=raw,
                data={"matrix": self._extract_matrix_after(raw, "matrix")},
            ).__dict__

        if self._mentions(q, "shortest path"):
            return CombinatorialOptimizationProblem(
                kind="shortest_path_dijkstra",
                raw_query=raw,
                data={
                    "edges": self._extract_weighted_edges(raw),
                    "start": self._extract_symbol_after(q, ("start",)),
                    "target": self._extract_symbol_after(q, ("target",)),
                },
            ).__dict__

        if self._mentions(q, "minimum spanning tree", "mst"):
            return CombinatorialOptimizationProblem(
                kind="minimum_spanning_tree",
                raw_query=raw,
                data={"edges": self._extract_weighted_edges(raw)},
            ).__dict__

        if self._mentions(q, "set cover"):
            return CombinatorialOptimizationProblem(
                kind="set_cover_greedy",
                raw_query=raw,
                data=self._parse_set_cover(raw),
            ).__dict__

        if self._mentions(q, "independent set"):
            return CombinatorialOptimizationProblem(
                kind="maximum_independent_set_bruteforce",
                raw_query=raw,
                data=self._parse_graph(raw),
            ).__dict__

        if self._mentions(q, "vertex cover"):
            return CombinatorialOptimizationProblem(
                kind="minimum_vertex_cover_bruteforce",
                raw_query=raw,
                data=self._parse_graph(raw),
            ).__dict__

        if self._mentions(q, "graph coloring"):
            graph = self._parse_graph(raw)
            graph["colors"] = int(self._extract_number_after(q, ("colors", "k"), default=3))
            return CombinatorialOptimizationProblem(
                kind="graph_coloring_bruteforce",
                raw_query=raw,
                data=graph,
            ).__dict__

        if self._mentions(q, "activity selection"):
            return CombinatorialOptimizationProblem(
                kind="activity_selection_greedy",
                raw_query=raw,
                data={
                    "starts": self._extract_vector_after(q, "starts"),
                    "finishes": self._extract_vector_after(q, "finishes"),
                },
            ).__dict__

        raise ValueError("Could not parse combinatorial optimization query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "zero_one_knapsack": self._solve_zero_one_knapsack,
            "fractional_knapsack": self._solve_fractional_knapsack,
            "assignment_bruteforce": self._solve_assignment,
            "tsp_bruteforce": self._solve_tsp,
            "shortest_path_dijkstra": self._solve_shortest_path,
            "minimum_spanning_tree": self._solve_mst,
            "set_cover_greedy": self._solve_set_cover,
            "maximum_independent_set_bruteforce": self._solve_independent_set,
            "minimum_vertex_cover_bruteforce": self._solve_vertex_cover,
            "graph_coloring_bruteforce": self._solve_graph_coloring,
            "activity_selection_greedy": self._solve_activity_selection,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown combinatorial optimization kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CombinatorialOptimizationAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CombinatorialOptimizationAnswer):
            return f"Combinatorial optimization result: {answer}"

        lines = [
            "Combinatorial Optimization Expert Decision",
            "-----------------------------------------",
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

    def _solve_definition(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("combinatorial_optimization"))

        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_zero_one_knapsack(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        capacity = p.data["capacity"]
        values = p.data["values"]
        weights = p.data["weights"]
        self._validate_items(values, weights)

        n = len(values)
        dp = [[0] * (capacity + 1) for _ in range(n + 1)]

        for i in range(1, n + 1):
            value = values[i - 1]
            weight = weights[i - 1]
            for cap in range(capacity + 1):
                dp[i][cap] = dp[i - 1][cap]
                if weight <= cap:
                    dp[i][cap] = max(dp[i][cap], dp[i - 1][cap - weight] + value)

        selected = []
        cap = capacity
        for i in range(n, 0, -1):
            if dp[i][cap] != dp[i - 1][cap]:
                selected.append(i - 1)
                cap -= weights[i - 1]
        selected.reverse()

        answer = self._answer(
            "zero_one_knapsack",
            "Solved 0/1 knapsack using dynamic programming.",
            {
                "capacity": capacity,
                "max_value": dp[n][capacity],
                "selected_indices": selected,
                "selected_weight": sum(weights[i] for i in selected),
            },
            0.99,
        )
        return answer, [Step("Run dynamic programming table", f"max_value={dp[n][capacity]}, selected={selected}")]

    def _solve_fractional_knapsack(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        capacity = p.data["capacity"]
        values = p.data["values"]
        weights = p.data["weights"]
        self._validate_items(values, weights)

        items = sorted(
            [(i, values[i], weights[i], values[i] / weights[i]) for i in range(len(values))],
            key=lambda item: item[3],
            reverse=True,
        )

        remaining = capacity
        total = 0.0
        fractions = []

        for index, value, weight, _ratio in items:
            if remaining <= 0:
                break
            take = min(1.0, remaining / weight)
            total += take * value
            remaining -= take * weight
            fractions.append({"index": index, "fraction": take, "value_taken": take * value})

        answer = self._answer(
            "fractional_knapsack",
            "Solved fractional knapsack greedily by value/weight ratio.",
            {"capacity": capacity, "max_value": total, "fractions": fractions},
            0.99,
        )
        return answer, [Step("Sort by value/weight ratio and fill capacity", str(fractions))]

    def _solve_assignment(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        matrix = p.data["matrix"]
        self._validate_square_matrix(matrix)

        n = len(matrix)
        best_perm = None
        best_cost = math.inf

        for perm in itertools.permutations(range(n)):
            cost = sum(matrix[i][perm[i]] for i in range(n))
            if cost < best_cost:
                best_cost = cost
                best_perm = perm

        answer = self._answer(
            "assignment_problem",
            "Solved small assignment problem by brute force.",
            {"minimum_cost": best_cost, "assignment": list(best_perm)},
            0.98,
        )
        return answer, [Step("Check all worker-task permutations", f"cost={best_cost}, assignment={best_perm}")]

    def _solve_tsp(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        matrix = p.data["matrix"]
        self._validate_square_matrix(matrix)

        n = len(matrix)
        best_path = None
        best_cost = math.inf

        for perm in itertools.permutations(range(1, n)):
            path = (0,) + perm + (0,)
            cost = sum(matrix[path[i]][path[i + 1]] for i in range(len(path) - 1))
            if cost < best_cost:
                best_cost = cost
                best_path = path

        answer = self._answer(
            "traveling_salesman_problem",
            "Solved small TSP by brute force from node 0.",
            {"minimum_tour_cost": best_cost, "tour": list(best_path)},
            0.97,
        )
        return answer, [Step("Check all Hamiltonian cycles from node 0", f"cost={best_cost}, tour={best_path}")]

    def _solve_shortest_path(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        edges = p.data["edges"]
        start = p.data["start"]
        target = p.data["target"]

        distance, path = self._dijkstra(edges, start, target)

        answer = self._answer(
            "shortest_path",
            "Computed shortest path using Dijkstra's algorithm.",
            {"start": start, "target": target, "distance": distance, "path": path},
            0.98,
        )
        return answer, [Step("Run Dijkstra priority queue", f"distance={distance}, path={path}")]

    def _solve_mst(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        edges = p.data["edges"]
        total, selected = self._kruskal(edges)

        answer = self._answer(
            "minimum_spanning_tree",
            "Computed minimum spanning tree using Kruskal's algorithm.",
            {"total_weight": total, "selected_edges": selected},
            0.98,
        )
        return answer, [Step("Sort edges and union components", f"weight={total}")]

    def _solve_set_cover(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        universe = set(p.data["universe"])
        sets = {name: set(values) for name, values in p.data["sets"].items()}

        uncovered = set(universe)
        chosen = []

        while uncovered:
            best_name = None
            best_cover = set()

            for name, values in sets.items():
                cover = values & uncovered
                if len(cover) > len(best_cover):
                    best_name = name
                    best_cover = cover

            if best_name is None or not best_cover:
                raise ValueError("Universe cannot be fully covered by provided sets.")

            chosen.append(best_name)
            uncovered -= best_cover

        answer = self._answer(
            "set_cover_greedy",
            "Computed greedy set cover approximation.",
            {"chosen_sets": chosen, "cover_size": len(chosen)},
            0.93,
        )
        return answer, [Step("Repeatedly choose set covering most uncovered elements", str(chosen))]

    def _solve_independent_set(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        nodes = p.data["nodes"]
        edges = {tuple(sorted(edge)) for edge in p.data["edges"]}

        best = []
        for size in range(len(nodes) + 1):
            for subset in itertools.combinations(nodes, size):
                if self._is_independent(subset, edges) and len(subset) > len(best):
                    best = list(subset)

        answer = self._answer(
            "maximum_independent_set",
            "Solved small maximum independent set by brute force.",
            {"independent_set": best, "size": len(best)},
            0.96,
        )
        return answer, [Step("Check all node subsets", str(best))]

    def _solve_vertex_cover(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        nodes = p.data["nodes"]
        edges = {tuple(sorted(edge)) for edge in p.data["edges"]}

        best = None
        for size in range(len(nodes) + 1):
            for subset in itertools.combinations(nodes, size):
                if self._is_vertex_cover(subset, edges):
                    best = list(subset)
                    break
            if best is not None:
                break

        answer = self._answer(
            "minimum_vertex_cover",
            "Solved small minimum vertex cover by brute force.",
            {"vertex_cover": best, "size": len(best)},
            0.96,
        )
        return answer, [Step("Check subsets by increasing size", str(best))]

    def _solve_graph_coloring(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        nodes = p.data["nodes"]
        edges = {tuple(sorted(edge)) for edge in p.data["edges"]}
        k = p.data["colors"]

        coloring = None
        for colors in itertools.product(range(k), repeat=len(nodes)):
            candidate = dict(zip(nodes, colors))
            if all(candidate[a] != candidate[b] for a, b in edges):
                coloring = candidate
                break

        answer = self._answer(
            "graph_coloring",
            "Searched for valid graph coloring with k colors.",
            {"colors": k, "coloring_exists": coloring is not None, "coloring": coloring},
            0.95,
        )
        return answer, [Step("Try color assignments until valid", str(coloring))]

    def _solve_activity_selection(self, p: CombinatorialOptimizationProblem) -> tuple[CombinatorialOptimizationAnswer, list[Step]]:
        starts = p.data["starts"]
        finishes = p.data["finishes"]

        if len(starts) != len(finishes):
            raise ValueError("starts and finishes must have equal length.")

        activities = sorted(
            [(i, starts[i], finishes[i]) for i in range(len(starts))],
            key=lambda item: item[2],
        )

        selected = []
        current_finish = -math.inf

        for index, start, finish in activities:
            if start >= current_finish:
                selected.append(index)
                current_finish = finish

        answer = self._answer(
            "activity_selection",
            "Selected maximum compatible activities greedily by earliest finish time.",
            {"selected_indices": selected, "count": len(selected)},
            0.98,
        )
        return answer, [Step("Sort by finish time and greedily select compatible activities", str(selected))]

    def _expected_value(self, p: CombinatorialOptimizationProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "zero_one_knapsack":
            capacity = d["capacity"]
            values = d["values"]
            weights = d["weights"]
            n = len(values)
            dp = [[0] * (capacity + 1) for _ in range(n + 1)]
            for i in range(1, n + 1):
                value = values[i - 1]
                weight = weights[i - 1]
                for cap in range(capacity + 1):
                    dp[i][cap] = dp[i - 1][cap]
                    if weight <= cap:
                        dp[i][cap] = max(dp[i][cap], dp[i - 1][cap - weight] + value)
            return {"key": "max_value", "value": dp[n][capacity]}

        if p.kind == "fractional_knapsack":
            items = sorted(
                [(d["values"][i], d["weights"][i], d["values"][i] / d["weights"][i]) for i in range(len(d["values"]))],
                key=lambda item: item[2],
                reverse=True,
            )
            remaining = d["capacity"]
            total = 0.0
            for value, weight, _ratio in items:
                if remaining <= 0:
                    break
                take = min(1.0, remaining / weight)
                total += take * value
                remaining -= take * weight
            return {"key": "max_value", "value": total}

        if p.kind == "assignment_bruteforce":
            matrix = d["matrix"]
            n = len(matrix)
            best_cost = min(sum(matrix[i][perm[i]] for i in range(n)) for perm in itertools.permutations(range(n)))
            return {"key": "minimum_cost", "value": best_cost}

        if p.kind == "tsp_bruteforce":
            matrix = d["matrix"]
            n = len(matrix)
            best_cost = math.inf
            for perm in itertools.permutations(range(1, n)):
                path = (0,) + perm + (0,)
                best_cost = min(best_cost, sum(matrix[path[i]][path[i + 1]] for i in range(len(path) - 1)))
            return {"key": "minimum_tour_cost", "value": best_cost}

        if p.kind == "shortest_path_dijkstra":
            distance, _ = self._dijkstra(d["edges"], d["start"], d["target"])
            return {"key": "distance", "value": distance}

        if p.kind == "minimum_spanning_tree":
            total, _ = self._kruskal(d["edges"])
            return {"key": "total_weight", "value": total}

        if p.kind == "activity_selection_greedy":
            starts = d["starts"]
            finishes = d["finishes"]
            activities = sorted([(starts[i], finishes[i]) for i in range(len(starts))], key=lambda item: item[1])
            count = 0
            current_finish = -math.inf
            for start, finish in activities:
                if start >= current_finish:
                    count += 1
                    current_finish = finish
            return {"key": "count", "value": count}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CombinatorialOptimizationAnswer:
        return CombinatorialOptimizationAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Inputs are treated as finite discrete structures.",
                "Brute-force solvers are intended for small examples only.",
                "Greedy algorithms are exact only for specific problem classes; otherwise they may be approximations.",
                "Weights/costs are assumed nonnegative where required by the algorithm.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for integer programming formulation, branch-and-bound, approximation ratio, or scaling strategy."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CombinatorialOptimizationProblem:
        if isinstance(problem, CombinatorialOptimizationProblem):
            return problem
        return CombinatorialOptimizationProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _validate_items(values: list[float], weights: list[float]) -> None:
        if len(values) != len(weights):
            raise ValueError("values and weights must have the same length.")
        if not values:
            raise ValueError("At least one item is required.")
        if any(weight <= 0 for weight in weights):
            raise ValueError("All weights must be positive.")

    @staticmethod
    def _validate_square_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        n = len(matrix)
        if any(len(row) != n for row in matrix):
            raise ValueError("Matrix must be square.")

    @staticmethod
    def _dijkstra(edges: list[tuple[str, str, float]], start: str, target: str) -> tuple[float, list[str]]:
        graph: dict[str, list[tuple[str, float]]] = {}
        for a, b, w in edges:
            if w < 0:
                raise ValueError("Dijkstra requires nonnegative weights.")
            graph.setdefault(a, []).append((b, w))
            graph.setdefault(b, []).append((a, w))

        queue = [(0.0, start, [start])]
        visited = set()

        while queue:
            distance, node, path = heapq.heappop(queue)
            if node == target:
                return distance, path
            if node in visited:
                continue
            visited.add(node)

            for neighbor, weight in graph.get(node, []):
                if neighbor not in visited:
                    heapq.heappush(queue, (distance + weight, neighbor, path + [neighbor]))

        return math.inf, []

    @staticmethod
    def _kruskal(edges: list[tuple[str, str, float]]) -> tuple[float, list[tuple[str, str, float]]]:
        parent = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(a: str, b: str) -> bool:
            ra = find(a)
            rb = find(b)
            if ra == rb:
                return False
            parent[rb] = ra
            return True

        selected = []
        total = 0.0

        for a, b, w in sorted(edges, key=lambda edge: edge[2]):
            if union(a, b):
                selected.append((a, b, w))
                total += w

        return total, selected

    @staticmethod
    def _is_independent(subset: tuple[str, ...], edges: set[tuple[str, str]]) -> bool:
        chosen = set(subset)
        return all(not (a in chosen and b in chosen) for a, b in edges)

    @staticmethod
    def _is_vertex_cover(subset: tuple[str, ...], edges: set[tuple[str, str]]) -> bool:
        chosen = set(subset)
        return all(a in chosen or b in chosen for a, b in edges)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("np-hard", "np hard")
            .replace("np-complete", "np complete")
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

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(
            r"\s+values\s+|\s+weights\s+|\s+capacity\s+|\s+starts\s+|\s+finishes\s+|\s+matrix\s+",
            body,
            maxsplit=1,
        )[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]

        if not values:
            raise ValueError(f"No numeric vector values found after {phrase}.")

        return values

    @staticmethod
    def _extract_matrix_after(raw: str, phrase: str) -> list[list[float]]:
        low = raw.lower()
        idx = low.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")

        body = raw[idx + len(phrase) :].strip(" :")
        rows = [row.strip() for row in body.split(";") if row.strip()]

        matrix = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)

        if not matrix:
            raise ValueError("No matrix values found.")

        return matrix

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str | None = None) -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+([a-zA-Z]\w*)", query)
            if match:
                return match.group(1).upper()

        if default is not None:
            return default

        raise ValueError(f"Could not extract symbol after anchors {anchors}.")

    @staticmethod
    def _extract_weighted_edges(raw: str) -> list[tuple[str, str, float]]:
        body = raw
        idx = body.lower().find("edges")
        if idx != -1:
            body = body[idx + len("edges") :]

        body = re.split(r"\s+start\s+|\s+target\s+", body, maxsplit=1, flags=re.IGNORECASE)[0]
        tokens = re.findall(r"[A-Za-z]\w*|-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)

        edges = []
        i = 0
        while i + 2 < len(tokens):
            a = tokens[i].upper()
            b = tokens[i + 1].upper()
            try:
                w = float(tokens[i + 2])
            except ValueError:
                i += 1
                continue
            edges.append((a, b, w))
            i += 3

        if not edges:
            raise ValueError("No weighted edges found.")

        return edges

    @staticmethod
    def _parse_graph(raw: str) -> dict[str, Any]:
        node_match = re.search(r"nodes\s+(.+?)(?:\s+edges\s+|$)", raw, flags=re.IGNORECASE)
        if not node_match:
            raise ValueError("Graph query must include nodes.")

        nodes = [token.upper() for token in re.findall(r"[A-Za-z]\w*", node_match.group(1))]

        edge_match = re.search(r"edges\s+(.+)", raw, flags=re.IGNORECASE)
        edges = []
        if edge_match:
            edge_section = re.split(r"\s+colors\s+", edge_match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            tokens = [token.upper() for token in re.findall(r"[A-Za-z]\w*", edge_section)]
            if len(tokens) % 2 != 0:
                raise ValueError("Edges must be listed as pairs.")
            edges = [(tokens[i], tokens[i + 1]) for i in range(0, len(tokens), 2)]

        return {"nodes": nodes, "edges": edges}

    @staticmethod
    def _parse_set_cover(raw: str) -> dict[str, Any]:
        universe_match = re.search(r"universe\s+(.+?)\s+sets\s+", raw, flags=re.IGNORECASE)
        if not universe_match:
            raise ValueError("Set cover query must include universe and sets.")

        universe = re.findall(r"\w+", universe_match.group(1))

        sets_part = raw[raw.lower().find("sets") + len("sets") :].strip()
        pieces = [piece.strip() for piece in sets_part.split(";") if piece.strip()]
        sets = {}

        for piece in pieces:
            if ":" not in piece:
                continue
            name, values_text = piece.split(":", 1)
            sets[name.strip().upper()] = re.findall(r"\w+", values_text)

        if not universe or not sets:
            raise ValueError("Set cover requires nonempty universe and at least one set.")

        return {"universe": universe, "sets": sets}

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "combinatorial optimization": "combinatorial_optimization",
            "discrete optimization": "discrete_optimization",
            "knapsack": "knapsack_problem",
            "assignment": "assignment_problem",
            "traveling salesman": "traveling_salesman_problem",
            "tsp": "traveling_salesman_problem",
            "shortest path": "shortest_path",
            "minimum spanning tree": "minimum_spanning_tree",
            "mst": "minimum_spanning_tree",
            "set cover": "set_cover",
            "vertex cover": "vertex_cover",
            "independent set": "independent_set",
            "graph coloring": "graph_coloring",
            "greedy": "greedy_algorithm",
            "dynamic programming": "dynamic_programming",
            "branch and bound": "branch_and_bound",
            "integer programming": "integer_programming",
            "np hard": "np_hardness",
            "np complete": "np_completeness",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "combinatorial_optimization"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
