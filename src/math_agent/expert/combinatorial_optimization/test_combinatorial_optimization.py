"""Focused tests for the combinatorial_optimization expert package."""

from __future__ import annotations

from math_agent.expert.combinatorial_optimization.expert import CombinatorialOptimizationExpert


def test_define_combinatorial_optimization() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("define combinatorial optimization")
    assert result.ok
    assert "definition" in result.answer.result


def test_zero_one_knapsack() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("knapsack capacity 5 values 10 7 12 weights 3 2 4")
    assert result.ok
    assert result.answer.result["max_value"] == 17


def test_fractional_knapsack() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("fractional knapsack capacity 5 values 10 7 12 weights 3 2 4")
    assert result.ok
    assert result.answer.result["max_value"] >= 17


def test_assignment_problem() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("assignment matrix 9 2 7;6 4 3;5 8 1")
    assert result.ok
    assert result.answer.result["minimum_cost"] == 9


def test_tsp_bruteforce() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("tsp matrix 0 10 15 20;10 0 35 25;15 35 0 30;20 25 30 0")
    assert result.ok
    assert result.answer.result["minimum_tour_cost"] == 80


def test_shortest_path() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("shortest path nodes A B C D edges A B 1 B C 2 A C 5 C D 1 start A target D")
    assert result.ok
    assert result.answer.result["distance"] == 4


def test_minimum_spanning_tree() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("minimum spanning tree edges A B 1 B C 2 A C 5 C D 1 B D 4")
    assert result.ok
    assert result.answer.result["total_weight"] == 4


def test_set_cover_greedy() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("set cover universe 1 2 3 4 sets A:1 2;B:2 3;C:3 4;D:4")
    assert result.ok
    assert set(result.answer.result["chosen_sets"])


def test_independent_set() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("independent set nodes A B C edges A B B C")
    assert result.ok
    assert result.answer.result["size"] == 2


def test_vertex_cover() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("vertex cover nodes A B C edges A B B C")
    assert result.ok
    assert result.answer.result["size"] == 1


def test_graph_coloring() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("graph coloring nodes A B C edges A B B C A C colors 3")
    assert result.ok
    assert result.answer.result["coloring_exists"] is True


def test_activity_selection() -> None:
    expert = CombinatorialOptimizationExpert()
    result = expert.run("greedy activity selection starts 1 3 0 5 8 5 finishes 2 4 6 7 9 9")
    assert result.ok
    assert result.answer.result["count"] == 4
