"""Tests for Graph Theory Expert."""

from __future__ import annotations

import pytest

from src.math_agent.expert.graph_theory.expert import GraphTheoryExpert, GraphTheoryAnswer


@pytest.fixture
def expert() -> GraphTheoryExpert:
    return GraphTheoryExpert()


def test_can_handle_graph_queries(expert: GraphTheoryExpert) -> None:
    assert expert.can_handle("graph theory definition") > 0.0
    assert expert.can_handle("complete graph edges") > 0.0
    assert expert.can_handle("random chemistry question") == 0.0


def test_parse_and_solve_handshaking(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("sum of degrees 14, how many edges?")
    assert problem["kind"] == "handshaking_edges_from_degree_sum"
    answer, steps = expert.solve(problem)
    assert isinstance(answer, GraphTheoryAnswer)
    assert answer.result["edges"] == 7
    assert len(steps) == 1


def test_verify_handshaking(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("degree sum 20")
    answer, _ = expert.solve(problem)
    ok, confidence = expert.verify(problem, answer)
    assert ok
    assert confidence > 0.0


def test_complete_graph_edges(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("complete graph edges for n 8")
    answer, _ = expert.solve(problem)
    assert answer.result["edges"] == 28


def test_tree_edges(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("tree with 12 vertices how many edges")
    answer, _ = expert.solve(problem)
    assert answer.result["edges"] == 11


def test_eulerian_even_degrees(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("is graph eulerian with degrees 2 2 4 6")
    answer, _ = expert.solve(problem)
    assert answer.result["is_eulerian"] is True


def test_eulerian_odd_degree(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("eulerian check degrees 2 3 4")
    answer, _ = expert.solve(problem)
    assert answer.result["is_eulerian"] is False


def test_planar_faces_from_vertices_edges(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("planar graph with v 8 and e 12 find faces")
    answer, _ = expert.solve(problem)
    assert answer.result["faces"] == 6


def test_definition_bipartite(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("define bipartite graph")
    answer, _ = expert.solve(problem)
    assert "two sets" in answer.result["definition"].lower() or "split" in answer.result["definition"].lower()


def test_relevant_knowledge(expert: GraphTheoryExpert) -> None:
    problem = expert.parse("complete graph edges n 5")
    notes = expert.relevant_knowledge(problem)
    assert len(notes) >= 1


def test_parse_failure_raises(expert: GraphTheoryExpert) -> None:
    with pytest.raises(ValueError):
        expert.parse("integrate x squared")
