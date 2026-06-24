"""Tests for the AlgebraExpert folder-based agent."""

from __future__ import annotations

import pytest

from math_agent.expert import AlgebraExpert, ExpertResult, Memory


@pytest.fixture
def expert() -> AlgebraExpert:
    return AlgebraExpert()


class TestAlgebraExpert:
    def test_simplify(self, expert: AlgebraExpert) -> None:
        result = expert.run("simplify (x + 2) * (x + 3)")
        assert result.ok
        assert result.answer == "x**2 + 5*x + 6"
        assert result.verified

    def test_expand(self, expert: AlgebraExpert) -> None:
        result = expert.run("expand (x + 1)^2")
        assert result.answer == "x**2 + 2*x + 1"
        assert result.verified

    def test_factor(self, expert: AlgebraExpert) -> None:
        result = expert.run("factor x^2 - 5x + 6")
        assert result.ok
        assert "(x - 2)" in result.answer or "(x - 3)" in result.answer
        assert result.verified

    def test_solve_equation(self, expert: AlgebraExpert) -> None:
        result = expert.run("solve x^2 - 5x + 6 = 0")
        assert result.ok
        assert set(result.answer) == {"2", "3"}
        assert result.verified

    def test_system(self, expert: AlgebraExpert) -> None:
        result = expert.run("solve x + y = 10 and x - y = 2")
        assert result.ok
        assert result.answer == {"x": "6", "y": "4"}
        assert result.verified

    def test_memory(self) -> None:
        mem = Memory()
        expert = AlgebraExpert(memory=mem)
        expert.run("solve x + 2 = 5")
        assert len(mem) == 1
        assert mem.recall("solve x + 2 = 5") == ["3"]

    def test_result_type(self, expert: AlgebraExpert) -> None:
        assert isinstance(expert.run("simplify x + x"), ExpertResult)

    def test_examples(self, expert: AlgebraExpert) -> None:
        for query in expert.examples():
            assert expert.run(query).ok
