"""Tests for the ArithmeticExpert reference expert module."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ArithmeticExpert, ExpertResult, Memory


@pytest.fixture
def expert() -> ArithmeticExpert:
    return ArithmeticExpert()


class TestExpressions:
    def test_pemdas_order(self, expert: ArithmeticExpert) -> None:
        result = expert.run("2 + 3 * 4")
        assert result.ok
        assert result.answer == 14
        assert result.verified
        # The multiplication step must appear before the addition step.
        joined = "\n".join(str(s) for s in result.steps)
        assert "3 * 4 = 12" in joined
        assert "2 + 12 = 14" in joined

    def test_parentheses_and_power(self, expert: ArithmeticExpert) -> None:
        result = expert.run("(7 - 2) ** 3 / 5")
        assert result.answer == 25
        assert result.verified

    def test_caret_power(self, expert: ArithmeticExpert) -> None:
        result = expert.run("2 ^ 10")
        assert result.answer == 1024
        assert result.verified

    def test_division_by_zero(self, expert: ArithmeticExpert) -> None:
        result = expert.run("5 / 0")
        assert not result.ok
        assert "zero" in result.error.lower()

    def test_rejects_code_injection(self, expert: ArithmeticExpert) -> None:
        result = expert.run("__import__('os').system('echo hi')")
        assert not result.ok


class TestNamedOperations:
    def test_gcd(self, expert: ArithmeticExpert) -> None:
        result = expert.run("gcd of 48 and 36")
        assert result.answer == 12
        assert result.verified

    def test_lcm(self, expert: ArithmeticExpert) -> None:
        result = expert.run("lcm of 4 and 6")
        assert result.answer == 12
        assert result.verified

    def test_factorial(self, expert: ArithmeticExpert) -> None:
        result = expert.run("factorial of 6")
        assert result.answer == math.factorial(6)
        assert result.verified

    def test_modulo(self, expert: ArithmeticExpert) -> None:
        result = expert.run("17 mod 5")
        assert result.answer == 2
        assert result.verified

    def test_percent(self, expert: ArithmeticExpert) -> None:
        result = expert.run("what is 15% of 240")
        assert result.answer == pytest.approx(36)
        assert result.verified

    def test_word_op(self, expert: ArithmeticExpert) -> None:
        result = expert.run("add 12 and 30")
        assert result.answer == 42
        assert result.verified


class TestBrainFeatures:
    def test_returns_expert_result(self, expert: ArithmeticExpert) -> None:
        assert isinstance(expert.run("1 + 1"), ExpertResult)

    def test_explanation_present(self, expert: ArithmeticExpert) -> None:
        result = expert.run("2 + 3 * 4")
        assert "PEMDAS" in result.explanation or "order of operations" in result.explanation
        assert "Answer: 14" in result.explanation

    def test_knowledge_attached(self, expert: ArithmeticExpert) -> None:
        result = expert.run("gcd of 8 and 12")
        assert any("greatest common divisor" in k.lower() for k in result.knowledge)

    def test_memory_recall(self) -> None:
        mem = Memory()
        expert = ArithmeticExpert(memory=mem)
        expert.run("6 * 7")
        assert len(mem) == 1
        assert mem.recall("6 * 7") == 42

    def test_can_handle_scoring(self, expert: ArithmeticExpert) -> None:
        assert expert.can_handle("2 + 2") > 0.5
        assert expert.can_handle("gcd of 10 and 5") > 0.5
        assert expert.can_handle("solve x^2 = 4") == 0.0

    def test_examples_run(self, expert: ArithmeticExpert) -> None:
        for q in expert.examples():
            assert expert.run(q).ok
