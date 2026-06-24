"""Tests for the differential algebra expert."""

from __future__ import annotations

from math_agent.expert import DifferentialAlgebraExpert


def test_define_differential_algebra() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("define differential algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_derivation() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("define derivation")
    assert result.ok
    assert "definition" in result.answer.result


def test_symbolic_derivative() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("derivative expression x^3 + sin(x)")
    assert result.ok
    assert result.answer.result["derivative"] == "3*x**2 + cos(x)"


def test_product_rule() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("product rule f x^2 g sin(x)")
    assert result.ok
    assert result.answer.result["verified"] is True


def test_quotient_rule() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("quotient rule f x^2 g x+1")
    assert result.ok
    assert "derivative" in result.answer.result


def test_chain_rule() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("chain rule outer u^2 inner sin(x)")
    assert result.ok
    assert result.answer.result["composed"] == "sin(x)**2"


def test_leibniz_check() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("leibniz check f x^2 g x^3")
    assert result.ok
    assert result.answer.result["holds"] is True


def test_linearity_check() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("linearity check f x^2 g sin(x) a 3 b 4")
    assert result.ok
    assert result.answer.result["holds"] is True


def test_constant_check_true() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("constant check expression 5")
    assert result.ok
    assert result.answer.result["is_constant"] is True


def test_constant_check_false() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("constant check expression x^2")
    assert result.ok
    assert result.answer.result["is_constant"] is False


def test_differential_order() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("differential order expression y2 + y1^2 + y0")
    assert result.ok
    assert result.answer.result["order"] == 2


def test_differential_degree() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("differential degree expression y2^3 + y1^2")
    assert result.ok
    assert result.answer.result["leader"] == "y2"
    assert result.answer.result["degree"] == 3


def test_differential_monomials() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("differential monomials expression y2^3 + y1^2*y0")
    assert result.ok
    assert "monomials" in result.answer.result


def test_is_differential_polynomial_true() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("is differential polynomial expression y2^3 + y1^2")
    assert result.ok
    assert result.answer.result["is_differential_polynomial"] is True


def test_is_differential_polynomial_false() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("is differential polynomial expression sin(y1)")
    assert result.ok
    assert result.answer.result["is_differential_polynomial"] is False


def test_separant() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("separant expression y2^3 + y1^2 leader y2")
    assert result.ok
    assert result.answer.result["separant"] == "3*y2**2"


def test_initial() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("initial expression 5*y2^3 + y1 leader y2")
    assert result.ok
    assert result.answer.result["initial"] == "5"


def test_rank() -> None:
    expert = DifferentialAlgebraExpert()
    result = expert.run("rank expression y2^3 + y1^2")
    assert result.ok
    assert result.answer.result["rank"] == {"leader": "y2", "degree": 3}
