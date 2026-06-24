"""Focused tests for the computer algebra expert package."""

from __future__ import annotations

from math_agent.expert.computer_algebra.expert import ComputerAlgebraExpert


def test_define_computer_algebra() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("define computer algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_simplify() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("simplify (x^2 - 1)/(x - 1)")
    assert result.ok
    assert result.answer.result["simplified"] == "x + 1"


def test_expand() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("expand (x + 1)^3")
    assert result.ok
    assert result.answer.result["expanded"] == "x**3 + 3*x**2 + 3*x + 1"


def test_factor() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("factor x^2 - 1")
    assert result.ok
    assert result.answer.result["factored"] == "(x - 1)*(x + 1)"


def test_solve_equation() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("solve equation x^2 - 4 = 0")
    assert result.ok
    assert "-2" in result.answer.result["solutions"]
    assert "2" in result.answer.result["solutions"]


def test_polynomial_degree() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("polynomial degree x^5 + x^2 + 1")
    assert result.ok
    assert result.answer.result["degree"] == 5


def test_polynomial_roots() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("polynomial roots x^2 - 5*x + 6")
    assert result.ok
    assert result.answer.result["roots"] == ["2", "3"]


def test_polynomial_gcd() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("polynomial gcd x^3 - x and x^2 - 1")
    assert result.ok
    assert result.answer.result["gcd"] == "x**2 - 1"


def test_polynomial_divide() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("polynomial divide dividend x^3 - 1 divisor x - 1")
    assert result.ok
    assert result.answer.result["quotient"] == "x**2 + x + 1"
    assert result.answer.result["remainder"] == "0"


def test_rational_simplify() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("rational simplify (x^2 + 2*x + 1)/(x + 1)")
    assert result.ok
    assert result.answer.result["simplified"] == "x + 1"


def test_derivative() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("derivative x^3 + sin(x)")
    assert result.ok
    assert result.answer.result["derivative"] == "3*x**2 + cos(x)"


def test_integral() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("integral x^2 + 2*x")
    assert result.ok
    assert result.answer.result["integral"] == "x**3/3 + x**2 + C"


def test_limit() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("limit sin(x)/x as x to 0")
    assert result.ok
    assert result.answer.result["limit"] == "1"


def test_series() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("series exp(x) around 0 order 4")
    assert result.ok
    assert "x**4" in result.answer.result["series"]


def test_substitute() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("substitute expression x^2 + y variable x value 3")
    assert result.ok
    assert result.answer.result["value"] == "y + 9"


def test_determinant() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("determinant matrix 1 2;3 4")
    assert result.ok
    assert result.answer.result["determinant"] == "-2"


def test_inverse_matrix() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("inverse matrix 1 2;3 4")
    assert result.ok
    assert result.answer.result["inverse"] == [["-2", "1"], ["3/2", "-1/2"]]


def test_eigenvalues() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("eigenvalues matrix 2 0;0 3")
    assert result.ok
    assert result.answer.result["eigenvalues"] == {"2": 1, "3": 1}


def test_resultant() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("resultant f x^2-y g x-y variable x")
    assert result.ok
    assert "resultant" in result.answer.result


def test_groebner_basis() -> None:
    expert = ComputerAlgebraExpert()
    result = expert.run("groebner basis polynomials x^2-y, x*y-1 variables x y")
    assert result.ok
    assert "basis" in result.answer.result
