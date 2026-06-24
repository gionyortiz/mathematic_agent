import math

from math_agent.expert import ElementaryAlgebraExpert


def test_define_elementary_algebra():
    expert = ElementaryAlgebraExpert()
    result = expert.run("define elementary algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_simplify_expression():
    expert = ElementaryAlgebraExpert()
    result = expert.run("simplify expression 2*x + 3*x - 4")
    assert result.ok
    assert result.answer.result["simplified"] == "5*x - 4"


def test_expand_expression():
    expert = ElementaryAlgebraExpert()
    result = expert.run("expand expression (x + 2)^2")
    assert result.ok
    assert result.answer.result["expanded"] == "x**2 + 4*x + 4"


def test_factor_expression():
    expert = ElementaryAlgebraExpert()
    result = expert.run("factor expression x^2 + 5*x + 6")
    assert result.ok
    assert result.answer.result["factored"] == "(x + 2)*(x + 3)"


def test_evaluate_expression():
    expert = ElementaryAlgebraExpert()
    result = expert.run("evaluate expression 2*x + 3 at x 4")
    assert result.ok
    assert result.answer.result["value"] == 11


def test_linear_solve():
    expert = ElementaryAlgebraExpert()
    result = expert.run("linear solve equation 2*x + 3 = 11")
    assert result.ok
    assert result.answer.result["solutions"] == ["4"]


def test_linear_inequality():
    expert = ElementaryAlgebraExpert()
    result = expert.run("linear inequality solve 2*x + 3 < 7")
    assert result.ok
    assert "solution" in result.answer.result


def test_quadratic_solve():
    expert = ElementaryAlgebraExpert()
    result = expert.run("quadratic solve equation x^2 - 5*x + 6 = 0")
    assert result.ok
    assert sorted(result.answer.result["solutions"]) == ["2", "3"]


def test_quadratic_formula():
    expert = ElementaryAlgebraExpert()
    result = expert.run("quadratic formula a 1 b -5 c 6")
    assert result.ok
    assert result.answer.result["discriminant"] == 1
    assert sorted(result.answer.result["roots"]) == [2.0, 3.0]


def test_complete_square():
    expert = ElementaryAlgebraExpert()
    result = expert.run("complete square a 1 b -6 c 5")
    assert result.ok
    assert result.answer.result["h"] == 3
    assert result.answer.result["k"] == -4


def test_slope_intercept():
    expert = ElementaryAlgebraExpert()
    result = expert.run("slope intercept slope 2 intercept 3")
    assert result.ok
    assert result.answer.result["equation"] == "y = 2*x + 3"


def test_slope_from_points():
    expert = ElementaryAlgebraExpert()
    result = expert.run("slope from points x1 0 y1 0 x2 2 y2 4")
    assert result.ok
    assert result.answer.result["slope"] == 2


def test_linear_system():
    expert = ElementaryAlgebraExpert()
    result = expert.run("system solve a1 1 b1 1 c1 5 a2 1 b2 -1 c2 1")
    assert result.ok
    assert result.answer.result["x"] == 3
    assert result.answer.result["y"] == 2


def test_proportion_solve():
    expert = ElementaryAlgebraExpert()
    result = expert.run("proportion solve a 2 b 3 c 4")
    assert result.ok
    assert result.answer.result["x"] == 6


def test_exponent_multiply():
    expert = ElementaryAlgebraExpert()
    result = expert.run("exponent multiply base x power1 2 power2 3")
    assert result.ok
    assert result.answer.result["exponent"] == 5
    assert result.answer.result["form"] == "x^5"


def test_exponent_power():
    expert = ElementaryAlgebraExpert()
    result = expert.run("exponent power base x power1 2 power2 3")
    assert result.ok
    assert result.answer.result["exponent"] == 6
    assert result.answer.result["form"] == "x^6"


def test_radical_simplify():
    expert = ElementaryAlgebraExpert()
    result = expert.run("radical simplify n 50")
    assert result.ok
    assert result.answer.result["outside"] == 5
    assert result.answer.result["inside"] == 2
    assert result.answer.result["form"] == "5*sqrt(2)"


def test_absolute_value_equation():
    expert = ElementaryAlgebraExpert()
    result = expert.run("absolute equation expression x + 1 value 5")
    assert result.ok
    assert sorted(result.answer.result["solutions"]) == ["-6", "4"]


def test_percent_change():
    expert = ElementaryAlgebraExpert()
    result = expert.run("percent change old 100 new 110")
    assert result.ok
    assert math.isclose(result.answer.result["percent_change"], 10.0)


def test_arithmetic_sequence():
    expert = ElementaryAlgebraExpert()
    result = expert.run("arithmetic sequence a1 2 d 3 n 5")
    assert result.ok
    assert result.answer.result["a_n"] == 14


def test_geometric_sequence():
    expert = ElementaryAlgebraExpert()
    result = expert.run("geometric sequence a1 2 r 3 n 4")
    assert result.ok
    assert result.answer.result["a_n"] == 54
