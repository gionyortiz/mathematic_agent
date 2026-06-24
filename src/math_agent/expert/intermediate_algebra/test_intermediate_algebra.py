import math

from math_agent.expert.intermediate_algebra.expert import IntermediateAlgebraExpert


def test_define_intermediate_algebra():
    expert = IntermediateAlgebraExpert()
    result = expert.run("define intermediate algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_quadratic_formula():
    expert = IntermediateAlgebraExpert()
    result = expert.run("define quadratic formula")
    assert result.ok
    assert "definition" in result.answer.result


def test_linear_equation():
    expert = IntermediateAlgebraExpert()
    result = expert.run("linear equation a 2 b 3 c 7")
    assert result.ok
    assert result.answer.result["x"] == 2  # 2x+3=7 -> x=2


def test_linear_inequality_le():
    expert = IntermediateAlgebraExpert()
    result = expert.run("linear inequality a 2 b 3 sense le c 5")
    assert result.ok
    assert result.answer.result["boundary"] == 1  # 2x+3<=5 -> x<=1
    assert result.answer.result["solution_sense"] == "<="


def test_linear_inequality_reversed():
    # Dividing by negative reverses sense
    expert = IntermediateAlgebraExpert()
    result = expert.run("linear inequality a -1 b 0 sense le c 2")
    assert result.ok
    assert result.answer.result["boundary"] == -2  # -x<=2 -> x>=-2
    assert result.answer.result["solution_sense"] == ">="


def test_linear_system_2x2():
    expert = IntermediateAlgebraExpert()
    result = expert.run("linear system a1 1 b1 1 c1 3 a2 1 b2 -1 c2 1")
    assert result.ok
    assert result.answer.result["x"] == 2
    assert result.answer.result["y"] == 1


def test_slope_from_points():
    expert = IntermediateAlgebraExpert()
    result = expert.run("slope points x1 0 y1 0 x2 3 y2 6")
    assert result.ok
    assert result.answer.result["slope"] == 2


def test_slope_vertical():
    expert = IntermediateAlgebraExpert()
    result = expert.run("slope points x1 2 y1 0 x2 2 y2 5")
    assert result.ok
    assert result.answer.result["slope"] is None
    assert result.answer.result["vertical"] is True


def test_line_slope_intercept():
    expert = IntermediateAlgebraExpert()
    result = expert.run("line slope intercept m 2 b 1")
    assert result.ok
    assert result.answer.result["m"] == 2
    assert result.answer.result["b"] == 1


def test_point_slope_line():
    expert = IntermediateAlgebraExpert()
    result = expert.run("point slope line x1 1 y1 3 m 2")
    assert result.ok
    assert result.answer.result["m"] == 2
    assert result.answer.result["b"] == 1  # b = 3 - 2*1 = 1


def test_quadratic_discriminant_two_roots():
    expert = IntermediateAlgebraExpert()
    result = expert.run("quadratic discriminant a 1 b -3 c 2")
    assert result.ok
    assert result.answer.result["discriminant"] == 1  # 9 - 8 = 1
    assert result.answer.result["classification"] == "two_real_roots"


def test_quadratic_discriminant_complex():
    expert = IntermediateAlgebraExpert()
    result = expert.run("quadratic discriminant a 1 b 0 c 1")
    assert result.ok
    assert result.answer.result["discriminant"] == -4
    assert result.answer.result["classification"] == "two_complex_roots"


def test_quadratic_roots():
    expert = IntegralGeometryExpert = IntermediateAlgebraExpert()
    result = expert.run("quadratic roots a 1 b -3 c 2")
    assert result.ok
    roots = result.answer.result["real_roots"]
    assert roots is not None
    assert sorted(roots) == [1.0, 2.0]


def test_quadratic_vertex():
    expert = IntermediateAlgebraExpert()
    result = expert.run("quadratic vertex a 1 b -2 c 3")
    assert result.ok
    h, k = result.answer.result["vertex"]
    assert h == 1
    assert k == 2  # 1 - 2 + 3 = 2


def test_factor_quadratic():
    expert = IntermediateAlgebraExpert()
    result = expert.run("factor quadratic a 1 b -5 c 6")
    assert result.ok
    roots = result.answer.result["real_roots"]
    assert roots is not None
    assert sorted(roots) == [2.0, 3.0]


def test_polynomial_evaluate():
    expert = IntermediateAlgebraExpert()
    result = expert.run("polynomial evaluate coefficients 1 0 1 x 2")
    assert result.ok
    assert result.answer.result["value"] == 5  # 1 + 0*2 + 1*4 = 5


def test_polynomial_add():
    expert = IntermediateAlgebraExpert()
    result = expert.run("polynomial add p 1 2 3 q 0 1 2")
    assert result.ok
    assert result.answer.result["coefficients"] == [1.0, 3.0, 5.0]


def test_polynomial_subtract():
    expert = IntermediateAlgebraExpert()
    result = expert.run("polynomial subtract p 1 2 3 q 0 1 2")
    assert result.ok
    assert result.answer.result["coefficients"] == [1.0, 1.0, 1.0]


def test_polynomial_multiply():
    expert = IntermediateAlgebraExpert()
    result = expert.run("polynomial multiply p 1 1 q 1 -1")
    assert result.ok
    # (1+x)(1-x) = 1-x^2 -> coefficients [1, 0, -1]
    assert result.answer.result["coefficients"] == [1.0, 0.0, -1.0]


def test_rational_evaluate():
    expert = IntermediateAlgebraExpert()
    result = expert.run("rational evaluate numerator 1 0 denominator 1 1 x 2")
    assert result.ok
    # (1 + 0*2) / (1 + 1*2) = 1/3
    assert math.isclose(result.answer.result["value"], 1.0 / 3.0)


def test_simplify_square_root():
    expert = IntermediateAlgebraExpert()
    result = expert.run("simplify square root n 72")
    assert result.ok
    # sqrt(72) = 6*sqrt(2)
    assert result.answer.result["outside"] == 6
    assert result.answer.result["inside"] == 2


def test_absolute_value_equation():
    expert = IntermediateAlgebraExpert()
    result = expert.run("absolute equation a 1 b 2 c 5")
    assert result.ok
    # |x+2|=5 -> x=3 or x=-7
    assert sorted(result.answer.result["solutions"]) == [-7.0, 3.0]


def test_arithmetic_sequence_nth():
    expert = IntermediateAlgebraExpert()
    result = expert.run("arithmetic nth a1 3 d 4 n 5")
    assert result.ok
    assert result.answer.result["value"] == 19  # 3 + 4*4 = 19


def test_geometric_sequence_nth():
    expert = IntermediateAlgebraExpert()
    result = expert.run("geometric nth a1 2 r 3 n 4")
    assert result.ok
    assert result.answer.result["value"] == 54  # 2 * 3^3 = 54


def test_exponential_solve():
    expert = IntermediateAlgebraExpert()
    result = expert.run("exponential solve base 2 value 8")
    assert result.ok
    assert math.isclose(result.answer.result["x"], 3.0)  # 2^3 = 8


def test_log_solve():
    expert = IntermediateAlgebraExpert()
    result = expert.run("log solve base 2 value 3")
    assert result.ok
    assert result.answer.result["x"] == 8  # 2^3 = 8


def test_direct_variation():
    expert = IntermediateAlgebraExpert()
    result = expert.run("direct variation k 5 x 3")
    assert result.ok
    assert result.answer.result["y"] == 15


def test_inverse_variation():
    expert = IntermediateAlgebraExpert()
    result = expert.run("inverse variation k 12 x 4")
    assert result.ok
    assert result.answer.result["y"] == 3
