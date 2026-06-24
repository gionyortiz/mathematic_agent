import math

from math_agent.expert.interval_arithmetic.expert import IntervalArithmeticExpert


def test_define_interval_arithmetic():
    expert = IntervalArithmeticExpert()
    result = expert.run("define interval arithmetic")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_dependency_problem():
    expert = IntervalArithmeticExpert()
    result = expert.run("define dependency problem")
    assert result.ok
    assert "definition" in result.answer.result


def test_interval_check():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval check lower 1 upper 3")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_width_midpoint_radius():
    expert = IntervalArithmeticExpert()

    width = expert.run("interval width lower 1 upper 3")
    midpoint = expert.run("interval midpoint lower 1 upper 3")
    radius = expert.run("interval radius lower 1 upper 3")

    assert width.ok
    assert midpoint.ok
    assert radius.ok
    assert width.answer.result["width"] == 2
    assert midpoint.answer.result["midpoint"] == 2
    assert radius.answer.result["radius"] == 1


def test_contains_point():
    expert = IntervalArithmeticExpert()
    result = expert.run("contains point lower 1 upper 3 point 2")
    assert result.ok
    assert result.answer.result["contains"] is True


def test_interval_subset():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval subset inner_lower 1 inner_upper 2 outer_lower 0 outer_upper 3")
    assert result.ok
    assert result.answer.result["subset"] is True


def test_interval_hull_and_intersection():
    expert = IntervalArithmeticExpert()

    hull = expert.run("interval hull a_lower 1 a_upper 3 b_lower 2 b_upper 5")
    intersection = expert.run("interval intersection a_lower 1 a_upper 3 b_lower 2 b_upper 5")

    assert hull.ok
    assert intersection.ok
    assert hull.answer.result["interval"] == [1, 5]
    assert intersection.answer.result["interval"] == [2, 3]
    assert intersection.answer.result["empty"] is False


def test_interval_distance():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval distance a_lower 0 a_upper 1 b_lower 3 b_upper 5")
    assert result.ok
    assert result.answer.result["distance"] == 2


def test_interval_add():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval add a_lower 1 a_upper 3 b_lower 2 b_upper 5")
    assert result.ok
    assert result.answer.result["interval"] == [3, 8]


def test_interval_subtract():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval subtract a_lower 1 a_upper 3 b_lower 2 b_upper 5")
    assert result.ok
    assert result.answer.result["interval"] == [-4, 1]


def test_interval_multiply():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval multiply a_lower -1 a_upper 3 b_lower 2 b_upper 5")
    assert result.ok
    assert result.answer.result["interval"] == [-5, 15]


def test_interval_divide():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval divide a_lower 2 a_upper 6 b_lower 2 b_upper 3")
    assert result.ok
    assert result.answer.result["interval"] == [2 / 3, 3]


def test_interval_reciprocal():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval reciprocal lower 2 upper 4")
    assert result.ok
    assert result.answer.result["interval"] == [0.25, 0.5]


def test_interval_scale():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval scale lower 1 upper 3 scalar -2")
    assert result.ok
    assert result.answer.result["interval"] == [-6, -2]


def test_interval_power_integer_even():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval power lower -2 upper 3 exponent 2")
    assert result.ok
    assert result.answer.result["interval"] == [0, 9]


def test_interval_absolute():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval absolute lower -2 upper 3")
    assert result.ok
    assert result.answer.result["interval"] == [0, 3]


def test_interval_sqrt():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval sqrt lower 1 upper 4")
    assert result.ok
    assert result.answer.result["interval"] == [1, 2]


def test_interval_exp():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval exp lower 0 upper 1")
    assert result.ok
    assert math.isclose(result.answer.result["interval"][0], 1)
    assert math.isclose(result.answer.result["interval"][1], math.e)


def test_interval_log():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval log lower 1 upper 4")
    assert result.ok
    assert result.answer.result["interval"][0] == 0
    assert math.isclose(result.answer.result["interval"][1], math.log(4))


def test_interval_sin():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval sin lower 0 upper 1.5707963267948966")
    assert result.ok
    assert math.isclose(result.answer.result["interval"][0], 0)
    assert math.isclose(result.answer.result["interval"][1], 1)


def test_interval_cos():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval cos lower 0 upper 3.141592653589793")
    assert result.ok
    assert math.isclose(result.answer.result["interval"][0], -1)
    assert math.isclose(result.answer.result["interval"][1], 1)


def test_linear_range():
    expert = IntervalArithmeticExpert()
    result = expert.run("linear range coefficient 2 intercept 1 lower 0 upper 3")
    assert result.ok
    assert result.answer.result["interval"] == [1, 7]


def test_quadratic_range():
    expert = IntervalArithmeticExpert()
    result = expert.run("quadratic range a 1 b -2 c 0 lower 0 upper 3")
    assert result.ok
    assert result.answer.result["interval"] == [-1, 3]


def test_polynomial_interval_extension():
    expert = IntervalArithmeticExpert()
    result = expert.run("polynomial interval coefficients 1 2 3 lower 0 upper 1")
    assert result.ok
    assert result.answer.result["interval"] == [1, 6]


def test_interval_dot_product():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval dot a_lowers 1 2 a_uppers 2 3 b_lowers 4 5 b_uppers 5 6")
    assert result.ok
    assert result.answer.result["interval"] == [14, 28]


def test_interval_vector_norm_bound():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval norm bound lowers -1 2 uppers 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["upper_bound"], 5)


def test_interval_bisect():
    expert = IntervalArithmeticExpert()
    result = expert.run("interval bisect lower 1 upper 5")
    assert result.ok
    assert result.answer.result["midpoint"] == 3
    assert result.answer.result["left"] == [1, 3]
    assert result.answer.result["right"] == [3, 5]
