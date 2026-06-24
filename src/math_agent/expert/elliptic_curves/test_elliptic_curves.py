"""Tests for the Elliptic Curves expert."""

from __future__ import annotations

import pytest

from math_agent.expert import EllipticCurvesExpert


@pytest.fixture()
def expert():
    return EllipticCurvesExpert()


def test_define_elliptic_curves(expert):
    result = expert.run("define elliptic curves")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_group_law(expert):
    result = expert.run("define group law")
    assert result.ok
    assert "definition" in result.answer.result


def test_discriminant(expert):
    result = expert.run("discriminant a -1 b 1")
    assert result.ok
    assert result.answer.result["discriminant"] == -368


def test_nonsingular(expert):
    result = expert.run("nonsingular a -1 b 1")
    assert result.ok
    assert result.answer.result["nonsingular"] is True


def test_j_invariant(expert):
    result = expert.run("j invariant a -1 b 1")
    assert result.ok
    assert "j" in result.answer.result


def test_real_point_check(expert):
    result = expert.run("real point check a -1 b 1 x 0 y 1")
    assert result.ok
    assert result.answer.result["on_curve"] is True


def test_finite_point_check(expert):
    result = expert.run("finite point check a 2 b 3 p 97 x 3 y 6")
    assert result.ok
    assert result.answer.result["on_curve"] is True


def test_point_negate(expert):
    result = expert.run("point negate p 97 x 3 y 6")
    assert result.ok
    assert result.answer.result["point"] == [3, 91]


def test_point_add(expert):
    result = expert.run("point add a 2 b 3 p 97 x1 3 y1 6 x2 80 y2 10")
    assert result.ok
    assert result.answer.result["point"] != "O"


def test_point_double(expert):
    result = expert.run("point double a 2 b 3 p 97 x 3 y 6")
    assert result.ok
    assert result.answer.result["point"] == [80, 10]


def test_scalar_multiply_2(expert):
    result = expert.run("scalar multiply a 2 b 3 p 97 x 3 y 6 k 2")
    assert result.ok
    assert result.answer.result["point"] == [80, 10]


def test_scalar_multiply_20(expert):
    result = expert.run("scalar multiply a 2 b 3 p 97 x 3 y 6 k 20")
    assert result.ok
    assert "point" in result.answer.result


def test_point_order(expert):
    result = expert.run("point order a 2 b 3 p 97 x 3 y 6 max_steps 200")
    assert result.ok
    assert result.answer.result["order"] is not None


def test_count_points(expert):
    result = expert.run("count points a 2 b 3 p 97")
    assert result.ok
    assert result.answer.result["count"] > 0


def test_ecdh_shared(expert):
    result = expert.run("ecdh shared a 2 b 3 p 97 gx 3 gy 6 private1 5 private2 7")
    assert result.ok
    assert result.answer.result["match"] is True
    assert result.answer.result["shared1"] == result.answer.result["shared2"]


def test_mod_inverse(expert):
    result = expert.run("mod inverse a 3 p 97")
    assert result.ok
    assert result.answer.result["inverse"] == 65


def test_curve_rhs(expert):
    result = expert.run("curve rhs a 2 b 3 p 97 x 3")
    assert result.ok
    assert result.answer.result["rhs"] == 36