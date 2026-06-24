"""Tests for FractalGeometryExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FractalGeometryExpert


@pytest.fixture()
def expert() -> FractalGeometryExpert:
    return FractalGeometryExpert()


def test_define_fractal_geometry(expert: FractalGeometryExpert) -> None:
    result = expert.run("define fractal geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_cantor_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("cantor dimension")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], math.log(2) / math.log(3))


def test_sierpinski_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("sierpinski dimension")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], math.log(3) / math.log(2))


def test_koch_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("koch curve dimension")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], math.log(4) / math.log(3))


def test_menger_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("menger sponge dimension")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], math.log(20) / math.log(3))


def test_similarity_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("similarity dimension copies 4 scale_ratio 3")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], math.log(4) / math.log(3))


def test_scale_ratio_from_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("scale ratio from dimension copies 3 dimension 1.5849625")
    assert result.ok
    assert math.isclose(result.answer.result["scale_ratio"], 2.0, rel_tol=1e-6)


def test_copies_from_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("copies from dimension dimension 1 scale_ratio 2")
    assert result.ok
    assert math.isclose(result.answer.result["copies"], 2.0)


def test_box_counting_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("box counting dimension counts 1 2 4 8 scales 1 0.5 0.25 0.125")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], 1.0, rel_tol=1e-8)


def test_box_counting_local_slopes(expert: FractalGeometryExpert) -> None:
    result = expert.run("box counting local slopes counts 1 2 4 8 scales 1 0.5 0.25 0.125")
    assert result.ok
    assert all(math.isclose(v, 1.0, rel_tol=1e-8) for v in result.answer.result["slopes"])


def test_mass_radius_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("mass radius dimension masses 1 2 4 8 radii 1 2 4 8")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], 1.0, rel_tol=1e-8)


def test_capacity_dimension_two_scale(expert: FractalGeometryExpert) -> None:
    result = expert.run("capacity dimension two scale n1 4 e1 0.5 n2 16 e2 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], 2.0, rel_tol=1e-8)


def test_correlation_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("correlation dimension pair_counts 2 8 32 radii 1 2 4")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], 2.0, rel_tol=1e-8)


def test_multifractal_tau_q(expert: FractalGeometryExpert) -> None:
    result = expert.run("multifractal tau q q 2 Dq 1.5")
    assert result.ok
    assert math.isclose(result.answer.result["tau"], 1.5)


def test_hurst_to_dimension(expert: FractalGeometryExpert) -> None:
    result = expert.run("hurst to fractal dimension hurst 0.7")
    assert result.ok
    assert math.isclose(result.answer.result["dimension"], 1.3)


def test_fbm_psd_slope(expert: FractalGeometryExpert) -> None:
    result = expert.run("fbm psd slope hurst 0.7")
    assert result.ok
    assert math.isclose(result.answer.result["slope"], -(2 * 0.7 + 1))


def test_weierstrass_dimension_estimate(expert: FractalGeometryExpert) -> None:
    result = expert.run("weierstrass dimension estimate a 0.5 b 3")
    assert result.ok
    expected = 2 + math.log(0.5) / math.log(3)
    assert math.isclose(result.answer.result["dimension"], expected)


def test_perimeter_scaling_ratio(expert: FractalGeometryExpert) -> None:
    result = expert.run("perimeter scaling ratio scale 0.5 dimension 1.3")
    assert result.ok
    assert math.isclose(result.answer.result["ratio"], 0.5**1.3)


def test_area_scaling_ratio(expert: FractalGeometryExpert) -> None:
    result = expert.run("area scaling ratio scale 0.5 dimension 1.3")
    assert result.ok
    assert math.isclose(result.answer.result["ratio"], 0.5**1.3)


def test_coastline_resolution_length(expert: FractalGeometryExpert) -> None:
    result = expert.run("coastline resolution length l0 100 ratio 2 dimension 1.25 levels 3")
    assert result.ok
    assert result.answer.result["length"] > 100.0


def test_branching_fractal_nodes(expert: FractalGeometryExpert) -> None:
    result = expert.run("branching fractal nodes branching 3 depth 4")
    assert result.ok
    assert math.isclose(result.answer.result["nodes"], 121.0)


def test_lacunarity_from_counts(expert: FractalGeometryExpert) -> None:
    result = expert.run("lacunarity from counts counts 2 4 6 8")
    assert result.ok
    assert result.answer.result["lacunarity"] >= 1.0


def test_mandelbrot_escape(expert: FractalGeometryExpert) -> None:
    result = expert.run("mandelbrot escape real 1 imag 1 max_iter 20")
    assert result.ok
    assert result.answer.result["escaped"] is True


def test_julia_escape(expert: FractalGeometryExpert) -> None:
    result = expert.run("julia escape real -0.2 imag 0.8 c_real -0.4 c_imag 0.6 max_iter 20")
    assert result.ok
    assert isinstance(result.answer.result["iterations"], int)


def test_burning_ship_escape(expert: FractalGeometryExpert) -> None:
    result = expert.run("burning ship escape real -1.8 imag -0.03 max_iter 50")
    assert result.ok
    assert isinstance(result.answer.result["iterations"], int)


def test_escape_time_smooth(expert: FractalGeometryExpert) -> None:
    result = expert.run("escape time smooth real 1 imag 1 max_iter 50")
    assert result.ok
    assert result.answer.result["nu"] >= 0.0


def test_newton_fractal_step(expert: FractalGeometryExpert) -> None:
    result = expert.run("newton fractal step z_real 1 z_imag 0 target_real 1 target_imag 0")
    assert result.ok
    assert math.isclose(result.answer.result["next_real"], 1.0)


def test_lyapunov_logistic(expert: FractalGeometryExpert) -> None:
    result = expert.run("lyapunov logistic r 3.7 x0 0.2 iter 1000 burn_in 100")
    assert result.ok
    assert isinstance(result.answer.result["chaotic"], bool)


def test_invalid_query_raises(expert: FractalGeometryExpert) -> None:
    with pytest.raises(ValueError):
        expert.parse("unknown fractal operation")
