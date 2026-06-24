"""Focused tests for the analytic number theory expert package."""

from __future__ import annotations

import math

from math_agent.expert.analytic_number_theory.expert import AnalyticNumberTheoryExpert


def test_prime_counting_exact() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("prime counting pi 100")
    assert result.ok
    assert result.answer.result["pi_x"] == 25


def test_pnt_estimate() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("prime number theorem estimate x 1000")
    assert result.ok
    assert result.answer.result["pnt_estimate"] > 0


def test_nth_prime_estimate() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("nth prime estimate n 100")
    assert result.ok
    assert result.answer.result["estimate"] > 0


def test_chebyshev_theta() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("chebyshev theta x 30")
    assert result.ok
    assert result.answer.result["prime_count"] == 10


def test_chebyshev_psi() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("chebyshev psi x 30")
    assert result.ok
    assert result.answer.result["psi_x"] > 0


def test_von_mangoldt_prime_power() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("von mangoldt n 16")
    assert result.ok
    assert math.isclose(result.answer.result["lambda_n"], math.log(2))


def test_mobius() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("mobius n 30")
    assert result.ok
    assert result.answer.result["mobius"] == -1


def test_mertens() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("mertens n 10")
    assert result.ok
    assert result.answer.result["mertens"] == -1


def test_divisor_count() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("divisor count n 36")
    assert result.ok
    assert result.answer.result["tau_n"] == 9


def test_divisor_sum() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("divisor sum n 36")
    assert result.ok
    assert result.answer.result["sigma_n"] == 91


def test_euler_phi() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("euler phi n 36")
    assert result.ok
    assert result.answer.result["phi_n"] == 12


def test_harmonic_number() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("harmonic number n 10")
    assert result.ok
    assert math.isclose(result.answer.result["harmonic_n"], sum(1 / k for k in range(1, 11)))


def test_zeta_partial_sum() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("zeta approximation s 2 terms 1000")
    assert result.ok
    assert result.answer.result["zeta_partial_sum"] > 1


def test_eta_partial_sum() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("eta approximation s 2 terms 1000")
    assert result.ok
    assert result.answer.result["eta_partial_sum"] > 0


def test_euler_product() -> None:
    expert = AnalyticNumberTheoryExpert()
    result = expert.run("euler product zeta s 2 prime limit 100")
    assert result.ok
    assert result.answer.result["euler_product"] > 1
