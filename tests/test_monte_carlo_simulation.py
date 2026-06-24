"""Focused tests for the MonteCarlo simulation module."""

from __future__ import annotations

import math

from math_agent import MathAgent


def test_pi_estimate_seeded() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.estimate_pi(samples=25000, seed=42)
    assert abs(result["pi_estimate"] - math.pi) < 0.08
    assert len(result["ci95"]) == 2


def test_integral_estimate_seeded() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.integrate("x**2", 0.0, 1.0, samples=25000, seed=123)
    assert abs(result["estimate"] - (1.0 / 3.0)) < 0.04
    assert result["ci95"][0] < result["ci95"][1]


def test_random_walk_statistics() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.random_walk_1d(steps=100, trials=5000, seed=99)
    assert abs(result["mean_terminal"]) < 2.0
    assert result["variance_terminal"] > 0


def test_pi_convergence_series() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.estimate_pi_convergence(samples=10000, batch_size=1000, seed=5)
    assert result["checkpoints"][-1] == 10000
    assert len(result["checkpoints"]) == len(result["estimates"])
    assert abs(result["pi_estimate"] - math.pi) < 0.12


def test_integral_convergence_series() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.integrate_convergence("x", 0.0, 1.0, samples=10000, batch_size=1000, seed=11)
    assert result["checkpoints"][-1] == 10000
    assert len(result["checkpoints"]) == len(result["estimates"])
    assert abs(result["estimate"] - 0.5) < 0.05


def test_random_walk_diagnostics_paths() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.random_walk_1d_diagnostics(steps=40, trials=2000, seed=7, sample_paths=10)
    assert len(result["sampled_paths"]) == 10
    assert all(len(path) == 41 for path in result["sampled_paths"])
    assert len(result["terminals"]) == 2000


def test_integrate_antithetic_variates() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.integrate_antithetic("exp(x)", 0.0, 1.0, pairs=20000, seed=21)
    exact = math.e - 1.0
    assert abs(result["estimate"] - exact) < 0.03
    assert result["standard_error"] > 0


def test_random_walk_2d_diagnostics() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.random_walk_2d_diagnostics(steps=120, trials=3000, seed=23, sample_paths=12)
    assert len(result["sampled_paths"]) == 12
    assert all(len(path) == 121 for path in result["sampled_paths"])
    assert result["mean_terminal_r2"] > 0


def test_brownian_motion_1d_statistics() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.brownian_motion_1d(horizon=1.0, steps=300, paths=6000, seed=31, sample_paths=8)
    assert abs(result["mean_terminal"]) < 0.06
    assert abs(result["variance_terminal"] - 1.0) < 0.12
    assert len(result["sampled_paths"]) == 8


def test_black_scholes_option_price_mc_call() -> None:
    agent = MathAgent()
    result = agent.monte_carlo.black_scholes_option_price_mc(
        s0=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.2,
        paths=120000,
        option_type="call",
        antithetic=True,
        seed=41,
    )
    assert result["price"] > 0
    assert result["standard_error"] > 0
    assert result["ci95"][0] < result["price"] < result["ci95"][1]
