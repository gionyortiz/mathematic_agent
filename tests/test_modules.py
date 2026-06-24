"""Smoke tests covering one representative call per module."""

import math

from math_agent import MathAgent


agent = MathAgent()


def test_arithmetic():
    assert agent.arithmetic.evaluate("2 + 3 * 4") == 14


def test_algebra():
    assert set(agent.algebra.solve_equation("x**2 - 4")) == {"-2", "2"}


def test_linear_algebra():
    assert abs(agent.linear_algebra.determinant([[1, 2], [3, 4]]) - (-2.0)) < 1e-9


def test_number_theory():
    assert agent.number_theory.is_prime(97) is True
    assert agent.number_theory.gcd(48, 36) == 12


def test_combinatorics():
    assert agent.combinatorics.combinations_count(5, 2) == 10


def test_geometry():
    assert agent.geometry.distance((0, 0), (3, 4)) == 5.0


def test_analytic_geometry():
    assert agent.analytic_geometry.conic_classify(1, 0, 1) == "circle"


def test_topology():
    assert agent.topology.euler_characteristic(8, 12, 6) == 2  # cube


def test_calculus():
    assert agent.calculus.derivative("sin(x)") == "cos(x)"
    assert agent.calculus.integral("2*x") == "x**2"


def test_differential_equations():
    sol = agent.differential_equations.solve_ode("y' - y = 0")
    assert "exp(x)" in sol


def test_numerical_methods():
    # dy/dt = y, y(0)=1 -> y(1) ~ e with small step.
    traj = agent.numerical.runge_kutta4("y", 1.0, 0.0, 0.01, 100)
    assert abs(traj[-1][1] - math.e) < 1e-3


def test_probability():
    assert abs(agent.probability.bayes(0.5, 0.9, 0.6) - 0.75) < 1e-9


def test_statistics():
    stats = agent.statistics.describe([1, 2, 3, 4, 5])
    assert stats["mean"] == 3.0


def test_orbital_mechanics():
    v = agent.orbital.orbital_velocity(6.771e6)  # ~LEO
    assert 7600 < v < 7800


def test_rsa_roundtrip():
    keys = agent.rsa.generate_keys(bits=64)
    cipher = agent.rsa.encrypt_text("Hi", keys.public)
    assert agent.rsa.decrypt_text(cipher, keys.private) == "Hi"


def test_monte_carlo_pi():
    result = agent.monte_carlo.estimate_pi(samples=20000, seed=7)
    assert abs(result["pi_estimate"] - math.pi) < 0.08


def test_monte_carlo_integral():
    result = agent.monte_carlo.integrate("x**2", 0.0, 1.0, samples=30000, seed=9)
    assert abs(result["estimate"] - (1.0 / 3.0)) < 0.04


def test_router():
    assert agent.classify("compute the reentry trajectory")["module"] == "orbital_mechanics"
    assert agent.classify("encrypt this with rsa")["module"] == "rsa"
    assert agent.classify("run monte carlo simulation for pi")["module"] == "monte_carlo"
