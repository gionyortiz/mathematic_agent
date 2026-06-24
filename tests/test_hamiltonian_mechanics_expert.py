"""Tests for Hamiltonian Mechanics Expert Agent."""

import math

from src.math_agent.expert.hamiltonian_mechanics.expert import HamiltonianMechanicsExpert


def test_define_hamiltonian_mechanics():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("define hamiltonian mechanics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_poisson_bracket():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("define poisson bracket")
    assert result.ok
    assert "definition" in result.answer.result


def test_phase_space_dimension():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("phase space dimension dof 3")
    assert result.ok
    assert result.answer.result["dimension"] == 6


def test_mechanical_hamiltonian():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("mechanical hamiltonian p 2 mass 1 potential 3")
    assert result.ok
    assert result.answer.result["kinetic"] == 2
    assert result.answer.result["hamiltonian"] == 5


def test_hamilton_equations_symbolic():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("hamilton equations expression p^2/(2*m)+k*q^2/2 parameters m 1 k 4")
    assert result.ok
    assert result.answer.result["dqdt"] == "p/m"
    assert result.answer.result["dpdt"] == "-k*q"


def test_hamilton_equations_evaluate():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("hamilton equations evaluate expression p^2/(2*m)+k*q^2/2 at q 2 p 3 parameters m 1 k 4")
    assert result.ok
    assert result.answer.result["dqdt"] == 3
    assert result.answer.result["dpdt"] == -8


def test_harmonic_oscillator():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("harmonic oscillator q 2 p 3 mass 1 spring 4")
    assert result.ok
    assert result.answer.result["hamiltonian"] == 12.5
    assert result.answer.result["dqdt"] == 3
    assert result.answer.result["dpdt"] == -8


def test_poisson_bracket_symbolic():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("poisson bracket f q^2 g p^2")
    assert result.ok
    assert result.answer.result["bracket"] == "4*p*q"


def test_poisson_bracket_evaluate():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("poisson bracket evaluate f q^2 g p^2 at q 2 p 3")
    assert result.ok
    assert result.answer.result["value"] == 24


def test_hamiltonian_vector_field():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("hamiltonian vector field expression p^2/(2*m)+k*q^2/2 at q 2 p 3 parameters m 1 k 4")
    assert result.ok
    assert result.answer.result["vector_field"] == [3, -8]


def test_energy_conservation_autonomous():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("energy conservation check expression p^2/(2*m)+k*q^2/2 parameters m 1 k 4")
    assert result.ok
    assert result.answer.result["conserved_if_autonomous"] is True
    assert result.answer.result["partial_t"] == "0"


def test_time_derivative():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("time derivative expression t*q + p^2/2 at q 1 p 2 t 3")
    assert result.ok
    assert result.answer.result["partial_t"] == "q"
    assert result.answer.result["value"] == 1


def test_canonical_one_form():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("canonical one form q 2 p 3")
    assert result.ok
    assert result.answer.result["theta"] == "3 dq"


def test_symplectic_matrix_2x2():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("symplectic matrix 2x2 a 1 b 1 c 0 d 1")
    assert result.ok
    assert result.answer.result["determinant"] == 1
    assert result.answer.result["symplectic"] is True


def test_symplectic_euler_step():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("symplectic euler step q 1 p 0 h 0.1 mass 1 spring 1")
    assert result.ok
    assert math.isclose(result.answer.result["p_next"], -0.1)
    assert math.isclose(result.answer.result["q_next"], 0.99)


def test_legendre_quadratic():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("legendre quadratic mass 2 velocity 4 potential 3")
    assert result.ok
    assert result.answer.result["momentum"] == 8
    assert result.answer.result["lagrangian"] == 13
    assert result.answer.result["hamiltonian"] == 19


def test_action_phase_increment():
    expert = HamiltonianMechanicsExpert()
    result = expert.run("action phase increment p 3 dq 0.2 hamiltonian 10 dt 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["increment"], -0.4)
