"""Tests for Mathematical Physics Expert Module."""

import pytest
from src.math_agent.expert.mathematical_physics.expert import (
    MathematicalPhysicsExpert,
)


@pytest.fixture
def expert() -> MathematicalPhysicsExpert:
    """Create a Mathematical Physics expert for testing."""
    return MathematicalPhysicsExpert()


def test_definition(expert: MathematicalPhysicsExpert) -> None:
    """Test knowledge base definition retrieval."""
    result = expert.run("definition mathematical physics")
    assert result.ok
    assert "physics" in result.answer.conclusion.lower()


def test_newtons_second_law(expert: MathematicalPhysicsExpert) -> None:
    """Test Newton's Second Law: F = ma."""
    result = expert.run("newtons second law m 2 a 5")
    assert result.ok
    assert result.verified
    assert result.answer.result["f"] == pytest.approx(10.0)


def test_kinetic_energy(expert: MathematicalPhysicsExpert) -> None:
    """Test Kinetic Energy: KE = 0.5 * m * v^2."""
    result = expert.run("kinetic energy m 4 v 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["kinetic_energy"] == pytest.approx(18.0)


def test_potential_energy_gravity(expert: MathematicalPhysicsExpert) -> None:
    """Test Gravitational Potential Energy: PE = mgh."""
    result = expert.run("potential energy m 5 h 10")
    assert result.ok
    assert result.verified
    assert result.answer.result["potential_energy"] == pytest.approx(490.0)


def test_work_energy(expert: MathematicalPhysicsExpert) -> None:
    """Test Work-Energy: W = F * d * cos(θ)."""
    result = expert.run("work energy f 20 d 5 theta 0")
    assert result.ok
    assert result.verified
    assert result.answer.result["work"] == pytest.approx(100.0)


def test_power_physics(expert: MathematicalPhysicsExpert) -> None:
    """Test Power: P = W / t."""
    result = expert.run("power w 100 t 5")
    assert result.ok
    assert result.verified
    assert result.answer.result["power"] == pytest.approx(20.0)


def test_momentum(expert: MathematicalPhysicsExpert) -> None:
    """Test Momentum: p = m * v."""
    result = expert.run("momentum m 3 v 8")
    assert result.ok
    assert result.verified
    assert result.answer.result["momentum"] == pytest.approx(24.0)


def test_gravitational_force(expert: MathematicalPhysicsExpert) -> None:
    """Test Gravitational Force: F = G * (m1 * m2) / r^2."""
    result = expert.run("gravitational force m1 5.972e24 m2 7.342e22 r 3.844e8")
    assert result.ok
    assert result.verified
    assert "force" in result.answer.result


def test_coulomb_law(expert: MathematicalPhysicsExpert) -> None:
    """Test Coulomb's Law: F = k * |q1 * q2| / r^2."""
    result = expert.run("coulomb law q1 1e-6 q2 1e-6 r 0.01")
    assert result.ok
    assert result.verified
    assert "force" in result.answer.result
    assert result.answer.result["force"] > 0


def test_electric_field(expert: MathematicalPhysicsExpert) -> None:
    """Test Electric Field: E = F / q."""
    result = expert.run("electric field f 50 q 2e-6")
    assert result.ok
    assert result.verified
    assert result.answer.result["electric_field"] > 0


def test_magnetic_force(expert: MathematicalPhysicsExpert) -> None:
    """Test Magnetic Force: F = q * v * B * sin(θ)."""
    result = expert.run("magnetic force q 1e-6 v 1e4 b 2 theta 90")
    assert result.ok
    assert result.verified
    assert "force" in result.answer.result
    assert result.answer.result["force"] > 0


def test_wave_speed(expert: MathematicalPhysicsExpert) -> None:
    """Test Wave Speed: v = f * λ."""
    result = expert.run("wave speed f 100 wavelength 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["speed"] == pytest.approx(300.0)


def test_doppler_effect(expert: MathematicalPhysicsExpert) -> None:
    """Test Doppler Effect."""
    result = expert.run("doppler f 440 v_source 10 v_observer 0 v_sound 343")
    assert result.ok
    assert result.verified
    assert "observed_frequency" in result.answer.result


def test_thermodynamics_first_law(expert: MathematicalPhysicsExpert) -> None:
    """Test First Law of Thermodynamics: ΔU = Q - W."""
    result = expert.run("first law q 500 w 200")
    assert result.ok
    assert result.verified
    assert result.answer.result["internal_energy_change"] == pytest.approx(300.0)


def test_entropy_change(expert: MathematicalPhysicsExpert) -> None:
    """Test Entropy Change: ΔS = Q / T."""
    result = expert.run("entropy q 1000 t 400")
    assert result.ok
    assert result.verified
    assert result.answer.result["entropy_change"] == pytest.approx(2.5)


def test_ideal_gas_law(expert: MathematicalPhysicsExpert) -> None:
    """Test Ideal Gas Law: PV = nRT."""
    result = expert.run("ideal gas law p 101325 v 0.0224 n 1")
    assert result.ok
    assert result.verified
    assert "temperature" in result.answer.result


def test_de_broglie_wavelength(expert: MathematicalPhysicsExpert) -> None:
    """Test De Broglie Wavelength: λ = h / p."""
    result = expert.run("de broglie wavelength p 1e-24")
    assert result.ok
    assert result.verified
    assert "wavelength" in result.answer.result
    assert result.answer.result["wavelength"] > 0


def test_photon_energy(expert: MathematicalPhysicsExpert) -> None:
    """Test Photon Energy: E = h * f."""
    result = expert.run("photon energy f 5e14")
    assert result.ok
    assert result.verified
    assert "energy" in result.answer.result
    assert result.answer.result["energy"] > 0


def test_mass_energy_equivalence(expert: MathematicalPhysicsExpert) -> None:
    """Test Mass-Energy Equivalence: E = mc²."""
    result = expert.run("mass energy m 1")
    assert result.ok
    assert result.verified
    assert result.answer.result["energy"] == pytest.approx(9e16)


def test_simple_harmonic_motion_period(expert: MathematicalPhysicsExpert) -> None:
    """Test SHM Period: T = 2π√(m/k)."""
    result = expert.run("simple harmonic motion m 0.5 k 200")
    assert result.ok
    assert result.verified
    assert "period" in result.answer.result
    assert result.answer.result["period"] > 0


def test_invalid_physics_query(expert: MathematicalPhysicsExpert) -> None:
    """Test invalid physics query returns error."""
    result = expert.run("unknown physics concept without numbers")
    assert result.ok
    assert not result.verified
