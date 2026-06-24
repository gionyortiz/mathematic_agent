"""Focused tests for the classical_mechanics_mathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.classical_mechanics_mathematics.expert import ClassicalMechanicsMathematicsExpert


def test_force() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("force mass 10 acceleration 9.8")
    assert result.ok
    assert math.isclose(result.answer.result["force"], 98)


def test_acceleration() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("acceleration force 100 mass 20")
    assert result.ok
    assert math.isclose(result.answer.result["acceleration"], 5)


def test_kinematic_position() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("kinematic position x0 0 v0 10 acceleration 2 time 5")
    assert result.ok
    assert math.isclose(result.answer.result["position"], 75)


def test_kinematic_velocity() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("kinematic velocity v0 10 acceleration 2 time 5")
    assert result.ok
    assert math.isclose(result.answer.result["velocity"], 20)


def test_projectile_range() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("projectile range velocity 50 angle 45 gravity 9.8")
    assert result.ok
    assert result.answer.result["range"] > 0


def test_work() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("work force 100 distance 20 angle 0")
    assert result.ok
    assert math.isclose(result.answer.result["work"], 2000)


def test_power() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("power work 2000 time 10")
    assert result.ok
    assert math.isclose(result.answer.result["power"], 200)


def test_kinetic_energy() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("kinetic energy mass 5 velocity 12")
    assert result.ok
    assert math.isclose(result.answer.result["kinetic_energy"], 360)


def test_potential_energy() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("potential energy mass 10 gravity 9.8 height 20")
    assert result.ok
    assert math.isclose(result.answer.result["potential_energy"], 1960)


def test_momentum() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("momentum mass 5 velocity 12")
    assert result.ok
    assert math.isclose(result.answer.result["momentum"], 60)


def test_impulse() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("impulse force 100 time 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["impulse"], 50)


def test_elastic_collision() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("elastic collision m1 2 v1 5 m2 3 v2 -1")
    assert result.ok
    assert "v1_final" in result.answer.result
    assert "v2_final" in result.answer.result


def test_torque() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("torque force 50 lever arm 2 angle 90")
    assert result.ok
    assert math.isclose(result.answer.result["torque"], 100)


def test_rotational_kinetic_energy() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("rotational kinetic energy inertia 10 angular velocity 5")
    assert result.ok
    assert math.isclose(result.answer.result["rotational_kinetic_energy"], 125)


def test_moment_inertia_solid_disk() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("moment inertia solid disk mass 10 radius 2")
    assert result.ok
    assert math.isclose(result.answer.result["moment_of_inertia"], 20)


def test_centripetal_acceleration() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("centripetal acceleration velocity 20 radius 50")
    assert result.ok
    assert math.isclose(result.answer.result["centripetal_acceleration"], 8)


def test_hooke_force() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("hooke force spring 100 displacement 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["force"], -20)


def test_spring_energy() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("spring energy spring 100 displacement 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["spring_energy"], 2)


def test_sho_period() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("sho period mass 2 spring 50")
    assert result.ok
    assert result.answer.result["period"] > 0


def test_pendulum_period() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("pendulum period length 2 gravity 9.8")
    assert result.ok
    assert result.answer.result["period"] > 0


def test_gravity_force() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("gravity force m1 5.972e24 m2 1000 distance 7000000")
    assert result.ok
    assert result.answer.result["gravity_force"] > 0


def test_lagrangian() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("lagrangian kinetic 100 potential 40")
    assert result.ok
    assert math.isclose(result.answer.result["lagrangian"], 60)


def test_define_classical_mechanics() -> None:
    expert = ClassicalMechanicsMathematicsExpert()
    result = expert.run("define classical mechanics")
    assert result.ok
    assert "definition" in result.answer.result
