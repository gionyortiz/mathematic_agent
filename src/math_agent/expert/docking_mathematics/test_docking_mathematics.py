import math

from math_agent.expert import DockingMathematicsExpert


def test_define_docking_mathematics():
    expert = DockingMathematicsExpert()
    result = expert.run("define docking mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_relative_position():
    expert = DockingMathematicsExpert()
    result = expert.run("relative position target 0 0 0 chaser 10 0 0")
    assert result.ok
    assert result.answer.result["relative_position"] == [10.0, 0.0, 0.0]


def test_relative_velocity():
    expert = DockingMathematicsExpert()
    result = expert.run("relative velocity target 0 0 0 chaser -0.1 0 0")
    assert result.ok
    assert result.answer.result["relative_velocity"] == [-0.1, 0.0, 0.0]


def test_range():
    expert = DockingMathematicsExpert()
    result = expert.run("range vector 10 0 0")
    assert result.ok
    assert result.answer.result["range"] == 10


def test_range_rate():
    expert = DockingMathematicsExpert()
    result = expert.run("range rate position 10 0 0 velocity -0.1 0 0")
    assert result.ok
    assert math.isclose(result.answer.result["range_rate"], -0.1)


def test_closing_speed():
    expert = DockingMathematicsExpert()
    result = expert.run("closing speed position 10 0 0 velocity -0.1 0 0")
    assert result.ok
    assert math.isclose(result.answer.result["closing_speed"], 0.1)


def test_time_to_contact():
    expert = DockingMathematicsExpert()
    result = expert.run("time to contact range 10 closing_speed 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["time"], 100)


def test_line_of_sight():
    expert = DockingMathematicsExpert()
    result = expert.run("line of sight vector 10 0 0")
    assert result.ok
    assert result.answer.result["unit_vector"] == [1.0, 0.0, 0.0]


def test_lateral_offset():
    expert = DockingMathematicsExpert()
    result = expert.run("lateral offset position 10 0.2 0.1 axis 1 0 0")
    assert result.ok
    assert math.isclose(result.answer.result["lateral_offset"], math.sqrt(0.05))


def test_axial_distance():
    expert = DockingMathematicsExpert()
    result = expert.run("axial distance position 10 0.2 0.1 axis 1 0 0")
    assert result.ok
    assert math.isclose(result.answer.result["axial_distance"], 10)


def test_approach_cone():
    expert = DockingMathematicsExpert()
    result = expert.run("approach cone position 10 1 0 axis 1 0 0 angle 10")
    assert result.ok
    assert result.answer.result["inside_cone"] is True


def test_alignment_angle():
    expert = DockingMathematicsExpert()
    result = expert.run("alignment angle axis1 1 0 0 axis2 0.996 0.087 0")
    assert result.ok
    assert result.answer.result["angle"] >= 0
    assert result.answer.result["angle"] < 10


def test_quaternion_error():
    expert = DockingMathematicsExpert()
    result = expert.run("quaternion error q1 1 0 0 0 q2 0.999 0 0.0447 0")
    assert result.ok
    assert result.answer.result["angle"] >= 0


def test_soft_capture_check():
    expert = DockingMathematicsExpert()
    result = expert.run(
        "soft capture check range 0.15 lateral 0.02 angle 2 speed 0.03 "
        "max_range 0.2 max_lateral 0.05 max_angle 5 max_speed 0.05"
    )
    assert result.ok
    assert result.answer.result["captured"] is True


def test_hard_capture_check():
    expert = DockingMathematicsExpert()
    result = expert.run(
        "hard capture check range 0.02 lateral 0.005 angle 0.5 speed 0.005 "
        "max_range 0.05 max_lateral 0.01 max_angle 1 max_speed 0.01"
    )
    assert result.ok
    assert result.answer.result["captured"] is True


def test_contact_impulse():
    expert = DockingMathematicsExpert()
    result = expert.run("contact impulse mass 10000 velocity 0.02 restitution 0")
    assert result.ok
    assert math.isclose(result.answer.result["impulse"], 200)


def test_docking_kinetic_energy():
    expert = DockingMathematicsExpert()
    result = expert.run("docking kinetic energy mass 10000 speed 0.02")
    assert result.ok
    assert math.isclose(result.answer.result["energy"], 2.0)


def test_safe_approach_speed():
    expert = DockingMathematicsExpert()
    result = expert.run("safe approach speed speed 0.03 max_speed 0.05")
    assert result.ok
    assert result.answer.result["safe"] is True


def test_keepout_sphere():
    expert = DockingMathematicsExpert()
    result = expert.run("keepout sphere range 30 radius 25")
    assert result.ok
    assert result.answer.result["outside"] is True


def test_capture_corridor():
    expert = DockingMathematicsExpert()
    result = expert.run(
        "capture corridor position 10 0.5 0.2 axis 1 0 0 "
        "max_lateral 1 min_axial 0 max_axial 20"
    )
    assert result.ok
    assert result.answer.result["in_corridor"] is True
