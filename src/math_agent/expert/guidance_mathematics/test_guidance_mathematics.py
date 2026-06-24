import math

from src.math_agent.expert.guidance_mathematics.expert import GuidanceMathematicsExpert


def test_define_guidance_mathematics():
    expert = GuidanceMathematicsExpert()
    result = expert.run("define guidance mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_proportional_navigation():
    expert = GuidanceMathematicsExpert()
    result = expert.run("define proportional navigation")
    assert result.ok
    assert "definition" in result.answer.result


def test_relative_state():
    expert = GuidanceMathematicsExpert()
    result = expert.run(
        "relative state interceptor_pos 0 0 target_pos 1000 0 interceptor_vel 300 0 target_vel 0 0"
    )
    assert result.ok
    assert result.answer.result["relative_position"] == [1000.0, 0.0]
    assert result.answer.result["relative_velocity"] == [-300.0, 0.0]
    assert result.answer.result["range"] == 1000
    assert result.answer.result["closing_speed"] == 300


def test_range_from_vector():
    expert = GuidanceMathematicsExpert()
    result = expert.run("range vector 3000 4000")
    assert result.ok
    assert result.answer.result["range"] == 5000


def test_line_of_sight():
    expert = GuidanceMathematicsExpert()
    result = expert.run("line of sight vector 3 4")
    assert result.ok
    assert result.answer.result["unit_vector"] == [0.6, 0.8]


def test_bearing_angle():
    expert = GuidanceMathematicsExpert()
    result = expert.run("bearing angle r 1 1")
    assert result.ok
    assert result.answer.result["angle_degrees"] == 45


def test_range_rate():
    expert = GuidanceMathematicsExpert()
    result = expert.run("range rate r 1000 0 v -300 0")
    assert result.ok
    assert result.answer.result["range_rate"] == -300


def test_closing_speed():
    expert = GuidanceMathematicsExpert()
    result = expert.run("closing speed r 1000 0 v -300 0")
    assert result.ok
    assert result.answer.result["closing_speed"] == 300


def test_los_rate_2d():
    expert = GuidanceMathematicsExpert()
    result = expert.run("los rate 2d r 1000 0 v 0 100")
    assert result.ok
    assert result.answer.result["los_rate"] == 0.1


def test_time_to_go():
    expert = GuidanceMathematicsExpert()
    result = expert.run("time to go range 1000 closing_speed 300")
    assert result.ok
    assert math.isclose(result.answer.result["time_to_go"], 1000 / 300)


def test_pure_pursuit_heading():
    expert = GuidanceMathematicsExpert()
    result = expert.run("pure pursuit heading r 1000 1000")
    assert result.ok
    assert result.answer.result["heading_degrees"] == 45


def test_lead_angle():
    expert = GuidanceMathematicsExpert()
    result = expert.run("lead angle target_speed 200 interceptor_speed 500 crossing_angle 90")
    assert result.ok
    assert result.answer.result["possible"] is True
    assert math.isclose(result.answer.result["lead_angle_degrees"], math.degrees(math.asin(0.4)))


def test_proportional_navigation_acceleration():
    expert = GuidanceMathematicsExpert()
    result = expert.run("proportional navigation acceleration closing_speed 300 los_rate 0.01 navigation_constant 3")
    assert result.ok
    assert result.answer.result["acceleration"] == 9


def test_augmented_pn_acceleration():
    expert = GuidanceMathematicsExpert()
    result = expert.run(
        "augmented pn acceleration closing_speed 300 los_rate 0.01 navigation_constant 3 target_accel_normal 5"
    )
    assert result.ok
    assert result.answer.result["pn_acceleration"] == 9
    assert result.answer.result["augmentation"] == 7.5
    assert result.answer.result["acceleration"] == 16.5


def test_navigation_constant_from_command():
    expert = GuidanceMathematicsExpert()
    result = expert.run("navigation constant command desired_acceleration 30 closing_speed 300 los_rate 0.01")
    assert result.ok
    assert result.answer.result["navigation_constant"] == 10


def test_turn_radius():
    expert = GuidanceMathematicsExpert()
    result = expert.run("turn radius speed 300 acceleration 30")
    assert result.ok
    assert result.answer.result["radius"] == 3000


def test_lateral_acceleration():
    expert = GuidanceMathematicsExpert()
    result = expert.run("lateral acceleration speed 300 turn_rate 0.1")
    assert result.ok
    assert result.answer.result["acceleration"] == 30


def test_heading_error():
    expert = GuidanceMathematicsExpert()
    result = expert.run("heading error desired 45 current 370")
    assert result.ok
    assert result.answer.result["error_degrees"] == 35


def test_closest_approach():
    expert = GuidanceMathematicsExpert()
    result = expert.run("closest approach r 1000 100 v -300 0")
    assert result.ok
    assert math.isclose(result.answer.result["future_time"], 1000 / 300)
    assert math.isclose(result.answer.result["future_miss_distance"], 100)


def test_miss_distance_line():
    expert = GuidanceMathematicsExpert()
    result = expert.run("miss distance line r 1000 100 v -300 0")
    assert result.ok
    assert math.isclose(result.answer.result["miss_distance"], 100)


def test_constant_speed_intercept_time():
    expert = GuidanceMathematicsExpert()
    result = expert.run("constant speed intercept time r 1000 0 target_velocity 0 100 interceptor_speed 300")
    assert result.ok
    assert result.answer.result["possible"] is True
    assert result.answer.result["time"] > 0


def test_intercept_possible_speed():
    expert = GuidanceMathematicsExpert()
    result = expert.run("intercept possible interceptor_speed 500 target_speed 200")
    assert result.ok
    assert result.answer.result["possible"] is True
    assert result.answer.result["speed_margin"] == 300


def test_zero_effort_miss():
    expert = GuidanceMathematicsExpert()
    result = expert.run("zero effort miss r 1000 100 v -300 0 time 3")
    assert result.ok
    assert result.answer.result["vector"] == [100.0, 100.0]
    assert math.isclose(result.answer.result["magnitude"], math.sqrt(20000))


def test_capture_cone():
    expert = GuidanceMathematicsExpert()
    result = expert.run("capture cone r 1000 100 axis 1 0 max_angle 10")
    assert result.ok
    assert result.answer.result["inside"] is True


def test_pursuit_update():
    expert = GuidanceMathematicsExpert()
    result = expert.run("pursuit update position 0 0 target 1000 0 speed 300 dt 1")
    assert result.ok
    assert result.answer.result["new_position"] == [300.0, 0.0]
    assert result.answer.result["remaining_range"] == 700
