import math

from math_agent.expert.keplerian_mechanics.expert import KeplerianMechanicsExpert


def test_definition():
    expert = KeplerianMechanicsExpert()
    result = expert.run("define keplerian mechanics")
    assert result.ok
    assert "definition" in result.answer.result


def test_gravitational_parameter():
    expert = KeplerianMechanicsExpert()
    result = expert.run("gravitational parameter g 6.6743e-11 m1 5.972e24 m2 1000")
    assert result.ok
    expected = 6.6743e-11 * (5.972e24 + 1000)
    assert math.isclose(result.answer.result["mu"], expected)


def test_circular_and_escape_speed():
    expert = KeplerianMechanicsExpert()
    circular = expert.run("circular speed mu 398600 r 7000")
    escape = expert.run("escape speed mu 398600 r 7000")
    assert circular.ok and escape.ok
    assert math.isclose(circular.answer.result["speed"], math.sqrt(398600 / 7000))
    assert math.isclose(escape.answer.result["speed"], math.sqrt(2 * 398600 / 7000))


def test_period_and_mean_motion():
    expert = KeplerianMechanicsExpert()
    period = expert.run("orbital period mu 398600 a 7000")
    motion = expert.run("mean motion mu 398600 a 7000")
    assert period.ok and motion.ok
    assert math.isclose(period.answer.result["period"], 2 * math.pi * math.sqrt(7000**3 / 398600))
    assert math.isclose(motion.answer.result["mean_motion"], math.sqrt(398600 / 7000**3))


def test_vis_viva_speed():
    expert = KeplerianMechanicsExpert()
    result = expert.run("vis viva speed mu 398600 r 7000 a 10000")
    assert result.ok
    expected = math.sqrt(398600 * (2 / 7000 - 1 / 10000))
    assert math.isclose(result.answer.result["speed"], expected)


def test_specific_orbital_energy():
    expert = KeplerianMechanicsExpert()
    result = expert.run("specific orbital energy mu 398600 r 7000 v 7.5")
    assert result.ok
    expected = 7.5**2 / 2 - 398600 / 7000
    assert math.isclose(result.answer.result["energy"], expected)


def test_semimajor_axis_from_energy():
    expert = KeplerianMechanicsExpert()
    result = expert.run("semimajor axis from energy mu 398600 energy -20")
    assert result.ok
    assert math.isclose(result.answer.result["a"], 9965)


def test_periapsis_apoapsis_from_ae():
    expert = KeplerianMechanicsExpert()
    result = expert.run("periapsis apoapsis from a e a 10000 e 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["rp"], 9000)
    assert math.isclose(result.answer.result["ra"], 11000)


def test_ae_from_periapsis_apoapsis():
    expert = KeplerianMechanicsExpert()
    result = expert.run("a e from periapsis apoapsis rp 9000 ra 11000")
    assert result.ok
    assert math.isclose(result.answer.result["a"], 10000)
    assert math.isclose(result.answer.result["e"], 0.1)


def test_specific_angular_momentum_from_elements():
    expert = KeplerianMechanicsExpert()
    result = expert.run("specific angular momentum from elements mu 398600 a 10000 e 0.1")
    assert result.ok
    expected = math.sqrt(398600 * 10000 * (1 - 0.1**2))
    assert math.isclose(result.answer.result["h"], expected)


def test_specific_angular_momentum_from_vectors():
    expert = KeplerianMechanicsExpert()
    result = expert.run("specific angular momentum from vectors r 7000 0 0 v 0 7.5 1")
    assert result.ok
    assert math.isclose(result.answer.result["h"], 52964.610826475444)


def test_eccentricity_vector():
    expert = KeplerianMechanicsExpert()
    result = expert.run("eccentricity vector mu 398600 r 7000 0 0 v 0 7.5 1")
    assert result.ok
    assert len(result.answer.result["vector"]) == 3
    assert result.answer.result["e"] > 0


def test_orbit_classification():
    expert = KeplerianMechanicsExpert()
    result = expert.run("orbit classification e 1.2")
    assert result.ok
    assert result.answer.result["classification"] == "hyperbolic"


def test_mean_anomaly_propagation():
    expert = KeplerianMechanicsExpert()
    result = expert.run("mean anomaly propagation m0 0.1 n 0.01 dt 100")
    assert result.ok
    assert math.isclose(result.answer.result["M"], 1.1)


def test_solve_kepler_elliptic():
    expert = KeplerianMechanicsExpert()
    result = expert.run("solve kepler elliptic m 0.5 e 0.1")
    assert result.ok
    E = result.answer.result["E"]
    assert math.isclose(E - 0.1 * math.sin(E), 0.5, rel_tol=1e-9, abs_tol=1e-9)


def test_true_from_eccentric_anomaly():
    expert = KeplerianMechanicsExpert()
    result = expert.run("true anomaly from eccentric e 0.1 E 0.5")
    assert result.ok
    assert "f" in result.answer.result


def test_eccentric_anomaly_label_parses_separately_from_eccentricity():
    expert = KeplerianMechanicsExpert()
    parsed = expert.parse("radius from eccentric anomaly a 10000 e 0.1 E 0.5")
    assert math.isclose(parsed["data"]["e"], 0.1)
    assert math.isclose(parsed["data"]["E"], 0.5)


def test_eccentric_from_true_anomaly():
    expert = KeplerianMechanicsExpert()
    result = expert.run("eccentric anomaly from true e 0.1 f 0.5")
    assert result.ok
    assert "E" in result.answer.result


def test_radius_from_true_and_eccentric_anomaly():
    expert = KeplerianMechanicsExpert()
    r_true = expert.run("radius from true anomaly a 10000 e 0.1 f 0.5")
    r_ecc = expert.run("radius from eccentric anomaly a 10000 e 0.1 E 0.5")
    assert r_true.ok and r_ecc.ok
    assert r_true.answer.result["r"] > 0
    assert r_ecc.answer.result["r"] > 0


def test_perifocal_state():
    expert = KeplerianMechanicsExpert()
    result = expert.run("perifocal state mu 398600 a 10000 e 0.1 f 0.5")
    assert result.ok
    assert len(result.answer.result["r_pf"]) == 3
    assert len(result.answer.result["v_pf"]) == 3


def test_state_to_coe():
    expert = KeplerianMechanicsExpert()
    result = expert.run("state to coe mu 398600 r 7000 0 0 v 0 7.5 1")
    assert result.ok
    assert result.answer.result["a"] > 0
    assert result.answer.result["e"] >= 0


def test_hohmann_transfer():
    expert = KeplerianMechanicsExpert()
    result = expert.run("hohmann transfer mu 398600 r1 7000 r2 10000")
    assert result.ok
    assert result.answer.result["delta_v_total"] > 0
    assert result.answer.result["transfer_time"] > 0


def test_plane_change_delta_v():
    expert = KeplerianMechanicsExpert()
    result = expert.run("plane change delta v speed 7.5 delta_i_deg 10")
    assert result.ok
    expected = 2 * 7.5 * math.sin(math.radians(10) / 2)
    assert math.isclose(result.answer.result["delta_v"], expected)


def test_synodic_period():
    expert = KeplerianMechanicsExpert()
    result = expert.run("synodic period t1 365 t2 687")
    assert result.ok
    expected = 1 / abs(1 / 365 - 1 / 687)
    assert math.isclose(result.answer.result["period"], expected)


def test_sphere_of_influence_and_hill_radius():
    expert = KeplerianMechanicsExpert()
    soi = expert.run("sphere of influence a 149600000 mass_small 5.972e24 mass_large 1.989e30")
    hill = expert.run("hill radius a 149600000 e 0.0167 mass_small 5.972e24 mass_large 1.989e30")
    assert soi.ok and hill.ok
    assert soi.answer.result["radius"] > 0
    assert hill.answer.result["radius"] > 0


def test_areal_velocity():
    expert = KeplerianMechanicsExpert()
    result = expert.run("areal velocity h 53000")
    assert result.ok
    assert math.isclose(result.answer.result["areal_velocity"], 26500)


def test_hyperbolic_excess_and_c3():
    expert = KeplerianMechanicsExpert()
    result = expert.run("hyperbolic excess and c3 v_inf 3")
    assert result.ok
    assert math.isclose(result.answer.result["v_inf"], 3)
    assert math.isclose(result.answer.result["c3"], 9)
