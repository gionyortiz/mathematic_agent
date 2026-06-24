import math

from math_agent.expert.low_dimensional_topology.expert import LowDimensionalTopologyExpert


def test_definition():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("define low dimensional topology")
    assert result.ok
    assert "definition" in result.answer.result


def test_euler_from_vef():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("euler from vef v 10 e 15 f 7")
    assert result.ok
    assert math.isclose(result.answer.result["chi"], 2.0)


def test_genus_from_chi():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("genus from chi chi -2")
    assert result.ok
    assert math.isclose(result.answer.result["genus"], 2.0)


def test_chi_from_genus():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("chi from genus g 3")
    assert result.ok
    assert result.answer.result["chi"] == -4


def test_torus_knot_genus():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("torus knot genus p 3 q 5")
    assert result.ok
    assert result.answer.result["genus"] == 4


def test_torus_knot_crossings():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("torus knot crossings p 3 q 5")
    assert result.ok
    assert result.answer.result["crossings"] == 10


def test_linking_number():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("linking number signed crossings 2 2 -2 0")
    assert result.ok
    assert math.isclose(result.answer.result["lk"], 1.0)


def test_orientable_surface_boundary_rank():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("orientable surface boundary rank genus 2 boundaries 3")
    assert result.ok
    assert result.answer.result["rank"] == 6


def test_heegaard_rank_estimate():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("heegaard rank estimate genus 2")
    assert result.ok
    assert result.answer.result["rank_upper_bound"] == 2


def test_knot_complement_boundary_tori():
    expert = LowDimensionalTopologyExpert()
    result = expert.run("knot complement boundary tori components 1")
    assert result.ok
    assert result.answer.result["boundary_tori"] == 1


def test_connected_sum_genus_and_chi():
    expert = LowDimensionalTopologyExpert()
    g = expert.run("connected sum genus g1 2 g2 3")
    c = expert.run("connected sum chi chi1 -2 chi2 0")
    assert g.ok and c.ok
    assert g.answer.result["genus"] == 5
    assert c.answer.result["chi"] == -4


def test_parser_specificity_torus_knot_crossings_before_torus_knot_genus():
    expert = LowDimensionalTopologyExpert()
    parsed = expert.parse("torus knot crossings p 3 q 5")
    assert parsed["kind"] == "torus_knot_crossings"
