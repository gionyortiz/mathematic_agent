import math

from math_agent.expert.knot_theory.expert import KnotTheoryExpert


def test_definition():
    expert = KnotTheoryExpert()
    result = expert.run("define knot theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_crossing_count():
    expert = KnotTheoryExpert()
    result = expert.run("crossing count signs 1 -1 1")
    assert result.ok
    assert result.answer.result["crossing_count"] == 3


def test_writhe():
    expert = KnotTheoryExpert()
    result = expert.run("writhe signs 1 -1 1")
    assert result.ok
    assert result.answer.result["writhe"] == 1


def test_seifert_chi_and_genus():
    expert = KnotTheoryExpert()
    chi = expert.run("seifert euler characteristic seifert_circles 2 crossings 3")
    genus = expert.run("seifert genus from diagram seifert_circles 2 crossings 3")
    assert chi.ok and genus.ok
    assert chi.answer.result["chi"] == -1
    assert genus.answer.result["genus"] == 1


def test_unknot_check():
    expert = KnotTheoryExpert()
    result = expert.run("unknot check crossing_number 0")
    assert result.ok
    assert result.answer.result["is_unknot"] is True


def test_alternating_check():
    expert = KnotTheoryExpert()
    result = expert.run("alternating check alternating true")
    assert result.ok
    assert result.answer.result["alternating"] is True


def test_connected_sum_crossing_bound():
    expert = KnotTheoryExpert()
    result = expert.run("connected sum crossing bound c1 3 c2 4")
    assert result.ok
    assert result.answer.result["upper_bound"] == 7


def test_torus_knot_genus():
    expert = KnotTheoryExpert()
    result = expert.run("torus knot genus p 2 q 3")
    assert result.ok
    assert result.answer.result["genus"] == 1


def test_torus_knot_crossing_number():
    expert = KnotTheoryExpert()
    result = expert.run("torus knot crossing number p 2 q 5")
    assert result.ok
    assert result.answer.result["crossing_number"] == 5


def test_alexander_degree_genus_lower_bound():
    expert = KnotTheoryExpert()
    result = expert.run("alexander degree genus lower bound degree 4")
    assert result.ok
    assert result.answer.result["lower_bound"] == 2


def test_unknotting_number_signature_lower_bound():
    expert = KnotTheoryExpert()
    result = expert.run("unknotting number signature lower bound signature 4")
    assert result.ok
    assert result.answer.result["lower_bound"] == 2


def test_linking_number_from_crossings():
    expert = KnotTheoryExpert()
    result = expert.run("linking number from crossings signs 1 1 -1 -1")
    assert result.ok
    assert result.answer.result["linking_number"] == 0


def test_braid_writhe():
    expert = KnotTheoryExpert()
    result = expert.run("braid writhe exponents 1 -2 3")
    assert result.ok
    assert result.answer.result["writhe"] == 2


def test_mirror_writhe():
    expert = KnotTheoryExpert()
    result = expert.run("mirror writhe writhe 5")
    assert result.ok
    assert result.answer.result["mirror_writhe"] == -5


def test_jones_span_lower_bound():
    expert = KnotTheoryExpert()
    result = expert.run("jones span crossing lower bound span 8")
    assert result.ok
    assert result.answer.result["lower_bound"] == 8


def test_hyperbolic_flag():
    expert = KnotTheoryExpert()
    result = expert.run("hyperbolic flag crossing_number 8 torus false satellite false")
    assert result.ok
    assert result.answer.result["likely_hyperbolic"] is True


def test_gauss_code_crossing_count():
    expert = KnotTheoryExpert()
    result = expert.run("gauss code crossing count code 1 -2 3 -1 2 -3")
    assert result.ok
    assert result.answer.result["crossing_count"] == 3


def test_parser_branches_specificity():
    expert = KnotTheoryExpert()
    parsed = expert.parse("mirror writhe writhe 5")
    assert parsed["kind"] == "mirror_writhe"
    parsed = expert.parse("braid writhe exponents 1 -2 3")
    assert parsed["kind"] == "braid_writhe"
