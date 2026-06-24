"""Focused tests for the axiomatic set theory expert package."""

from __future__ import annotations

from math_agent.expert.axiomatic_set_theory.expert import AxiomaticSetTheoryExpert


def test_define_axiomatic_set_theory() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("define axiomatic set theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_membership() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("membership element 2 set {1,2,3}")
    assert result.ok
    assert result.answer.result["is_member"] is True


def test_subset() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("subset {1,2} of {1,2,3}")
    assert result.ok
    assert result.answer.result["is_subset"] is True


def test_union() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("union {1,2} and {2,3}")
    assert result.ok
    assert set(result.answer.result["union"]) == {1, 2, 3}


def test_power_set_size() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("power set {1,2}")
    assert result.ok
    assert result.answer.result["size"] == 4


def test_cartesian_product_size() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("cartesian product {1,2} and {a,b}")
    assert result.ok
    assert result.answer.result["size"] == 4


def test_function_check() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("function check {(1,a),(2,b)} from {1,2}")
    assert result.ok
    assert result.answer.result["is_function"] is True


def test_equivalence_relation_check() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("equivalence relation check {(1,1),(2,2),(1,2),(2,1)} on {1,2}")
    assert result.ok
    assert result.answer.result["is_equivalence_relation"] is True


def test_partition_check() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("partition check {{1,2},{3}} of {1,2,3}")
    assert result.ok
    assert result.answer.result["is_partition"] is True


def test_cardinality() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("cardinality {a,b,c}")
    assert result.ok
    assert result.answer.result["cardinality"] == 3


def test_countability_reals() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("countability reals")
    assert result.ok
    assert "uncountable" in result.answer.result["classification"]


def test_zfc_axiom() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("zfc axiom pairing")
    assert result.ok
    assert "pairing" in result.answer.result["explanation"].lower()


def test_cantor_theorem() -> None:
    expert = AxiomaticSetTheoryExpert()
    result = expert.run("cantor theorem")
    assert result.ok
    assert "power set" in result.answer.result["explanation"].lower()
