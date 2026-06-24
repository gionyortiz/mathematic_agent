"""Focused tests for the category_theory expert package."""

from __future__ import annotations

from math_agent.expert.category_theory.expert import CategoryTheoryExpert


def test_define_category_theory() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("define category theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_functor() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("define functor")
    assert result.ok
    assert "definition" in result.answer.result


def test_identity_check() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("check identity object A morphism id_A")
    assert result.ok
    assert result.answer.result["valid_identity_name"] is True


def test_composition_check() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("compose morphisms f A B g B C")
    assert result.ok
    assert result.answer.result["composable"] is True
    assert result.answer.result["composite"] == "g ∘ f: a -> c"


def test_composition_fail() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("compose morphisms f A B g C D")
    assert result.ok
    assert result.answer.result["composable"] is False


def test_associativity_check() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("check associativity f A B g B C h C D")
    assert result.ok
    assert result.answer.result["composable_chain"] is True
    assert result.answer.result["associativity_required"] is True


def test_isomorphism_check() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("is isomorphism f A B inverse g B A")
    assert result.ok
    assert result.answer.result["types_are_reverse"] is True
    assert result.answer.result["isomorphism_possible"] is True


def test_dual_product() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("dual concept product")
    assert result.ok
    assert result.answer.result["dual"] == "coproduct"


def test_dual_initial() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("dual concept initial object")
    assert result.ok
    assert result.answer.result["dual"] == "terminal object"


def test_functor_mapping() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("functor mapping object A to FA morphism f to Ff")
    assert result.ok
    assert "functor_laws" in result.answer.result


def test_natural_transformation_packet() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("natural transformation components eta_A eta_B square f")
    assert result.ok
    assert "naturality_square" in result.answer.result


def test_product_cone() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("product cone object P projections p1 p2")
    assert result.ok
    assert result.answer.result["product_object"] == "p"


def test_coproduct_cocone() -> None:
    expert = CategoryTheoryExpert()
    result = expert.run("coproduct cocone object C injections i1 i2")
    assert result.ok
    assert result.answer.result["coproduct_object"] == "c"
