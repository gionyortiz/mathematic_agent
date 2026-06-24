"""Tests for Group Theory expert."""

from __future__ import annotations

import pytest

from src.math_agent.expert.group_theory.expert import GroupTheoryAnswer, GroupTheoryExpert


@pytest.fixture
def expert() -> GroupTheoryExpert:
    return GroupTheoryExpert()


def test_can_handle_queries(expert: GroupTheoryExpert) -> None:
    assert expert.can_handle("group theory definition") > 0.0
    assert expert.can_handle("lagrange theorem index") > 0.0
    assert expert.can_handle("partial differential equation") == 0.0


def test_parse_lagrange_index(expert: GroupTheoryExpert) -> None:
    p = expert.parse("lagrange index with group order 60 and subgroup order 12")
    assert p["kind"] == "lagrange_index"
    assert p["data"]["group_order"] == 60
    assert p["data"]["subgroup_order"] == 12


def test_solve_lagrange_index(expert: GroupTheoryExpert) -> None:
    p = expert.parse("lagrange index with group order 60 and subgroup order 12")
    ans, steps = expert.solve(p)
    assert isinstance(ans, GroupTheoryAnswer)
    assert ans.result["index"] == 5
    assert len(steps) == 1


def test_verify_lagrange_index(expert: GroupTheoryExpert) -> None:
    p = expert.parse("lagrange index with group order 24 and subgroup order 6")
    ans, _ = expert.solve(p)
    ok, conf = expert.verify(p, ans)
    assert ok
    assert conf > 0.0


def test_order_mod_n(expert: GroupTheoryExpert) -> None:
    p = expert.parse("order of 2 modulo 7")
    ans, _ = expert.solve(p)
    assert ans.result["order"] == 3


def test_abelian_check_true(expert: GroupTheoryExpert) -> None:
    p = expert.parse("is this operation commutative table: 0,1;1,0")
    ans, _ = expert.solve(p)
    assert ans.result["is_abelian"] is True


def test_abelian_check_true_without_colon(expert: GroupTheoryExpert) -> None:
    p = expert.parse("is this operation commutative table 0,1;1,0")
    ans, _ = expert.solve(p)
    assert ans.result["is_abelian"] is True


def test_abelian_check_false(expert: GroupTheoryExpert) -> None:
    p = expert.parse("is this operation commutative table: 0,1;0,1")
    ans, _ = expert.solve(p)
    assert ans.result["is_abelian"] is False


def test_normal_subgroup_definition(expert: GroupTheoryExpert) -> None:
    p = expert.parse("define normal subgroup")
    ans, _ = expert.solve(p)
    assert "gng" in ans.result["definition"].lower() or "conjug" in ans.result["definition"].lower()


def test_kernel_definition(expert: GroupTheoryExpert) -> None:
    p = expert.parse("define kernel")
    ans, _ = expert.solve(p)
    assert "ker" in ans.result["definition"].lower() or "phi" in ans.result["definition"].lower()


def test_relevant_knowledge(expert: GroupTheoryExpert) -> None:
    p = expert.parse("order of 2 modulo 7")
    notes = expert.relevant_knowledge(p)
    assert len(notes) >= 1


def test_parse_failure(expert: GroupTheoryExpert) -> None:
    with pytest.raises(ValueError):
        expert.parse("integrate x squared")


def test_run_commutative_table_without_colon() -> None:
    expert = GroupTheoryExpert()
    result = expert.run("is this operation commutative table 0,1;1,0")
    assert result.ok
    assert result.answer.result["is_abelian"] is True


def test_run_commutative_table_with_colon() -> None:
    expert = GroupTheoryExpert()
    result = expert.run("is this operation commutative table: 0,1;1,0")
    assert result.ok
    assert result.answer.result["is_abelian"] is True


def test_scientific_number_parsing_for_lagrange() -> None:
    expert = GroupTheoryExpert()
    result = expert.run("lagrange index with group order 6e1 and subgroup order 1.2e1")
    assert result.ok
    assert result.answer.result["index"] == 5


def test_run_order_mod_n() -> None:
    expert = GroupTheoryExpert()
    result = expert.run("order of 7 modulo 15")
    assert result.ok
    assert result.answer.result["order"] == 4
