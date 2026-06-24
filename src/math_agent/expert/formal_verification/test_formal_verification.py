"""Tests for FormalVerificationExpert."""

from __future__ import annotations

import pytest

from math_agent.expert import FormalVerificationExpert


@pytest.fixture()
def expert() -> FormalVerificationExpert:
    return FormalVerificationExpert()


def test_define_formal_verification(expert: FormalVerificationExpert) -> None:
    result = expert.run("define formal verification")
    assert result.ok
    assert "definition" in result.answer.result


def test_logical_implication(expert: FormalVerificationExpert) -> None:
    result = expert.run("implication premise true conclusion false")
    assert result.ok
    assert result.answer.result["valid"] is False


def test_logical_equivalence(expert: FormalVerificationExpert) -> None:
    result = expert.run("equivalence left true right true")
    assert result.ok
    assert result.answer.result["equivalent"] is True


def test_invariant_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("invariant check init true preservation true")
    assert result.ok
    assert result.answer.result["holds"] is True


def test_induction_validity(expert: FormalVerificationExpert) -> None:
    result = expert.run("induction validity base true step false")
    assert result.ok
    assert result.answer.result["valid"] is False


def test_ltl_eventually_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("ltl eventually check trace 0 0 1 0")
    assert result.ok
    assert result.answer.result["satisfied"] is True


def test_state_space_bound(expert: FormalVerificationExpert) -> None:
    result = expert.run("state space bound states 10 reachable 7")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_k_induction_validity(expert: FormalVerificationExpert) -> None:
    result = expert.run("k induction validity base true step true strengthen true")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_ltl_globally_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("ltl globally check trace 1 1 1")
    assert result.ok
    assert result.answer.result["satisfied"] is True


def test_ltl_until_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("ltl until check left_trace 1 1 0 right_trace 0 1 0")
    assert result.ok
    assert result.answer.result["satisfied"] is True


def test_ctl_ex_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("ctl ex check successors 2")
    assert result.ok
    assert result.answer.result["satisfied"] is True


def test_ctl_ax_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("ctl ax check good_successors 3 total_successors 3")
    assert result.ok
    assert result.answer.result["satisfied"] is True


def test_proof_obligations_complete(expert: FormalVerificationExpert) -> None:
    result = expert.run("proof obligations obligations 4 discharged 4")
    assert result.ok
    assert result.answer.result["complete"] is True


def test_counterexample_within_bound(expert: FormalVerificationExpert) -> None:
    result = expert.run("counterexample bound length 4 bound 10")
    assert result.ok
    assert result.answer.result["within_bound"] is True


def test_bmc_bug_depth(expert: FormalVerificationExpert) -> None:
    result = expert.run("bmc bug depth bug_depth 5 bound 8")
    assert result.ok
    assert result.answer.result["found_within_bound"] is True


def test_ranking_function_decrease(expert: FormalVerificationExpert) -> None:
    result = expert.run("ranking function decrease current 9 next 7")
    assert result.ok
    assert result.answer.result["decreases"] is True


def test_deadlock_presence(expert: FormalVerificationExpert) -> None:
    result = expert.run("deadlock check min_outgoing 0")
    assert result.ok
    assert result.answer.result["has_deadlock"] is True


def test_transition_totality(expert: FormalVerificationExpert) -> None:
    result = expert.run("transition totality states 3 symbols 2 transitions 6")
    assert result.ok
    assert result.answer.result["total"] is True


def test_determinism_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("determinism check max_choices 1")
    assert result.ok
    assert result.answer.result["deterministic"] is True


def test_bisimulation_candidate(expert: FormalVerificationExpert) -> None:
    result = expert.run("bisimulation candidate symmetric true transfer true")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_assume_guarantee_rule(expert: FormalVerificationExpert) -> None:
    result = expert.run("assume guarantee check assumption true guarantee true")
    assert result.ok
    assert result.answer.result["rule_applies"] is True


def test_hoare_consequence_rule(expert: FormalVerificationExpert) -> None:
    result = expert.run("hoare consequence pre_implies true post_implied true")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_safety_violation_trace(expert: FormalVerificationExpert) -> None:
    result = expert.run("safety violation trace 0 0 1")
    assert result.ok
    assert result.answer.result["violated"] is True


def test_liveness_witness(expert: FormalVerificationExpert) -> None:
    result = expert.run("liveness witness recurrence_count 2")
    assert result.ok
    assert result.answer.result["witnessed"] is True


def test_fairness_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("fairness check enabled_count 4 scheduled_count 4")
    assert result.ok
    assert result.answer.result["fair"] is True


def test_simulation_relation_check(expert: FormalVerificationExpert) -> None:
    result = expert.run("simulation relation check init_related true step_related true")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_invalid_query(expert: FormalVerificationExpert) -> None:
    result = expert.run("nonsense phrase with no formal meaning")
    assert result.ok is False