"""Tests for measure theory expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.measure_theory.expert import MeasureTheoryExpert


@pytest.fixture
def expert() -> MeasureTheoryExpert:
    return MeasureTheoryExpert()


def test_definition(expert: MeasureTheoryExpert) -> None:
    result = expert.run("definition measure theory")
    assert result.ok
    assert result.verified
    assert result.answer.result["topic"] == "measure_theory"


def test_measure_space(expert: MeasureTheoryExpert) -> None:
    result = expert.run("measure space")
    assert result.ok
    assert result.verified
    assert result.answer.result["valid"] is True


def test_outer_measure_subadditivity(expert: MeasureTheoryExpert) -> None:
    result = expert.run("outer measure subadditivity lhs 2 rhs 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["subadditivity_holds"] is True


def test_measure_monotonicity(expert: MeasureTheoryExpert) -> None:
    result = expert.run("measure monotonicity mu_a 2 mu_b 5")
    assert result.ok
    assert result.verified
    assert result.answer.result["monotonicity_holds"] is True


def test_countable_additivity(expert: MeasureTheoryExpert) -> None:
    result = expert.run("countable additivity probs 0.1 0.2 0.3 total 0.6")
    assert result.ok
    assert result.verified
    assert result.answer.result["additivity_holds"] is True


def test_continuity_below(expert: MeasureTheoryExpert) -> None:
    result = expert.run("continuity from below seq_last 1.0 union 1.0")
    assert result.ok
    assert result.verified
    assert result.answer.result["continuity_below_holds"] is True


def test_continuity_above(expert: MeasureTheoryExpert) -> None:
    result = expert.run("continuity from above seq_last 0.2 inter 0.2 finite_first true")
    assert result.ok
    assert result.verified
    assert result.answer.result["continuity_above_holds"] is True


def test_caratheodory_criterion(expert: MeasureTheoryExpert) -> None:
    result = expert.run("caratheodory criterion mu_e 5 mu_e_int 2 mu_e_diff 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["caratheodory_holds"] is True


def test_null_set_subset(expert: MeasureTheoryExpert) -> None:
    result = expert.run("null set subset subset_measure 0")
    assert result.ok
    assert result.verified
    assert result.answer.result["subset_null"] is True


def test_completion_measure_space(expert: MeasureTheoryExpert) -> None:
    result = expert.run("completion measure space has_subsets true")
    assert result.ok
    assert result.verified
    assert result.answer.result["completion_valid"] is True


def test_borel_sigma_algebra(expert: MeasureTheoryExpert) -> None:
    result = expert.run("borel sigma algebra generated_by_open_sets true")
    assert result.ok
    assert result.verified
    assert result.answer.result["borel_valid"] is True


def test_lebesgue_measure_interval(expert: MeasureTheoryExpert) -> None:
    result = expert.run("lebesgue measure interval a 2 b 7")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["interval_measure"], 5.0)


def test_product_measure_rectangle(expert: MeasureTheoryExpert) -> None:
    result = expert.run("product measure rectangle mu_a 3 mu_b 4")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["product_measure"], 12.0)


def test_fatou_lemma(expert: MeasureTheoryExpert) -> None:
    result = expert.run("fatou lemma int_liminf 2 liminf_int 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["fatou_holds"] is True


def test_tonelli_fubini(expert: MeasureTheoryExpert) -> None:
    result = expert.run("tonelli fubini integral_xy 4 integral_yx 4 nonnegative_or_integrable true")
    assert result.ok
    assert result.verified
    assert result.answer.result["tonelli_fubini_holds"] is True


def test_radon_nikodym(expert: MeasureTheoryExpert) -> None:
    result = expert.run("radon nikodym f_values 1 2 3 probs 0.2 0.3 0.5")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["rn_integral"], 2.3)


def test_invalid_query(expert: MeasureTheoryExpert) -> None:
    result = expert.run("unknown measure theory concept")
    assert result.ok
    assert not result.verified
