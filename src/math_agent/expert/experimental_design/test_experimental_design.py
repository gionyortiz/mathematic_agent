"""Tests for ExperimentalDesignExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ExperimentalDesignExpert


@pytest.fixture()
def expert() -> ExperimentalDesignExpert:
    return ExperimentalDesignExpert()


def test_define_experimental_design(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("define experimental design")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_randomization(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("define randomization")
    assert result.ok
    assert "definition" in result.answer.result


def test_balanced_allocation(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("balanced allocation total 100 groups 4")
    assert result.ok
    assert result.answer.result["allocation"] == [25, 25, 25, 25]


def test_random_assignment(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("random assignment units 10 treatments 2 seed 42")
    assert result.ok
    assert len(result.answer.result["assignments"]) == 10
    assert result.answer.result["counts"] == {"treatment_1": 5, "treatment_2": 5}


def test_treatment_effect(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("treatment effect mean_treatment 12 mean_control 10")
    assert result.ok
    assert result.answer.result["effect"] == 2


def test_relative_lift(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("relative lift treatment 110 control 100")
    assert result.ok
    assert result.answer.result["lift"] == 0.1
    assert result.answer.result["percent_lift"] == 10


def test_mean_difference_vectors(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("mean difference treatment 12 14 16 control 10 12 14")
    assert result.ok
    assert result.answer.result["effect"] == 2


def test_pooled_variance(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("pooled variance group1 12 14 16 group2 10 12 14")
    assert result.ok
    assert math.isclose(result.answer.result["pooled_variance"], 4)


def test_standard_error_difference(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("standard error difference sd1 2 n1 50 sd2 3 n2 60")
    assert result.ok
    expected = math.sqrt(4 / 50 + 9 / 60)
    assert math.isclose(result.answer.result["se"], expected)


def test_t_statistic(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("t statistic estimate 2 se 0.5")
    assert result.ok
    assert result.answer.result["t"] == 4


def test_confidence_interval(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("confidence interval estimate 2 se 0.5 critical 1.96")
    assert result.ok
    assert math.isclose(result.answer.result["lower"], 1.02)
    assert math.isclose(result.answer.result["upper"], 2.98)


def test_sample_size_two_means(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("sample size two means effect 5 sigma 10 z_alpha 1.96 z_beta 0.84")
    assert result.ok
    assert result.answer.result["n_per_group"] == math.ceil(2 * 100 * (2.8**2) / 25)


def test_minimum_detectable_effect(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("minimum detectable effect z_alpha 1.96 z_beta 0.84 sigma 10 n_per_group 100")
    assert result.ok
    expected = 2.8 * math.sqrt(2 * 100 / 100)
    assert math.isclose(result.answer.result["mde"], expected)


def test_power_two_means(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("power two means effect 5 sigma 10 n_per_group 100 z_alpha 1.96")
    assert result.ok
    assert 0 < result.answer.result["power"] < 1


def test_margin_error_proportion(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("margin error proportion p 0.5 n 1000 critical 1.96")
    assert result.ok
    expected = 1.96 * math.sqrt(0.5 * 0.5 / 1000)
    assert math.isclose(result.answer.result["margin"], expected)


def test_factorial_cells(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("factorial cells levels 2 3 4")
    assert result.ok
    assert result.answer.result["cells"] == 24


def test_full_factorial_runs(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("full factorial runs levels 2 3 replicates 2")
    assert result.ok
    assert result.answer.result["runs"] == 12


def test_fractional_factorial_runs(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("fractional factorial runs factors 5 fraction_power 1 replicates 1")
    assert result.ok
    assert result.answer.result["runs"] == 16


def test_randomized_complete_block_runs(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("randomized complete block runs treatments 3 blocks 4 replicates 1")
    assert result.ok
    assert result.answer.result["runs"] == 12


def test_latin_square_size(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("latin square size 4")
    assert result.ok
    assert result.answer.result["runs"] == 16


def test_blocking_efficiency(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("blocking efficiency variance_unblocked 10 variance_blocked 6")
    assert result.ok
    assert math.isclose(result.answer.result["efficiency"], 10 / 6)


def test_one_way_anova(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("anova one way groups 1 2 3;2 3 4;5 6 7")
    assert result.ok
    assert result.answer.result["df_between"] == 2
    assert result.answer.result["df_within"] == 6
    assert result.answer.result["f"] > 0


def test_design_effect(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("design effect cluster_size 20 icc 0.05")
    assert result.ok
    assert math.isclose(result.answer.result["design_effect"], 1.95)


def test_effective_sample_size(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("effective sample size n 1000 design_effect 1.95")
    assert result.ok
    assert math.isclose(result.answer.result["effective_n"], 1000 / 1.95)


def test_ab_conversion_rate(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("ab conversion rate conversions 50 visitors 1000")
    assert result.ok
    assert result.answer.result["rate"] == 0.05


def test_ab_two_proportion_z(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("ab test z c_t 60 n_t 1000 c_c 50 n_c 1000")
    assert result.ok
    assert math.isclose(result.answer.result["rate_treatment"], 0.06)
    assert math.isclose(result.answer.result["rate_control"], 0.05)
    assert "z" in result.answer.result


def test_standardized_mean_difference(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("standardized mean difference mean1 10 mean2 8 sd_pooled 4")
    assert result.ok
    assert result.answer.result["smd"] == 0.5


def test_replication_count(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("replication count total_runs 24 unique_conditions 8")
    assert result.ok
    assert result.answer.result["replications"] == 3
    assert result.answer.result["balanced"] is True


def test_orthogonality_check(expert: ExperimentalDesignExpert) -> None:
    result = expert.run("orthogonality check columns 1 -1 1 -1;1 1 -1 -1")
    assert result.ok
    assert result.answer.result["orthogonal"] is True
    assert result.answer.result["dot_products"][0]["dot"] == 0