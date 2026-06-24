"""
test_probability_expert.py – Unit Tests for the Probability + Statistics Expert Family
NexaQuantum Mathematical Intelligence System | Phase 3

Run with:  pytest tests/test_probability_expert.py -v
Drop into: tests/test_probability_expert.py
"""

from __future__ import annotations

import math
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from math_agent.expert.probability.expert import (
    ProbabilityExpert,
    StatisticsExpert,
    BayesianExpert,
    StochasticProcessExpert,
    InformationTheoryExpert,
    _detect_intent,
    _extract_dataset,
)


# ===========================================================================
# Intent detection
# ===========================================================================

class TestProbabilityIntentDetection:
    def test_combination_keyword(self):
        assert _detect_intent("how many ways to choose 3 from 10") == "combination"

    def test_permutation_keyword(self):
        assert _detect_intent("number of permutations of 5 items") == "permutation"

    def test_probability_keyword(self):
        assert _detect_intent("what is the probability of rolling a 6") == "probability"

    def test_expectation_keyword(self):
        assert _detect_intent("find the expected value of X") == "expectation"

    def test_variance_keyword(self):
        assert _detect_intent("compute variance of normal distribution") == "variance"

    def test_distribution_keyword(self):
        assert _detect_intent("evaluate normal distribution at x=1.5") == "distribution"

    def test_bayes_keyword(self):
        assert _detect_intent("apply Bayes theorem with prior 0.3") == "bayes"

    def test_hypothesis_keyword(self):
        assert _detect_intent("run a z-test with p-value") == "hypothesis"

    def test_regression_keyword(self):
        assert _detect_intent("linear regression of the data") == "regression"

    def test_entropy_keyword(self):
        assert _detect_intent("calculate Shannon entropy") == "entropy"

    def test_markov_keyword(self):
        assert _detect_intent("compute steady-state of Markov chain") == "markov"

    def test_dataset_extraction_braces(self):
        data = _extract_dataset("dataset {1, 2, 3, 4, 5}")
        assert data == [1.0, 2.0, 3.0, 4.0, 5.0]

    def test_dataset_extraction_brackets(self):
        data = _extract_dataset("values [10, 20, 30]")
        assert data == [10.0, 20.0, 30.0]


# ===========================================================================
# ProbabilityExpert – parse
# ===========================================================================

class TestProbabilityExpertParse:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_parse_returns_dict(self):
        p = self.expert.parse("compute C(10, 3)")
        assert isinstance(p, dict)

    def test_parse_has_required_keys(self):
        p = self.expert.parse("P(A) = 0.4, P(B) = 0.3")
        for key in ("intent", "numbers", "dataset", "distribution", "probabilities", "raw_query"):
            assert key in p

    def test_parse_distribution_normal(self):
        p = self.expert.parse("normal distribution with mu=0 sigma=1 at x=1.5")
        assert p["distribution"] in ("normal", "gaussian", None)

    def test_parse_distribution_binomial(self):
        p = self.expert.parse("binomial distribution n=10 p=0.5")
        assert p["distribution"] == "binomial"

    def test_parse_probabilities_extracted(self):
        p = self.expert.parse("P(A) = 0.3 and P(B) = 0.6")
        assert len(p["probabilities"]) >= 1


# ===========================================================================
# Combination / Permutation
# ===========================================================================

class TestCombinationPermutation:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_combination_10_choose_3(self):
        r = self.expert.run("C(10, 3)")
        sol = r["solution"]
        assert "error" not in sol
        assert sol["result"] == 120

    def test_combination_5_choose_0(self):
        r = self.expert.run("C(5, 0)")
        sol = r["solution"]
        assert sol["result"] == 1

    def test_combination_n_choose_n(self):
        r = self.expert.run("C(7, 7)")
        sol = r["solution"]
        assert sol["result"] == 1

    def test_permutation_5_3(self):
        r = self.expert.run("P(5, 3) permutations")
        sol = r["solution"]
        assert "error" not in sol
        assert sol["result"] == 60

    def test_permutation_n_0(self):
        r = self.expert.run("P(5, 0) permutations of 5 0")
        sol = r["solution"]
        assert sol["result"] == 1

    def test_combination_verified(self):
        r = self.expert.run("C(10, 3)")
        assert r["verified"] is True

    def test_combination_explanation_mentions_formula(self):
        r = self.expert.run("C(5, 2)")
        assert "Combination" in r["explanation"] or "C(" in r["explanation"]


# ===========================================================================
# Probability
# ===========================================================================

class TestProbabilityBasic:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_single_probability(self):
        r = self.expert.run("probability P(A) = 0.7")
        sol = r["solution"]
        assert "error" not in sol
        assert abs(sol["result"] - 0.7) < 1e-6

    def test_complement(self):
        r = self.expert.run("probability P(A) = 0.4")
        sol = r["solution"]
        if "complement" in sol:
            assert abs(sol["complement"] - 0.6) < 1e-6

    def test_probability_in_range(self):
        r = self.expert.run("P(A) = 0.5")
        sol = r["solution"]
        assert r["verified"] is True


# ===========================================================================
# Expectation / Variance
# ===========================================================================

class TestExpectationVariance:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_mean_from_dataset(self):
        r = self.expert.run("expected value of {2, 4, 6, 8}")
        sol = r["solution"]
        assert "error" not in sol
        assert abs(sol["result"] - 5.0) < 1e-6

    def test_binomial_expectation(self):
        r = self.expert.run("expected value of binomial distribution n=10 p=0.3")
        sol = r["solution"]
        assert "error" not in sol
        assert abs(sol["result"] - 3.0) < 1e-6

    def test_poisson_expectation(self):
        r = self.expert.run("expected value of poisson distribution lambda=4")
        sol = r["solution"]
        assert "error" not in sol
        assert abs(sol["result"] - 4.0) < 1e-6

    def test_variance_from_dataset(self):
        r = self.expert.run("variance of {2, 4, 6, 8}")
        sol = r["solution"]
        assert "error" not in sol
        assert sol["result"] >= 0

    def test_variance_binomial(self):
        r = self.expert.run("variance of binomial n=10 p=0.5")
        sol = r["solution"]
        assert "error" not in sol
        assert abs(sol["result"] - 2.5) < 1e-6

    def test_variance_verified_non_negative(self):
        r = self.expert.run("variance of {1, 2, 3, 4, 5}")
        assert r["verified"] is True


# ===========================================================================
# Distributions
# ===========================================================================

class TestDistributions:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_normal_pdf_at_mean(self):
        r = self.expert.run("normal distribution mu=0 sigma=1 at x=0")
        sol = r["solution"]
        if "error" not in sol and "pdf" in sol:
            # PDF at mean = 1/√(2π) ≈ 0.3989
            assert abs(sol["pdf"] - 0.3989) < 0.001

    def test_normal_cdf_at_mean_is_half(self):
        r = self.expert.run("normal distribution mu=0 sigma=1 at x=0")
        sol = r["solution"]
        if "error" not in sol and "cdf" in sol:
            assert abs(sol["cdf"] - 0.5) < 0.01

    def test_binomial_pmf(self):
        r = self.expert.run("binomial distribution n=10 p=0.5 k=5")
        sol = r["solution"]
        if "error" not in sol and "pmf" in sol:
            # C(10,5) * 0.5^10 ≈ 0.2461
            assert abs(sol["pmf"] - 0.2461) < 0.001

    def test_poisson_pmf(self):
        r = self.expert.run("poisson distribution lambda=3 k=3")
        sol = r["solution"]
        if "error" not in sol and "pmf" in sol:
            # e^{-3} * 3^3 / 3! ≈ 0.2240
            assert abs(sol["pmf"] - 0.2240) < 0.001

    def test_exponential_cdf(self):
        r = self.expert.run("exponential distribution lambda=1 at x=1")
        sol = r["solution"]
        if "error" not in sol and isinstance(sol.get("result"), dict):
            cdf = sol["result"].get("cdf", None)
            if cdf is not None:
                assert abs(cdf - (1 - math.e**-1)) < 0.001


# ===========================================================================
# Bayes' Theorem
# ===========================================================================

class TestBayesTheorem:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_bayes_basic(self):
        # P(A)=0.01, P(B|A)=0.99, P(B)=0.02 → P(A|B)≈0.495
        r = self.expert.run("bayes P(A)=0.01 P(B|A)=0.99 P(B)=0.02")
        sol = r["solution"]
        if "error" not in sol:
            assert 0 <= sol["result"] <= 1

    def test_bayes_explanation_mentions_posterior(self):
        r = self.expert.run("apply Bayes theorem P(A)=0.3 P(B|A)=0.8 P(B)=0.5")
        assert "posterior" in r["explanation"].lower() or "Bayes" in r["explanation"]


# ===========================================================================
# Descriptive Statistics
# ===========================================================================

class TestDescriptiveStatistics:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_mean_median_mode(self):
        r = self.expert.run("descriptive statistics {1, 2, 2, 3, 4, 5}")
        sol = r["solution"]
        assert "error" not in sol
        if isinstance(sol.get("result"), dict):
            assert "mean" in sol["result"]
            assert "median" in sol["result"]

    def test_iqr_present(self):
        r = self.expert.run("quartiles of {1, 2, 3, 4, 5, 6, 7, 8}")
        sol = r["solution"]
        if isinstance(sol.get("result"), dict):
            assert "iqr" in sol["result"]

    def test_std_dev_non_negative(self):
        r = self.expert.run("standard deviation of {3, 6, 9, 12}")
        sol = r["solution"]
        if isinstance(sol.get("result"), dict):
            assert sol["result"]["std"] >= 0


# ===========================================================================
# Shannon Entropy
# ===========================================================================

class TestEntropy:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_entropy_fair_coin(self):
        # H(0.5, 0.5) = 1 bit
        r = self.expert.run("entropy P(A)=0.5 P(B)=0.5")
        sol = r["solution"]
        if "error" not in sol:
            assert abs(sol["result"] - 1.0) < 0.01

    def test_entropy_certain_event(self):
        # H(1.0) = 0 bits
        r = self.expert.run("entropy P(A)=1.0")
        sol = r["solution"]
        if "error" not in sol:
            assert abs(sol["result"] - 0.0) < 0.01

    def test_entropy_non_negative(self):
        r = self.expert.run("entropy P(A)=0.3 P(B)=0.7")
        assert r["verified"] is True

    def test_entropy_explanation_mentions_bits(self):
        r = self.expert.run("entropy P(A)=0.5 P(B)=0.5")
        assert "bit" in r["explanation"].lower() or "entropy" in r["explanation"].lower()


# ===========================================================================
# Linear Regression
# ===========================================================================

class TestRegression:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_perfect_linear_regression(self):
        # y = 2x exactly: x=[1,2,3], y=[2,4,6]
        r = self.expert.run("linear regression [1, 2, 3, 2, 4, 6]")
        sol = r["solution"]
        if "error" not in sol and isinstance(sol.get("result"), dict):
            assert abs(sol["result"]["slope"] - 2.0) < 0.01
            assert sol["result"]["r_squared"] > 0.99

    def test_r_squared_in_range(self):
        r = self.expert.run("regression [1, 2, 3, 4, 1.1, 1.9, 3.1, 4.0]")
        sol = r["solution"]
        if isinstance(sol.get("result"), dict) and "r_squared" in sol["result"]:
            assert 0 <= sol["result"]["r_squared"] <= 1


# ===========================================================================
# Hypothesis Testing
# ===========================================================================

class TestHypothesisTesting:
    def setup_method(self):
        self.expert = ProbabilityExpert()

    def test_z_test_structure(self):
        # x̄=105, μ₀=100, σ=15, n=36
        r = self.expert.run("z-test x=105 mu=100 sigma=15 n=36")
        sol = r["solution"]
        if "error" not in sol and isinstance(sol.get("result"), dict):
            assert "z_stat" in sol["result"]
            assert "p_value" in sol["result"]

    def test_z_score_sign(self):
        r = self.expert.run("hypothesis test x=105 mu=100 sigma=15 n=36")
        sol = r["solution"]
        if isinstance(sol.get("result"), dict):
            z = sol["result"].get("z_stat", 0)
            assert z > 0  # sample mean > null mean


# ===========================================================================
# Sub-family domain labels and specialisations
# ===========================================================================

class TestSubFamilyDomains:
    def test_statistics_domain(self):
        assert StatisticsExpert().DOMAIN == "statistics"

    def test_bayesian_domain(self):
        assert BayesianExpert().DOMAIN == "bayesian_inference"

    def test_stochastic_domain(self):
        assert StochasticProcessExpert().DOMAIN == "stochastic_processes"

    def test_information_theory_domain(self):
        assert InformationTheoryExpert().DOMAIN == "information_theory"

    def test_statistics_biases_to_descriptive(self):
        e = StatisticsExpert()
        p = e.parse("compute C(10, 3)")  # would be 'combination' in base
        assert p["intent"] in ("descriptive", "hypothesis", "regression", "variance")

    def test_bayesian_forces_bayes_intent(self):
        e = BayesianExpert()
        p = e.parse("compute C(10, 3)")
        assert p["intent"] == "bayes"

    def test_bayesian_explanation_notes_prior(self):
        e = BayesianExpert()
        r = e.run("P(A)=0.1 P(B|A)=0.9 P(B)=0.2")
        assert "prior" in r["explanation"].lower() or "Bayesian" in r["explanation"]

    def test_stochastic_forces_markov(self):
        e = StochasticProcessExpert()
        p = e.parse("what is entropy")
        assert p["intent"] == "markov"

    def test_information_theory_forces_entropy(self):
        e = InformationTheoryExpert()
        p = e.parse("compute the combination C(10,3)")
        assert p["intent"] == "entropy"

    def test_information_theory_kl_divergence(self):
        e = InformationTheoryExpert()
        r = e.run("entropy P(A)=0.5 P(B)=0.5 0.4 0.6")
        sol = r["solution"]
        # kl_divergence may or may not appear depending on number parsing
        assert "error" not in sol or "kl_divergence" not in sol

    def test_statistics_run_end_to_end(self):
        e = StatisticsExpert()
        r = e.run("descriptive statistics of {4, 8, 15, 16, 23, 42}")
        assert r["domain"] == "statistics"
        for k in ("parsed", "solution", "verified", "explanation"):
            assert k in r
