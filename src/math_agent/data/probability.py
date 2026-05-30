"""Probability: distributions, Bayes' theorem, expectation."""

from __future__ import annotations

from typing import Sequence

from scipy import stats


class Probability:
    """Common probability computations."""

    def binomial_pmf(self, k: int, n: int, p: float) -> float:
        return float(stats.binom.pmf(k, n, p))

    def poisson_pmf(self, k: int, lam: float) -> float:
        return float(stats.poisson.pmf(k, lam))

    def normal_pdf(self, x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
        return float(stats.norm.pdf(x, mu, sigma))

    def normal_cdf(self, x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
        return float(stats.norm.cdf(x, mu, sigma))

    def bayes(self, prior: float, likelihood: float, evidence: float) -> float:
        """Posterior = (likelihood * prior) / evidence."""
        if evidence == 0:
            raise ValueError("Evidence probability cannot be zero.")
        return (likelihood * prior) / evidence

    def expectation(self, values: Sequence[float], probabilities: Sequence[float]) -> float:
        if abs(sum(probabilities) - 1.0) > 1e-6:
            raise ValueError("Probabilities must sum to 1.")
        return sum(v * p for v, p in zip(values, probabilities))

    def variance(self, values: Sequence[float], probabilities: Sequence[float]) -> float:
        mean = self.expectation(values, probabilities)
        return sum(p * (v - mean) ** 2 for v, p in zip(values, probabilities))
