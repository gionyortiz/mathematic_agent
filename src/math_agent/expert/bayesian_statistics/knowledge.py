"""Knowledge base for the Bayesian Statistics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "bayesian_statistics": (
        "Bayesian statistics uses probability distributions to represent uncertainty about parameters, "
        "then updates those distributions using observed data."
    ),
    "posterior_mean": (
        "The posterior mean is the expected value of a parameter under the posterior distribution."
    ),
    "posterior_variance": (
        "Posterior variance measures uncertainty remaining after updating with data."
    ),
    "credible_interval": (
        "A credible interval is a Bayesian interval containing a parameter with a specified posterior probability."
    ),
    "conjugate_prior": (
        "A conjugate prior produces a posterior in the same distribution family after observing data."
    ),
    "beta_binomial": (
        "The Beta-Binomial model uses a Beta prior for an unknown Bernoulli/binomial probability."
    ),
    "beta_posterior": (
        "For Beta(alpha,beta) prior with successes and failures, posterior is Beta(alpha+successes,beta+failures)."
    ),
    "beta_predictive": (
        "The posterior predictive probability of the next Bernoulli success is posterior_alpha/(posterior_alpha+posterior_beta)."
    ),
    "beta_map": (
        "The interior MAP of Beta(alpha,beta) is (alpha-1)/(alpha+beta-2), valid when alpha,beta > 1."
    ),
    "normal_normal_model": (
        "In a Normal-Normal conjugate model, prior precision and data precision combine to form posterior precision."
    ),
    "gamma_poisson_model": (
        "The Gamma-Poisson model uses a Gamma prior for a Poisson rate. Posterior alpha adds counts and beta adds exposure."
    ),
    "posterior_predictive": (
        "Posterior predictive distributions forecast future data by integrating over posterior parameter uncertainty."
    ),
    "bayesian_ab_testing": (
        "Bayesian A/B testing compares posterior distributions, often estimating P(B>A)."
    ),
    "bayes_factor": (
        "A Bayes factor updates odds by comparing the marginal likelihood of evidence under competing hypotheses."
    ),
    "posterior_odds": (
        "Posterior odds equal prior odds multiplied by the Bayes factor."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["bayesian_statistics", "credible_interval", "conjugate_prior"],
    "beta_binomial_posterior": ["beta_binomial", "beta_posterior", "posterior_mean"],
    "beta_mean": ["posterior_mean", "beta_binomial"],
    "beta_variance": ["posterior_variance", "beta_binomial"],
    "beta_map": ["beta_map", "beta_posterior"],
    "beta_posterior_predictive": ["beta_predictive", "posterior_predictive"],
    "normal_normal_posterior": ["normal_normal_model", "posterior_mean", "posterior_variance"],
    "normal_credible_interval": ["credible_interval", "normal_normal_model"],
    "gamma_poisson_posterior": ["gamma_poisson_model", "posterior_mean"],
    "poisson_predictive_mean": ["posterior_predictive", "gamma_poisson_model"],
    "beta_ab_test_mc": ["bayesian_ab_testing", "beta_binomial"],
    "posterior_odds": ["posterior_odds", "bayes_factor"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "bayesian_statistics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
