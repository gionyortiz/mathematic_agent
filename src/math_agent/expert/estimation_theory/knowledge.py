"""Knowledge base for the Estimation Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "estimation_theory": (
        "Estimation theory studies how unknown parameters are estimated from data and how estimator quality "
        "is measured through bias, variance, MSE, information, and uncertainty bounds."
    ),
    "estimator": "An estimator is a rule or statistic used to infer an unknown parameter from observed data.",
    "bias": "Bias is E[theta_hat] - theta. An unbiased estimator has zero bias.",
    "variance": "Estimator variance measures how much an estimator fluctuates across repeated samples.",
    "mean_squared_error": "Mean squared error decomposes as MSE = variance + bias squared.",
    "standard_error": (
        "A standard error is the standard deviation of an estimator, often sigma/sqrt(n) for a sample mean."
    ),
    "confidence_interval": (
        "A confidence interval estimates a plausible range for a parameter using estimate +/- critical value "
        "times standard error."
    ),
    "maximum_likelihood_estimation": (
        "Maximum likelihood estimation chooses parameter values that maximize the probability of the observed data."
    ),
    "method_of_moments": "Method of moments estimates parameters by matching theoretical moments to sample moments.",
    "fisher_information": "Fisher information measures how much information observations carry about an unknown parameter.",
    "cramer_rao_lower_bound": (
        "The Cramer-Rao lower bound gives a lower bound on variance for unbiased estimators under regularity conditions."
    ),
    "bayesian_estimation": (
        "Bayesian estimation combines prior distributions with data likelihood to form posterior distributions."
    ),
    "beta_bernoulli_model": (
        "The Beta-Bernoulli model is conjugate: Beta(alpha,beta) prior plus Bernoulli data gives "
        "Beta(alpha+s,beta+f)."
    ),
    "weighted_estimator": (
        "A weighted estimator combines observations using assigned weights, often as sum(w_i x_i)/sum(w_i)."
    ),
    "kalman_filter": (
        "A Kalman filter recursively estimates state using prediction and measurement update steps."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["estimation_theory", "estimator", "mean_squared_error"],
    "bias": ["bias", "estimator"],
    "estimator_variance_from_estimates": ["variance"],
    "mean_squared_error_from_bias_variance": ["mean_squared_error", "bias", "variance"],
    "sample_mean": ["estimator"],
    "sample_variance_unbiased": ["variance"],
    "standard_error": ["standard_error"],
    "confidence_interval": ["confidence_interval", "standard_error"],
    "gaussian_mle_mean": ["maximum_likelihood_estimation"],
    "gaussian_mle_variance": ["maximum_likelihood_estimation"],
    "bernoulli_mle": ["maximum_likelihood_estimation"],
    "poisson_mle": ["maximum_likelihood_estimation"],
    "method_of_moments_mean": ["method_of_moments"],
    "fisher_information_normal_mean": ["fisher_information"],
    "crlb_normal_mean": ["cramer_rao_lower_bound", "fisher_information"],
    "fisher_information_bernoulli": ["fisher_information"],
    "crlb_bernoulli": ["cramer_rao_lower_bound"],
    "beta_bernoulli_posterior": ["beta_bernoulli_model", "bayesian_estimation"],
    "beta_bernoulli_posterior_mean": ["beta_bernoulli_model", "bayesian_estimation"],
    "beta_bernoulli_map": ["beta_bernoulli_model", "bayesian_estimation"],
    "weighted_mean": ["weighted_estimator"],
    "kalman_scalar_predict": ["kalman_filter"],
    "kalman_scalar_update": ["kalman_filter"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "estimation_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]