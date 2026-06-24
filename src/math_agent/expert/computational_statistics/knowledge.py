"""Knowledge base for the Computational Statistics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "computational_statistics": (
        "Computational statistics uses algorithms and computation to estimate, simulate, "
        "fit, resample, and evaluate statistical models and data summaries."
    ),
    "descriptive_statistics": (
        "Descriptive statistics summarize data using quantities such as mean, variance, standard deviation, and quantiles."
    ),
    "mean": (
        "The arithmetic mean is the sum of values divided by the number of values."
    ),
    "variance": (
        "Variance measures average squared deviation from the mean. Sample variance usually divides by n-1."
    ),
    "standard_deviation": (
        "Standard deviation is the square root of variance."
    ),
    "z_score": (
        "A z-score standardizes a value by subtracting the mean and dividing by standard deviation."
    ),
    "covariance": (
        "Covariance measures joint variation between two variables."
    ),
    "correlation": (
        "Correlation normalizes covariance by the product of standard deviations."
    ),
    "regression": (
        "Regression fits a model to describe or predict a response from inputs."
    ),
    "mean_squared_error": (
        "Mean squared error averages squared differences between predictions and observed values."
    ),
    "likelihood": (
        "A likelihood evaluates how plausible parameter values are given observed data under a model."
    ),
    "log_likelihood": (
        "Log-likelihood is the logarithm of likelihood and is usually easier to compute and optimize."
    ),
    "maximum_likelihood_estimation": (
        "Maximum likelihood estimation chooses parameters that maximize the likelihood of observed data."
    ),
    "histogram": (
        "A histogram counts how many data points fall into intervals called bins."
    ),
    "empirical_distribution": (
        "The empirical distribution is the distribution placing equal mass on observed data points."
    ),
    "bootstrap": (
        "Bootstrap resampling estimates uncertainty by repeatedly sampling with replacement from observed data."
    ),
    "monte_carlo": (
        "Monte Carlo methods use random simulation to approximate mathematical or statistical quantities."
    ),
    "permutation_test": (
        "A permutation test estimates significance by comparing observed statistics to statistics after label shuffling."
    ),
    "train_test_split": (
        "A train/test split separates data into training and evaluation subsets."
    ),
    "resampling": (
        "Resampling methods repeatedly draw from observed or simulated data to estimate variability or significance."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["computational_statistics", "bootstrap", "monte_carlo"],
    "mean": ["mean", "descriptive_statistics"],
    "variance": ["variance", "descriptive_statistics"],
    "standard_deviation": ["standard_deviation", "variance"],
    "z_scores": ["z_score", "standard_deviation"],
    "covariance": ["covariance"],
    "correlation": ["correlation", "covariance"],
    "linear_regression": ["regression", "mean_squared_error"],
    "mean_squared_error": ["mean_squared_error"],
    "binomial_likelihood": ["likelihood"],
    "normal_log_likelihood": ["log_likelihood", "likelihood"],
    "mle_bernoulli": ["maximum_likelihood_estimation", "likelihood"],
    "mle_normal": ["maximum_likelihood_estimation", "likelihood"],
    "histogram": ["histogram"],
    "empirical_cdf": ["empirical_distribution"],
    "bootstrap_mean_ci": ["bootstrap", "resampling"],
    "monte_carlo_pi": ["monte_carlo"],
    "permutation_test_mean_difference": ["permutation_test", "resampling"],
    "train_test_split": ["train_test_split"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "computational_statistics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
