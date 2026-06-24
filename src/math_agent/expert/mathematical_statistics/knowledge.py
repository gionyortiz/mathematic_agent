"""Knowledge base for mathematical statistics expert module."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "mathematical_statistics": "Mathematical statistics focuses on estimation, inference, probability models, and data-driven reasoning.",
    "mean": "Arithmetic mean: x_bar = (sum x_i) / n.",
    "median": "Median is the middle value of sorted data (or average of two middle values for even n).",
    "mode": "Mode is the most frequently occurring value(s).",
    "variance_population": "Population variance: sigma^2 = (1/N) * sum((x_i - mu)^2).",
    "variance_sample": "Sample variance: s^2 = (1/(n-1)) * sum((x_i - x_bar)^2).",
    "stddev_population": "Population standard deviation: sigma = sqrt(sigma^2).",
    "stddev_sample": "Sample standard deviation: s = sqrt(s^2).",
    "z_score": "Z-score: z = (x - mu) / sigma.",
    "binomial_probability": "Binomial pmf: P(X=k) = C(n,k) p^k (1-p)^(n-k).",
    "poisson_probability": "Poisson pmf: P(X=k) = e^(-lambda) lambda^k / k!.",
    "confidence_interval_mean_known_sigma": "Confidence interval (known sigma): x_bar +/- z * sigma / sqrt(n).",
    "covariance": "Sample covariance: cov(X,Y) = sum((x_i-x_bar)(y_i-y_bar)) / (n-1).",
    "correlation": "Pearson correlation: r = cov(X,Y) / (s_x s_y).",
    "t_score": "t-score: t = (x_bar - mu) / (s / sqrt(n)).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["mathematical_statistics"],
    "mean": ["mean"],
    "median": ["median"],
    "mode": ["mode"],
    "variance_population": ["variance_population"],
    "variance_sample": ["variance_sample"],
    "stddev_population": ["stddev_population", "variance_population"],
    "stddev_sample": ["stddev_sample", "variance_sample"],
    "z_score": ["z_score"],
    "binomial_probability": ["binomial_probability"],
    "poisson_probability": ["poisson_probability"],
    "confidence_interval_mean_known_sigma": ["confidence_interval_mean_known_sigma"],
    "covariance": ["covariance"],
    "correlation": ["correlation", "covariance"],
    "t_score": ["t_score"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "mathematical_statistics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
