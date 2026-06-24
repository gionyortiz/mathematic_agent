"""Knowledge base for the Inferential Statistics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "inferential_statistics": (
        "Inferential statistics uses sample data to estimate population quantities, quantify uncertainty, "
        "test hypotheses, and make probabilistic conclusions about broader populations."
    ),
    "population": "A population is the full group or process about which inference is made.",
    "sample": "A sample is the observed subset of data used to infer properties of a population.",
    "estimator": "An estimator is a statistic used to estimate an unknown population parameter.",
    "sampling_distribution": "A sampling distribution is the distribution of a statistic over repeated samples.",
    "central_limit_theorem": (
        "The central limit theorem says sample means are approximately normal under broad conditions, "
        "with standard error sigma/sqrt(n)."
    ),
    "standard_error": "A standard error is the standard deviation of a statistic's sampling distribution.",
    "confidence_interval": (
        "A confidence interval estimates a plausible range for a population parameter using "
        "estimate +/- critical value times standard error."
    ),
    "margin_of_error": "Margin of error is the critical value times standard error.",
    "hypothesis_testing": (
        "Hypothesis testing compares observed evidence against a null hypothesis using a test statistic "
        "and p-value or rejection rule."
    ),
    "p_value": (
        "A p-value is the probability, under the null hypothesis, of obtaining evidence at least as extreme "
        "as observed."
    ),
    "proportion_inference": (
        "Proportion inference estimates or tests population proportions using sample proportions and "
        "binomial approximations."
    ),
    "difference_in_means": (
        "Inference for a difference in means uses the estimated difference and its standard error."
    ),
    "correlation_inference": (
        "Correlation inference studies the strength and uncertainty of linear association between paired variables."
    ),
    "regression_inference": (
        "Regression inference estimates relationships between predictors and outcomes, often using least squares."
    ),
    "chi_square_inference": "Chi-square inference compares observed count data with expected counts.",
    "anova": (
        "ANOVA compares group means by decomposing total variation into between-group and within-group parts."
    ),
    "bootstrap_inference": (
        "Bootstrap inference uses resampling or bootstrap replicate statistics to estimate uncertainty."
    ),
    "finite_population_correction": (
        "Finite population correction adjusts standard errors when sampling without replacement from a "
        "finite population."
    ),
    "sample_size": (
        "Sample size planning chooses n to achieve a desired margin of error or statistical power."
    ),
    "effect_size": "Effect size measures practical magnitude, such as Cohen's d for standardized mean differences.",
    "odds_ratio": "An odds ratio compares odds between two groups in a 2x2 table.",
    "relative_risk": "Relative risk compares event probabilities between exposed and control groups.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["inferential_statistics", "confidence_interval", "standard_error"],
    "sample_mean": ["estimator", "sample"],
    "sample_variance": ["estimator", "sample"],
    "sample_standard_deviation": ["estimator", "sample"],
    "standard_error_mean": ["standard_error"],
    "standard_error_proportion": ["standard_error", "proportion_inference"],
    "clt_sampling_distribution": ["central_limit_theorem", "sampling_distribution"],
    "z_statistic": ["hypothesis_testing"],
    "p_value_z": ["p_value", "hypothesis_testing"],
    "confidence_interval_generic": ["confidence_interval", "margin_of_error"],
    "confidence_interval_mean_known_sigma": ["confidence_interval", "standard_error"],
    "confidence_interval_proportion": ["confidence_interval", "proportion_inference"],
    "margin_error_mean": ["margin_of_error", "standard_error"],
    "margin_error_proportion": ["margin_of_error", "proportion_inference"],
    "sample_size_mean_margin": ["sample_size", "margin_of_error"],
    "sample_size_proportion_margin": ["sample_size", "proportion_inference"],
    "one_sample_z_test_mean": ["hypothesis_testing", "standard_error"],
    "one_sample_t_statistic": ["hypothesis_testing", "standard_error"],
    "two_mean_standard_error": ["difference_in_means", "standard_error"],
    "two_mean_confidence_interval": ["difference_in_means", "confidence_interval"],
    "one_proportion_z_test": ["proportion_inference", "hypothesis_testing"],
    "pooled_proportion": ["proportion_inference"],
    "two_proportion_z_test": ["proportion_inference", "hypothesis_testing"],
    "sample_covariance": ["correlation_inference"],
    "sample_correlation": ["correlation_inference"],
    "correlation_t_statistic": ["correlation_inference", "hypothesis_testing"],
    "simple_linear_regression": ["regression_inference"],
    "linear_regression_predict": ["regression_inference"],
    "chi_square_goodness_statistic": ["chi_square_inference"],
    "chi_square_independence": ["chi_square_inference"],
    "one_way_anova": ["anova"],
    "bootstrap_standard_error": ["bootstrap_inference", "standard_error"],
    "finite_population_correction": ["finite_population_correction"],
    "cohen_d": ["effect_size"],
    "odds_ratio": ["odds_ratio"],
    "relative_risk": ["relative_risk"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "inferential_statistics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
