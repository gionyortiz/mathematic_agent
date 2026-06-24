"""Knowledge base for the Frequentist Statistics expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "frequentist_statistics": (
        "Frequentist statistics uses hypothesis testing, p-values, and confidence intervals "
        "to quantify evidence and uncertainty in data-driven inference."
    ),
    "hypothesis_test": (
        "A hypothesis test uses observed data to evaluate the evidence against a null hypothesis H0, "
        "computing a p-value as the probability of observing data as extreme or more under H0."
    ),
    "p_value": (
        "The p-value is the probability of observing a test statistic as extreme or more extreme than "
        "the observed value under the null hypothesis. Small p-values (typically < 0.05) suggest evidence "
        "against H0."
    ),
    "confidence_interval": (
        "A confidence interval is a range [L, U] constructed such that if sampling were repeated, "
        "the interval would contain the true parameter in approximately 95% (or specified level) of samples."
    ),
    "t_test": (
        "A t-test compares sample means to a hypothesized value or to another sample mean. "
        "Uses the t-statistic = (sample_mean - hypothesized) / (sample_sd / sqrt(n))."
    ),
    "one_sample_t_test": (
        "Tests whether a single sample mean differs from a hypothesized value. "
        "t = (x_bar - mu0) / (s / sqrt(n)); df = n - 1."
    ),
    "two_sample_t_test": (
        "Tests whether two independent sample means differ. "
        "t = (x_bar1 - x_bar2) / sqrt(s_p^2 * (1/n1 + 1/n2)); df = n1 + n2 - 2."
    ),
    "z_test": (
        "A z-test uses the standard normal distribution, applicable when the population SD is known "
        "or sample size is large. z = (sample_mean - hypothesized) / (population_sd / sqrt(n))."
    ),
    "chi_square_test": (
        "Chi-square test for independence examines association between categorical variables. "
        "Chi^2 = sum((observed - expected)^2 / expected); df = (rows-1) * (cols-1)."
    ),
    "power_analysis": (
        "Statistical power is the probability of correctly rejecting H0 when it is false (1 - beta). "
        "Power depends on effect size, sample size, and significance level."
    ),
    "effect_size": (
        "Effect size (Cohen's d) quantifies the magnitude of a difference independent of sample size: "
        "d = (mean1 - mean2) / pooled_sd."
    ),
    "type_i_error": (
        "Type I error (false positive): rejecting H0 when H0 is true. Probability is alpha (significance level)."
    ),
    "type_ii_error": (
        "Type II error (false negative): failing to reject H0 when H0 is false. Probability is beta; power = 1 - beta."
    ),
    "linear_regression": (
        "Linear regression fits y = a + b*x. Slope b = cov(x,y)/var(x); intercept a = y_bar - b*x_bar."
    ),
    "anova": (
        "ANOVA (Analysis of Variance) tests whether means of 3+ groups differ by comparing between-group and within-group variance. "
        "F = MS_between / MS_within."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["frequentist_statistics", "hypothesis_test"],
    "hypothesis_test": ["hypothesis_test", "p_value"],
    "p_value": ["p_value", "type_i_error"],
    "confidence_interval": ["confidence_interval", "t_test"],
    "one_sample_t_test": ["one_sample_t_test", "t_test"],
    "two_sample_t_test": ["two_sample_t_test", "t_test"],
    "z_test": ["z_test", "hypothesis_test"],
    "chi_square_test": ["chi_square_test", "hypothesis_test"],
    "power_analysis": ["power_analysis", "effect_size"],
    "linear_regression": ["linear_regression", "frequentist_statistics"],
    "anova": ["anova", "hypothesis_test"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "frequentist_statistics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
