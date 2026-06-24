"""Knowledge base for the Hypothesis Testing Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "hypothesis_testing": (
        "Hypothesis testing is a frequentist framework for comparing observed data against a null hypothesis "
        "using a test statistic, sampling distribution, significance level, and p-value or rejection rule."
    ),
    "null_hypothesis": "The null hypothesis H0 is the baseline claim tested against the data.",
    "alternative_hypothesis": (
        "The alternative hypothesis H1 or Ha is the competing claim, often two-sided, greater-than, or less-than."
    ),
    "test_statistic": "A test statistic summarizes evidence against the null hypothesis in standardized form.",
    "p_value": (
        "A p-value is the probability, under the null hypothesis, of observing a result at least as extreme as the one observed."
    ),
    "significance_level": "The significance level alpha is the chosen threshold for rejecting the null hypothesis.",
    "type_i_error": "Type I error is rejecting a true null hypothesis; its probability is controlled by alpha.",
    "type_ii_error": "Type II error is failing to reject a false null hypothesis; its probability is beta.",
    "statistical_power": "Power is 1-beta, the probability of rejecting the null when a specified alternative is true.",
    "z_test": "A z test uses the standard normal distribution, usually when variance is known or sample size is large.",
    "t_test": "A t test uses a t statistic and is common when population variance is unknown.",
    "proportion_test": (
        "A proportion z test compares observed success proportions with a null value or another sample proportion."
    ),
    "chi_square_test": (
        "Chi-square tests compare observed counts against expected counts or test independence in contingency tables."
    ),
    "anova": "ANOVA compares group means by decomposing variability into between-group and within-group components.",
    "confidence_interval": "A confidence interval has form estimate +/- critical value times standard error.",
    "effect_size": "Effect size measures the magnitude of a difference, often standardized as Cohen's d.",
    "bonferroni_correction": "Bonferroni correction controls family-wise error rate by using alpha/m for m tests.",
    "false_discovery_rate": (
        "False discovery rate procedures, such as Benjamini-Hochberg, control the expected proportion of false discoveries."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["hypothesis_testing", "null_hypothesis", "p_value"],
    "z_statistic": ["test_statistic", "z_test"],
    "p_value_z": ["p_value", "z_test"],
    "critical_z": ["significance_level", "z_test"],
    "reject_decision": ["significance_level", "p_value"],
    "confidence_interval": ["confidence_interval"],
    "one_sample_z_test_mean": ["z_test"],
    "one_sample_t_statistic": ["t_test"],
    "two_sample_z_test_mean": ["z_test"],
    "welch_two_sample_t_statistic": ["t_test"],
    "one_proportion_z_test": ["proportion_test", "z_test"],
    "two_proportion_z_test": ["proportion_test", "z_test"],
    "pooled_proportion": ["proportion_test"],
    "cohen_d": ["effect_size"],
    "chi_square_goodness_statistic": ["chi_square_test"],
    "chi_square_independence": ["chi_square_test"],
    "chi_square_independence_df": ["chi_square_test"],
    "one_way_anova": ["anova"],
    "bonferroni_alpha": ["bonferroni_correction"],
    "benjamini_hochberg": ["false_discovery_rate"],
    "sample_size_mean_z": ["statistical_power", "z_test"],
    "power_z_approx": ["statistical_power", "z_test"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "hypothesis_testing"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
