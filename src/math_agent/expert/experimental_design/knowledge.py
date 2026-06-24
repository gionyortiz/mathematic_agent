"""Knowledge base for the Experimental Design Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "experimental_design": (
        "Experimental design is the planning of experiments so that data can support valid, efficient, "
        "and interpretable conclusions about treatments, factors, or interventions."
    ),
    "randomization": (
        "Randomization assigns experimental units to treatments by chance to reduce systematic bias "
        "and support causal interpretation."
    ),
    "control_group": "A control group provides a baseline for comparison against treatment groups.",
    "treatment_effect": "A treatment effect is commonly measured as the treatment outcome minus the control outcome.",
    "replication": "Replication repeats treatment conditions to estimate variability and improve precision.",
    "blocking": (
        "Blocking groups similar experimental units so treatment comparisons occur within more homogeneous groups."
    ),
    "factorial_design": "A factorial design studies multiple factors simultaneously using combinations of factor levels.",
    "fractional_factorial_design": (
        "A fractional factorial design uses a structured subset of full factorial runs to reduce cost while "
        "estimating selected effects."
    ),
    "randomized_complete_block_design": "A randomized complete block design includes every treatment in every block.",
    "latin_square_design": "A Latin square controls for two blocking factors using an n by n layout with n treatments.",
    "anova": "ANOVA partitions variability into between-group and within-group components to compare means.",
    "statistical_power": "Power is the probability of detecting an effect of a given size when it truly exists.",
    "sample_size": "Sample size planning chooses how many units are needed for precision or power targets.",
    "minimum_detectable_effect": (
        "The minimum detectable effect is the smallest effect size detectable under chosen alpha, power, "
        "and variance assumptions."
    ),
    "ab_testing": "A/B testing compares two variants, often by conversion rates or mean outcomes.",
    "cluster_design": (
        "Cluster designs assign or sample groups of units; intra-cluster correlation inflates variance via design effect."
    ),
    "orthogonality": "Orthogonal design columns are uncorrelated in the design matrix, simplifying effect estimation.",
    "standardized_mean_difference": (
        "A standardized mean difference divides a raw mean difference by a pooled standard deviation."
    ),
    "confidence_interval": "A confidence interval is estimate plus/minus critical value times standard error.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["experimental_design", "randomization", "replication"],
    "balanced_allocation": ["randomization", "replication"],
    "random_assignment": ["randomization"],
    "treatment_effect_difference": ["treatment_effect", "control_group"],
    "relative_lift": ["treatment_effect", "ab_testing"],
    "mean_difference_vectors": ["treatment_effect"],
    "pooled_variance": ["standardized_mean_difference"],
    "standard_error_difference": ["confidence_interval"],
    "t_statistic": ["confidence_interval"],
    "confidence_interval": ["confidence_interval"],
    "sample_size_two_means": ["sample_size", "statistical_power"],
    "minimum_detectable_effect_two_means": ["minimum_detectable_effect", "statistical_power"],
    "power_two_means_approx": ["statistical_power"],
    "margin_error_proportion": ["sample_size", "ab_testing"],
    "factorial_cells": ["factorial_design"],
    "full_factorial_runs": ["factorial_design", "replication"],
    "fractional_factorial_runs": ["fractional_factorial_design"],
    "randomized_complete_block_runs": ["randomized_complete_block_design", "blocking"],
    "latin_square_size": ["latin_square_design", "blocking"],
    "blocking_efficiency": ["blocking"],
    "one_way_anova": ["anova"],
    "cluster_design_effect": ["cluster_design"],
    "effective_sample_size": ["cluster_design", "sample_size"],
    "ab_conversion_rate": ["ab_testing"],
    "ab_two_proportion_z": ["ab_testing"],
    "standardized_mean_difference": ["standardized_mean_difference"],
    "replication_count": ["replication"],
    "orthogonality_check": ["orthogonality", "factorial_design"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "experimental_design"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]