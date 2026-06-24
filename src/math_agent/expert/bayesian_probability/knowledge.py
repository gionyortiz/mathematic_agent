"""Knowledge base for the Bayesian Probability Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "bayesian_probability": (
        "Bayesian probability treats probability as a degree of belief updated by evidence. "
        "It combines prior belief, likelihood, and evidence to compute posterior belief."
    ),
    "bayes_theorem": (
        "Bayes theorem states P(H|E)=P(E|H)P(H)/P(E), where H is a hypothesis and E is evidence."
    ),
    "prior_probability": (
        "A prior probability is the probability assigned to a hypothesis before observing the current evidence."
    ),
    "likelihood": (
        "A likelihood is the probability of observing evidence given a hypothesis, P(E|H)."
    ),
    "evidence": (
        "Evidence probability P(E) is the total probability of observing the evidence under all relevant hypotheses."
    ),
    "posterior_probability": (
        "A posterior probability is the updated probability of a hypothesis after observing evidence."
    ),
    "conditional_probability": ("Conditional probability is P(A|B)=P(A∩B)/P(B), when P(B)>0."),
    "diagnostic_testing": (
        "Bayesian diagnostic testing updates disease probability using prevalence, sensitivity, and specificity."
    ),
    "sensitivity": (
        "Sensitivity is the probability a test is positive when the condition is truly present."
    ),
    "specificity": (
        "Specificity is the probability a test is negative when the condition is truly absent."
    ),
    "false_positive_rate": ("False positive rate is 1-specificity."),
    "false_negative_rate": ("False negative rate is 1-sensitivity."),
    "odds_form": ("Bayes theorem in odds form: posterior odds = prior odds x likelihood ratio."),
    "bayes_factor": (
        "A Bayes factor compares how strongly evidence supports one hypothesis over another."
    ),
    "likelihood_ratio": (
        "A likelihood ratio compares probability of evidence under two competing hypotheses."
    ),
    "sequential_update": (
        "Sequential Bayesian updating applies new likelihood ratios one after another to the current odds."
    ),
    "beta_posterior": (
        "For Bernoulli/binomial data, a Beta(alpha,beta) prior updates to Beta(alpha+successes,beta+failures)."
    ),
    "beta_binomial": ("The beta-binomial model uses a Beta prior for an unknown Bernoulli probability."),
    "posterior_predictive": (
        "Posterior predictive probability estimates the probability of a future observation after updating the posterior."
    ),
    "map_estimate": ("A MAP estimate is the parameter value with maximum posterior density."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["bayesian_probability", "bayes_theorem", "posterior_probability"],
    "posterior_from_evidence": ["bayes_theorem", "prior_probability", "likelihood", "evidence"],
    "bayes_binary_positive_test": ["bayes_theorem", "diagnostic_testing", "false_positive_rate"],
    "diagnostic_test_posterior": ["diagnostic_testing", "sensitivity", "specificity"],
    "conditional_probability": ["conditional_probability"],
    "likelihood_ratio_positive": ["likelihood_ratio", "sensitivity", "false_positive_rate"],
    "probability_odds_update": ["odds_form", "likelihood_ratio"],
    "posterior_odds_from_prior_odds": ["odds_form"],
    "bayes_factor_update": ["bayes_factor", "odds_form"],
    "sequential_likelihood_ratio_update": ["sequential_update", "odds_form"],
    "beta_posterior": ["beta_posterior", "beta_binomial"],
    "beta_predictive_probability": ["posterior_predictive", "beta_posterior"],
    "beta_map_estimate": ["map_estimate", "beta_posterior"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "bayesian_probability"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
