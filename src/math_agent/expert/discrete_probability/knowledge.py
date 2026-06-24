"""Knowledge base for the Discrete Probability Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "discrete_probability": (
        "Discrete probability studies random outcomes from finite or countable sample spaces."
    ),
    "sample_space": (
        "A sample space is the set of all possible outcomes of a random experiment."
    ),
    "probability_mass_function": (
        "A probability mass function assigns probability to each value of a discrete random variable."
    ),
    "cumulative_distribution_function": (
        "For a discrete variable X, the CDF is F(x)=P(X<=x), computed by summing PMF values up to x."
    ),
    "complement_rule": (
        "The complement rule is P(A^c)=1-P(A)."
    ),
    "union_rule": (
        "The union rule is P(A or B)=P(A)+P(B)-P(A and B)."
    ),
    "conditional_probability": (
        "Conditional probability is P(A|B)=P(A and B)/P(B), when P(B)>0."
    ),
    "independence": (
        "Events A and B are independent when P(A and B)=P(A)P(B)."
    ),
    "bayes_theorem": (
        "Bayes theorem updates probabilities: P(H|E)=P(E|H)P(H)/P(E)."
    ),
    "expected_value": (
        "For a discrete random variable, E[X]=sum x p(x)."
    ),
    "variance": (
        "Variance is Var(X)=E[(X-E[X])^2]."
    ),
    "bernoulli_distribution": (
        "A Bernoulli random variable takes values 1 with probability p and 0 with probability 1-p."
    ),
    "binomial_distribution": (
        "A binomial random variable counts successes in n independent Bernoulli trials."
    ),
    "geometric_distribution": (
        "The geometric distribution models the trial count until first success, with P(X=k)=(1-p)^(k-1)p."
    ),
    "discrete_uniform_distribution": (
        "A discrete uniform distribution gives equal probability to each outcome in a finite set."
    ),
    "normalization": (
        "A valid PMF has nonnegative probabilities that sum to 1."
    ),
    "probability_table": (
        "A probability table lists outcomes and their probability masses."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["discrete_probability", "sample_space", "probability_mass_function"],
    "complement_probability": ["complement_rule"],
    "union_probability": ["union_rule"],
    "independent_intersection": ["independence"],
    "conditional_probability": ["conditional_probability"],
    "bayes_theorem": ["bayes_theorem", "conditional_probability"],
    "independence_check": ["independence"],
    "pmf_normalization": ["normalization", "probability_mass_function"],
    "pmf_expected_value": ["expected_value", "probability_mass_function"],
    "pmf_variance": ["variance", "expected_value"],
    "pmf_cdf_at": ["cumulative_distribution_function", "probability_mass_function"],
    "discrete_uniform_probability": ["discrete_uniform_distribution"],
    "discrete_uniform_mean": ["discrete_uniform_distribution", "expected_value"],
    "discrete_uniform_variance": ["discrete_uniform_distribution", "variance"],
    "bernoulli_mean": ["bernoulli_distribution", "expected_value"],
    "bernoulli_variance": ["bernoulli_distribution", "variance"],
    "bernoulli_pmf": ["bernoulli_distribution", "probability_mass_function"],
    "binomial_pmf": ["binomial_distribution", "probability_mass_function"],
    "binomial_mean": ["binomial_distribution", "expected_value"],
    "binomial_variance": ["binomial_distribution", "variance"],
    "binomial_cdf": ["binomial_distribution", "cumulative_distribution_function"],
    "geometric_pmf": ["geometric_distribution", "probability_mass_function"],
    "geometric_mean": ["geometric_distribution", "expected_value"],
    "geometric_variance": ["geometric_distribution", "variance"],
    "probability_table": ["probability_table", "normalization"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "discrete_probability"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
