"""Knowledge base for the Continuous Probability Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "continuous_probability": (
        "Continuous probability studies random variables whose possible values form intervals or continua. "
        "Probabilities are computed as areas under probability density functions."
    ),
    "continuous_random_variable": (
        "A continuous random variable can take values over a continuum. Individual exact points usually have probability zero."
    ),
    "probability_density_function": (
        "A probability density function f(x) is nonnegative and integrates to 1 over its support. "
        "Interval probability is found by integrating f(x)."
    ),
    "cumulative_distribution_function": (
        "A cumulative distribution function is F(x)=P(X≤x), found by integrating the density up to x."
    ),
    "interval_probability": (
        "For continuous variables, P(a≤X≤b)=F(b)-F(a)=∫_a^b f(x)dx."
    ),
    "expected_value": (
        "For continuous X, expected value is E[X]=∫x f(x)dx over the support."
    ),
    "variance": (
        "Variance is Var(X)=E[X²]-E[X]²."
    ),
    "uniform_distribution": (
        "For X~Uniform(a,b), density is 1/(b-a), mean is (a+b)/2, variance is (b-a)²/12."
    ),
    "normal_distribution": (
        "A normal distribution is defined by mean μ and standard deviation σ, with bell-shaped density."
    ),
    "standard_normal_distribution": (
        "The standard normal distribution has mean 0 and standard deviation 1."
    ),
    "z_score": (
        "A z-score standardizes a value: z=(x-μ)/σ."
    ),
    "quantile": (
        "A quantile is the value x such that F(x)=p."
    ),
    "exponential_distribution": (
        "The exponential distribution with rate λ has density λe^(-λx) for x≥0, mean 1/λ, and variance 1/λ²."
    ),
    "memoryless_property": (
        "The exponential distribution is memoryless: P(X>s+t | X>s)=P(X>t)."
    ),
    "survival_function": (
        "A survival function is S(x)=P(X>x)=1-F(x)."
    ),
    "linear_transformation": (
        "If Y=aX+b, then E[Y]=aE[X]+b and Var(Y)=a²Var(X)."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["continuous_probability", "continuous_random_variable", "probability_density_function"],
    "density_normalization": ["probability_density_function"],
    "density_interval_probability": ["interval_probability", "probability_density_function"],
    "cdf_from_density": ["cumulative_distribution_function", "probability_density_function"],
    "expected_value_density": ["expected_value", "probability_density_function"],
    "variance_density": ["variance", "expected_value"],
    "uniform_interval_probability": ["uniform_distribution", "interval_probability"],
    "uniform_mean": ["uniform_distribution", "expected_value"],
    "uniform_variance": ["uniform_distribution", "variance"],
    "normal_interval_probability": ["normal_distribution", "interval_probability"],
    "normal_cdf": ["normal_distribution", "cumulative_distribution_function"],
    "normal_quantile": ["normal_distribution", "quantile"],
    "z_score": ["z_score", "standard_normal_distribution"],
    "standard_normal_interval_probability": ["standard_normal_distribution", "interval_probability"],
    "exponential_interval_probability": ["exponential_distribution", "interval_probability"],
    "exponential_survival": ["exponential_distribution", "survival_function"],
    "exponential_mean": ["exponential_distribution", "expected_value"],
    "exponential_variance": ["exponential_distribution", "variance"],
    "exponential_memoryless": ["memoryless_property", "exponential_distribution"],
    "linear_transformation_mean_variance": ["linear_transformation", "expected_value", "variance"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "continuous_probability"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
