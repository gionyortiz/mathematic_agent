"""Knowledge base for the Econometrics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "econometrics": (
        "Econometrics applies statistical methods to economic data to estimate relationships, "
        "test hypotheses, forecast outcomes, and study causal effects."
    ),
    "regression": (
        "Regression models the relationship between an outcome variable and one or more explanatory variables."
    ),
    "ordinary_least_squares": (
        "Ordinary least squares estimates regression coefficients by minimizing the sum of squared residuals."
    ),
    "residual": (
        "A residual is the difference between an observed value and a fitted value: e=y-yhat."
    ),
    "r_squared": (
        "R-squared measures the share of outcome variation explained by a regression model."
    ),
    "adjusted_r_squared": (
        "Adjusted R-squared penalizes adding regressors that do not improve model fit enough."
    ),
    "hypothesis_testing": (
        "Hypothesis testing compares an estimated statistic to a null hypothesis using standard errors and critical values."
    ),
    "standard_error": (
        "A standard error measures sampling uncertainty of an estimator."
    ),
    "confidence_interval": (
        "A confidence interval is estimate plus or minus a critical value times the standard error."
    ),
    "endogeneity": (
        "Endogeneity occurs when a regressor is correlated with the error term, causing biased or inconsistent estimates."
    ),
    "omitted_variable_bias": (
        "Omitted variable bias occurs when an omitted factor affects the outcome and is correlated with an included regressor."
    ),
    "instrumental_variables": (
        "Instrumental variables use external variation that affects the treatment but affects the outcome only through that treatment."
    ),
    "first_stage": (
        "The first stage measures how strongly an instrument predicts the endogenous regressor."
    ),
    "difference_in_differences": (
        "Difference-in-differences estimates treatment effects by comparing before-after changes between treated and control groups."
    ),
    "parallel_trends": (
        "Difference-in-differences relies on treated and control groups having parallel counterfactual trends."
    ),
    "elasticity": (
        "Elasticity measures percent change in one variable divided by percent change in another."
    ),
    "log_growth": (
        "Log growth ln(end)-ln(start) approximates percentage growth for small changes."
    ),
    "autocorrelation": (
        "Autocorrelation measures correlation of a series with its own lagged values."
    ),
    "durbin_watson": (
        "The Durbin-Watson statistic detects first-order residual autocorrelation using squared residual differences."
    ),
    "heteroskedasticity": (
        "Heteroskedasticity means the error variance changes across observations."
    ),
    "fixed_effects": (
        "Fixed effects control for group-specific time-invariant unobserved factors."
    ),
    "forecast_error": (
        "Forecast error metrics compare actual values to predicted or forecast values."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["econometrics", "regression", "endogeneity"],
    "ols_simple": ["ordinary_least_squares", "regression"],
    "ols_predict": ["ordinary_least_squares"],
    "residuals": ["residual"],
    "sum_squared_errors": ["ordinary_least_squares", "residual"],
    "r_squared": ["r_squared"],
    "adjusted_r_squared": ["adjusted_r_squared"],
    "t_statistic": ["hypothesis_testing", "standard_error"],
    "confidence_interval": ["confidence_interval", "standard_error"],
    "hypothesis_decision": ["hypothesis_testing"],
    "omitted_variable_bias_direction": ["omitted_variable_bias", "endogeneity"],
    "wald_iv": ["instrumental_variables"],
    "first_stage_f_stat": ["first_stage", "instrumental_variables"],
    "difference_in_differences": ["difference_in_differences", "parallel_trends"],
    "percent_elasticity": ["elasticity"],
    "point_elasticity": ["elasticity"],
    "log_growth": ["log_growth"],
    "autocorrelation": ["autocorrelation"],
    "durbin_watson": ["durbin_watson", "autocorrelation"],
    "fixed_effect_demean": ["fixed_effects"],
    "forecast_mae": ["forecast_error"],
    "forecast_rmse": ["forecast_error"],
    "forecast_mape": ["forecast_error"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "econometrics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
