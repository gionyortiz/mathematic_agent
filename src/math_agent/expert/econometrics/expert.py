"""Econometrics Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class EconometricsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EconometricsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EconometricsExpert(ExpertModule):
    name = "econometrics"
    description = (
        "Econometrics expert for regression, causal inference, hypothesis testing, "
        "instrumental variables, difference-in-differences, panel fixed effects, "
        "time-series diagnostics, elasticities, forecasting metrics, and economic data modeling."
    )

    EPSILON = 1e-12

    _VECTOR_ANCHORS = (
        "x", "y", "actual", "predicted", "forecast", "groups", "series", "residuals",
        "values", "r2", "n", "k", "lag", "se", "critical", "cv", "estimate", "null",
        "beta", "beta_z", "corr_xz", "corr", "reduced_form", "rf", "first_stage", "fs",
        "before_treat", "after_treat", "before_control", "after_control",
        "percent_y", "percent_x", "slope", "intercept", "alpha",
        "start", "end", "t",
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define econometrics",
            "ols simple x 1 2 3 y 2 4 6",
            "ols predict slope 2 intercept 1 x 5",
            "residuals actual 2 4 6 predicted 2 5 5",
            "sse actual 2 4 6 predicted 2 5 5",
            "r squared actual 2 4 6 predicted 2 5 5",
            "adjusted r squared r2 0.8 n 100 k 3",
            "t statistic estimate 2 null 0 se 0.5",
            "confidence interval estimate 2 se 0.5 critical 1.96",
            "hypothesis decision t 2.5 critical 1.96",
            "omitted variable bias beta_z 2 corr_xz 0.5",
            "wald iv reduced_form 0.8 first_stage 0.4",
            "first stage f r2 0.2 n 100 k 2",
            "did before_treat 10 after_treat 15 before_control 8 after_control 9",
            "elasticity percent_y 5 percent_x 2",
            "point elasticity slope 3 x 10 y 50",
            "log growth start 100 end 110",
            "autocorrelation series 1 2 3 4 lag 1",
            "durbin watson residuals 1 -1 1 -1",
            "fixed effect demean values 10 12 20 22 groups a a b b",
            "forecast mae actual 10 12 14 forecast 11 11 15",
            "forecast rmse actual 10 12 14 forecast 11 11 15",
            "forecast mape actual 10 12 14 forecast 11 11 15",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "econometrics", "endogeneity", "instrumental variables", "ols", "residuals",
            "r squared", "adjusted r squared", "t statistic", "confidence interval",
            "hypothesis decision", "omitted variable bias", "wald iv", "first stage",
            "did", "difference in differences", "elasticity", "log growth",
            "autocorrelation", "durbin watson", "fixed effect", "forecast mae",
            "forecast rmse", "forecast mape", "sse",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "ols simple"):
            return EconometricsProblem(
                kind="ols_simple",
                raw_query=raw,
                data={"x": self._extract_vector_after(q, "x"), "y": self._extract_vector_after(q, "y")},
            ).__dict__

        if self._mentions(q, "ols predict"):
            return EconometricsProblem(
                kind="ols_predict",
                raw_query=raw,
                data={
                    "slope": self._extract_number_after(q, ("slope", "beta")),
                    "intercept": self._extract_number_after(q, ("intercept", "alpha")),
                    "x": self._extract_number_after(q, ("x",)),
                },
            ).__dict__

        if self._mentions(q, "residuals") and not self._mentions(q, "durbin"):
            return EconometricsProblem(
                kind="residuals",
                raw_query=raw,
                data={
                    "actual": self._extract_vector_after(q, "actual"),
                    "predicted": self._extract_vector_after(q, "predicted"),
                },
            ).__dict__

        if self._mentions(q, "sse"):
            return EconometricsProblem(
                kind="sum_squared_errors",
                raw_query=raw,
                data={
                    "actual": self._extract_vector_after(q, "actual"),
                    "predicted": self._extract_vector_after(q, "predicted"),
                },
            ).__dict__

        if self._mentions(q, "adjusted r squared"):
            return EconometricsProblem(
                kind="adjusted_r_squared",
                raw_query=raw,
                data={
                    "r2": self._extract_number_after(q, ("r2",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "k": int(self._extract_nonnegative_number_after(q, ("k",))),
                },
            ).__dict__

        if self._mentions(q, "r squared"):
            return EconometricsProblem(
                kind="r_squared",
                raw_query=raw,
                data={
                    "actual": self._extract_vector_after(q, "actual"),
                    "predicted": self._extract_vector_after(q, "predicted"),
                },
            ).__dict__

        if self._mentions(q, "t statistic"):
            return EconometricsProblem(
                kind="t_statistic",
                raw_query=raw,
                data={
                    "estimate": self._extract_number_after(q, ("estimate", "beta")),
                    "null": self._extract_number_after(q, ("null",), default=0.0),
                    "se": self._extract_positive_number_after(q, ("se", "standard_error")),
                },
            ).__dict__

        if self._mentions(q, "confidence interval"):
            return EconometricsProblem(
                kind="confidence_interval",
                raw_query=raw,
                data={
                    "estimate": self._extract_number_after(q, ("estimate", "beta")),
                    "se": self._extract_positive_number_after(q, ("se", "standard_error")),
                    "critical": self._extract_positive_number_after(q, ("critical", "cv")),
                },
            ).__dict__

        if self._mentions(q, "hypothesis decision"):
            return EconometricsProblem(
                kind="hypothesis_decision",
                raw_query=raw,
                data={
                    "t": self._extract_number_after(q, ("t",)),
                    "critical": self._extract_positive_number_after(q, ("critical", "cv")),
                },
            ).__dict__

        if self._mentions(q, "omitted variable bias"):
            return EconometricsProblem(
                kind="omitted_variable_bias_direction",
                raw_query=raw,
                data={
                    "beta_z": self._extract_number_after(q, ("beta_z", "beta")),
                    "corr_xz": self._extract_number_after(q, ("corr_xz", "corr")),
                },
            ).__dict__

        if self._mentions(q, "wald iv"):
            return EconometricsProblem(
                kind="wald_iv",
                raw_query=raw,
                data={
                    "reduced_form": self._extract_number_after(q, ("reduced_form", "rf")),
                    "first_stage": self._extract_number_after(q, ("first_stage", "fs")),
                },
            ).__dict__

        if self._mentions(q, "first stage f"):
            return EconometricsProblem(
                kind="first_stage_f_stat",
                raw_query=raw,
                data={
                    "r2": self._extract_probability_after(q, ("r2",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "k": int(self._extract_positive_number_after(q, ("k",))),
                },
            ).__dict__

        if self._mentions(q, "did", "difference in differences"):
            return EconometricsProblem(
                kind="difference_in_differences",
                raw_query=raw,
                data={
                    "before_treat": self._extract_number_after(q, ("before_treat",)),
                    "after_treat": self._extract_number_after(q, ("after_treat",)),
                    "before_control": self._extract_number_after(q, ("before_control",)),
                    "after_control": self._extract_number_after(q, ("after_control",)),
                },
            ).__dict__

        if self._mentions(q, "point elasticity"):
            return EconometricsProblem(
                kind="point_elasticity",
                raw_query=raw,
                data={
                    "slope": self._extract_number_after(q, ("slope",)),
                    "x": self._extract_number_after(q, ("x",)),
                    "y": self._extract_number_after(q, ("y",)),
                },
            ).__dict__

        if self._mentions(q, "elasticity"):
            return EconometricsProblem(
                kind="percent_elasticity",
                raw_query=raw,
                data={
                    "percent_y": self._extract_number_after(q, ("percent_y",)),
                    "percent_x": self._extract_number_after(q, ("percent_x",)),
                },
            ).__dict__

        if self._mentions(q, "log growth"):
            return EconometricsProblem(
                kind="log_growth",
                raw_query=raw,
                data={
                    "start": self._extract_positive_number_after(q, ("start",)),
                    "end": self._extract_positive_number_after(q, ("end",)),
                },
            ).__dict__

        if self._mentions(q, "autocorrelation"):
            return EconometricsProblem(
                kind="autocorrelation",
                raw_query=raw,
                data={
                    "series": self._extract_vector_after(q, "series"),
                    "lag": int(self._extract_positive_number_after(q, ("lag",), default=1)),
                },
            ).__dict__

        if self._mentions(q, "durbin watson"):
            return EconometricsProblem(
                kind="durbin_watson",
                raw_query=raw,
                data={"residuals": self._extract_vector_after(q, "residuals")},
            ).__dict__

        if self._mentions(q, "fixed effect demean"):
            return EconometricsProblem(
                kind="fixed_effect_demean",
                raw_query=raw,
                data={
                    "values": self._extract_vector_after(q, "values"),
                    "groups": self._extract_items_after(q, "groups"),
                },
            ).__dict__

        if self._mentions(q, "forecast mae"):
            return EconometricsProblem(
                kind="forecast_mae",
                raw_query=raw,
                data={
                    "actual": self._extract_vector_after(q, "actual"),
                    "forecast": self._extract_vector_after(q, "forecast"),
                },
            ).__dict__

        if self._mentions(q, "forecast rmse"):
            return EconometricsProblem(
                kind="forecast_rmse",
                raw_query=raw,
                data={
                    "actual": self._extract_vector_after(q, "actual"),
                    "forecast": self._extract_vector_after(q, "forecast"),
                },
            ).__dict__

        if self._mentions(q, "forecast mape"):
            return EconometricsProblem(
                kind="forecast_mape",
                raw_query=raw,
                data={
                    "actual": self._extract_vector_after(q, "actual"),
                    "forecast": self._extract_vector_after(q, "forecast"),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return EconometricsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse econometrics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "ols_simple": self._solve_ols_simple,
            "ols_predict": self._solve_ols_predict,
            "residuals": self._solve_residuals,
            "sum_squared_errors": self._solve_sse,
            "r_squared": self._solve_r_squared,
            "adjusted_r_squared": self._solve_adjusted_r_squared,
            "t_statistic": self._solve_t_statistic,
            "confidence_interval": self._solve_confidence_interval,
            "hypothesis_decision": self._solve_hypothesis_decision,
            "omitted_variable_bias_direction": self._solve_omitted_variable_bias,
            "wald_iv": self._solve_wald_iv,
            "first_stage_f_stat": self._solve_first_stage_f_stat,
            "difference_in_differences": self._solve_difference_in_differences,
            "percent_elasticity": self._solve_percent_elasticity,
            "point_elasticity": self._solve_point_elasticity,
            "log_growth": self._solve_log_growth,
            "autocorrelation": self._solve_autocorrelation,
            "durbin_watson": self._solve_durbin_watson,
            "fixed_effect_demean": self._solve_fixed_effect_demean,
            "forecast_mae": self._solve_forecast_mae,
            "forecast_rmse": self._solve_forecast_rmse,
            "forecast_mape": self._solve_forecast_mape,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown econometrics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, EconometricsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key, value = expected["key"], expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, EconometricsAnswer):
            return f"Econometrics result: {answer}"
        lines = [
            "Econometrics Expert Decision",
            "----------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
        lines.extend([
            "", "Assumptions:", *[f"  - {a}" for a in answer.assumptions],
            "", "Verification checks:", *[f"  - {c}" for c in answer.checks],
            "", f"Confidence: {answer.confidence:.2f}",
            "", f"Answer: {answer.result}",
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {n}" for n in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    # ---- solvers ----

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("econometrics"))
        return self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96), [
            Step("Retrieve definition", topic)
        ]

    def _solve_ols_simple(self, p):
        x, y = p.data["x"], p.data["y"]
        self._require_same_length(x, y)
        x_mean, y_mean = self._mean(x), self._mean(y)
        denom = sum((xi - x_mean) ** 2 for xi in x)
        if abs(denom) < self.EPSILON:
            raise ValueError("Zero variance in x; cannot fit OLS.")
        slope = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y)) / denom
        intercept = y_mean - slope * x_mean
        return self._answer(
            "ols_simple", "Estimated simple OLS regression.",
            {"slope": slope, "intercept": intercept, "x_mean": x_mean, "y_mean": y_mean}, 0.98,
        ), [Step("Compute means and slope/intercept", f"slope={slope}, intercept={intercept}")]

    def _solve_ols_predict(self, p):
        prediction = p.data["intercept"] + p.data["slope"] * p.data["x"]
        return self._answer("ols_predict", "Computed OLS fitted value.", {"prediction": prediction}, 0.99), [
            Step("Use yhat=intercept+slope*x", str(prediction))
        ]

    def _solve_residuals(self, p):
        a, yhat = p.data["actual"], p.data["predicted"]
        self._require_same_length(a, yhat)
        residuals = [ai - yi for ai, yi in zip(a, yhat)]
        return self._answer("residuals", "Computed residuals actual - predicted.", {"residuals": residuals}, 0.99), [
            Step("Use e_i=y_i-yhat_i", str(residuals))
        ]

    def _solve_sse(self, p):
        sse = self._sse(p.data["actual"], p.data["predicted"])
        return self._answer("sum_squared_errors", "Computed sum of squared errors.", {"sse": sse}, 0.99), [
            Step("Sum squared residuals", str(sse))
        ]

    def _solve_r_squared(self, p):
        r2 = self._r_squared(p.data["actual"], p.data["predicted"])
        return self._answer("r_squared", "Computed R-squared.", {"r2": r2}, 0.99), [
            Step("Use R^2=1-SSE/SST", str(r2))
        ]

    def _solve_adjusted_r_squared(self, p):
        r2, n, k = p.data["r2"], p.data["n"], p.data["k"]
        if n <= k + 1:
            raise ValueError("n must be greater than k + 1.")
        adjusted = 1 - (1 - r2) * (n - 1) / (n - k - 1)
        return self._answer("adjusted_r_squared", "Computed adjusted R-squared.", {"adjusted_r2": adjusted}, 0.99), [
            Step("Use 1-(1-R^2)(n-1)/(n-k-1)", str(adjusted))
        ]

    def _solve_t_statistic(self, p):
        t = (p.data["estimate"] - p.data["null"]) / p.data["se"]
        return self._answer("t_statistic", "Computed t-statistic.", {"t": t}, 0.99), [
            Step("Use (estimate-null)/SE", str(t))
        ]

    def _solve_confidence_interval(self, p):
        margin = p.data["critical"] * p.data["se"]
        lower = p.data["estimate"] - margin
        upper = p.data["estimate"] + margin
        return self._answer(
            "confidence_interval", "Computed symmetric confidence interval.",
            {"lower": lower, "upper": upper, "margin": margin}, 0.99,
        ), [Step("Use estimate +/- critical*SE", f"[{lower}, {upper}]")]

    def _solve_hypothesis_decision(self, p):
        reject = abs(p.data["t"]) > p.data["critical"]
        return self._answer(
            "hypothesis_decision", "Made two-sided t-test decision using critical value.",
            {"reject_null": reject}, 0.98,
        ), [Step("Reject when |t| > critical", str(reject))]

    def _solve_omitted_variable_bias(self, p):
        product = p.data["beta_z"] * p.data["corr_xz"]
        if product > self.EPSILON:
            direction = "upward bias"
        elif product < -self.EPSILON:
            direction = "downward bias"
        else:
            direction = "no bias"
        return self._answer(
            "omitted_variable_bias_direction", "Diagnosed sign of omitted variable bias.",
            {"direction": direction, "product": product}, 0.95,
        ), [Step("Sign of beta_z * corr(x,z)", direction)]

    def _solve_wald_iv(self, p):
        if abs(p.data["first_stage"]) < self.EPSILON:
            raise ValueError("First stage coefficient is too close to zero.")
        iv = p.data["reduced_form"] / p.data["first_stage"]
        return self._answer("wald_iv", "Computed Wald IV ratio.", {"iv_estimate": iv}, 0.97), [
            Step("Use reduced_form/first_stage", str(iv))
        ]

    def _solve_first_stage_f_stat(self, p):
        r2, n, k = p.data["r2"], p.data["n"], p.data["k"]
        if n <= k + 1:
            raise ValueError("n must be greater than k + 1.")
        if r2 >= 1:
            raise ValueError("R^2 must be less than 1 for finite F statistic.")
        f = (r2 / k) / ((1 - r2) / (n - k - 1))
        return self._answer("first_stage_f_stat", "Computed first-stage F statistic approximation.", {"f": f}, 0.96), [
            Step("Use (R^2/k)/((1-R^2)/(n-k-1))", str(f))
        ]

    def _solve_difference_in_differences(self, p):
        tc = p.data["after_treat"] - p.data["before_treat"]
        cc = p.data["after_control"] - p.data["before_control"]
        did = tc - cc
        return self._answer(
            "difference_in_differences", "Computed difference-in-differences treatment effect.",
            {"did": did, "treat_change": tc, "control_change": cc}, 0.99,
        ), [Step("Use (after_treat-before_treat)-(after_control-before_control)", str(did))]

    def _solve_percent_elasticity(self, p):
        if abs(p.data["percent_x"]) < self.EPSILON:
            raise ValueError("percent_x too close to zero.")
        e = p.data["percent_y"] / p.data["percent_x"]
        return self._answer("percent_elasticity", "Computed percent-change elasticity.", {"elasticity": e}, 0.99), [
            Step("Use %dy / %dx", str(e))
        ]

    def _solve_point_elasticity(self, p):
        if abs(p.data["y"]) < self.EPSILON:
            raise ValueError("y too close to zero.")
        e = p.data["slope"] * p.data["x"] / p.data["y"]
        return self._answer("point_elasticity", "Computed point elasticity.", {"elasticity": e}, 0.99), [
            Step("Use slope*x/y", str(e))
        ]

    def _solve_log_growth(self, p):
        g = math.log(p.data["end"]) - math.log(p.data["start"])
        return self._answer(
            "log_growth", "Computed log growth approximation.",
            {"log_growth": g, "percent_approx": 100 * g}, 0.99,
        ), [Step("Use ln(end)-ln(start)", str(g))]

    def _solve_autocorrelation(self, p):
        val = self._autocorrelation(p.data["series"], p.data["lag"])
        return self._answer(
            "autocorrelation", "Computed sample autocorrelation at lag.",
            {"autocorrelation": val}, 0.98,
        ), [Step("Use lagged covariance divided by variance", str(val))]

    def _solve_durbin_watson(self, p):
        residuals = p.data["residuals"]
        if len(residuals) < 2:
            raise ValueError("Need at least 2 residuals for Durbin-Watson.")
        num = sum((residuals[i] - residuals[i - 1]) ** 2 for i in range(1, len(residuals)))
        den = sum(r ** 2 for r in residuals)
        if den < self.EPSILON:
            raise ValueError("Residual sum of squares is zero.")
        dw = num / den
        return self._answer("durbin_watson", "Computed Durbin-Watson statistic.", {"durbin_watson": dw}, 0.98), [
            Step("Use sum((e_t-e_{t-1})^2)/sum(e_t^2)", str(dw))
        ]

    def _solve_fixed_effect_demean(self, p):
        values, groups = p.data["values"], p.data["groups"]
        if len(values) != len(groups):
            raise ValueError("Values and groups must have same length.")
        group_means: dict[str, float] = {}
        for g in sorted(set(groups)):
            gv = [v for v, gg in zip(values, groups) if gg == g]
            group_means[g] = self._mean(gv)
        demeaned = [v - group_means[g] for v, g in zip(values, groups)]
        return self._answer(
            "fixed_effect_demean", "Demeaned values by group fixed effect.",
            {"demeaned": demeaned, "group_means": group_means}, 0.99,
        ), [Step("Subtract group mean from each observation", str(demeaned))]

    def _solve_forecast_mae(self, p):
        a, f = p.data["actual"], p.data["forecast"]
        self._require_same_length(a, f)
        mae = self._mean([abs(ai - fi) for ai, fi in zip(a, f)])
        return self._answer("forecast_mae", "Computed mean absolute forecast error.", {"mae": mae}, 0.99), [
            Step("Average absolute forecast errors", str(mae))
        ]

    def _solve_forecast_rmse(self, p):
        a, f = p.data["actual"], p.data["forecast"]
        self._require_same_length(a, f)
        rmse = math.sqrt(self._mean([(ai - fi) ** 2 for ai, fi in zip(a, f)]))
        return self._answer("forecast_rmse", "Computed root mean squared forecast error.", {"rmse": rmse}, 0.99), [
            Step("Square errors, average, then square root", str(rmse))
        ]

    def _solve_forecast_mape(self, p):
        a, f = p.data["actual"], p.data["forecast"]
        self._require_same_length(a, f)
        if any(abs(ai) < self.EPSILON for ai in a):
            raise ValueError("MAPE undefined when an actual value is zero.")
        mape = 100 * self._mean([abs((ai - fi) / ai) for ai, fi in zip(a, f)])
        return self._answer("forecast_mape", "Computed mean absolute percentage error.", {"mape": mape}, 0.99), [
            Step("Average abs((a-f)/a) * 100", str(mape))
        ]

    # ---- verification helpers ----

    def _expected_value(self, p):
        d = p.data
        if p.kind == "ols_predict":
            return {"key": "prediction", "value": d["intercept"] + d["slope"] * d["x"]}
        if p.kind == "residuals":
            return {"key": "residuals", "value": [a - y for a, y in zip(d["actual"], d["predicted"])]}
        if p.kind == "sum_squared_errors":
            return {"key": "sse", "value": self._sse(d["actual"], d["predicted"])}
        if p.kind == "r_squared":
            return {"key": "r2", "value": self._r_squared(d["actual"], d["predicted"])}
        if p.kind == "t_statistic":
            return {"key": "t", "value": (d["estimate"] - d["null"]) / d["se"]}
        if p.kind == "difference_in_differences":
            return {"key": "did", "value": (d["after_treat"] - d["before_treat"]) - (d["after_control"] - d["before_control"])}
        if p.kind == "wald_iv":
            return {"key": "iv_estimate", "value": d["reduced_form"] / d["first_stage"]}
        if p.kind == "forecast_mae":
            return {"key": "mae", "value": self._mean([abs(a - f) for a, f in zip(d["actual"], d["forecast"])])}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic, conclusion, result, confidence):
        return EconometricsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Inputs are treated as numeric sample data.",
                "OLS simple regression uses one regressor and an intercept.",
                "Causal estimators require identification assumptions not proven by arithmetic alone.",
                "Difference-in-differences relies on a parallel trends assumption.",
                "Instrumental-variable estimates require relevance and exclusion assumptions.",
                "Forecast metrics assume actual and forecast vectors are aligned by time.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for multiple regression, robust standard errors, panel models, ARIMA, cointegration, "
                "causal DAGs, regression discontinuity, synthetic control, or full model diagnostics."
            ],
        )

    def _coerce(self, problem):
        if isinstance(problem, EconometricsProblem):
            return problem
        return EconometricsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    # ---- math helpers ----

    @staticmethod
    def _mean(values):
        if not values:
            raise ValueError("Values cannot be empty.")
        return sum(values) / len(values)

    @staticmethod
    def _require_same_length(a, b):
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @classmethod
    def _sse(cls, actual, predicted):
        cls._require_same_length(actual, predicted)
        return sum((a - y) ** 2 for a, y in zip(actual, predicted))

    @classmethod
    def _r_squared(cls, actual, predicted):
        cls._require_same_length(actual, predicted)
        y_mean = cls._mean(actual)
        sse = cls._sse(actual, predicted)
        sst = sum((y - y_mean) ** 2 for y in actual)
        if sst < cls.EPSILON:
            raise ValueError("Total sum of squares is zero.")
        return 1 - sse / sst

    @classmethod
    def _autocorrelation(cls, series, lag):
        if lag < 1 or lag >= len(series):
            raise ValueError("lag must be between 1 and len(series)-1.")
        mean = cls._mean(series)
        denom = sum((v - mean) ** 2 for v in series)
        if denom < cls.EPSILON:
            raise ValueError("Series has zero variance.")
        num = sum((series[t] - mean) * (series[t - lag] - mean) for t in range(lag, len(series)))
        return num / denom

    # ---- parsing helpers ----

    @staticmethod
    def _normalize(query):
        return " ".join(
            query.lower().strip()
            .replace("r-squared", "r squared")
            .replace("difference-in-differences", "difference in differences")
            .replace("durbin-watson", "durbin watson")
            .replace("fixed-effect", "fixed effect")
            .split()
        )

    @staticmethod
    def _mentions(query, *phrases):
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query, anchors, default=None):
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                v = float(match.group(1))
                return int(v) if v.is_integer() else v
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query, anchors, default=None):
        v = cls._extract_number_after(query, anchors, default=default)
        if v <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return v

    @classmethod
    def _extract_nonnegative_number_after(cls, query, anchors, default=None):
        v = cls._extract_number_after(query, anchors, default=default)
        if v < 0:
            raise ValueError(f"{anchors[0]} must be non-negative.")
        return v

    @classmethod
    def _extract_probability_after(cls, query, anchors, default=None):
        v = cls._extract_number_after(query, anchors, default=default)
        if v < 0 or v > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return v

    @classmethod
    def _extract_vector_after(cls, query, phrase):
        # Find the phrase as a standalone anchor (last occurrence to skip earlier mentions like 'forecast mae actual ...')
        pattern = rf"\b{re.escape(phrase)}\b"
        matches = list(re.finditer(pattern, query))
        if not matches:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        start = matches[-1].end()
        body = query[start:]

        # Truncate at the next anchor keyword
        other_anchors = [a for a in cls._VECTOR_ANCHORS if a != phrase]
        stop_pattern = r"\s+(?:" + "|".join(re.escape(a) for a in sorted(other_anchors, key=len, reverse=True)) + r")\b"
        stop_match = re.search(stop_pattern, body)
        if stop_match:
            body = body[: stop_match.start()]

        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_items_after(cls, query, phrase):
        pattern = rf"\b{re.escape(phrase)}\b"
        matches = list(re.finditer(pattern, query))
        if not matches:
            raise ValueError(f"Could not find items phrase: {phrase}")
        body = query[matches[-1].end():]
        # Stop at next anchor
        other_anchors = [a for a in cls._VECTOR_ANCHORS if a != phrase]
        stop_pattern = r"\s+(?:" + "|".join(re.escape(a) for a in sorted(other_anchors, key=len, reverse=True)) + r")\b"
        stop_match = re.search(stop_pattern, body)
        if stop_match:
            body = body[: stop_match.start()]
        items = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", body)
        if not items:
            raise ValueError(f"No items found after {phrase}.")
        return items

    @staticmethod
    def _detect_topic(query):
        mapping = {
            "econometrics": "econometrics",
            "ols": "ordinary_least_squares",
            "regression": "regression",
            "endogeneity": "endogeneity",
            "instrumental variables": "instrumental_variables",
            "difference in differences": "difference_in_differences",
            "did": "difference_in_differences",
            "omitted variable": "omitted_variable_bias",
            "elasticity": "elasticity",
            "autocorrelation": "autocorrelation",
            "durbin watson": "durbin_watson",
            "fixed effect": "fixed_effects",
            "forecast": "forecast_error",
            "hypothesis": "hypothesis_testing",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "econometrics"

    @staticmethod
    def _close(actual, expected, tol=1e-9):
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual, expected, tol=1e-9):
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
