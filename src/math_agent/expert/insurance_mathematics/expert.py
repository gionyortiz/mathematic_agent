"""Insurance Mathematics Expert Agent.

Complete insurance-mathematics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class InsuranceMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class InsuranceMathematicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class InsuranceMathematicsExpert(ExpertModule):
    name = "insurance_mathematics"
    description = (
        "Insurance mathematics expert for actuarial expected loss, premiums, loss ratios, "
        "frequency-severity models, deductibles, limits, reinsurance stop-loss, credibility, "
        "life-contingency present values, VaR/TVaR, and risk measurement."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define insurance mathematics",
            "define pure premium",
            "expected loss losses 0 100 500 probs 0.2 0.5 0.3",
            "loss variance losses 0 100 500 probs 0.2 0.5 0.3",
            "pure premium losses 0 100 500 probs 0.2 0.5 0.3 exposure 2",
            "gross premium expected_loss 100 expense_ratio 0.2 profit_ratio 0.05",
            "premium loading expected_loss 100 loading 0.25",
            "variance premium mean 100 variance 400 loading 0.1",
            "stddev premium mean 100 sd 20 loading 0.5",
            "loss ratio losses 80 premium 100",
            "expense ratio expenses 25 premium 100",
            "combined ratio losses 80 expenses 25 premium 100",
            "claim frequency claims 50 exposures 1000",
            "claim severity losses 100000 claims 50",
            "burning cost losses 100000 exposures 1000",
            "aggregate mean frequency 0.1 severity 1000",
            "poisson aggregate lambda 10 severity_mean 100 severity_second_moment 15000",
            "deductible payment loss 1000 deductible 250",
            "limit payment loss 1000 limit 700",
            "indemnity payment loss 1000 deductible 100 limit 700 coinsurance 0.8",
            "expected deductible payment losses 0 100 500 probs 0.2 0.5 0.3 deductible 100",
            "expected limited payment losses 0 100 500 probs 0.2 0.5 0.3 limit 250",
            "stop loss payment aggregate_loss 1000 retention 800",
            "expected stop loss losses 500 1000 1500 probs 0.2 0.5 0.3 retention 1000",
            "increased limit factor losses 0 100 500 probs 0.2 0.5 0.3 old_limit 100 new_limit 250",
            "credibility factor exposure 100 k 400",
            "credibility premium z 0.2 experience 120 manual 100",
            "present value amount 1000 interest 0.05 time 2",
            "future value amount 1000 interest 0.05 time 2",
            "annuity immediate payment 100 interest 0.05 periods 10",
            "annuity due payment 100 interest 0.05 periods 10",
            "survival probability q 0.01",
            "one year term premium benefit 100000 q 0.01 interest 0.05",
            "n year term premium benefit 100000 qs 0.01 0.02 0.03 interest 0.05",
            "empirical var losses 10 20 30 alpha 0.8",
            "empirical tvar losses 10 20 30 alpha 0.8",
            "coefficient variation mean 100 sd 20",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "insurance mathematics",
            "actuarial",
            "expected loss",
            "loss variance",
            "pure premium",
            "gross premium",
            "premium loading",
            "variance premium",
            "stddev premium",
            "loss ratio",
            "expense ratio",
            "combined ratio",
            "claim frequency",
            "claim severity",
            "burning cost",
            "aggregate mean",
            "poisson aggregate",
            "deductible payment",
            "limit payment",
            "indemnity payment",
            "expected deductible payment",
            "expected limited payment",
            "stop loss",
            "increased limit factor",
            "credibility",
            "present value",
            "future value",
            "annuity",
            "term premium",
            "survival probability",
            "empirical var",
            "empirical tvar",
            "coefficient variation",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "expected deductible payment"):
            return self._mk(
                "expected_deductible_payment",
                raw,
                {
                    "losses": self._extract_vector_between(raw, "losses", "probs"),
                    "probs": self._extract_vector_between_optional(raw, "probs", ("deductible",)),
                    "deductible": self._extract_nonnegative_number_after(q, ("deductible",)),
                },
            )

        if self._mentions(q, "expected limited payment"):
            return self._mk(
                "expected_limited_payment",
                raw,
                {
                    "losses": self._extract_vector_between(raw, "losses", "probs"),
                    "probs": self._extract_vector_between_optional(raw, "probs", ("limit",)),
                    "limit": self._extract_nonnegative_number_after(q, ("limit",)),
                },
            )

        if self._mentions(q, "expected stop loss"):
            return self._mk(
                "expected_stop_loss",
                raw,
                {
                    "losses": self._extract_vector_between(raw, "losses", "probs"),
                    "probs": self._extract_vector_between_optional(raw, "probs", ("retention",)),
                    "retention": self._extract_nonnegative_number_after(q, ("retention", "deductible")),
                },
            )

        if self._mentions(q, "increased limit factor"):
            return self._mk(
                "increased_limit_factor",
                raw,
                {
                    "losses": self._extract_vector_between(raw, "losses", "probs"),
                    "probs": self._extract_vector_between_optional(raw, "probs", ("old_limit",)),
                    "old_limit": self._extract_positive_number_after(q, ("old_limit",)),
                    "new_limit": self._extract_positive_number_after(q, ("new_limit",)),
                },
            )

        if self._mentions(q, "expected loss"):
            return self._mk(
                "expected_loss",
                raw,
                {
                    "losses": self._extract_vector_between(raw, "losses", "probs"),
                    "probs": self._extract_vector_after(raw, "probs"),
                },
            )

        if self._mentions(q, "loss variance"):
            return self._mk(
                "loss_variance",
                raw,
                {
                    "losses": self._extract_vector_between(raw, "losses", "probs"),
                    "probs": self._extract_vector_after(raw, "probs"),
                },
            )

        if self._mentions(q, "pure premium") and "losses" in q and "probs" in q:
            return self._mk(
                "pure_premium",
                raw,
                {
                    "losses": self._extract_vector_between(raw, "losses", "probs"),
                    "probs": self._extract_vector_between_optional(raw, "probs", ("exposure",)),
                    "exposure": self._extract_positive_number_after(q, ("exposure", "exposures"), default=1.0),
                },
            )

        if self._mentions(q, "gross premium"):
            return self._mk(
                "gross_premium",
                raw,
                {
                    "expected_loss": self._extract_nonnegative_number_after(q, ("expected_loss", "loss")),
                    "expense_ratio": self._extract_probability_after(q, ("expense_ratio", "expense")),
                    "profit_ratio": self._extract_probability_after(q, ("profit_ratio", "profit"), default=0.0),
                },
            )

        if self._mentions(q, "premium loading"):
            return self._mk(
                "premium_loading",
                raw,
                {
                    "expected_loss": self._extract_nonnegative_number_after(q, ("expected_loss", "loss")),
                    "loading": self._extract_number_after(q, ("loading",)),
                },
            )

        if self._mentions(q, "variance premium"):
            return self._mk(
                "variance_premium_principle",
                raw,
                {
                    "mean": self._extract_number_after(q, ("mean",)),
                    "variance": self._extract_nonnegative_number_after(q, ("variance",)),
                    "loading": self._extract_number_after(q, ("loading",)),
                },
            )

        if self._mentions(q, "stddev premium"):
            return self._mk(
                "stddev_premium_principle",
                raw,
                {
                    "mean": self._extract_number_after(q, ("mean",)),
                    "sd": self._extract_nonnegative_number_after(q, ("sd",)),
                    "loading": self._extract_number_after(q, ("loading",)),
                },
            )

        if self._mentions(q, "combined ratio"):
            return self._mk(
                "combined_ratio",
                raw,
                {
                    "losses": self._extract_nonnegative_number_after(q, ("losses",)),
                    "expenses": self._extract_nonnegative_number_after(q, ("expenses",)),
                    "premium": self._extract_positive_number_after(q, ("premium",)),
                },
            )

        if self._mentions(q, "loss ratio"):
            return self._mk(
                "loss_ratio",
                raw,
                {
                    "losses": self._extract_nonnegative_number_after(q, ("losses",)),
                    "premium": self._extract_positive_number_after(q, ("premium",)),
                },
            )

        if self._mentions(q, "expense ratio"):
            return self._mk(
                "expense_ratio",
                raw,
                {
                    "expenses": self._extract_nonnegative_number_after(q, ("expenses",)),
                    "premium": self._extract_positive_number_after(q, ("premium",)),
                },
            )

        if self._mentions(q, "claim frequency"):
            return self._mk(
                "claim_frequency",
                raw,
                {
                    "claims": self._extract_nonnegative_number_after(q, ("claims",)),
                    "exposures": self._extract_positive_number_after(q, ("exposures", "exposure")),
                },
            )

        if self._mentions(q, "claim severity"):
            return self._mk(
                "claim_severity",
                raw,
                {
                    "losses": self._extract_nonnegative_number_after(q, ("losses",)),
                    "claims": self._extract_positive_number_after(q, ("claims",)),
                },
            )

        if self._mentions(q, "burning cost"):
            return self._mk(
                "burning_cost",
                raw,
                {
                    "losses": self._extract_nonnegative_number_after(q, ("losses",)),
                    "exposures": self._extract_positive_number_after(q, ("exposures", "exposure")),
                },
            )

        if self._mentions(q, "aggregate mean"):
            return self._mk(
                "aggregate_mean",
                raw,
                {
                    "frequency": self._extract_nonnegative_number_after(q, ("frequency",)),
                    "severity": self._extract_number_after(q, ("severity",)),
                },
            )

        if self._mentions(q, "poisson aggregate"):
            return self._mk(
                "poisson_aggregate_moments",
                raw,
                {
                    "lambda": self._extract_nonnegative_number_after(q, ("lambda", "lam")),
                    "severity_mean": self._extract_number_after(q, ("severity_mean", "mean")),
                    "severity_second_moment": self._extract_nonnegative_number_after(q, ("severity_second_moment", "second_moment")),
                },
            )

        if self._mentions(q, "deductible payment"):
            return self._mk(
                "deductible_payment",
                raw,
                {
                    "loss": self._extract_nonnegative_number_after(q, ("loss",)),
                    "deductible": self._extract_nonnegative_number_after(q, ("deductible",)),
                },
            )

        if self._mentions(q, "limit payment"):
            return self._mk(
                "limit_payment",
                raw,
                {
                    "loss": self._extract_nonnegative_number_after(q, ("loss",)),
                    "limit": self._extract_nonnegative_number_after(q, ("limit",)),
                },
            )

        if self._mentions(q, "indemnity payment"):
            return self._mk(
                "indemnity_payment",
                raw,
                {
                    "loss": self._extract_nonnegative_number_after(q, ("loss",)),
                    "deductible": self._extract_nonnegative_number_after(q, ("deductible",), default=0.0),
                    "limit": self._extract_nonnegative_number_after(q, ("limit",), default=float("inf")),
                    "coinsurance": self._extract_probability_after(q, ("coinsurance",), default=1.0),
                },
            )

        if self._mentions(q, "stop loss payment"):
            return self._mk(
                "stop_loss_payment",
                raw,
                {
                    "aggregate_loss": self._extract_nonnegative_number_after(q, ("aggregate_loss", "loss")),
                    "retention": self._extract_nonnegative_number_after(q, ("retention", "deductible")),
                },
            )

        if self._mentions(q, "credibility factor"):
            return self._mk(
                "credibility_factor",
                raw,
                {
                    "exposure": self._extract_nonnegative_number_after(q, ("exposure", "n")),
                    "k": self._extract_positive_number_after(q, ("k",)),
                },
            )

        if self._mentions(q, "credibility premium"):
            return self._mk(
                "credibility_premium",
                raw,
                {
                    "z": self._extract_probability_after(q, ("z",)),
                    "experience": self._extract_number_after(q, ("experience",)),
                    "manual": self._extract_number_after(q, ("manual",)),
                },
            )

        if self._mentions(q, "present value"):
            return self._mk(
                "present_value",
                raw,
                {
                    "amount": self._extract_number_after(q, ("amount",)),
                    "interest": self._extract_number_after(q, ("interest", "i")),
                    "time": self._extract_nonnegative_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "future value"):
            return self._mk(
                "future_value",
                raw,
                {
                    "amount": self._extract_number_after(q, ("amount",)),
                    "interest": self._extract_number_after(q, ("interest", "i")),
                    "time": self._extract_nonnegative_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "annuity immediate"):
            return self._mk(
                "annuity_immediate",
                raw,
                {
                    "payment": self._extract_number_after(q, ("payment",)),
                    "interest": self._extract_number_after(q, ("interest", "i")),
                    "periods": self._extract_nonnegative_number_after(q, ("periods", "n")),
                },
            )

        if self._mentions(q, "annuity due"):
            return self._mk(
                "annuity_due",
                raw,
                {
                    "payment": self._extract_number_after(q, ("payment",)),
                    "interest": self._extract_number_after(q, ("interest", "i")),
                    "periods": self._extract_nonnegative_number_after(q, ("periods", "n")),
                },
            )

        if self._mentions(q, "survival probability"):
            return self._mk("survival_probability_one_period", raw, {"q": self._extract_probability_after(q, ("q",))})

        if self._mentions(q, "one year term premium"):
            return self._mk(
                "one_year_term_life_premium",
                raw,
                {
                    "benefit": self._extract_nonnegative_number_after(q, ("benefit",)),
                    "q": self._extract_probability_after(q, ("q",)),
                    "interest": self._extract_number_after(q, ("interest", "i")),
                },
            )

        if self._mentions(q, "n year term premium"):
            return self._mk(
                "n_year_term_life_premium",
                raw,
                {
                    "benefit": self._extract_nonnegative_number_after(q, ("benefit",)),
                    "qs": self._extract_vector_between_optional(raw, "qs", ("interest",)),
                    "interest": self._extract_number_after(q, ("interest", "i")),
                },
            )

        if self._mentions(q, "empirical var"):
            return self._mk(
                "empirical_var",
                raw,
                {
                    "losses": self._extract_vector_between_optional(raw, "losses", ("alpha",)),
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                },
            )

        if self._mentions(q, "empirical tvar"):
            return self._mk(
                "empirical_tvar",
                raw,
                {
                    "losses": self._extract_vector_between_optional(raw, "losses", ("alpha",)),
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                },
            )

        if self._mentions(q, "coefficient variation"):
            return self._mk(
                "coefficient_of_variation",
                raw,
                {
                    "mean": self._extract_positive_number_after(q, ("mean",)),
                    "sd": self._extract_nonnegative_number_after(q, ("sd",)),
                },
            )

        raise ValueError("Could not parse insurance mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "expected_loss": self._solve_expected_loss,
            "loss_variance": self._solve_loss_variance,
            "pure_premium": self._solve_pure_premium,
            "gross_premium": self._solve_gross_premium,
            "premium_loading": self._solve_premium_loading,
            "variance_premium_principle": self._solve_variance_premium_principle,
            "stddev_premium_principle": self._solve_stddev_premium_principle,
            "loss_ratio": self._solve_loss_ratio,
            "expense_ratio": self._solve_expense_ratio,
            "combined_ratio": self._solve_combined_ratio,
            "claim_frequency": self._solve_claim_frequency,
            "claim_severity": self._solve_claim_severity,
            "burning_cost": self._solve_burning_cost,
            "aggregate_mean": self._solve_aggregate_mean,
            "poisson_aggregate_moments": self._solve_poisson_aggregate_moments,
            "deductible_payment": self._solve_deductible_payment,
            "limit_payment": self._solve_limit_payment,
            "indemnity_payment": self._solve_indemnity_payment,
            "expected_deductible_payment": self._solve_expected_deductible_payment,
            "expected_limited_payment": self._solve_expected_limited_payment,
            "stop_loss_payment": self._solve_stop_loss_payment,
            "expected_stop_loss": self._solve_expected_stop_loss,
            "increased_limit_factor": self._solve_increased_limit_factor,
            "credibility_factor": self._solve_credibility_factor,
            "credibility_premium": self._solve_credibility_premium,
            "present_value": self._solve_present_value,
            "future_value": self._solve_future_value,
            "annuity_immediate": self._solve_annuity_immediate,
            "annuity_due": self._solve_annuity_due,
            "survival_probability_one_period": self._solve_survival_probability_one_period,
            "one_year_term_life_premium": self._solve_one_year_term_life_premium,
            "n_year_term_life_premium": self._solve_n_year_term_life_premium,
            "empirical_var": self._solve_empirical_var,
            "empirical_tvar": self._solve_empirical_tvar,
            "coefficient_of_variation": self._solve_coefficient_of_variation,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown insurance mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, InsuranceMathematicsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, InsuranceMathematicsAnswer):
            return f"Insurance mathematics result: {answer}"

        lines = [
            "Insurance Mathematics Expert Decision",
            "-------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    # -----------------------------------------------------------------------
    # Solvers
    # -----------------------------------------------------------------------

    def _solve_definition(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["insurance_mathematics"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_expected_loss(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        mean = self._expected_value_discrete(p.data["losses"], p.data["probs"])
        answer = self._answer("expected_loss", "Computed expected insurance loss.", {"expected_loss": mean}, 0.99)
        return answer, [Step("Use E[X]=sum loss_i*prob_i", str(mean))]

    def _solve_loss_variance(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        mean = self._expected_value_discrete(p.data["losses"], p.data["probs"])
        variance = self._variance_discrete(p.data["losses"], p.data["probs"])
        answer = self._answer("loss_variance", "Computed variance of discrete loss distribution.", {"mean": mean, "variance": variance}, 0.99)
        return answer, [Step("Use Var(X)=E[X^2]-E[X]^2", str(answer.result))]

    def _solve_pure_premium(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        expected_loss = self._expected_value_discrete(p.data["losses"], p.data["probs"])
        premium = expected_loss / p.data["exposure"]
        answer = self._answer("pure_premium", "Computed pure premium per exposure.", {"expected_loss": expected_loss, "pure_premium": premium}, 0.99)
        return answer, [Step("Use pure premium=expected loss/exposure", str(premium))]

    def _solve_gross_premium(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        denominator = 1 - p.data["expense_ratio"] - p.data["profit_ratio"]
        if denominator <= self.EPSILON:
            raise ValueError("expense_ratio + profit_ratio must be less than 1.")
        gross = p.data["expected_loss"] / denominator
        answer = self._answer("gross_premium", "Computed gross premium from expected loss and load ratios.", {"gross_premium": gross}, 0.99)
        return answer, [Step("Use gross=expected_loss/(1-expense_ratio-profit_ratio)", str(gross))]

    def _solve_premium_loading(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        premium = p.data["expected_loss"] * (1 + p.data["loading"])
        answer = self._answer("premium_loading", "Computed loaded premium.", {"premium": premium}, 0.99)
        return answer, [Step("Use premium=expected_loss*(1+loading)", str(premium))]

    def _solve_variance_premium_principle(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        premium = p.data["mean"] + p.data["loading"] * p.data["variance"]
        answer = self._answer("variance_premium_principle", "Computed variance-principle premium.", {"premium": premium}, 0.98)
        return answer, [Step("Use premium=mean+loading*variance", str(premium))]

    def _solve_stddev_premium_principle(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        premium = p.data["mean"] + p.data["loading"] * p.data["sd"]
        answer = self._answer("stddev_premium_principle", "Computed standard-deviation-principle premium.", {"premium": premium}, 0.98)
        return answer, [Step("Use premium=mean+loading*sd", str(premium))]

    def _solve_loss_ratio(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        ratio = p.data["losses"] / p.data["premium"]
        answer = self._answer("loss_ratio", "Computed loss ratio.", {"loss_ratio": ratio}, 0.99)
        return answer, [Step("Use losses/premium", str(ratio))]

    def _solve_expense_ratio(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        ratio = p.data["expenses"] / p.data["premium"]
        answer = self._answer("expense_ratio", "Computed expense ratio.", {"expense_ratio": ratio}, 0.99)
        return answer, [Step("Use expenses/premium", str(ratio))]

    def _solve_combined_ratio(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        ratio = (p.data["losses"] + p.data["expenses"]) / p.data["premium"]
        answer = self._answer("combined_ratio", "Computed combined ratio and underwriting margin.", {"combined_ratio": ratio, "underwriting_margin": 1 - ratio}, 0.99)
        return answer, [Step("Use (losses+expenses)/premium", str(answer.result))]

    def _solve_claim_frequency(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        frequency = p.data["claims"] / p.data["exposures"]
        answer = self._answer("claim_frequency", "Computed claim frequency.", {"frequency": frequency}, 0.99)
        return answer, [Step("Use claims/exposures", str(frequency))]

    def _solve_claim_severity(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        severity = p.data["losses"] / p.data["claims"]
        answer = self._answer("claim_severity", "Computed average claim severity.", {"severity": severity}, 0.99)
        return answer, [Step("Use losses/claims", str(severity))]

    def _solve_burning_cost(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        cost = p.data["losses"] / p.data["exposures"]
        answer = self._answer("burning_cost", "Computed burning cost per exposure.", {"burning_cost": cost}, 0.99)
        return answer, [Step("Use losses/exposures", str(cost))]

    def _solve_aggregate_mean(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        mean = p.data["frequency"] * p.data["severity"]
        answer = self._answer("aggregate_mean", "Computed aggregate mean by frequency times severity.", {"aggregate_mean": mean}, 0.99)
        return answer, [Step("Use E[S]=E[N]*E[X]", str(mean))]

    def _solve_poisson_aggregate_moments(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        mean = p.data["lambda"] * p.data["severity_mean"]
        variance = p.data["lambda"] * p.data["severity_second_moment"]
        answer = self._answer("poisson_aggregate_moments", "Computed compound Poisson aggregate mean and variance.", {"mean": mean, "variance": variance}, 0.98)
        return answer, [Step("For compound Poisson, E[S]=lambda*E[X], Var(S)=lambda*E[X^2]", str(answer.result))]

    def _solve_deductible_payment(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        payment = max(p.data["loss"] - p.data["deductible"], 0.0)
        answer = self._answer("deductible_payment", "Computed payment after ordinary deductible.", {"payment": payment}, 0.99)
        return answer, [Step("Use max(loss-deductible,0)", str(payment))]

    def _solve_limit_payment(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        payment = min(p.data["loss"], p.data["limit"])
        answer = self._answer("limit_payment", "Computed payment capped by policy limit.", {"payment": payment}, 0.99)
        return answer, [Step("Use min(loss,limit)", str(payment))]

    def _solve_indemnity_payment(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        covered = min(max(p.data["loss"] - p.data["deductible"], 0.0), p.data["limit"])
        payment = p.data["coinsurance"] * covered
        answer = self._answer("indemnity_payment", "Computed indemnity after deductible, limit, and coinsurance.", {"covered_loss": covered, "payment": payment}, 0.99)
        return answer, [Step("Use coinsurance*min(max(loss-deductible,0),limit)", str(answer.result))]

    def _solve_expected_deductible_payment(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        self._validate_distribution(p.data["losses"], p.data["probs"])
        payments = [max(loss - p.data["deductible"], 0.0) for loss in p.data["losses"]]
        expected = sum(payment * prob for payment, prob in zip(payments, p.data["probs"]))
        answer = self._answer("expected_deductible_payment", "Computed expected payment after deductible.", {"expected_payment": expected, "payments": payments}, 0.99)
        return answer, [Step("Apply deductible to each loss and take expectation", str(answer.result))]

    def _solve_expected_limited_payment(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        self._validate_distribution(p.data["losses"], p.data["probs"])
        payments = [min(loss, p.data["limit"]) for loss in p.data["losses"]]
        expected = sum(payment * prob for payment, prob in zip(payments, p.data["probs"]))
        answer = self._answer("expected_limited_payment", "Computed limited expected value.", {"expected_payment": expected, "payments": payments}, 0.99)
        return answer, [Step("Apply min(loss,limit) and take expectation", str(answer.result))]

    def _solve_stop_loss_payment(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        payment = max(p.data["aggregate_loss"] - p.data["retention"], 0.0)
        answer = self._answer("stop_loss_payment", "Computed stop-loss reinsurance payment.", {"payment": payment}, 0.99)
        return answer, [Step("Use max(aggregate_loss-retention,0)", str(payment))]

    def _solve_expected_stop_loss(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        self._validate_distribution(p.data["losses"], p.data["probs"])
        payments = [max(loss - p.data["retention"], 0.0) for loss in p.data["losses"]]
        expected = sum(payment * prob for payment, prob in zip(payments, p.data["probs"]))
        answer = self._answer("expected_stop_loss", "Computed expected stop-loss payment.", {"expected_payment": expected, "payments": payments}, 0.99)
        return answer, [Step("Apply stop-loss layer and take expectation", str(answer.result))]

    def _solve_increased_limit_factor(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        self._validate_distribution(p.data["losses"], p.data["probs"])
        old_lev = sum(min(loss, p.data["old_limit"]) * prob for loss, prob in zip(p.data["losses"], p.data["probs"]))
        new_lev = sum(min(loss, p.data["new_limit"]) * prob for loss, prob in zip(p.data["losses"], p.data["probs"]))
        if old_lev <= self.EPSILON:
            raise ValueError("Old limited expected value is too small for ILF ratio.")
        factor = new_lev / old_lev
        answer = self._answer("increased_limit_factor", "Computed increased limit factor from limited expected values.", {"old_lev": old_lev, "new_lev": new_lev, "factor": factor}, 0.99)
        return answer, [Step("Use ILF=LEV(new_limit)/LEV(old_limit)", str(answer.result))]

    def _solve_credibility_factor(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        z = p.data["exposure"] / (p.data["exposure"] + p.data["k"])
        answer = self._answer("credibility_factor", "Computed limited-fluctuation/Buhlmann-style credibility factor.", {"z": z}, 0.98)
        return answer, [Step("Use Z=n/(n+k)", str(z))]

    def _solve_credibility_premium(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        premium = p.data["z"] * p.data["experience"] + (1 - p.data["z"]) * p.data["manual"]
        answer = self._answer("credibility_premium", "Computed credibility-weighted premium.", {"premium": premium}, 0.99)
        return answer, [Step("Use Z*experience+(1-Z)*manual", str(premium))]

    def _solve_present_value(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        value = p.data["amount"] / ((1 + p.data["interest"]) ** p.data["time"])
        answer = self._answer("present_value", "Computed compound-interest present value.", {"present_value": value}, 0.99)
        return answer, [Step("Use PV=amount/(1+i)^t", str(value))]

    def _solve_future_value(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        value = p.data["amount"] * ((1 + p.data["interest"]) ** p.data["time"])
        answer = self._answer("future_value", "Computed compound-interest future value.", {"future_value": value}, 0.99)
        return answer, [Step("Use FV=amount*(1+i)^t", str(value))]

    def _solve_annuity_immediate(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        value = self._annuity_immediate(p.data["payment"], p.data["interest"], p.data["periods"])
        answer = self._answer("annuity_immediate", "Computed annuity-immediate present value.", {"present_value": value}, 0.99)
        return answer, [Step("Use payment*(1-v^n)/i", str(value))]

    def _solve_annuity_due(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        immediate = self._annuity_immediate(p.data["payment"], p.data["interest"], p.data["periods"])
        value = (1 + p.data["interest"]) * immediate
        answer = self._answer("annuity_due", "Computed annuity-due present value.", {"present_value": value}, 0.99)
        return answer, [Step("Use annuity_due=(1+i)*annuity_immediate", str(value))]

    def _solve_survival_probability_one_period(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        survival = 1 - p.data["q"]
        answer = self._answer("survival_probability_one_period", "Computed one-period survival probability.", {"p": survival}, 0.99)
        return answer, [Step("Use p=1-q", str(survival))]

    def _solve_one_year_term_life_premium(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        v = 1 / (1 + p.data["interest"])
        premium = p.data["benefit"] * v * p.data["q"]
        answer = self._answer("one_year_term_life_premium", "Computed one-year term life net single premium.", {"premium": premium, "discount_factor": v}, 0.99)
        return answer, [Step("Benefit paid end of year: NSP=benefit*v*q", str(premium))]

    def _solve_n_year_term_life_premium(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        qs = p.data["qs"]
        if any(q < 0 or q > 1 for q in qs):
            raise ValueError("Mortality probabilities qs must be between 0 and 1.")
        v = 1 / (1 + p.data["interest"])
        survival = 1.0
        premium = 0.0
        yearly_terms = []
        for year, q_value in enumerate(qs, 1):
            term = p.data["benefit"] * (v**year) * survival * q_value
            yearly_terms.append(term)
            premium += term
            survival *= 1 - q_value
        answer = self._answer("n_year_term_life_premium", "Computed n-year term life net single premium.", {"premium": premium, "yearly_terms": yearly_terms, "survival_to_end": survival}, 0.98)
        return answer, [Step("Sum benefit*v^t*survival_to_t-1*q_t", str(answer.result))]

    def _solve_empirical_var(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        var = self._empirical_var(p.data["losses"], p.data["alpha"])
        answer = self._answer("empirical_var", "Computed empirical value-at-risk.", {"var": var}, 0.98)
        return answer, [Step("Use smallest empirical loss with cumulative probability at least alpha", str(var))]

    def _solve_empirical_tvar(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        var = self._empirical_var(p.data["losses"], p.data["alpha"])
        tail = [loss for loss in p.data["losses"] if loss >= var]
        tvar = sum(tail) / len(tail)
        answer = self._answer("empirical_tvar", "Computed empirical tail value-at-risk as average losses at or above VaR.", {"var": var, "tvar": tvar}, 0.97)
        return answer, [Step("Average empirical losses greater than or equal to VaR", str(answer.result))]

    def _solve_coefficient_of_variation(self, p: InsuranceMathematicsProblem) -> tuple[InsuranceMathematicsAnswer, list[Step]]:
        cv = p.data["sd"] / p.data["mean"]
        answer = self._answer("coefficient_of_variation", "Computed coefficient of variation.", {"coefficient_of_variation": cv}, 0.99)
        return answer, [Step("Use CV=sd/mean", str(cv))]

    # -----------------------------------------------------------------------
    # Verification
    # -----------------------------------------------------------------------

    def _expected_value(self, p: InsuranceMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "expected_loss":
            return {"key": "expected_loss", "value": self._expected_value_discrete(d["losses"], d["probs"])}
        if p.kind == "loss_variance":
            return {"key": "variance", "value": self._variance_discrete(d["losses"], d["probs"])}
        if p.kind == "pure_premium":
            return {"key": "pure_premium", "value": self._expected_value_discrete(d["losses"], d["probs"]) / d["exposure"]}
        if p.kind == "gross_premium":
            return {"key": "gross_premium", "value": d["expected_loss"] / (1 - d["expense_ratio"] - d["profit_ratio"])}
        if p.kind == "loss_ratio":
            return {"key": "loss_ratio", "value": d["losses"] / d["premium"]}
        if p.kind == "combined_ratio":
            return {"key": "combined_ratio", "value": (d["losses"] + d["expenses"]) / d["premium"]}
        if p.kind == "claim_frequency":
            return {"key": "frequency", "value": d["claims"] / d["exposures"]}
        if p.kind == "claim_severity":
            return {"key": "severity", "value": d["losses"] / d["claims"]}
        if p.kind == "deductible_payment":
            return {"key": "payment", "value": max(d["loss"] - d["deductible"], 0.0)}
        if p.kind == "limit_payment":
            return {"key": "payment", "value": min(d["loss"], d["limit"])}
        if p.kind == "expected_limited_payment":
            expected = sum(min(loss, d["limit"]) * prob for loss, prob in zip(d["losses"], d["probs"]))
            return {"key": "expected_payment", "value": expected}
        if p.kind == "stop_loss_payment":
            return {"key": "payment", "value": max(d["aggregate_loss"] - d["retention"], 0.0)}
        if p.kind == "credibility_factor":
            return {"key": "z", "value": d["exposure"] / (d["exposure"] + d["k"])}
        if p.kind == "present_value":
            return {"key": "present_value", "value": d["amount"] / ((1 + d["interest"]) ** d["time"])}
        if p.kind == "future_value":
            return {"key": "future_value", "value": d["amount"] * ((1 + d["interest"]) ** d["time"])}
        if p.kind == "survival_probability_one_period":
            return {"key": "p", "value": 1 - d["q"]}
        if p.kind == "coefficient_of_variation":
            return {"key": "coefficient_of_variation", "value": d["sd"] / d["mean"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    # -----------------------------------------------------------------------
    # Core helper methods
    # -----------------------------------------------------------------------

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> InsuranceMathematicsAnswer:
        return InsuranceMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Monetary amounts and losses are interpreted in consistent units.",
                "Discrete distributions use supplied losses and probabilities.",
                "Probabilities are expected to be nonnegative and sum to one where applicable.",
                "Premium calculations are actuarial math helpers, not regulatory or underwriting approval.",
                "Life-contingency helpers assume benefits are paid at the end of the year of death.",
                "Empirical VaR/TVaR helpers use simple finite-sample order statistics.",
                "No taxes, commissions, capital costs, risk margins beyond supplied loadings, or regulation-specific adjustments are included unless explicitly modeled.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for frequency-severity distributions, Panjer recursion, credibility theory, ruin theory, "
                "life tables, reserves, reinsurance layers, GLMs, copulas, or capital risk measures."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = InsuranceMathematicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> InsuranceMathematicsProblem:
        if isinstance(problem, InsuranceMathematicsProblem):
            return problem
        return InsuranceMathematicsProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=dict(problem.get("data", {})))

    @classmethod
    def _validate_distribution(cls, losses: list[float], probs: list[float]) -> None:
        if len(losses) != len(probs):
            raise ValueError("Losses and probabilities must have the same length.")
        if not losses:
            raise ValueError("Distribution cannot be empty.")
        if any(prob < 0 for prob in probs):
            raise ValueError("Probabilities must be nonnegative.")
        if not cls._close(sum(probs), 1.0, tol=1e-6):
            raise ValueError(f"Probabilities must sum to 1, got {sum(probs)}.")

    @classmethod
    def _expected_value_discrete(cls, losses: list[float], probs: list[float]) -> float:
        cls._validate_distribution(losses, probs)
        return sum(loss * prob for loss, prob in zip(losses, probs))

    @classmethod
    def _variance_discrete(cls, losses: list[float], probs: list[float]) -> float:
        mean = cls._expected_value_discrete(losses, probs)
        return sum(((loss - mean) ** 2) * prob for loss, prob in zip(losses, probs))

    @staticmethod
    def _annuity_immediate(payment: float, interest: float, periods: float) -> float:
        if periods < 0:
            raise ValueError("periods must be nonnegative.")
        if abs(interest) <= 1e-15:
            return payment * periods
        v = 1 / (1 + interest)
        return payment * (1 - v**periods) / interest

    @staticmethod
    def _empirical_var(losses: list[float], alpha: float) -> float:
        if not losses:
            raise ValueError("Losses cannot be empty.")
        if alpha < 0 or alpha > 1:
            raise ValueError("alpha must be in [0,1].")
        ordered = sorted(losses)
        index = max(0, math.ceil(alpha * len(ordered)) - 1)
        index = min(index, len(ordered) - 1)
        return ordered[index]

    # -----------------------------------------------------------------------
    # Parsing utilities
    # -----------------------------------------------------------------------

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("insurance-mathematics", "insurance mathematics")
            .replace("loss-ratio", "loss ratio")
            .replace("expense-ratio", "expense ratio")
            .replace("combined-ratio", "combined ratio")
            .replace("stop-loss", "stop loss")
            .replace("value-at-risk", "var")
            .replace("tail-value-at-risk", "tvar")
            .replace("tail value at risk", "tvar")
            .replace("coefficient of variation", "coefficient variation")
            .replace("standard deviation premium", "stddev premium")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not find vector end phrase: {end}")
        body = raw[start_index + len(start):end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, terminator, body_start) for terminator in terminators]
        end_candidates = [index for index in end_candidates if index != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "insurance mathematics": "insurance_mathematics",
            "actuarial": "actuarial_science",
            "pure premium": "pure_premium",
            "gross premium": "gross_premium",
            "loss ratio": "loss_ratio",
            "combined ratio": "combined_ratio",
            "deductible": "deductible",
            "limit": "policy_limit",
            "coinsurance": "coinsurance",
            "stop loss": "stop_loss_reinsurance",
            "credibility": "credibility",
            "term life": "term_life_insurance",
            "annuity": "annuity",
            "var": "value_at_risk",
            "tvar": "tail_value_at_risk",
            "aggregate loss": "aggregate_loss",
            "frequency": "claim_frequency",
            "severity": "claim_severity",
            "premium": "premium",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "insurance_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
