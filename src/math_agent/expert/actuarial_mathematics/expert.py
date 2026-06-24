"""Actuarial Mathematics Expert Agent.

Complete actuarial reasoning subsystem for:
- present value
- future value
- discounting
- annuities
- perpetuities
- survival and mortality
- life insurance premium
- pure premium
- loaded premium
- loss ratio
- reserves
- force of interest
- effective interest conversion
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ActuarialProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ActuarialAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ActuarialMathematicsExpert(ExpertModule):
    name = "actuarial_mathematics"
    description = (
        "Actuarial mathematics expert for present value, future value, annuities, "
        "premiums, reserves, mortality, survival, insurance pricing, loss ratios, "
        "risk loading, and interest-rate conversion."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "present value of 1000 after 5 years at 4%",
            "future value of 1000 for 5 years at 4%",
            "discount factor at 5%",
            "annuity immediate payment 500 for 10 years at 3%",
            "annuity due payment 500 for 10 years at 3%",
            "perpetuity payment 100 at 5%",
            "survival probability q 0.01 for 5 years",
            "mortality probability q 0.01 for 5 years",
            "life insurance premium benefit 100000 q 0.002 i 0.04",
            "pure premium expected claim 50000 frequency 0.02",
            "loaded premium pure premium 200 loading 25%",
            "loss ratio claims 800000 premiums 1000000",
            "reserve benefit 100000 premium 1200 after 3 years at 4% q 0.01",
            "force of interest for effective rate 5%",
            "effective interest from force 0.04879",
            "life expectancy q 0.01",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "actuarial",
            "annuity",
            "premium",
            "reserve",
            "survival",
            "mortality",
            "life insurance",
            "present value",
            "future value",
            "discount",
            "benefit",
            "claim",
            "loss ratio",
            "pure premium",
            "loaded premium",
            "perpetuity",
            "force of interest",
            "life expectancy",
        )

        if any(term in q for term in terms):
            return 0.95

        if re.search(r"\b(q\s*=|i\s*=|interest|mortality rate|benefit|premium)\b", q):
            return 0.75

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "force of interest"):
            return ActuarialProblem(
                kind="force_of_interest",
                raw_query=raw,
                data={"interest": self._extract_rate(q)},
            ).__dict__

        if self._mentions(q, "effective interest from force", "effective rate from force"):
            return ActuarialProblem(
                kind="effective_interest_from_force",
                raw_query=raw,
                data={"force": self._extract_number_after(q, ("force", "delta", "is", "="))},
            ).__dict__

        if self._mentions(q, "future value", "accumulated value"):
            return ActuarialProblem(
                kind="future_value",
                raw_query=raw,
                data={
                    "amount": self._extract_number_after(q, ("of", "amount", "value", "is", "=")),
                    "years": self._extract_int_after(q, ("after", "in", "for", "years"), default=1),
                    "interest": self._extract_rate(q),
                },
            ).__dict__

        if self._mentions(q, "present value"):
            return ActuarialProblem(
                kind="present_value",
                raw_query=raw,
                data={
                    "amount": self._extract_number_after(q, ("of", "amount", "value", "is", "=")),
                    "years": self._extract_int_after(q, ("after", "in", "for", "years"), default=1),
                    "interest": self._extract_rate(q),
                },
            ).__dict__

        if self._mentions(q, "discount factor"):
            return ActuarialProblem(
                kind="discount_factor",
                raw_query=raw,
                data={"interest": self._extract_rate(q)},
            ).__dict__

        if self._mentions(q, "annuity due", "annuity-due"):
            return ActuarialProblem(
                kind="annuity_due_present_value",
                raw_query=raw,
                data={
                    "payment": self._extract_number_after(q, ("payment", "payment of", "pmt", "is", "=")),
                    "years": self._extract_int_after(q, ("for", "years", "year", "over"), default=1),
                    "interest": self._extract_rate(q),
                },
            ).__dict__

        if self._mentions(q, "annuity"):
            return ActuarialProblem(
                kind="annuity_immediate_present_value",
                raw_query=raw,
                data={
                    "payment": self._extract_number_after(q, ("payment", "payment of", "pmt", "is", "=")),
                    "years": self._extract_int_after(q, ("for", "years", "year", "over"), default=1),
                    "interest": self._extract_rate(q),
                },
            ).__dict__

        if self._mentions(q, "perpetuity"):
            return ActuarialProblem(
                kind="perpetuity_present_value",
                raw_query=raw,
                data={
                    "payment": self._extract_number_after(q, ("payment", "payment of", "pmt", "is", "=")),
                    "interest": self._extract_rate(q),
                },
            ).__dict__

        if self._mentions(q, "mortality probability"):
            return ActuarialProblem(
                kind="mortality_probability",
                raw_query=raw,
                data={
                    "q": self._extract_rate_value(q, "q"),
                    "years": self._extract_int_after(q, ("for", "over", "years", "year"), default=1),
                },
            ).__dict__

        if self._mentions(q, "survival probability", "survival"):
            return ActuarialProblem(
                kind="survival_probability",
                raw_query=raw,
                data={
                    "q": self._extract_rate_value(q, "q"),
                    "years": self._extract_int_after(q, ("for", "over", "years", "year"), default=1),
                },
            ).__dict__

        if self._mentions(q, "life expectancy"):
            return ActuarialProblem(
                kind="life_expectancy_constant_q",
                raw_query=raw,
                data={"q": self._extract_rate_value(q, "q")},
            ).__dict__

        if self._mentions(q, "loaded premium"):
            return ActuarialProblem(
                kind="loaded_premium",
                raw_query=raw,
                data={
                    "pure_premium": self._extract_number_after(q, ("pure premium", "premium", "is", "=")),
                    "loading": self._extract_rate_after(q, ("loading", "load", "margin")),
                },
            ).__dict__

        if self._mentions(q, "pure premium"):
            return ActuarialProblem(
                kind="pure_premium",
                raw_query=raw,
                data={
                    "expected_claim": self._extract_number_after(
                        q, ("expected claim", "claim", "benefit", "severity", "is", "=")
                    ),
                    "frequency": self._extract_number_after(
                        q, ("frequency", "claim frequency", "probability", "q", "is", "=")
                    ),
                },
            ).__dict__

        if self._mentions(q, "loss ratio"):
            return ActuarialProblem(
                kind="loss_ratio",
                raw_query=raw,
                data={
                    "claims": self._extract_number_after(q, ("claims", "losses", "is", "=")),
                    "premiums": self._extract_number_after(
                        q, ("premiums", "premium", "written premium", "earned premium", "is", "=")
                    ),
                },
            ).__dict__

        if self._mentions(q, "reserve"):
            return ActuarialProblem(
                kind="prospective_reserve",
                raw_query=raw,
                data={
                    "benefit": self._extract_number_after(q, ("benefit", "sum insured", "coverage", "insured", "is", "=")),
                    "premium": self._extract_number_after(q, ("premium", "payment", "is", "=")),
                    "years": self._extract_int_after(q, ("after", "in", "for"), default=1),
                    "q": self._extract_rate_value(q, "q"),
                    "interest": self._extract_rate(q),
                },
            ).__dict__

        if self._mentions(q, "life insurance", "insurance premium", "premium"):
            return ActuarialProblem(
                kind="single_period_life_insurance_premium",
                raw_query=raw,
                data={
                    "benefit": self._extract_number_after(q, ("benefit", "sum insured", "coverage", "insured", "is", "=")),
                    "q": self._extract_rate_value(q, "q"),
                    "interest": self._extract_rate_value(q, "i"),
                },
            ).__dict__

        if self._mentions(q, "mortality"):
            return ActuarialProblem(
                kind="survival_probability",
                raw_query=raw,
                data={
                    "q": self._extract_rate_value(q, "q"),
                    "years": self._extract_int_after(q, ("for", "over", "years", "year"), default=1),
                },
            ).__dict__

        raise ValueError("Could not parse actuarial query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "present_value": self._solve_present_value,
            "future_value": self._solve_future_value,
            "discount_factor": self._solve_discount_factor,
            "annuity_immediate_present_value": self._solve_annuity_immediate,
            "annuity_due_present_value": self._solve_annuity_due,
            "perpetuity_present_value": self._solve_perpetuity,
            "single_period_life_insurance_premium": self._solve_single_period_life_insurance_premium,
            "loaded_premium": self._solve_loaded_premium,
            "pure_premium": self._solve_pure_premium,
            "loss_ratio": self._solve_loss_ratio,
            "survival_probability": self._solve_survival_probability,
            "mortality_probability": self._solve_mortality_probability,
            "life_expectancy_constant_q": self._solve_life_expectancy_constant_q,
            "prospective_reserve": self._solve_prospective_reserve,
            "force_of_interest": self._solve_force_of_interest,
            "effective_interest_from_force": self._solve_effective_interest_from_force,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown actuarial kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ActuarialAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            ok = self._close(answer.result[key], value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ActuarialAnswer):
            return f"Actuarial result: {answer}"

        lines = [
            "Actuarial Mathematics Expert Decision",
            "--------------------------------------",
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
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_present_value(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        amount = self._nonnegative(p.data["amount"], "amount")
        years = self._nonnegative(p.data["years"], "years")
        i = self._rate(p.data["interest"], "interest")
        v = self._discount_factor(i)
        pv = amount * (v**years)

        answer = ActuarialAnswer(
            topic="present_value",
            conclusion="Discounted the future cash flow to today.",
            result={"present_value": pv, "discount_factor": v},
            assumptions=["Interest rate is an effective annual rate.", "Cash flow occurs at the end of the stated period."],
            checks=[f"PV = {amount} * ({v})^{years} = {pv}"],
            confidence=0.99,
            next_steps=["Ask for future value, annuity value, or reserve."],
        )
        return answer, [Step("Apply present value discounting", f"PV = amount/(1+i)^t = {pv}")]

    def _solve_future_value(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        amount = self._nonnegative(p.data["amount"], "amount")
        years = self._nonnegative(p.data["years"], "years")
        i = self._rate(p.data["interest"], "interest")
        fv = amount * ((1 + i) ** years)

        answer = ActuarialAnswer(
            topic="future_value",
            conclusion="Accumulated the amount forward with compound interest.",
            result={"future_value": fv},
            assumptions=["Interest rate is effective annual.", "Annual compounding is assumed."],
            checks=[f"FV = {amount} * (1 + {i})^{years} = {fv}"],
            confidence=0.99,
            next_steps=["Ask for present value or force of interest."],
        )
        return answer, [Step("Apply compound accumulation", f"FV = amount(1+i)^t = {fv}")]

    def _solve_discount_factor(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        i = self._rate(p.data["interest"], "interest")
        v = self._discount_factor(i)

        answer = ActuarialAnswer(
            topic="discount_factor",
            conclusion="Computed the one-period discount factor.",
            result={"discount_factor": v},
            assumptions=["Interest is effective per period."],
            checks=[f"v = 1/(1+{i}) = {v}"],
            confidence=0.99,
            next_steps=["Ask for present value using v^t."],
        )
        return answer, [Step("Compute discount factor", f"v = 1/(1+i) = {v}")]

    def _solve_annuity_immediate(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        payment = self._nonnegative(p.data["payment"], "payment")
        years = int(self._nonnegative(p.data["years"], "years"))
        i = self._rate(p.data["interest"], "interest")
        v = self._discount_factor(i)

        pv = payment * years if i == 0 else payment * (1 - v**years) / i

        answer = ActuarialAnswer(
            topic="annuity_immediate",
            conclusion="Calculated present value of an annuity-immediate.",
            result={"present_value": pv, "discount_factor": v},
            assumptions=["Payments are level.", "Payments occur at the end of each period."],
            checks=[f"a-angle-n = (1 - v^n)/i with n={years}, i={i}"],
            confidence=0.98,
            next_steps=["Ask for annuity-due or life-contingent annuity."],
        )
        return answer, [Step("Use annuity-immediate formula", f"PV = PMT(1-v^n)/i = {pv}")]

    def _solve_annuity_due(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        payment = self._nonnegative(p.data["payment"], "payment")
        years = int(self._nonnegative(p.data["years"], "years"))
        i = self._rate(p.data["interest"], "interest")
        v = self._discount_factor(i)

        pv = payment * years if i == 0 else payment * ((1 - v**years) / i) * (1 + i)

        answer = ActuarialAnswer(
            topic="annuity_due",
            conclusion="Calculated present value of an annuity-due.",
            result={"present_value": pv, "discount_factor": v},
            assumptions=["Payments are level.", "Payments occur at the beginning of each period."],
            checks=["Annuity-due equals annuity-immediate multiplied by (1+i)."],
            confidence=0.98,
            next_steps=["Ask for annuity-immediate comparison."],
        )
        return answer, [Step("Use annuity-due formula", f"PV_due = PMT * a_n * (1+i) = {pv}")]

    def _solve_perpetuity(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        payment = self._nonnegative(p.data["payment"], "payment")
        i = self._rate(p.data["interest"], "interest")
        if i <= 0:
            raise ValueError("Perpetuity requires positive interest rate.")

        pv = payment / i

        answer = ActuarialAnswer(
            topic="perpetuity",
            conclusion="Calculated present value of a level perpetuity-immediate.",
            result={"present_value": pv},
            assumptions=["Payments continue forever.", "Payments occur at period end.", "Interest rate is positive."],
            checks=[f"PV = {payment}/{i} = {pv}"],
            confidence=0.98,
            next_steps=["Ask for perpetuity-due or growing perpetuity."],
        )
        return answer, [Step("Use perpetuity formula", f"PV = PMT/i = {pv}")]

    def _solve_single_period_life_insurance_premium(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        benefit = self._nonnegative(p.data["benefit"], "benefit")
        q_rate = self._probability(p.data["q"], "mortality q")
        i = self._rate(p.data["interest"], "interest")
        v = self._discount_factor(i)
        premium = benefit * q_rate * v

        answer = ActuarialAnswer(
            topic="single_net_premium",
            conclusion="Estimated a single net premium from expected present value of benefit.",
            result={"premium": premium, "epv_benefit": premium, "survival_probability": 1 - q_rate},
            assumptions=["One-period death benefit.", "No expenses.", "No profit loading.", "Mortality q applies for one period."],
            checks=[f"Premium = benefit * q * v = {benefit} * {q_rate} * {v}"],
            confidence=0.92,
            next_steps=["Ask for loaded premium or multi-period reserve."],
        )
        return answer, [Step("Calculate expected present value of benefit", f"EPV = B*q*v = {premium}")]

    def _solve_loaded_premium(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        pure_premium = self._nonnegative(p.data["pure_premium"], "pure premium")
        loading = self._rate(p.data["loading"], "loading")
        loaded = pure_premium * (1 + loading)

        answer = ActuarialAnswer(
            topic="loaded_premium",
            conclusion="Applied multiplicative risk/expense loading to pure premium.",
            result={"loaded_premium": loaded},
            assumptions=["Loading is applied as pure premium times (1 + loading)."],
            checks=[f"Loaded premium = {pure_premium} * (1 + {loading}) = {loaded}"],
            confidence=0.97,
            next_steps=["Ask for loss ratio or expense loading split."],
        )
        return answer, [Step("Apply loading", f"Loaded premium = pure premium(1+loading) = {loaded}")]

    def _solve_pure_premium(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        expected_claim = self._nonnegative(p.data["expected_claim"], "expected claim")
        frequency = self._probability(p.data["frequency"], "claim frequency")
        pure = expected_claim * frequency

        answer = ActuarialAnswer(
            topic="pure_premium",
            conclusion="Computed pure premium as expected severity times claim frequency.",
            result={"pure_premium": pure},
            assumptions=["Expected claim amount is severity.", "Frequency is claim probability or expected claim count."],
            checks=[f"Pure premium = {expected_claim} * {frequency} = {pure}"],
            confidence=0.96,
            next_steps=["Ask for loaded premium using expense/profit margin."],
        )
        return answer, [Step("Compute expected loss cost", f"Pure premium = severity * frequency = {pure}")]

    def _solve_loss_ratio(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        claims = self._nonnegative(p.data["claims"], "claims")
        premiums = self._positive(p.data["premiums"], "premiums")
        ratio = claims / premiums

        answer = ActuarialAnswer(
            topic="loss_ratio",
            conclusion="Calculated loss ratio as claims divided by premiums.",
            result={"loss_ratio": ratio, "percentage": ratio * 100},
            assumptions=["Claims and premiums are measured over the same period."],
            checks=[f"Loss ratio = {claims}/{premiums} = {ratio}"],
            confidence=0.99,
            next_steps=["Ask for combined ratio with expenses."],
        )
        return answer, [Step("Compute loss ratio", f"Loss ratio = claims/premiums = {ratio}")]

    def _solve_survival_probability(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        q_rate = self._probability(p.data["q"], "mortality q")
        years = int(self._nonnegative(p.data["years"], "years"))
        survival = (1 - q_rate) ** years

        answer = ActuarialAnswer(
            topic="survival_probability",
            conclusion="Computed survival probability under constant annual mortality.",
            result={"survival_probability": survival},
            assumptions=["Mortality q is constant.", "Annual periods are independent."],
            checks=[f"Survival = (1 - {q_rate})^{years} = {survival}"],
            confidence=0.95,
            next_steps=["Ask for mortality probability or life expectancy."],
        )
        return answer, [Step("Apply repeated survival", f"p = (1-q)^n = {survival}")]

    def _solve_mortality_probability(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        q_rate = self._probability(p.data["q"], "mortality q")
        years = int(self._nonnegative(p.data["years"], "years"))
        mortality = 1 - ((1 - q_rate) ** years)

        answer = ActuarialAnswer(
            topic="mortality_probability",
            conclusion="Computed probability of death within the period.",
            result={"mortality_probability": mortality},
            assumptions=["Mortality q is constant.", "Annual periods are independent."],
            checks=[f"Mortality = 1 - (1 - {q_rate})^{years} = {mortality}"],
            confidence=0.95,
            next_steps=["Ask for survival probability or insurance EPV."],
        )
        return answer, [Step("Calculate complement of survival", f"q_n = 1 - (1-q)^n = {mortality}")]

    def _solve_life_expectancy_constant_q(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        q_rate = self._probability(p.data["q"], "mortality q")
        if q_rate == 0:
            raise ValueError("Constant q of zero gives infinite life expectancy in this simplified model.")

        expectation = 1 / q_rate

        answer = ActuarialAnswer(
            topic="life_expectancy",
            conclusion="Estimated life expectancy using a simplified geometric lifetime model.",
            result={"life_expectancy_periods": expectation},
            assumptions=["Mortality q is constant forever.", "This is a simplified discrete model."],
            checks=[f"E[T] = 1/q = 1/{q_rate} = {expectation}"],
            confidence=0.82,
            next_steps=["Use a full life table for professional valuation."],
        )
        return answer, [Step("Use geometric lifetime approximation", f"E[T] = 1/q = {expectation}")]

    def _solve_prospective_reserve(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        benefit = self._nonnegative(p.data["benefit"], "benefit")
        premium = self._nonnegative(p.data["premium"], "premium")
        years = int(self._nonnegative(p.data["years"], "years"))
        q_rate = self._probability(p.data["q"], "mortality q")
        i = self._rate(p.data["interest"], "interest")
        v = self._discount_factor(i)
        survival = (1 - q_rate) ** years

        reserve = benefit * q_rate * (v**years) - premium * survival * (v**years)

        answer = ActuarialAnswer(
            topic="prospective_reserve",
            conclusion="Computed a simplified prospective reserve approximation.",
            result={"reserve": reserve, "discount_factor": v, "survival_probability": survival},
            assumptions=["Simplified reserve model.", "Constant mortality.", "No expenses.", "No surrender value."],
            checks=["Reserve = discounted expected benefit minus discounted expected premium."],
            confidence=0.90,
            next_steps=["Ask for a full multi-period reserve recursion."],
        )
        return answer, [Step("Compare future obligations and premiums", f"Reserve = B*q*v^t - P*p*v^t = {reserve}")]

    def _solve_force_of_interest(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        i = self._rate(p.data["interest"], "interest")
        delta = math.log(1 + i)

        answer = ActuarialAnswer(
            topic="force_of_interest",
            conclusion="Converted effective annual interest to force of interest.",
            result={"force_of_interest": delta},
            assumptions=["Effective annual interest rate is used."],
            checks=[f"δ = ln(1 + {i}) = {delta}"],
            confidence=0.99,
            next_steps=["Ask for effective rate from force of interest."],
        )
        return answer, [Step("Use force of interest conversion", f"δ = ln(1+i) = {delta}")]

    def _solve_effective_interest_from_force(self, p: ActuarialProblem) -> tuple[ActuarialAnswer, list[Step]]:
        delta = p.data["force"]
        i = math.exp(delta) - 1

        answer = ActuarialAnswer(
            topic="effective_interest",
            conclusion="Converted force of interest to effective annual interest.",
            result={"effective_interest": i},
            assumptions=["Force of interest is constant over one year."],
            checks=[f"i = e^{delta} - 1 = {i}"],
            confidence=0.99,
            next_steps=["Ask for present value using this effective rate."],
        )
        return answer, [Step("Invert force of interest", f"i = exp(δ)-1 = {i}")]

    def _expected_value(self, p: ActuarialProblem) -> dict[str, Any]:
        data = p.data

        if p.kind == "present_value":
            return {"key": "present_value", "value": data["amount"] * (self._discount_factor(data["interest"]) ** data["years"])}

        if p.kind == "future_value":
            return {"key": "future_value", "value": data["amount"] * ((1 + data["interest"]) ** data["years"])}

        if p.kind == "discount_factor":
            return {"key": "discount_factor", "value": self._discount_factor(data["interest"])}

        if p.kind == "annuity_immediate_present_value":
            i = data["interest"]
            v = self._discount_factor(i)
            value = data["payment"] * data["years"] if i == 0 else data["payment"] * (1 - v**data["years"]) / i
            return {"key": "present_value", "value": value}

        if p.kind == "annuity_due_present_value":
            i = data["interest"]
            v = self._discount_factor(i)
            value = data["payment"] * data["years"] if i == 0 else data["payment"] * ((1 - v**data["years"]) / i) * (1 + i)
            return {"key": "present_value", "value": value}

        if p.kind == "perpetuity_present_value":
            return {"key": "present_value", "value": data["payment"] / data["interest"]}

        if p.kind == "single_period_life_insurance_premium":
            return {"key": "premium", "value": data["benefit"] * data["q"] * self._discount_factor(data["interest"])}

        if p.kind == "loaded_premium":
            return {"key": "loaded_premium", "value": data["pure_premium"] * (1 + data["loading"])}

        if p.kind == "pure_premium":
            return {"key": "pure_premium", "value": data["expected_claim"] * data["frequency"]}

        if p.kind == "loss_ratio":
            return {"key": "loss_ratio", "value": data["claims"] / data["premiums"]}

        if p.kind == "survival_probability":
            return {"key": "survival_probability", "value": (1 - data["q"]) ** data["years"]}

        if p.kind == "mortality_probability":
            return {"key": "mortality_probability", "value": 1 - ((1 - data["q"]) ** data["years"])}

        if p.kind == "life_expectancy_constant_q":
            return {"key": "life_expectancy_periods", "value": 1 / data["q"]}

        if p.kind == "prospective_reserve":
            v = self._discount_factor(data["interest"])
            survival = (1 - data["q"]) ** data["years"]
            value = data["benefit"] * data["q"] * (v**data["years"]) - data["premium"] * survival * (v**data["years"])
            return {"key": "reserve", "value": value}

        if p.kind == "force_of_interest":
            return {"key": "force_of_interest", "value": math.log(1 + data["interest"])}

        if p.kind == "effective_interest_from_force":
            return {"key": "effective_interest", "value": math.exp(data["force"]) - 1}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _coerce(self, problem: dict[str, Any]) -> ActuarialProblem:
        if isinstance(problem, ActuarialProblem):
            return problem
        return ActuarialProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("δ", " delta ").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _discount_factor(interest: float) -> float:
        return 1 / (1 + interest)

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _nonnegative(value: float, name: str) -> float:
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")
        return value

    @staticmethod
    def _rate(value: float, name: str) -> float:
        if value < -1:
            raise ValueError(f"{name} cannot be below -100%.")
        return value

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...]) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            escaped = re.escape(anchor)
            patterns = [
                rf"{escaped}\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)",
                rf"(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*{escaped}",
            ]
            for pattern in patterns:
                match = re.search(pattern, query)
                if match:
                    return float(match.group(1))

        numbers = re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)
        if numbers:
            return float(numbers[0])

        raise ValueError("Could not find a numeric value in the actuarial query.")

    @staticmethod
    def _extract_int_after(query: str, anchors: tuple[str, ...], default: int = 1) -> int:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"{re.escape(anchor)}\s*(?:=|is|of|:)?\s*(\d+)"
            match = re.search(pattern, query)
            if match:
                return int(match.group(1))

        match = re.search(r"\bfor\s+(\d+)\s+years?\b", query)
        if match:
            return int(match.group(1))

        return default

    @staticmethod
    def _extract_rate(query: str) -> float:
        patterns = [
            r"(?:interest|rate|i)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)%",
            r"(-?\d+(?:\.\d+)?)%\s*(?:interest|rate)?",
            r"(?:interest|rate|i)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
        ]

        for pattern in patterns:
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return value / 100.0 if abs(value) > 1 else value

        return 0.0

    @staticmethod
    def _extract_rate_after(query: str, anchors: tuple[str, ...]) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            escaped = re.escape(anchor)
            patterns = [
                rf"{escaped}\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)%",
                rf"{escaped}\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
            ]
            for pattern in patterns:
                match = re.search(pattern, query)
                if match:
                    value = float(match.group(1))
                    return value / 100.0 if abs(value) > 1 else value

        return 0.0

    @staticmethod
    def _extract_rate_value(query: str, label: str) -> float:
        patterns = [
            rf"{re.escape(label)}\s*(?:=|is|of|:)?\s*(\d+(?:\.\d+)?)%",
            rf"{re.escape(label)}\s*(?:=|is|of|:)?\s*(\d+(?:\.\d+)?)",
            rf"{re.escape(label)}\s+(\d+(?:\.\d+)?)",
        ]

        for pattern in patterns:
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return value / 100.0 if "%" in match.group(0) else value

        return 0.0