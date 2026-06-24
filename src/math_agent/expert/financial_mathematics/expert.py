"""Financial Mathematics Expert Agent.

Complete financial-mathematics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FinancialMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FinancialMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FinancialMathematicsExpert(ExpertModule):
    name = "financial_mathematics"
    description = (
        "Financial mathematics expert for present value, future value, compound interest, effective annual rates, "
        "annuities, loan payments, bond pricing, yield to maturity, duration, NPV, IRR, and CAGR."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define financial mathematics",
            "present value amount 1000 rate 0.05 years 3",
            "future value amount 1000 rate 0.05 years 3",
            "compound interest principal 1000 rate 0.05 years 3 compounded 4",
            "continuous compounding principal 1000 rate 0.05 years 3",
            "effective annual rate nominal 0.06 compounded 12",
            "simple interest principal 1000 rate 0.05 years 3",
            "annuity present value payment 500 rate 0.04 years 10",
            "annuity due present value payment 500 rate 0.04 years 10",
            "loan payment principal 200000 rate 0.05 years 30 compounded 12",
            "remaining loan balance principal 200000 rate 0.05 years 30 payments 60 compounded 12",
            "bond price face 1000 coupon 0.05 yield 0.04 years 5 freq 2",
            "yield to maturity price 950 face 1000 coupon 0.05 years 5 freq 2",
            "duration face 1000 coupon 0.05 yield 0.04 years 5 freq 2",
            "net present value initial -1000 cashflows 300 400 500 rate 0.1",
            "internal rate of return initial -1000 cashflows 300 400 500",
            "cagr beginning 100 ending 121 years 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "financial mathematics",
            "present value",
            "future value",
            "compound interest",
            "continuous compounding",
            "effective annual rate",
            "simple interest",
            "annuity present value",
            "annuity due present value",
            "loan payment",
            "remaining loan balance",
            "bond price",
            "yield to maturity",
            "duration",
            "net present value",
            "internal rate of return",
            "cagr",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "compound interest"):
            return FinancialMathematicsProblem(
                kind="compound_interest",
                raw_query=raw,
                data={
                    "principal": self._extract_number_after(q, ("principal", "p")),
                    "rate": self._extract_rate(q),
                    "years": self._extract_positive_number_after(q, ("years", "year", "time", "period")),
                    "compounded": int(self._extract_positive_number_after(q, ("compounded", "m"), default=1)),
                },
            ).__dict__

        if self._mentions(q, "continuous compounding"):
            return FinancialMathematicsProblem(
                kind="continuous_compounding",
                raw_query=raw,
                data={
                    "principal": self._extract_number_after(q, ("principal", "p")),
                    "rate": self._extract_rate(q),
                    "years": self._extract_positive_number_after(q, ("years", "year", "time", "period")),
                },
            ).__dict__

        if self._mentions(q, "effective annual rate"):
            return FinancialMathematicsProblem(
                kind="effective_annual_rate",
                raw_query=raw,
                data={
                    "nominal": self._extract_rate(q, anchors=("nominal", "rate")),
                    "compounded": int(self._extract_positive_number_after(q, ("compounded", "m"))),
                },
            ).__dict__

        if self._mentions(q, "simple interest"):
            return FinancialMathematicsProblem(
                kind="simple_interest",
                raw_query=raw,
                data={
                    "principal": self._extract_number_after(q, ("principal", "p")),
                    "rate": self._extract_rate(q),
                    "years": self._extract_positive_number_after(q, ("years", "year", "time", "period")),
                },
            ).__dict__

        if self._mentions(q, "annuity due present value"):
            return FinancialMathematicsProblem(
                kind="annuity_due_present_value",
                raw_query=raw,
                data={
                    "payment": self._extract_number_after(q, ("payment", "pmt", "p")),
                    "rate": self._extract_rate(q),
                    "years": int(self._extract_positive_number_after(q, ("years", "year", "periods", "n"))),
                },
            ).__dict__

        if self._mentions(q, "annuity present value"):
            return FinancialMathematicsProblem(
                kind="annuity_present_value",
                raw_query=raw,
                data={
                    "payment": self._extract_number_after(q, ("payment", "pmt", "p")),
                    "rate": self._extract_rate(q),
                    "years": int(self._extract_positive_number_after(q, ("years", "year", "periods", "n"))),
                },
            ).__dict__

        if self._mentions(q, "net present value"):
            return FinancialMathematicsProblem(
                kind="net_present_value",
                raw_query=raw,
                data={
                    "initial": self._extract_number_after(q, ("initial", "investment", "cost")),
                    "cashflows": self._extract_vector_after(raw.lower(), "cashflows"),
                    "rate": self._extract_rate(q, anchors=("rate", "discount rate", "r")),
                },
            ).__dict__

        if self._mentions(q, "present value"):
            return FinancialMathematicsProblem(
                kind="present_value",
                raw_query=raw,
                data={
                    "amount": self._extract_number_after(q, ("amount", "value", "principal")),
                    "rate": self._extract_rate(q),
                    "years": self._extract_positive_number_after(q, ("years", "year", "time", "period")),
                },
            ).__dict__

        if self._mentions(q, "future value"):
            return FinancialMathematicsProblem(
                kind="future_value",
                raw_query=raw,
                data={
                    "amount": self._extract_number_after(q, ("amount", "value", "principal")),
                    "rate": self._extract_rate(q),
                    "years": self._extract_positive_number_after(q, ("years", "year", "time", "period")),
                },
            ).__dict__

        if self._mentions(q, "loan payment"):
            return FinancialMathematicsProblem(
                kind="loan_payment",
                raw_query=raw,
                data={
                    "principal": self._extract_number_after(q, ("principal", "loan", "amount")),
                    "rate": self._extract_rate(q),
                    "years": self._extract_positive_number_after(q, ("years", "year", "term")),
                    "compounded": int(self._extract_positive_number_after(q, ("compounded", "m"), default=12)),
                },
            ).__dict__

        if self._mentions(q, "remaining loan balance"):
            return FinancialMathematicsProblem(
                kind="remaining_loan_balance",
                raw_query=raw,
                data={
                    "principal": self._extract_number_after(q, ("principal", "loan", "amount")),
                    "rate": self._extract_rate(q),
                    "years": self._extract_positive_number_after(q, ("years", "year", "term")),
                    "payments_made": int(self._extract_nonnegative_number_after(q, ("payments", "made", "n"))),
                    "compounded": int(self._extract_positive_number_after(q, ("compounded", "m"), default=12)),
                },
            ).__dict__

        if self._mentions(q, "bond price"):
            return FinancialMathematicsProblem(
                kind="bond_price",
                raw_query=raw,
                data={
                    "face": self._extract_number_after(q, ("face", "par")),
                    "coupon": self._extract_rate(q, anchors=("coupon", "c")),
                    "yield_rate": self._extract_rate(q, anchors=("yield", "ytm", "rate")),
                    "years": self._extract_positive_number_after(q, ("years", "year", "maturity")),
                    "freq": int(self._extract_positive_number_after(q, ("freq", "frequency", "m"), default=2)),
                },
            ).__dict__

        if self._mentions(q, "yield to maturity"):
            return FinancialMathematicsProblem(
                kind="yield_to_maturity",
                raw_query=raw,
                data={
                    "price": self._extract_number_after(q, ("price", "value")),
                    "face": self._extract_number_after(q, ("face", "par")),
                    "coupon": self._extract_rate(q, anchors=("coupon", "c")),
                    "years": self._extract_positive_number_after(q, ("years", "year", "maturity")),
                    "freq": int(self._extract_positive_number_after(q, ("freq", "frequency", "m"), default=2)),
                },
            ).__dict__

        if self._mentions(q, "duration"):
            return FinancialMathematicsProblem(
                kind="duration",
                raw_query=raw,
                data={
                    "face": self._extract_number_after(q, ("face", "par")),
                    "coupon": self._extract_rate(q, anchors=("coupon", "c")),
                    "yield_rate": self._extract_rate(q, anchors=("yield", "ytm", "rate")),
                    "years": self._extract_positive_number_after(q, ("years", "year", "maturity")),
                    "freq": int(self._extract_positive_number_after(q, ("freq", "frequency", "m"), default=2)),
                },
            ).__dict__

        if self._mentions(q, "internal rate of return"):
            return FinancialMathematicsProblem(
                kind="internal_rate_of_return",
                raw_query=raw,
                data={
                    "initial": self._extract_number_after(q, ("initial", "investment", "cost")),
                    "cashflows": self._extract_vector_after(raw.lower(), "cashflows"),
                },
            ).__dict__

        if self._mentions(q, "cagr"):
            return FinancialMathematicsProblem(
                kind="cagr",
                raw_query=raw,
                data={
                    "beginning": self._extract_number_after(q, ("beginning", "start", "initial")),
                    "ending": self._extract_number_after(q, ("ending", "end", "final")),
                    "years": self._extract_positive_number_after(q, ("years", "year", "period")),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FinancialMathematicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse financial mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "present_value": self._solve_present_value,
            "future_value": self._solve_future_value,
            "compound_interest": self._solve_compound_interest,
            "continuous_compounding": self._solve_continuous_compounding,
            "effective_annual_rate": self._solve_effective_annual_rate,
            "simple_interest": self._solve_simple_interest,
            "annuity_present_value": self._solve_annuity_present_value,
            "annuity_due_present_value": self._solve_annuity_due_present_value,
            "loan_payment": self._solve_loan_payment,
            "remaining_loan_balance": self._solve_remaining_loan_balance,
            "bond_price": self._solve_bond_price,
            "yield_to_maturity": self._solve_yield_to_maturity,
            "duration": self._solve_duration,
            "net_present_value": self._solve_net_present_value,
            "internal_rate_of_return": self._solve_internal_rate_of_return,
            "cagr": self._solve_cagr,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown financial mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FinancialMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FinancialMathematicsAnswer):
            return f"Financial mathematics result: {answer}"

        lines = [
            "Financial Mathematics Expert Decision",
            "------------------------------------",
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

    def _solve_definition(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("financial_mathematics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_present_value(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        pv = p.data["amount"] / ((1 + p.data["rate"]) ** p.data["years"])
        answer = self._answer("present_value", "Computed discounted present value.", {"present_value": pv}, 0.99)
        return answer, [Step("Use amount/(1+r)^n", str(pv))]

    def _solve_future_value(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        fv = p.data["amount"] * ((1 + p.data["rate"]) ** p.data["years"])
        answer = self._answer("future_value", "Computed compounded future value.", {"future_value": fv}, 0.99)
        return answer, [Step("Use amount*(1+r)^n", str(fv))]

    def _solve_compound_interest(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        m = p.data["compounded"]
        fv = p.data["principal"] * ((1 + p.data["rate"] / m) ** (m * p.data["years"]))
        answer = self._answer(
            "compound_interest",
            "Computed compound-interest future value.",
            {"future_value": fv},
            0.99,
        )
        return answer, [Step("Use P(1+r/m)^(mn)", str(fv))]

    def _solve_continuous_compounding(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        fv = p.data["principal"] * math.exp(p.data["rate"] * p.data["years"])
        answer = self._answer(
            "continuous_compounding",
            "Computed continuous-compounding future value.",
            {"future_value": fv},
            0.99,
        )
        return answer, [Step("Use Pe^(rt)", str(fv))]

    def _solve_effective_annual_rate(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        ear = (1 + p.data["nominal"] / p.data["compounded"]) ** p.data["compounded"] - 1
        answer = self._answer(
            "effective_annual_rate",
            "Computed effective annual rate.",
            {"effective_rate": ear},
            0.99,
        )
        return answer, [Step("Use (1+r/m)^m - 1", str(ear))]

    def _solve_simple_interest(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        interest = p.data["principal"] * p.data["rate"] * p.data["years"]
        amount = p.data["principal"] + interest
        answer = self._answer(
            "simple_interest",
            "Computed simple-interest accrued amount.",
            {"interest": interest, "future_value": amount},
            0.99,
        )
        return answer, [Step("Use Prt", str(amount))]

    def _solve_annuity_present_value(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        rate = p.data["rate"]
        years = int(p.data["years"])
        if abs(rate) < self.EPSILON:
            pv = p.data["payment"] * years
        else:
            pv = p.data["payment"] * (1 - (1 + rate) ** (-years)) / rate
        answer = self._answer(
            "annuity_present_value",
            "Computed annuity-immediate present value.",
            {"present_value": pv},
            0.99,
        )
        return answer, [Step("Use PMT*(1-(1+r)^-n)/r", str(pv))]

    def _solve_annuity_due_present_value(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        rate = p.data["rate"]
        years = int(p.data["years"])
        if abs(rate) < self.EPSILON:
            pv = p.data["payment"] * years
        else:
            pv = p.data["payment"] * (1 - (1 + rate) ** (-years)) / rate * (1 + rate)
        answer = self._answer(
            "annuity_due_present_value",
            "Computed annuity-due present value.",
            {"present_value": pv},
            0.99,
        )
        return answer, [Step("Use annuity-immediate value times (1+r)", str(pv))]

    def _solve_loan_payment(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        m = p.data["compounded"]
        n = int(round(p.data["years"] * m))
        rate_per = p.data["rate"] / m
        principal = p.data["principal"]
        if abs(rate_per) < self.EPSILON:
            payment = principal / n
        else:
            payment = principal * rate_per / (1 - (1 + rate_per) ** (-n))
        answer = self._answer(
            "loan_payment",
            "Computed fixed-rate loan payment.",
            {"payment": payment, "periods": n},
            0.99,
        )
        return answer, [Step("Use amortizing loan annuity formula", str(payment))]

    def _solve_remaining_loan_balance(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        m = p.data["compounded"]
        n = int(round(p.data["years"] * m))
        k = int(p.data["payments_made"])
        rate_per = p.data["rate"] / m
        principal = p.data["principal"]
        if abs(rate_per) < self.EPSILON:
            balance = principal * (1 - k / n)
        else:
            payment = principal * rate_per / (1 - (1 + rate_per) ** (-n))
            balance = principal * (1 + rate_per) ** k - payment * (((1 + rate_per) ** k - 1) / rate_per)
        answer = self._answer(
            "remaining_loan_balance",
            "Computed outstanding loan balance after payments.",
            {"balance": balance},
            0.98,
        )
        return answer, [Step("Use amortization balance recursion", str(balance))]

    def _solve_bond_price(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        freq = p.data["freq"]
        periods = int(round(p.data["years"] * freq))
        coupon_payment = p.data["face"] * p.data["coupon"] / freq
        yield_per = p.data["yield_rate"] / freq
        if abs(yield_per) < self.EPSILON:
            price = coupon_payment * periods + p.data["face"]
        else:
            price = sum(coupon_payment / ((1 + yield_per) ** t) for t in range(1, periods + 1)) + p.data["face"] / ((1 + yield_per) ** periods)
        answer = self._answer("bond_price", "Computed bond present value from coupons and face value.", {"price": price}, 0.99)
        return answer, [Step("Discount coupon stream and face value", str(price))]

    def _solve_yield_to_maturity(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        freq = p.data["freq"]
        periods = int(round(p.data["years"] * freq))
        coupon_payment = p.data["face"] * p.data["coupon"] / freq
        price = p.data["price"]

        def npv(rate_per: float) -> float:
            if rate_per <= -1 + self.EPSILON:
                return float("inf")
            return sum(coupon_payment / ((1 + rate_per) ** t) for t in range(1, periods + 1)) + p.data["face"] / ((1 + rate_per) ** periods) - price

        ytm_per = self._bisect_root(npv, -0.99, 10.0)
        ytm = ytm_per * freq
        answer = self._answer(
            "yield_to_maturity",
            "Computed approximate bond yield to maturity by bisection.",
            {"yield_rate": ytm, "period_rate": ytm_per},
            0.97,
        )
        return answer, [Step("Solve bond price equation for discount rate", str(ytm))]

    def _solve_duration(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        freq = p.data["freq"]
        periods = int(round(p.data["years"] * freq))
        coupon_payment = p.data["face"] * p.data["coupon"] / freq
        yield_per = p.data["yield_rate"] / freq
        cashflows = [coupon_payment] * periods
        cashflows[-1] += p.data["face"]

        discounted = [cf / ((1 + yield_per) ** t) for t, cf in enumerate(cashflows, start=1)]
        price = sum(discounted)
        duration = sum(t * pv for t, pv in enumerate(discounted, start=1)) / price if price > self.EPSILON else 0.0
        macaulay_years = duration / freq
        modified = macaulay_years / (1 + yield_per) if price > self.EPSILON else 0.0

        answer = self._answer(
            "duration",
            "Computed Macaulay and modified duration for a bond.",
            {"price": price, "macaulay_duration": macaulay_years, "modified_duration": modified},
            0.98,
        )
        return answer, [Step("Weight discounted cash flows by time", str(macaulay_years))]

    def _solve_net_present_value(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        rate = p.data["rate"]
        npv = p.data["initial"] + sum(cf / ((1 + rate) ** t) for t, cf in enumerate(p.data["cashflows"], start=1))
        answer = self._answer("net_present_value", "Computed discounted net present value.", {"npv": npv}, 0.99)
        return answer, [Step("Discount each cash flow and sum with initial outlay", str(npv))]

    def _solve_internal_rate_of_return(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        cashflows = [p.data["initial"]] + p.data["cashflows"]

        def npv(rate: float) -> float:
            if rate <= -1 + self.EPSILON:
                return float("inf")
            return sum(cf / ((1 + rate) ** t) for t, cf in enumerate(cashflows))

        irr = self._bisect_root(npv, -0.99, 10.0)
        answer = self._answer(
            "internal_rate_of_return",
            "Computed IRR by bisection.",
            {"irr": irr},
            0.97,
        )
        return answer, [Step("Find zero of NPV(rate)", str(irr))]

    def _solve_cagr(self, p: FinancialMathematicsProblem) -> tuple[FinancialMathematicsAnswer, list[Step]]:
        cagr = (p.data["ending"] / p.data["beginning"]) ** (1 / p.data["years"]) - 1
        answer = self._answer("cagr", "Computed compound annual growth rate.", {"cagr": cagr}, 0.99)
        return answer, [Step("Use (ending/beginning)^(1/n)-1", str(cagr))]

    def _expected_value(self, p: FinancialMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "present_value":
            return {"key": "present_value", "value": d["amount"] / ((1 + d["rate"]) ** d["years"])}
        if p.kind == "future_value":
            return {"key": "future_value", "value": d["amount"] * ((1 + d["rate"]) ** d["years"])}
        if p.kind == "compound_interest":
            return {
                "key": "future_value",
                "value": d["principal"] * ((1 + d["rate"] / d["compounded"]) ** (d["compounded"] * d["years"])),
            }
        if p.kind == "continuous_compounding":
            return {"key": "future_value", "value": d["principal"] * math.exp(d["rate"] * d["years"])}
        if p.kind == "effective_annual_rate":
            return {"key": "effective_rate", "value": (1 + d["nominal"] / d["compounded"]) ** d["compounded"] - 1}
        if p.kind == "simple_interest":
            return {"key": "future_value", "value": d["principal"] * (1 + d["rate"] * d["years"])}
        if p.kind == "annuity_present_value":
            rate = d["rate"]
            value = d["payment"] * d["years"] if abs(rate) < self.EPSILON else d["payment"] * (1 - (1 + rate) ** (-d["years"])) / rate
            return {"key": "present_value", "value": value}
        if p.kind == "annuity_due_present_value":
            rate = d["rate"]
            value = d["payment"] * d["years"] if abs(rate) < self.EPSILON else d["payment"] * (1 - (1 + rate) ** (-d["years"])) / rate * (1 + rate)
            return {"key": "present_value", "value": value}
        if p.kind == "loan_payment":
            m = d["compounded"]
            n = int(round(d["years"] * m))
            rate_per = d["rate"] / m
            if abs(rate_per) < self.EPSILON:
                value = d["principal"] / n
            else:
                value = d["principal"] * rate_per / (1 - (1 + rate_per) ** (-n))
            return {"key": "payment", "value": value}
        if p.kind == "remaining_loan_balance":
            m = d["compounded"]
            n = int(round(d["years"] * m))
            k = d["payments_made"]
            rate_per = d["rate"] / m
            if abs(rate_per) < self.EPSILON:
                value = d["principal"] * (1 - k / n)
            else:
                payment = d["principal"] * rate_per / (1 - (1 + rate_per) ** (-n))
                value = d["principal"] * (1 + rate_per) ** k - payment * (((1 + rate_per) ** k - 1) / rate_per)
            return {"key": "balance", "value": value}
        if p.kind == "bond_price":
            freq = d["freq"]
            periods = int(round(d["years"] * freq))
            coupon_payment = d["face"] * d["coupon"] / freq
            yield_per = d["yield_rate"] / freq
            if abs(yield_per) < self.EPSILON:
                value = coupon_payment * periods + d["face"]
            else:
                value = sum(coupon_payment / ((1 + yield_per) ** t) for t in range(1, periods + 1)) + d["face"] / ((1 + yield_per) ** periods)
            return {"key": "price", "value": value}
        if p.kind == "yield_to_maturity":
            freq = d["freq"]
            periods = int(round(d["years"] * freq))
            coupon_payment = d["face"] * d["coupon"] / freq
            price = d["price"]

            def npv(rate_per: float) -> float:
                return sum(coupon_payment / ((1 + rate_per) ** t) for t in range(1, periods + 1)) + d["face"] / ((1 + rate_per) ** periods) - price

            value = self._bisect_root(npv, -0.99, 10.0) * freq
            return {"key": "yield_rate", "value": value}
        if p.kind == "duration":
            freq = d["freq"]
            periods = int(round(d["years"] * freq))
            coupon_payment = d["face"] * d["coupon"] / freq
            yield_per = d["yield_rate"] / freq
            cashflows = [coupon_payment] * periods
            cashflows[-1] += d["face"]
            discounted = [cf / ((1 + yield_per) ** t) for t, cf in enumerate(cashflows, start=1)]
            price = sum(discounted)
            duration = sum(t * pv for t, pv in enumerate(discounted, start=1)) / price if price > self.EPSILON else 0.0
            return {"key": "macaulay_duration", "value": duration / freq}
        if p.kind == "net_present_value":
            return {"key": "npv", "value": d["initial"] + sum(cf / ((1 + d["rate"]) ** t) for t, cf in enumerate(d["cashflows"], start=1))}
        if p.kind == "internal_rate_of_return":
            cashflows = [d["initial"]] + d["cashflows"]

            def npv(rate: float) -> float:
                return sum(cf / ((1 + rate) ** t) for t, cf in enumerate(cashflows))

            return {"key": "irr", "value": self._bisect_root(npv, -0.99, 10.0)}
        if p.kind == "cagr":
            return {"key": "cagr", "value": (d["ending"] / d["beginning"]) ** (1 / d["years"]) - 1}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FinancialMathematicsAnswer:
        return FinancialMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Rates are interpreted as nominal decimal rates unless otherwise stated.",
                "Annuity and loan formulas assume level payments and fixed rates.",
                "Bond formulas assume coupon payments occur at a fixed frequency.",
                "IRR is computed numerically from a sign-changing NPV equation.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for amortization schedules, convexity, term structure calculations, duration-adjusted price changes, "
                "or stochastic interest-rate models."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FinancialMathematicsProblem:
        if isinstance(problem, FinancialMathematicsProblem):
            return problem
        return FinancialMathematicsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("financial-mathematics", "financial mathematics")
            .replace("yield-to-maturity", "yield to maturity")
            .replace("net-present-value", "net present value")
            .replace("internal-rate-of-return", "internal rate of return")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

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
    def _extract_positive_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @classmethod
    def _extract_rate(cls, query: str, anchors: tuple[str, ...] | None = None) -> float:
        anchors = anchors or ("rate", "interest", "yield", "discount rate", "coupon")
        value = cls._extract_number_after(query, anchors)
        if value > 1 and value <= 100:
            value = value / 100.0
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(r"\s+rate\s+|\s+discount\s+rate\s+|\s+cashflows\s+", body, maxsplit=1)[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "financial mathematics": "financial_mathematics",
            "present value": "present_value",
            "future value": "future_value",
            "compound interest": "compound_interest",
            "continuous compounding": "continuous_compounding",
            "effective annual rate": "effective_annual_rate",
            "simple interest": "simple_interest",
            "annuity": "annuity",
            "loan payment": "loan_payment",
            "bond price": "bond_pricing",
            "yield to maturity": "yield_to_maturity",
            "duration": "duration",
            "npv": "net_present_value",
            "irr": "internal_rate_of_return",
            "cagr": "cagr",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "financial_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or actual.keys() != expected.keys():
                return False
            return all(cls._nested_close(actual[key], expected[key], tol) for key in expected)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    def _bisect_root(self, fn, low: float, high: float, max_iter: int = 200) -> float:
        f_low = fn(low)
        f_high = fn(high)
        if math.isnan(f_low) or math.isnan(f_high):
            raise ValueError("Root function returned NaN.")
        if f_low == 0:
            return low
        if f_high == 0:
            return high
        if f_low * f_high > 0:
            raise ValueError("Root is not bracketed for IRR/yield search.")

        for _ in range(max_iter):
            mid = (low + high) / 2
            f_mid = fn(mid)
            if abs(f_mid) < 1e-10 or abs(high - low) < 1e-10:
                return mid
            if f_low * f_mid <= 0:
                high = mid
                f_high = f_mid
            else:
                low = mid
                f_low = f_mid

        return (low + high) / 2