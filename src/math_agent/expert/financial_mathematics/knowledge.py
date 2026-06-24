"""Knowledge base for the Financial Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "financial_mathematics": (
        "Financial mathematics studies time value of money, discounting, compounding, loans, bonds, and investment metrics."
    ),
    "time_value_of_money": "Money today is worth more than the same nominal amount in the future because it can earn interest.",
    "present_value": "Present value discounts a future amount by (1+r)^n or an equivalent discount factor.",
    "future_value": "Future value compounds a present amount forward by (1+r)^n.",
    "compound_interest": "Compound interest applies interest on both principal and accumulated interest.",
    "continuous_compounding": "Continuous compounding uses e^(rt).",
    "effective_annual_rate": "Effective annual rate is (1+r/m)^m-1 for nominal rate r compounded m times per year.",
    "simple_interest": "Simple interest is principal times rate times time.",
    "annuity": "An annuity is a sequence of equal payments discounted or accumulated over time.",
    "loan_payment": "Fixed-rate loan payment uses the annuity-immediate present value formula.",
    "bond_pricing": "Bond price is the present value of coupon payments plus face value.",
    "yield_to_maturity": "Yield to maturity is the discount rate that matches bond price to promised cash flows.",
    "duration": "Macaulay duration is the weighted average present value time of bond cash flows.",
    "net_present_value": "NPV is the sum of discounted cash flows, including initial investment.",
    "internal_rate_of_return": "IRR is the discount rate that makes NPV equal to zero.",
    "cagr": "Compound annual growth rate is (ending/beginning)^(1/n)-1.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["financial_mathematics", "time_value_of_money"],
    "present_value": ["present_value", "time_value_of_money"],
    "future_value": ["future_value", "time_value_of_money"],
    "compound_interest": ["compound_interest"],
    "continuous_compounding": ["continuous_compounding"],
    "effective_annual_rate": ["effective_annual_rate"],
    "simple_interest": ["simple_interest"],
    "annuity_present_value": ["annuity"],
    "annuity_due_present_value": ["annuity"],
    "loan_payment": ["loan_payment", "annuity"],
    "remaining_loan_balance": ["loan_payment", "annuity"],
    "bond_price": ["bond_pricing", "present_value"],
    "yield_to_maturity": ["yield_to_maturity", "bond_pricing"],
    "duration": ["duration", "bond_pricing"],
    "net_present_value": ["net_present_value"],
    "internal_rate_of_return": ["internal_rate_of_return", "net_present_value"],
    "cagr": ["cagr"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "financial_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]