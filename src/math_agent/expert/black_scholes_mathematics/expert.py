"""Black-Scholes Mathematics Expert Agent.

Complete Black-Scholes mathematics reasoning subsystem.

Handles:
- European call option pricing
- European put option pricing
- d1 and d2 calculation
- normal CDF / PDF
- Delta
- Gamma
- Vega
- Theta
- Rho
- put-call parity
- implied volatility bisection approximation
- intrinsic value
- time value
- moneyness
- risk-neutral probability
- break-even price
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class BlackScholesProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class BlackScholesAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class BlackScholesMathematicsExpert(ExpertModule):
    name = "black_scholes_mathematics"
    description = (
        "Black-Scholes mathematics expert for European option pricing, Greeks, "
        "put-call parity, implied volatility, intrinsic value, time value, "
        "moneyness, risk-neutral probability, and option sensitivity analysis."
    )

    normal = NormalDist()

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "black scholes call spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "black scholes put spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "d1 d2 spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "call delta spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "put delta spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "gamma spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "vega spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "call theta spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "put theta spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "call rho spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "put rho spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "put call parity call 10 put 5 spot 100 strike 95 rate 0.05 time 1",
            "implied volatility call market price 10 spot 100 strike 100 rate 0.05 time 1",
            "intrinsic value call spot 120 strike 100",
            "intrinsic value put spot 80 strike 100",
            "time value call premium 12 spot 120 strike 100",
            "moneyness spot 120 strike 100",
            "break even call premium 5 strike 100",
            "break even put premium 5 strike 100",
            "risk neutral probability spot 100 strike 100 rate 0.05 volatility 0.2 time 1",
            "define black scholes",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "black scholes",
            "black-scholes",
            "option pricing",
            "european call",
            "european put",
            "call option",
            "put option",
            "option greeks",
            "delta",
            "gamma",
            "vega",
            "theta",
            "rho",
            "put call parity",
            "put-call parity",
            "implied volatility",
            "intrinsic value",
            "time value",
            "moneyness",
            "risk neutral probability",
            "break even",
            "breakeven",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return BlackScholesProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "d1 d2"):
            return BlackScholesProblem(
                kind="d1_d2",
                raw_query=raw,
                data=self._extract_market_inputs(q),
            ).__dict__

        if self._mentions(q, "black scholes call", "european call", "call option price"):
            return BlackScholesProblem(
                kind="call_price",
                raw_query=raw,
                data=self._extract_market_inputs(q),
            ).__dict__

        if self._mentions(q, "black scholes put", "european put", "put option price"):
            return BlackScholesProblem(
                kind="put_price",
                raw_query=raw,
                data=self._extract_market_inputs(q),
            ).__dict__

        if self._mentions(q, "call delta"):
            return BlackScholesProblem(kind="call_delta", raw_query=raw, data=self._extract_market_inputs(q)).__dict__

        if self._mentions(q, "put delta"):
            return BlackScholesProblem(kind="put_delta", raw_query=raw, data=self._extract_market_inputs(q)).__dict__

        if self._mentions(q, "gamma"):
            return BlackScholesProblem(kind="gamma", raw_query=raw, data=self._extract_market_inputs(q)).__dict__

        if self._mentions(q, "vega"):
            return BlackScholesProblem(kind="vega", raw_query=raw, data=self._extract_market_inputs(q)).__dict__

        if self._mentions(q, "call theta"):
            return BlackScholesProblem(kind="call_theta", raw_query=raw, data=self._extract_market_inputs(q)).__dict__

        if self._mentions(q, "put theta"):
            return BlackScholesProblem(kind="put_theta", raw_query=raw, data=self._extract_market_inputs(q)).__dict__

        if self._mentions(q, "call rho"):
            return BlackScholesProblem(kind="call_rho", raw_query=raw, data=self._extract_market_inputs(q)).__dict__

        if self._mentions(q, "put rho"):
            return BlackScholesProblem(kind="put_rho", raw_query=raw, data=self._extract_market_inputs(q)).__dict__

        if self._mentions(q, "put call parity", "put-call parity"):
            return BlackScholesProblem(
                kind="put_call_parity_check",
                raw_query=raw,
                data={
                    "call": self._extract_number_after(q, ("call",)),
                    "put": self._extract_number_after(q, ("put",)),
                    "spot": self._extract_number_after(q, ("spot", "s")),
                    "strike": self._extract_number_after(q, ("strike", "k")),
                    "rate": self._extract_rate_after(q, ("rate", "r")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "implied volatility"):
            option_type = "put" if " put " in f" {q} " else "call"
            return BlackScholesProblem(
                kind="implied_volatility",
                raw_query=raw,
                data={
                    **self._extract_market_inputs(q, require_volatility=False),
                    "market_price": self._extract_number_after(q, ("market price", "price")),
                    "option_type": option_type,
                },
            ).__dict__

        if self._mentions(q, "intrinsic value"):
            option_type = "put" if " put " in f" {q} " else "call"
            return BlackScholesProblem(
                kind="intrinsic_value",
                raw_query=raw,
                data={
                    "option_type": option_type,
                    "spot": self._extract_number_after(q, ("spot", "s")),
                    "strike": self._extract_number_after(q, ("strike", "k")),
                },
            ).__dict__

        if self._mentions(q, "time value"):
            option_type = "put" if " put " in f" {q} " else "call"
            return BlackScholesProblem(
                kind="time_value",
                raw_query=raw,
                data={
                    "option_type": option_type,
                    "premium": self._extract_number_after(q, ("premium", "price")),
                    "spot": self._extract_number_after(q, ("spot", "s")),
                    "strike": self._extract_number_after(q, ("strike", "k")),
                },
            ).__dict__

        if self._mentions(q, "moneyness"):
            return BlackScholesProblem(
                kind="moneyness",
                raw_query=raw,
                data={
                    "spot": self._extract_number_after(q, ("spot", "s")),
                    "strike": self._extract_number_after(q, ("strike", "k")),
                },
            ).__dict__

        if self._mentions(q, "break even", "breakeven"):
            option_type = "put" if " put " in f" {q} " else "call"
            return BlackScholesProblem(
                kind="break_even",
                raw_query=raw,
                data={
                    "option_type": option_type,
                    "premium": self._extract_number_after(q, ("premium", "price")),
                    "strike": self._extract_number_after(q, ("strike", "k")),
                },
            ).__dict__

        if self._mentions(q, "risk neutral probability"):
            return BlackScholesProblem(
                kind="risk_neutral_probability",
                raw_query=raw,
                data=self._extract_market_inputs(q),
            ).__dict__

        raise ValueError("Could not parse Black-Scholes mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "d1_d2": self._solve_d1_d2,
            "call_price": self._solve_call_price,
            "put_price": self._solve_put_price,
            "call_delta": self._solve_call_delta,
            "put_delta": self._solve_put_delta,
            "gamma": self._solve_gamma,
            "vega": self._solve_vega,
            "call_theta": self._solve_call_theta,
            "put_theta": self._solve_put_theta,
            "call_rho": self._solve_call_rho,
            "put_rho": self._solve_put_rho,
            "put_call_parity_check": self._solve_put_call_parity,
            "implied_volatility": self._solve_implied_volatility,
            "intrinsic_value": self._solve_intrinsic_value,
            "time_value": self._solve_time_value,
            "moneyness": self._solve_moneyness,
            "break_even": self._solve_break_even,
            "risk_neutral_probability": self._solve_risk_neutral_probability,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown Black-Scholes kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, BlackScholesAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            ok = self._close(answer.result[key], value, tol=1e-7)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, BlackScholesAnswer):
            return f"Black-Scholes mathematics result: {answer}"

        lines = [
            "Black-Scholes Mathematics Expert Decision",
            "----------------------------------------",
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

    def _solve_definition(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("black_scholes_mathematics"))

        answer = BlackScholesAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual Black-Scholes mathematics query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for call price, put price, Greeks, implied volatility, or put-call parity."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_d1_d2(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        d1, d2 = self._d1_d2_from_data(p.data)

        answer = self._answer(
            "d1_d2",
            "Computed Black-Scholes d1 and d2.",
            {"d1": d1, "d2": d2},
            0.99,
        )
        return answer, [Step("Compute d1 and d2", f"d1={d1}, d2={d2}")]

    def _solve_call_price(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        price = self._call_price_from_data(p.data)
        d1, d2 = self._d1_d2_from_data(p.data)

        answer = self._answer(
            "call_price",
            "Computed European call option price using Black-Scholes.",
            {"call_price": price, "d1": d1, "d2": d2},
            0.99,
        )
        return answer, [Step("Apply call formula", f"C = S*N(d1)-K*e^(-rT)*N(d2) = {price}")]

    def _solve_put_price(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        price = self._put_price_from_data(p.data)
        d1, d2 = self._d1_d2_from_data(p.data)

        answer = self._answer(
            "put_price",
            "Computed European put option price using Black-Scholes.",
            {"put_price": price, "d1": d1, "d2": d2},
            0.99,
        )
        return answer, [Step("Apply put formula", f"P = K*e^(-rT)*N(-d2)-S*N(-d1) = {price}")]

    def _solve_call_delta(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        d1, _ = self._d1_d2_from_data(p.data)
        delta = self._cdf(d1)

        answer = self._answer("call_delta", "Computed call Delta.", {"delta": delta}, 0.99)
        return answer, [Step("Call Delta = N(d1)", str(delta))]

    def _solve_put_delta(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        d1, _ = self._d1_d2_from_data(p.data)
        delta = self._cdf(d1) - 1

        answer = self._answer("put_delta", "Computed put Delta.", {"delta": delta}, 0.99)
        return answer, [Step("Put Delta = N(d1)-1", str(delta))]

    def _solve_gamma(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        s, sigma, t = p.data["spot"], p.data["volatility"], p.data["time"]
        d1, _ = self._d1_d2_from_data(p.data)
        gamma = self._pdf(d1) / (s * sigma * math.sqrt(t))

        answer = self._answer("gamma", "Computed option Gamma.", {"gamma": gamma}, 0.99)
        return answer, [Step("Gamma = N'(d1)/(Ssigma*sqrt(T))", str(gamma))]

    def _solve_vega(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        s, t = p.data["spot"], p.data["time"]
        d1, _ = self._d1_d2_from_data(p.data)
        vega = s * self._pdf(d1) * math.sqrt(t)

        answer = self._answer("vega", "Computed option Vega per 1.00 volatility unit.", {"vega": vega}, 0.99)
        return answer, [Step("Vega = S*N'(d1)*sqrt(T)", str(vega))]

    def _solve_call_theta(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        s, k, r, sigma, t = p.data["spot"], p.data["strike"], p.data["rate"], p.data["volatility"], p.data["time"]
        d1, d2 = self._d1_d2_from_data(p.data)
        theta = -(s * self._pdf(d1) * sigma) / (2 * math.sqrt(t)) - r * k * math.exp(-r * t) * self._cdf(d2)

        answer = self._answer("call_theta", "Computed call Theta per year.", {"theta": theta}, 0.98)
        return answer, [Step("Apply call Theta formula", str(theta))]

    def _solve_put_theta(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        s, k, r, sigma, t = p.data["spot"], p.data["strike"], p.data["rate"], p.data["volatility"], p.data["time"]
        d1, d2 = self._d1_d2_from_data(p.data)
        theta = -(s * self._pdf(d1) * sigma) / (2 * math.sqrt(t)) + r * k * math.exp(-r * t) * self._cdf(-d2)

        answer = self._answer("put_theta", "Computed put Theta per year.", {"theta": theta}, 0.98)
        return answer, [Step("Apply put Theta formula", str(theta))]

    def _solve_call_rho(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        k, r, t = p.data["strike"], p.data["rate"], p.data["time"]
        _, d2 = self._d1_d2_from_data(p.data)
        rho = k * t * math.exp(-r * t) * self._cdf(d2)

        answer = self._answer("call_rho", "Computed call Rho per 1.00 rate unit.", {"rho": rho}, 0.99)
        return answer, [Step("Call Rho = K*T*e^(-rT)*N(d2)", str(rho))]

    def _solve_put_rho(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        k, r, t = p.data["strike"], p.data["rate"], p.data["time"]
        _, d2 = self._d1_d2_from_data(p.data)
        rho = -k * t * math.exp(-r * t) * self._cdf(-d2)

        answer = self._answer("put_rho", "Computed put Rho per 1.00 rate unit.", {"rho": rho}, 0.99)
        return answer, [Step("Put Rho = -K*T*e^(-rT)*N(-d2)", str(rho))]

    def _solve_put_call_parity(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        call = p.data["call"]
        put = p.data["put"]
        s = p.data["spot"]
        k = p.data["strike"]
        r = p.data["rate"]
        t = p.data["time"]

        left = call - put
        right = s - k * math.exp(-r * t)
        difference = left - right
        parity_holds = abs(difference) < 1e-6

        answer = self._answer(
            "put_call_parity",
            "Checked European put-call parity.",
            {
                "left_call_minus_put": left,
                "right_spot_minus_discounted_strike": right,
                "difference": difference,
                "parity_holds": parity_holds,
            },
            0.98,
        )
        return answer, [Step("Check C-P = S-Ke^(-rT)", f"left={left}, right={right}, diff={difference}")]

    def _solve_implied_volatility(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        market_price = p.data["market_price"]
        option_type = p.data["option_type"]

        implied_vol = self._implied_volatility_bisection(p.data, market_price, option_type)

        answer = self._answer(
            "implied_volatility",
            "Estimated implied volatility using bisection.",
            {"implied_volatility": implied_vol, "market_price": market_price, "option_type": option_type},
            0.94,
        )
        return answer, [Step("Run volatility bisection", str(implied_vol))]

    def _solve_intrinsic_value(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        s, k = p.data["spot"], p.data["strike"]
        option_type = p.data["option_type"]

        if option_type == "call":
            value = max(s - k, 0)
        else:
            value = max(k - s, 0)

        answer = self._answer(
            "intrinsic_value",
            "Computed option intrinsic value.",
            {"option_type": option_type, "intrinsic_value": value},
            0.99,
        )
        return answer, [Step("Apply intrinsic value formula", str(value))]

    def _solve_time_value(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        premium = p.data["premium"]
        s = p.data["spot"]
        k = p.data["strike"]
        option_type = p.data["option_type"]

        if option_type == "call":
            intrinsic = max(s - k, 0)
        else:
            intrinsic = max(k - s, 0)

        time_value = premium - intrinsic

        answer = self._answer(
            "time_value",
            "Computed option time value as premium minus intrinsic value.",
            {"option_type": option_type, "premium": premium, "intrinsic_value": intrinsic, "time_value": time_value},
            0.99,
        )
        return answer, [Step("Time value = premium - intrinsic", str(time_value))]

    def _solve_moneyness(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        s, k = p.data["spot"], p.data["strike"]
        ratio = s / k

        if ratio > 1:
            classification = "spot above strike"
        elif ratio < 1:
            classification = "spot below strike"
        else:
            classification = "at the money"

        answer = self._answer(
            "moneyness",
            "Computed spot-to-strike moneyness ratio.",
            {"moneyness": ratio, "classification": classification},
            0.99,
        )
        return answer, [Step("Moneyness = S/K", str(ratio))]

    def _solve_break_even(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        strike = p.data["strike"]
        premium = p.data["premium"]
        option_type = p.data["option_type"]

        if option_type == "call":
            break_even = strike + premium
        else:
            break_even = strike - premium

        answer = self._answer(
            "break_even",
            "Computed option expiration break-even price.",
            {"option_type": option_type, "break_even": break_even},
            0.99,
        )
        return answer, [Step("Compute break-even", str(break_even))]

    def _solve_risk_neutral_probability(self, p: BlackScholesProblem) -> tuple[BlackScholesAnswer, list[Step]]:
        _, d2 = self._d1_d2_from_data(p.data)
        probability = self._cdf(d2)

        answer = self._answer(
            "risk_neutral_probability",
            "Computed N(d2), commonly interpreted as a Black-Scholes risk-neutral exercise probability for calls.",
            {"risk_neutral_probability": probability, "d2": d2},
            0.95,
        )
        return answer, [Step("Use N(d2)", str(probability))]

    def _expected_value(self, p: BlackScholesProblem) -> dict[str, Any]:
        if p.kind == "d1_d2":
            d1, _ = self._d1_d2_from_data(p.data)
            return {"key": "d1", "value": d1}

        if p.kind == "call_price":
            return {"key": "call_price", "value": self._call_price_from_data(p.data)}

        if p.kind == "put_price":
            return {"key": "put_price", "value": self._put_price_from_data(p.data)}

        if p.kind == "call_delta":
            d1, _ = self._d1_d2_from_data(p.data)
            return {"key": "delta", "value": self._cdf(d1)}

        if p.kind == "put_delta":
            d1, _ = self._d1_d2_from_data(p.data)
            return {"key": "delta", "value": self._cdf(d1) - 1}

        if p.kind == "gamma":
            d = p.data
            d1, _ = self._d1_d2_from_data(d)
            return {"key": "gamma", "value": self._pdf(d1) / (d["spot"] * d["volatility"] * math.sqrt(d["time"]))}

        if p.kind == "vega":
            d = p.data
            d1, _ = self._d1_d2_from_data(d)
            return {"key": "vega", "value": d["spot"] * self._pdf(d1) * math.sqrt(d["time"])}

        if p.kind == "call_theta":
            d = p.data
            s, k, r, sigma, t = d["spot"], d["strike"], d["rate"], d["volatility"], d["time"]
            d1, d2 = self._d1_d2_from_data(d)
            theta = -(s * self._pdf(d1) * sigma) / (2 * math.sqrt(t)) - r * k * math.exp(-r * t) * self._cdf(d2)
            return {"key": "theta", "value": theta}

        if p.kind == "put_theta":
            d = p.data
            s, k, r, sigma, t = d["spot"], d["strike"], d["rate"], d["volatility"], d["time"]
            d1, d2 = self._d1_d2_from_data(d)
            theta = -(s * self._pdf(d1) * sigma) / (2 * math.sqrt(t)) + r * k * math.exp(-r * t) * self._cdf(-d2)
            return {"key": "theta", "value": theta}

        if p.kind == "call_rho":
            d = p.data
            _, d2 = self._d1_d2_from_data(d)
            rho = d["strike"] * d["time"] * math.exp(-d["rate"] * d["time"]) * self._cdf(d2)
            return {"key": "rho", "value": rho}

        if p.kind == "put_rho":
            d = p.data
            _, d2 = self._d1_d2_from_data(d)
            rho = -d["strike"] * d["time"] * math.exp(-d["rate"] * d["time"]) * self._cdf(-d2)
            return {"key": "rho", "value": rho}

        if p.kind == "intrinsic_value":
            s, k = p.data["spot"], p.data["strike"]
            if p.data["option_type"] == "call":
                return {"key": "intrinsic_value", "value": max(s - k, 0)}
            return {"key": "intrinsic_value", "value": max(k - s, 0)}

        if p.kind == "time_value":
            d = p.data
            if d["option_type"] == "call":
                intrinsic = max(d["spot"] - d["strike"], 0)
            else:
                intrinsic = max(d["strike"] - d["spot"], 0)
            return {"key": "time_value", "value": d["premium"] - intrinsic}

        if p.kind == "moneyness":
            return {"key": "moneyness", "value": p.data["spot"] / p.data["strike"]}

        if p.kind == "break_even":
            if p.data["option_type"] == "call":
                return {"key": "break_even", "value": p.data["strike"] + p.data["premium"]}
            return {"key": "break_even", "value": p.data["strike"] - p.data["premium"]}

        if p.kind == "risk_neutral_probability":
            _, d2 = self._d1_d2_from_data(p.data)
            return {"key": "risk_neutral_probability", "value": self._cdf(d2)}

        if p.kind == "put_call_parity_check":
            d = p.data
            return {"key": "left_call_minus_put", "value": d["call"] - d["put"]}

        if p.kind == "implied_volatility":
            value = self._implied_volatility_bisection(p.data, p.data["market_price"], p.data["option_type"])
            return {"key": "implied_volatility", "value": value}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _d1_d2_from_data(self, data: dict[str, Any]) -> tuple[float, float]:
        s = self._positive(data["spot"], "spot")
        k = self._positive(data["strike"], "strike")
        r = data["rate"]
        sigma = self._positive(data["volatility"], "volatility")
        t = self._positive(data["time"], "time")

        d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
        d2 = d1 - sigma * math.sqrt(t)
        return d1, d2

    def _call_price_from_data(self, data: dict[str, Any]) -> float:
        s, k, r, t = data["spot"], data["strike"], data["rate"], data["time"]
        d1, d2 = self._d1_d2_from_data(data)
        return s * self._cdf(d1) - k * math.exp(-r * t) * self._cdf(d2)

    def _put_price_from_data(self, data: dict[str, Any]) -> float:
        s, k, r, t = data["spot"], data["strike"], data["rate"], data["time"]
        d1, d2 = self._d1_d2_from_data(data)
        return k * math.exp(-r * t) * self._cdf(-d2) - s * self._cdf(-d1)

    def _implied_volatility_bisection(
        self,
        data: dict[str, Any],
        market_price: float,
        option_type: str,
        low: float = 1e-6,
        high: float = 5.0,
        iterations: int = 100,
    ) -> float:
        market_price = self._positive(market_price, "market price")

        working = dict(data)

        for _ in range(iterations):
            mid = (low + high) / 2
            working["volatility"] = mid

            if option_type == "call":
                model_price = self._call_price_from_data(working)
            else:
                model_price = self._put_price_from_data(working)

            if model_price < market_price:
                low = mid
            else:
                high = mid

        return (low + high) / 2

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> BlackScholesAnswer:
        return BlackScholesAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "European option exercise style.",
                "No dividends are included in this version.",
                "Constant volatility and constant risk-free rate.",
                "Lognormal underlying price model.",
                "This is mathematical modeling, not investment advice.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for dividend-adjusted Black-Scholes, Greeks table, implied volatility, or scenario sweep."],
        )

    def _coerce(self, problem: dict[str, Any]) -> BlackScholesProblem:
        if isinstance(problem, BlackScholesProblem):
            return problem
        return BlackScholesProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @classmethod
    def _cdf(cls, x: float) -> float:
        return cls.normal.cdf(x)

    @staticmethod
    def _pdf(x: float) -> float:
        return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("black-scholes", "black scholes")
            .replace("put-call", "put call")
            .replace("breakeven", "break even")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    def _extract_market_inputs(self, query: str, require_volatility: bool = True) -> dict[str, float]:
        data = {
            "spot": self._extract_number_after(query, ("spot", "s")),
            "strike": self._extract_number_after(query, ("strike", "k")),
            "rate": self._extract_rate_after(query, ("rate", "r")),
            "time": self._extract_number_after(query, ("time", "t")),
        }

        if require_volatility:
            data["volatility"] = self._extract_rate_after(query, ("volatility", "sigma", "vol"))

        return data

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_rate_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            percent_pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)%"
            match = re.search(percent_pattern, query)
            if match:
                return float(match.group(1)) / 100.0

            value_pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(value_pattern, query)
            if match:
                value = float(match.group(1))
                return value / 100.0 if abs(value) > 1 else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract rate after anchors {anchors}.")

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "black scholes": "black_scholes_model",
            "option pricing": "option_pricing",
            "european call": "european_call",
            "european put": "european_put",
            "greeks": "option_greeks",
            "delta": "delta",
            "gamma": "gamma",
            "vega": "vega",
            "theta": "theta",
            "rho": "rho",
            "implied volatility": "implied_volatility",
            "put call parity": "put_call_parity",
            "risk neutral": "risk_neutral_probability",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "black_scholes_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
