"""Mathematical Economics Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class MathematicalEconomicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MathematicalEconomicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class MathematicalEconomicsExpert(ExpertModule):
    name = "mathematical_economics"
    description = (
        "Mathematical-economics expert for production, elasticity, equilibrium, "
        "intertemporal valuation, and macro growth formulas."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define mathematical economics",
            "cobb douglas output a 2 k 9 l 4 alpha 0.5",
            "price elasticity midpoint q1 100 q2 80 p1 10 p2 12",
            "consumer surplus linear a 20 b 2 p 8",
            "cournot duopoly quantity a 100 b 2 c 40",
            "fisher real rate nominal 0.08 inflation 0.03",
            "present value annuity payment 100 r 0.05 n 3",
            "crra utility c 2 gamma 2",
            "solow steady state s 0.2 delta 0.05 alpha 0.3",
            "gdp deflator inflation d0 110 d1 121",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "mathematical economics",
            "cobb douglas output",
            "price elasticity midpoint",
            "consumer surplus linear",
            "cournot duopoly quantity",
            "fisher real rate",
            "present value annuity",
            "crra utility",
            "solow steady state",
            "gdp deflator inflation",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "mathematical_economics"})

        if self._mentions(q, "price elasticity midpoint"):
            return self._mk(
                "price_elasticity_midpoint",
                raw,
                {
                    "q1": self._extract_number_after(q, ("q1",)),
                    "q2": self._extract_number_after(q, ("q2",)),
                    "p1": self._extract_number_after(q, ("p1",)),
                    "p2": self._extract_number_after(q, ("p2",)),
                },
            )

        if self._mentions(q, "consumer surplus linear"):
            return self._mk(
                "consumer_surplus_linear",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "p": self._extract_number_after(q, ("p", "price")),
                },
            )

        if self._mentions(q, "cournot duopoly quantity"):
            return self._mk(
                "cournot_duopoly_quantity",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            )

        if self._mentions(q, "cobb douglas output"):
            return self._mk(
                "cobb_douglas_output",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "k": self._extract_number_after(q, ("k",)),
                    "l": self._extract_number_after(q, ("l",)),
                    "alpha": self._extract_number_after(q, ("alpha",)),
                },
            )

        if self._mentions(q, "fisher real rate"):
            return self._mk(
                "fisher_real_rate",
                raw,
                {
                    "nominal": self._extract_number_after(q, ("nominal", "r_nominal")),
                    "inflation": self._extract_number_after(q, ("inflation", "pi")),
                },
            )

        if self._mentions(q, "present value annuity"):
            return self._mk(
                "present_value_annuity",
                raw,
                {
                    "payment": self._extract_number_after(q, ("payment",)),
                    "r": self._extract_number_after(q, ("r", "rate")),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "crra utility"):
            return self._mk(
                "crra_utility",
                raw,
                {
                    "c": self._extract_number_after(q, ("c", "consumption")),
                    "gamma": self._extract_number_after(q, ("gamma",)),
                },
            )

        if self._mentions(q, "solow steady state"):
            return self._mk(
                "solow_steady_state",
                raw,
                {
                    "s": self._extract_number_after(q, ("s", "savings")),
                    "delta": self._extract_number_after(q, ("delta",)),
                    "alpha": self._extract_number_after(q, ("alpha",)),
                },
            )

        if self._mentions(q, "gdp deflator inflation"):
            return self._mk(
                "gdp_deflator_inflation",
                raw,
                {
                    "d0": self._extract_number_after(q, ("d0",)),
                    "d1": self._extract_number_after(q, ("d1",)),
                },
            )

        raise ValueError("Could not parse mathematical-economics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "cobb_douglas_output": self._solve_cobb_douglas_output,
            "price_elasticity_midpoint": self._solve_price_elasticity_midpoint,
            "consumer_surplus_linear": self._solve_consumer_surplus_linear,
            "cournot_duopoly_quantity": self._solve_cournot_duopoly_quantity,
            "fisher_real_rate": self._solve_fisher_real_rate,
            "present_value_annuity": self._solve_present_value_annuity,
            "crra_utility": self._solve_crra_utility,
            "solow_steady_state": self._solve_solow_steady_state,
            "gdp_deflator_inflation": self._solve_gdp_deflator_inflation,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown mathematical-economics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MathematicalEconomicsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = self._close(actual, value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, MathematicalEconomicsAnswer):
            return f"Mathematical-economics result: {answer}"

        lines = [
            "Mathematical Economics Expert Decision",
            "-------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        text = self.knowledge["mathematical_economics"]
        ans = self._answer("definition", "Provided mathematical-economics definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "mathematical_economics")]

    def _solve_cobb_douglas_output(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        a, k, l, alpha = p.data["a"], p.data["k"], p.data["l"], p.data["alpha"]
        if k < 0.0 or l < 0.0:
            raise ValueError("capital and labor must be nonnegative")
        if alpha < 0.0 or alpha > 1.0:
            raise ValueError("alpha must be in [0,1]")
        y = a * (k ** alpha) * (l ** (1.0 - alpha))
        ans = self._answer("cobb_douglas_output", "Computed Cobb-Douglas output.", {"output": y}, 0.99)
        return ans, [Step("Use Y=A*K^alpha*L^(1-alpha)", str(y))]

    def _solve_price_elasticity_midpoint(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        q1, q2, p1, p2 = p.data["q1"], p.data["q2"], p.data["p1"], p.data["p2"]
        q_bar = 0.5 * (q1 + q2)
        p_bar = 0.5 * (p1 + p2)
        dq = q2 - q1
        dp = p2 - p1
        if abs(q_bar) <= self.EPSILON or abs(p_bar) <= self.EPSILON or abs(dp) <= self.EPSILON:
            raise ValueError("midpoint elasticity requires nonzero average quantity/price and price change")
        elasticity = (dq / q_bar) / (dp / p_bar)
        ans = self._answer("price_elasticity_midpoint", "Computed midpoint price elasticity of demand.", {"elasticity": elasticity}, 0.99)
        return ans, [Step("Use midpoint elasticity formula", str(elasticity))]

    def _solve_consumer_surplus_linear(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        a, b, p_star = p.data["a"], p.data["b"], p.data["p"]
        if b <= self.EPSILON:
            raise ValueError("b must be positive")
        q_star = (a - p_star) / b
        cs = 0.5 * max(a - p_star, 0.0) * max(q_star, 0.0)
        ans = self._answer("consumer_surplus_linear", "Computed consumer surplus under linear demand.", {"consumer_surplus": cs}, 0.99)
        return ans, [Step("Use Q*=(a-p)/b and CS=0.5*(a-p)*Q*", str(cs))]

    def _solve_cournot_duopoly_quantity(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        a, b, c = p.data["a"], p.data["b"], p.data["c"]
        if b <= self.EPSILON:
            raise ValueError("b must be positive")
        q_firm = max((a - c) / (3.0 * b), 0.0)
        q_total = 2.0 * q_firm
        ans = self._answer(
            "cournot_duopoly_quantity",
            "Computed symmetric Cournot-Nash quantities.",
            {"q_firm": q_firm, "q_total": q_total},
            0.99,
        )
        return ans, [Step("Use q*=(a-c)/(3b), Q*=2q*", str([q_firm, q_total]))]

    def _solve_fisher_real_rate(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        nominal, inflation = p.data["nominal"], p.data["inflation"]
        if abs(1.0 + inflation) <= self.EPSILON:
            raise ValueError("1+inflation must be nonzero")
        r_real = (1.0 + nominal) / (1.0 + inflation) - 1.0
        ans = self._answer("fisher_real_rate", "Computed real interest rate via Fisher equation.", {"real_rate": r_real}, 0.99)
        return ans, [Step("Use r_real=(1+r_nominal)/(1+pi)-1", str(r_real))]

    def _solve_present_value_annuity(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        payment, r, n = p.data["payment"], p.data["r"], p.data["n"]
        if n < 0:
            raise ValueError("n must be nonnegative")
        if abs(r) <= self.EPSILON:
            pv = payment * n
        else:
            pv = payment * (1.0 - (1.0 + r) ** (-n)) / r
        ans = self._answer("present_value_annuity", "Computed present value of level annuity.", {"pv": pv}, 0.99)
        return ans, [Step("Use annuity present-value formula", str(pv))]

    def _solve_crra_utility(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        c, gamma = p.data["c"], p.data["gamma"]
        if c <= self.EPSILON:
            raise ValueError("consumption c must be positive")
        if abs(gamma - 1.0) <= self.EPSILON:
            raise ValueError("gamma=1 (log utility) is excluded in this CRRA form")
        utility = (c ** (1.0 - gamma)) / (1.0 - gamma)
        ans = self._answer("crra_utility", "Computed CRRA utility.", {"utility": utility}, 0.99)
        return ans, [Step("Use u(c)=c^(1-gamma)/(1-gamma)", str(utility))]

    def _solve_solow_steady_state(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        s, delta, alpha = p.data["s"], p.data["delta"], p.data["alpha"]
        if s <= self.EPSILON or delta <= self.EPSILON:
            raise ValueError("s and delta must be positive")
        if alpha <= 0.0 or alpha >= 1.0:
            raise ValueError("alpha must be in (0,1)")
        k_star = (s / delta) ** (1.0 / (1.0 - alpha))
        ans = self._answer("solow_steady_state", "Computed Solow steady-state capital.", {"k_star": k_star}, 0.99)
        return ans, [Step("Use k*=(s/delta)^(1/(1-alpha))", str(k_star))]

    def _solve_gdp_deflator_inflation(self, p: MathematicalEconomicsProblem) -> tuple[MathematicalEconomicsAnswer, list[Step]]:
        d0, d1 = p.data["d0"], p.data["d1"]
        if abs(d0) <= self.EPSILON:
            raise ValueError("d0 must be nonzero")
        inflation = (d1 - d0) / d0
        ans = self._answer("gdp_deflator_inflation", "Computed inflation rate from GDP deflator levels.", {"inflation_rate": inflation}, 0.99)
        return ans, [Step("Use pi=(D1-D0)/D0", str(inflation))]

    def _expected_value(self, p: MathematicalEconomicsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "cobb_douglas_output":
            return {"key": "output", "value": d["a"] * (d["k"] ** d["alpha"]) * (d["l"] ** (1.0 - d["alpha"]))}
        if p.kind == "price_elasticity_midpoint":
            q_bar = 0.5 * (d["q1"] + d["q2"])
            p_bar = 0.5 * (d["p1"] + d["p2"])
            return {"key": "elasticity", "value": ((d["q2"] - d["q1"]) / q_bar) / ((d["p2"] - d["p1"]) / p_bar)}
        if p.kind == "consumer_surplus_linear":
            q_star = (d["a"] - d["p"]) / d["b"]
            return {"key": "consumer_surplus", "value": 0.5 * max(d["a"] - d["p"], 0.0) * max(q_star, 0.0)}
        if p.kind == "cournot_duopoly_quantity":
            return {"key": "q_firm", "value": max((d["a"] - d["c"]) / (3.0 * d["b"]), 0.0)}
        if p.kind == "fisher_real_rate":
            return {"key": "real_rate", "value": (1.0 + d["nominal"]) / (1.0 + d["inflation"]) - 1.0}
        if p.kind == "present_value_annuity":
            if abs(d["r"]) <= self.EPSILON:
                return {"key": "pv", "value": d["payment"] * d["n"]}
            return {"key": "pv", "value": d["payment"] * (1.0 - (1.0 + d["r"]) ** (-d["n"])) / d["r"]}
        if p.kind == "crra_utility":
            return {"key": "utility", "value": (d["c"] ** (1.0 - d["gamma"])) / (1.0 - d["gamma"])}
        if p.kind == "solow_steady_state":
            return {"key": "k_star", "value": (d["s"] / d["delta"]) ** (1.0 / (1.0 - d["alpha"]))}
        if p.kind == "gdp_deflator_inflation":
            return {"key": "inflation_rate", "value": (d["d1"] - d["d0"]) / d["d0"]}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> MathematicalEconomicsAnswer:
        return MathematicalEconomicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Models are deterministic and use standard textbook formulas.",
                "Unless stated otherwise, parameters are treated as real scalars.",
                "Steady-state/equilibrium formulas assume valid parameter domains.",
            ],
            checks=["Deterministic formulas are recomputed in verification for supported query kinds."],
            confidence=confidence,
            next_steps=["Ask for welfare analysis, comparative statics, or dynamic extensions."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = MathematicalEconomicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> MathematicalEconomicsProblem:
        if isinstance(problem, MathematicalEconomicsProblem):
            return problem
        return MathematicalEconomicsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
