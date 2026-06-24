"""Analytic Number Theory Expert Agent.

Complete analytic-number-theory reasoning subsystem.

Handles:
- prime counting function pi(x)
- logarithmic integral approximation
- prime number theorem approximation
- nth prime approximation
- Chebyshev functions theta(x) and psi(x)
- von Mangoldt function
- Mobius function
- Mertens function
- divisor-counting function tau(n)
- divisor-sum function sigma(n)
- Euler phi
- harmonic sums
- Riemann zeta finite approximation
- Dirichlet eta finite approximation
- Euler product finite approximation
- asymptotic notation explanations
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AnalyticNumberTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AnalyticNumberTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AnalyticNumberTheoryExpert(ExpertModule):
    name = "analytic_number_theory"
    description = (
        "Analytic number theory expert for prime counting, asymptotics, "
        "zeta/eta finite approximations, divisor functions, Mobius/Mertens, "
        "Chebyshev functions, von Mangoldt, and prime number theorem estimates."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "prime counting pi 100",
            "prime number theorem estimate x 1000",
            "nth prime estimate n 100",
            "logarithmic integral estimate x 100",
            "chebyshev theta x 30",
            "chebyshev psi x 30",
            "von mangoldt n 16",
            "mobius n 30",
            "mertens n 10",
            "divisor count n 36",
            "divisor sum n 36",
            "euler phi n 36",
            "harmonic number n 10",
            "zeta approximation s 2 terms 10000",
            "eta approximation s 2 terms 10000",
            "euler product zeta s 2 prime limit 100",
            "define prime number theorem",
            "define riemann zeta",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "analytic number theory",
            "prime counting",
            "pi x",
            "pi",
            "prime number theorem",
            "pnt",
            "logarithmic integral",
            "li(x)",
            "nth prime",
            "chebyshev",
            "theta",
            "psi",
            "von mangoldt",
            "mobius",
            "mobius",
            "mertens",
            "divisor count",
            "divisor sum",
            "tau",
            "sigma",
            "euler phi",
            "totient",
            "harmonic number",
            "riemann zeta",
            "zeta",
            "dirichlet eta",
            "eta",
            "euler product",
            "asymptotic",
            "big o",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return AnalyticNumberTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "prime counting", "pi "):
            return AnalyticNumberTheoryProblem(
                kind="prime_counting_exact",
                raw_query=raw,
                data={"x": int(self._extract_number_after(q, ("x", "pi"), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "prime number theorem", "pnt"):
            return AnalyticNumberTheoryProblem(
                kind="prime_number_theorem_estimate",
                raw_query=raw,
                data={"x": float(self._extract_number_after(q, ("x",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "nth prime"):
            return AnalyticNumberTheoryProblem(
                kind="nth_prime_estimate",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "logarithmic integral", "li(x)", "li "):
            return AnalyticNumberTheoryProblem(
                kind="logarithmic_integral_estimate",
                raw_query=raw,
                data={"x": float(self._extract_number_after(q, ("x",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "chebyshev theta", "theta"):
            return AnalyticNumberTheoryProblem(
                kind="chebyshev_theta",
                raw_query=raw,
                data={"x": int(self._extract_number_after(q, ("x",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "chebyshev psi", "psi"):
            return AnalyticNumberTheoryProblem(
                kind="chebyshev_psi",
                raw_query=raw,
                data={"x": int(self._extract_number_after(q, ("x",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "von mangoldt"):
            return AnalyticNumberTheoryProblem(
                kind="von_mangoldt",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "mobius", "mobius"):
            return AnalyticNumberTheoryProblem(
                kind="mobius",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "mertens"):
            return AnalyticNumberTheoryProblem(
                kind="mertens",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "divisor count", "tau"):
            return AnalyticNumberTheoryProblem(
                kind="divisor_count",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "divisor sum", "sigma"):
            return AnalyticNumberTheoryProblem(
                kind="divisor_sum",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "euler phi", "totient"):
            return AnalyticNumberTheoryProblem(
                kind="euler_phi",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "harmonic number", "harmonic"):
            return AnalyticNumberTheoryProblem(
                kind="harmonic_number",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "euler product"):
            return AnalyticNumberTheoryProblem(
                kind="euler_product_zeta",
                raw_query=raw,
                data={
                    "s": float(self._extract_number_after(q, ("s",), default=2.0)),
                    "prime_limit": int(self._extract_number_after(q, ("prime limit", "limit"), default=100)),
                },
            ).__dict__

        if re.search(r"\beta approximation\b|\bdirichlet eta\b|\beta\b", q):
            return AnalyticNumberTheoryProblem(
                kind="eta_partial_sum",
                raw_query=raw,
                data={
                    "s": float(self._extract_number_after(q, ("s",), default=2.0)),
                    "terms": int(self._extract_number_after(q, ("terms", "n"), default=1000)),
                },
            ).__dict__

        if self._mentions(q, "zeta approximation", "riemann zeta", "zeta"):
            return AnalyticNumberTheoryProblem(
                kind="zeta_partial_sum",
                raw_query=raw,
                data={
                    "s": float(self._extract_number_after(q, ("s",), default=2.0)),
                    "terms": int(self._extract_number_after(q, ("terms", "n"), default=1000)),
                },
            ).__dict__

        raise ValueError("Could not parse analytic number theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "prime_counting_exact": self._solve_prime_counting_exact,
            "prime_number_theorem_estimate": self._solve_pnt_estimate,
            "nth_prime_estimate": self._solve_nth_prime_estimate,
            "logarithmic_integral_estimate": self._solve_log_integral_estimate,
            "chebyshev_theta": self._solve_chebyshev_theta,
            "chebyshev_psi": self._solve_chebyshev_psi,
            "von_mangoldt": self._solve_von_mangoldt,
            "mobius": self._solve_mobius,
            "mertens": self._solve_mertens,
            "divisor_count": self._solve_divisor_count,
            "divisor_sum": self._solve_divisor_sum,
            "euler_phi": self._solve_euler_phi,
            "harmonic_number": self._solve_harmonic_number,
            "zeta_partial_sum": self._solve_zeta_partial_sum,
            "eta_partial_sum": self._solve_eta_partial_sum,
            "euler_product_zeta": self._solve_euler_product_zeta,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown analytic number theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AnalyticNumberTheoryAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "prime_counting_exact":
                ok = result["pi_x"] == len(self._primes_up_to(p.data["x"]))

            elif p.kind == "chebyshev_theta":
                expected = sum(math.log(prime) for prime in self._primes_up_to(p.data["x"]))
                ok = self._close(result["theta_x"], expected)

            elif p.kind == "von_mangoldt":
                expected = self._von_mangoldt_value(p.data["n"])
                ok = self._close(result["lambda_n"], expected)

            elif p.kind == "mobius":
                expected = self._mobius_value(p.data["n"])
                ok = result["mobius"] == expected

            elif p.kind == "mertens":
                expected = sum(self._mobius_value(k) for k in range(1, p.data["n"] + 1))
                ok = result["mertens"] == expected

            elif p.kind == "divisor_count":
                expected = self._divisor_count_value(p.data["n"])
                ok = result["tau_n"] == expected

            elif p.kind == "divisor_sum":
                expected = self._divisor_sum_value(p.data["n"])
                ok = result["sigma_n"] == expected

            elif p.kind == "euler_phi":
                expected = self._phi(p.data["n"])
                ok = result["phi_n"] == expected

            elif p.kind == "harmonic_number":
                expected = sum(1 / k for k in range(1, p.data["n"] + 1))
                ok = self._close(result["harmonic_n"], expected)

            elif p.kind == "zeta_partial_sum":
                s_value, terms = p.data["s"], p.data["terms"]
                expected = sum(1 / (k**s_value) for k in range(1, terms + 1))
                ok = self._close(result["zeta_partial_sum"], expected)

            elif p.kind == "eta_partial_sum":
                s_value, terms = p.data["s"], p.data["terms"]
                expected = sum(((-1) ** (k - 1)) / (k**s_value) for k in range(1, terms + 1))
                ok = self._close(result["eta_partial_sum"], expected)

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AnalyticNumberTheoryAnswer):
            return f"Analytic number theory result: {answer}"

        lines = [
            "Analytic Number Theory Expert Decision",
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

    def _solve_definition(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("analytic_number_theory"))

        answer = AnalyticNumberTheoryAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual analytic-number-theory query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for prime counting, zeta approximation, divisor sums, or Chebyshev functions."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_prime_counting_exact(
        self, p: AnalyticNumberTheoryProblem
    ) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        x_value = int(p.data["x"])
        primes = self._primes_up_to(x_value)
        count = len(primes)

        answer = AnalyticNumberTheoryAnswer(
            topic="prime_counting_function",
            conclusion=f"Computed exact pi({x_value}) by sieving primes up to x.",
            result={"x": x_value, "pi_x": count, "primes": primes},
            assumptions=["x is a nonnegative integer.", "Exact sieve used for small/medium x."],
            checks=[f"Found {count} primes <= {x_value}."],
            confidence=0.99,
            next_steps=["Ask for PNT estimate or logarithmic integral comparison."],
        )
        return answer, [Step("Sieve primes", f"pi({x_value}) = {count}")]

    def _solve_pnt_estimate(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        x_value = float(p.data["x"])
        if x_value <= 1:
            raise ValueError("Prime number theorem estimate requires x > 1.")

        estimate = x_value / math.log(x_value)

        answer = AnalyticNumberTheoryAnswer(
            topic="prime_number_theorem",
            conclusion="Estimated prime count using x/log(x).",
            result={"x": x_value, "pnt_estimate": estimate},
            assumptions=["Asymptotic estimate; accuracy improves as x grows."],
            checks=["pi(x) ~ x/log(x)."],
            confidence=0.88,
            next_steps=["Ask for exact pi(x) or logarithmic integral estimate."],
        )
        return answer, [Step("Apply PNT approximation", f"{x_value}/log({x_value}) = {estimate}")]

    def _solve_nth_prime_estimate(
        self, p: AnalyticNumberTheoryProblem
    ) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        n_value = int(p.data["n"])
        if n_value < 1:
            raise ValueError("n must be positive.")

        if n_value < 6:
            small = [2, 3, 5, 7, 11]
            estimate = small[n_value - 1]
        else:
            estimate = n_value * (math.log(n_value) + math.log(math.log(n_value)))

        answer = AnalyticNumberTheoryAnswer(
            topic="nth_prime_estimate",
            conclusion="Estimated the nth prime using the standard asymptotic formula.",
            result={"n": n_value, "estimate": estimate},
            assumptions=["Asymptotic formula is approximate for large n."],
            checks=["p_n ~= n(log n + log log n)."],
            confidence=0.86,
            next_steps=["Ask for exact nth prime via sieve."],
        )
        return answer, [Step("Apply nth-prime estimate", str(estimate))]

    def _solve_log_integral_estimate(
        self, p: AnalyticNumberTheoryProblem
    ) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        x_value = float(p.data["x"])
        if x_value <= 2:
            raise ValueError("This simple logarithmic integral estimate uses numeric integration from 2 to x.")

        estimate = self._numeric_log_integral(x_value)

        answer = AnalyticNumberTheoryAnswer(
            topic="logarithmic_integral",
            conclusion="Estimated li(x) by numerical integration of 1/log(t) from 2 to x.",
            result={"x": x_value, "li_estimate_from_2": estimate},
            assumptions=["Simple numerical trapezoid integration.", "Offset from classical li(x) convention ignored."],
            checks=["Integrated 1/log(t) over [2,x]."],
            confidence=0.82,
            next_steps=["Ask for comparison with exact pi(x)."],
        )
        return answer, [Step("Numerically integrate 1/log(t)", str(estimate))]

    def _solve_chebyshev_theta(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        x_value = int(p.data["x"])
        primes = self._primes_up_to(x_value)
        theta = sum(math.log(prime) for prime in primes)

        answer = AnalyticNumberTheoryAnswer(
            topic="chebyshev_theta",
            conclusion="Computed theta(x)=Sum_{p<=x} log p.",
            result={"x": x_value, "theta_x": theta, "prime_count": len(primes)},
            assumptions=["Natural logarithm used."],
            checks=["Summed log(p) over primes <= x."],
            confidence=0.99,
            next_steps=["Ask for Chebyshev psi function."],
        )
        return answer, [Step("Sum logs of primes", f"theta({x_value}) = {theta}")]

    def _solve_chebyshev_psi(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        x_value = int(p.data["x"])
        total = 0.0

        for n_value in range(1, x_value + 1):
            total += self._von_mangoldt_value(n_value)

        answer = AnalyticNumberTheoryAnswer(
            topic="chebyshev_psi",
            conclusion="Computed psi(x)=Sum_{n<=x} Lambda(n).",
            result={"x": x_value, "psi_x": total},
            assumptions=["Natural logarithm used.", "Lambda(n) is von Mangoldt function."],
            checks=["Summed von Mangoldt values for n<=x."],
            confidence=0.98,
            next_steps=["Ask for theta(x) comparison."],
        )
        return answer, [Step("Sum von Mangoldt values", f"psi({x_value}) = {total}")]

    def _solve_von_mangoldt(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        n_value = int(p.data["n"])
        value = self._von_mangoldt_value(n_value)

        answer = AnalyticNumberTheoryAnswer(
            topic="von_mangoldt",
            conclusion="Computed von Mangoldt function Lambda(n).",
            result={"n": n_value, "lambda_n": value},
            assumptions=["Lambda(n)=log(p) if n is a prime power p^k, otherwise 0."],
            checks=["Checked prime-power structure."],
            confidence=0.98,
            next_steps=["Ask for Chebyshev psi using Lambda(n)."],
        )
        return answer, [Step("Check prime power", f"Lambda({n_value}) = {value}")]

    def _solve_mobius(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        n_value = int(p.data["n"])
        value = self._mobius_value(n_value)

        answer = AnalyticNumberTheoryAnswer(
            topic="mobius_function",
            conclusion="Computed Mobius function mu(n).",
            result={"n": n_value, "mobius": value},
            assumptions=["mu(n)=0 if n has a squared prime factor; otherwise (-1)^k."],
            checks=["Prime factorization checked for repeated factors."],
            confidence=0.99,
            next_steps=["Ask for Mertens function."],
        )
        return answer, [Step("Evaluate Mobius rule", f"mu({n_value}) = {value}")]

    def _solve_mertens(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        n_value = int(p.data["n"])
        value = sum(self._mobius_value(k) for k in range(1, n_value + 1))

        answer = AnalyticNumberTheoryAnswer(
            topic="mertens_function",
            conclusion="Computed Mertens function M(n)=Sum_{k<=n} mu(k).",
            result={"n": n_value, "mertens": value},
            assumptions=["Finite summatory Mobius function."],
            checks=["Summed mu(k) from 1 to n."],
            confidence=0.98,
            next_steps=["Ask for Mobius values or summatory behavior."],
        )
        return answer, [Step("Sum Mobius function", f"M({n_value}) = {value}")]

    def _solve_divisor_count(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        n_value = int(p.data["n"])
        value = self._divisor_count_value(n_value)

        answer = AnalyticNumberTheoryAnswer(
            topic="divisor_count",
            conclusion="Computed divisor-counting function tau(n).",
            result={"n": n_value, "tau_n": value},
            assumptions=["n is positive integer."],
            checks=["Used product of exponent+1 from prime factorization."],
            confidence=0.99,
            next_steps=["Ask for divisor-sum function sigma(n)."],
        )
        return answer, [Step("Use divisor-count formula", f"tau({n_value}) = {value}")]

    def _solve_divisor_sum(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        n_value = int(p.data["n"])
        value = self._divisor_sum_value(n_value)

        answer = AnalyticNumberTheoryAnswer(
            topic="divisor_sum",
            conclusion="Computed divisor-sum function sigma(n).",
            result={"n": n_value, "sigma_n": value},
            assumptions=["n is positive integer."],
            checks=["Summed all positive divisors."],
            confidence=0.99,
            next_steps=["Ask for multiplicative formula."],
        )
        return answer, [Step("Sum divisors", f"sigma({n_value}) = {value}")]

    def _solve_euler_phi(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        n_value = int(p.data["n"])
        value = self._phi(n_value)

        answer = AnalyticNumberTheoryAnswer(
            topic="euler_phi",
            conclusion="Computed Euler totient function phi(n).",
            result={"n": n_value, "phi_n": value},
            assumptions=["n is positive integer."],
            checks=["Counted/factored coprime residues."],
            confidence=0.99,
            next_steps=["Ask for Dirichlet convolution relations."],
        )
        return answer, [Step("Compute totient", f"phi({n_value}) = {value}")]

    def _solve_harmonic_number(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        n_value = int(p.data["n"])
        value = sum(1 / k for k in range(1, n_value + 1))

        answer = AnalyticNumberTheoryAnswer(
            topic="harmonic_number",
            conclusion="Computed finite harmonic number H_n.",
            result={"n": n_value, "harmonic_n": value},
            assumptions=["H_n = 1 + 1/2 + ... + 1/n."],
            checks=["Finite reciprocal sum evaluated directly."],
            confidence=0.99,
            next_steps=["Ask for asymptotic estimate H_n ~= log n + gamma."],
        )
        return answer, [Step("Sum reciprocals", f"H_{n_value} = {value}")]

    def _solve_zeta_partial_sum(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        s_value = p.data["s"]
        terms = int(p.data["terms"])
        if s_value <= 1:
            raise ValueError("The zeta series partial sum converges only for s > 1.")

        value = sum(1 / (k**s_value) for k in range(1, terms + 1))

        answer = AnalyticNumberTheoryAnswer(
            topic="riemann_zeta",
            conclusion="Computed finite partial sum approximation to zeta(s).",
            result={"s": s_value, "terms": terms, "zeta_partial_sum": value},
            assumptions=["Dirichlet series zeta(s)=Sum 1/n^s for s>1.", "Finite truncation approximation."],
            checks=["Summed n=1 to terms."],
            confidence=0.92,
            next_steps=["Ask for Euler product approximation."],
        )
        return answer, [Step("Compute zeta partial sum", str(value))]

    def _solve_eta_partial_sum(self, p: AnalyticNumberTheoryProblem) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        s_value = p.data["s"]
        terms = int(p.data["terms"])

        value = sum(((-1) ** (k - 1)) / (k**s_value) for k in range(1, terms + 1))

        answer = AnalyticNumberTheoryAnswer(
            topic="dirichlet_eta",
            conclusion="Computed finite partial sum approximation to eta(s).",
            result={"s": s_value, "terms": terms, "eta_partial_sum": value},
            assumptions=["eta(s)=Sum(-1)^(n-1)/n^s.", "Finite truncation approximation."],
            checks=["Alternating terms summed directly."],
            confidence=0.92,
            next_steps=["Ask for relation eta(s)=(1-2^(1-s))zeta(s)."],
        )
        return answer, [Step("Compute eta partial sum", str(value))]

    def _solve_euler_product_zeta(
        self, p: AnalyticNumberTheoryProblem
    ) -> tuple[AnalyticNumberTheoryAnswer, list[Step]]:
        s_value = p.data["s"]
        prime_limit = int(p.data["prime_limit"])
        if s_value <= 1:
            raise ValueError("Euler product for zeta converges absolutely for s > 1.")

        primes = self._primes_up_to(prime_limit)
        product = 1.0
        for prime in primes:
            product *= 1 / (1 - prime ** (-s_value))

        answer = AnalyticNumberTheoryAnswer(
            topic="euler_product",
            conclusion="Computed finite Euler product approximation to zeta(s).",
            result={"s": s_value, "prime_limit": prime_limit, "prime_count": len(primes), "euler_product": product},
            assumptions=["Finite product over primes <= prime_limit.", "Requires s>1."],
            checks=["Product Prod(1-p^-s)^-1 evaluated."],
            confidence=0.91,
            next_steps=["Compare with zeta partial sum."],
        )
        return answer, [Step("Compute Euler product over primes", str(product))]

    def _coerce(self, problem: dict[str, Any]) -> AnalyticNumberTheoryProblem:
        if isinstance(problem, AnalyticNumberTheoryProblem):
            return problem
        return AnalyticNumberTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("pi", "pi").replace("π", "pi").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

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

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "analytic number theory": "analytic_number_theory",
            "prime number theorem": "prime_number_theorem",
            "prime counting": "prime_counting_function",
            "riemann zeta": "riemann_zeta",
            "zeta": "riemann_zeta",
            "dirichlet eta": "dirichlet_eta",
            "eta": "dirichlet_eta",
            "euler product": "euler_product",
            "chebyshev": "chebyshev_functions",
            "von mangoldt": "von_mangoldt",
            "mobius": "mobius_function",
            "mertens": "mertens_function",
            "divisor": "divisor_functions",
            "asymptotic": "asymptotic_notation",
            "big o": "asymptotic_notation",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "analytic_number_theory"

    @staticmethod
    def _primes_up_to(n: int) -> list[int]:
        if n < 2:
            return []

        sieve = [True] * (n + 1)
        sieve[0] = False
        sieve[1] = False

        for p in range(2, int(math.sqrt(n)) + 1):
            if sieve[p]:
                for multiple in range(p * p, n + 1, p):
                    sieve[multiple] = False

        return [i for i, is_prime in enumerate(sieve) if is_prime]

    @staticmethod
    def _factor(n: int) -> dict[int, int]:
        if n <= 0:
            raise ValueError("n must be positive.")

        result: dict[int, int] = {}
        d = 2

        while d * d <= n:
            while n % d == 0:
                result[d] = result.get(d, 0) + 1
                n //= d
            d += 1

        if n > 1:
            result[n] = result.get(n, 0) + 1

        return result

    @classmethod
    def _von_mangoldt_value(cls, n: int) -> float:
        if n < 1:
            raise ValueError("n must be positive.")
        if n == 1:
            return 0.0

        factors = cls._factor(n)

        if len(factors) == 1:
            prime = next(iter(factors))
            return math.log(prime)

        return 0.0

    @classmethod
    def _mobius_value(cls, n: int) -> int:
        if n < 1:
            raise ValueError("n must be positive.")
        if n == 1:
            return 1

        factors = cls._factor(n)

        if any(exp > 1 for exp in factors.values()):
            return 0

        return -1 if len(factors) % 2 else 1

    @classmethod
    def _divisor_count_value(cls, n: int) -> int:
        factors = cls._factor(n)
        total = 1
        for exp in factors.values():
            total *= exp + 1
        return total

    @classmethod
    def _divisor_sum_value(cls, n: int) -> int:
        factors = cls._factor(n)
        total = 1
        for prime, exp in factors.items():
            total *= (prime ** (exp + 1) - 1) // (prime - 1)
        return total

    @classmethod
    def _phi(cls, n: int) -> int:
        if n <= 0:
            raise ValueError("n must be positive.")

        result = n
        for prime in cls._factor(n):
            result -= result // prime

        return result

    @staticmethod
    def _numeric_log_integral(x: float, intervals: int = 10_000) -> float:
        start = 2.0
        if x <= start:
            return 0.0

        h = (x - start) / intervals
        total = 0.0

        for i in range(intervals + 1):
            t = start + i * h
            weight = 0.5 if i in {0, intervals} else 1.0
            total += weight * (1 / math.log(t))

        return total * h

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)
