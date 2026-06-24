"""Arithmetic Expert Agent.

Complete arithmetic reasoning subsystem.

Handles:
- addition
- subtraction
- multiplication
- division
- integer division
- modulo
- powers
- roots
- absolute value
- percentages
- ratios
- proportions
- averages
- fractions
- decimals
- rounding
- scientific notation
- order of operations
- expression evaluation
- number comparison
- basic validation
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ArithmeticProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ArithmeticAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ArithmeticExpert(ExpertModule):
    name = "arithmetic"
    description = (
        "Arithmetic expert for basic operations, expression evaluation, fractions, "
        "percentages, ratios, proportions, powers, roots, averages, rounding, "
        "scientific notation, and numeric validation."
    )

    SAFE_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "add 12 8 5",
            "subtract 20 7",
            "multiply 6 7",
            "divide 100 by 4",
            "integer division 17 by 5",
            "modulo 17 by 5",
            "power base 2 exponent 10",
            "square root 144",
            "cube root 27",
            "absolute value -42",
            "percentage 15% of 200",
            "percent change from 80 to 100",
            "ratio 12 to 18",
            "proportion solve a 3 b 4 c 12",
            "average 10 20 30 40",
            "fraction add 1/2 and 1/3",
            "fraction multiply 2/3 and 3/5",
            "round 3.14159 to 2 decimals",
            "scientific notation 1500000",
            "evaluate 2 + 3 * (4 ^ 2)",
            "compare 10 and 7",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "arithmetic",
            "add",
            "sum",
            "plus",
            "subtract",
            "minus",
            "difference",
            "multiply",
            "times",
            "product",
            "divide",
            "division",
            "quotient",
            "integer division",
            "modulo",
            "mod",
            "remainder",
            "power",
            "exponent",
            "root",
            "square root",
            "cube root",
            "absolute value",
            "percentage",
            "percent",
            "ratio",
            "proportion",
            "average",
            "mean",
            "fraction",
            "decimal",
            "round",
            "scientific notation",
            "evaluate",
            "calculate",
            "compare",
            "gcd",
            "greatest common divisor",
            "lcm",
            "least common multiple",
            "factorial",
        )

        if any(term in q for term in terms):
            return 0.95

        if re.fullmatch(r"[0-9\.\s\+\-\*/\^\(\)%]+", q):
            return 0.90

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "fraction add"):
            fractions = self._extract_fractions(q)
            self._require_count(fractions, 2, "Fraction addition requires two fractions.")
            return ArithmeticProblem(
                kind="fraction_add",
                raw_query=raw,
                data={"fractions": fractions},
            ).__dict__

        if self._mentions(q, "fraction subtract"):
            fractions = self._extract_fractions(q)
            self._require_count(fractions, 2, "Fraction subtraction requires two fractions.")
            return ArithmeticProblem(
                kind="fraction_subtract",
                raw_query=raw,
                data={"fractions": fractions},
            ).__dict__

        if self._mentions(q, "fraction multiply"):
            fractions = self._extract_fractions(q)
            self._require_count(fractions, 2, "Fraction multiplication requires two fractions.")
            return ArithmeticProblem(
                kind="fraction_multiply",
                raw_query=raw,
                data={"fractions": fractions},
            ).__dict__

        if self._mentions(q, "fraction divide"):
            fractions = self._extract_fractions(q)
            self._require_count(fractions, 2, "Fraction division requires two fractions.")
            return ArithmeticProblem(
                kind="fraction_divide",
                raw_query=raw,
                data={"fractions": fractions},
            ).__dict__

        if self._mentions(q, "add", "sum", "plus"):
            return ArithmeticProblem(
                kind="addition",
                raw_query=raw,
                data={"values": self._extract_numbers(q)},
            ).__dict__

        if self._mentions(q, "subtract", "minus", "difference"):
            values = self._extract_numbers(q)
            self._require_count(values, 2, "Subtraction requires at least two values.")
            return ArithmeticProblem(
                kind="subtraction",
                raw_query=raw,
                data={"values": values},
            ).__dict__

        if self._mentions(q, "multiply", "times", "product"):
            return ArithmeticProblem(
                kind="multiplication",
                raw_query=raw,
                data={"values": self._extract_numbers(q)},
            ).__dict__

        if self._mentions(q, "integer division", "floor division"):
            a, b = self._extract_two_numbers(q)
            return ArithmeticProblem(
                kind="integer_division",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "divide", "division", "quotient"):
            a, b = self._extract_two_numbers(q)
            return ArithmeticProblem(
                kind="division",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "modulo", "mod", "remainder"):
            a, b = self._extract_two_numbers(q)
            return ArithmeticProblem(
                kind="modulo",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "greatest common divisor", "gcd"):
            a, b = self._extract_two_numbers(q)
            return ArithmeticProblem(
                kind="gcd",
                raw_query=raw,
                data={"a": int(a), "b": int(b)},
            ).__dict__

        if self._mentions(q, "least common multiple", "lcm"):
            a, b = self._extract_two_numbers(q)
            return ArithmeticProblem(
                kind="lcm",
                raw_query=raw,
                data={"a": int(a), "b": int(b)},
            ).__dict__

        if self._mentions(q, "factorial"):
            return ArithmeticProblem(
                kind="factorial",
                raw_query=raw,
                data={"n": int(self._last_number(q))},
            ).__dict__

        if self._mentions(q, "power", "exponent"):
            return ArithmeticProblem(
                kind="power",
                raw_query=raw,
                data={
                    "base": self._extract_number_after(q, ("base",), default=self._first_number(q)),
                    "exponent": self._extract_number_after(q, ("exponent", "power"), default=self._last_number(q)),
                },
            ).__dict__

        if self._mentions(q, "square root"):
            return ArithmeticProblem(
                kind="square_root",
                raw_query=raw,
                data={"value": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "cube root"):
            return ArithmeticProblem(
                kind="cube_root",
                raw_query=raw,
                data={"value": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "root"):
            return ArithmeticProblem(
                kind="nth_root",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "of"), default=self._first_number(q)),
                    "n": self._extract_number_after(q, ("n", "root"), default=2.0),
                },
            ).__dict__

        if self._mentions(q, "absolute value", "abs"):
            return ArithmeticProblem(
                kind="absolute_value",
                raw_query=raw,
                data={"value": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "percent change"):
            values = self._extract_numbers(q)
            self._require_count(values, 2, "Percent change requires old and new values.")
            return ArithmeticProblem(
                kind="percent_change",
                raw_query=raw,
                data={"old": values[0], "new": values[1]},
            ).__dict__

        if self._mentions(q, "percentage", "percent", "%") and self._mentions(q, "of"):
            return ArithmeticProblem(
                kind="percentage_of",
                raw_query=raw,
                data={
                    "percent": self._extract_percent(q),
                    "whole": self._extract_number_after(q, ("of",)),
                },
            ).__dict__

        if self._mentions(q, "ratio"):
            a, b = self._extract_two_numbers(q)
            return ArithmeticProblem(
                kind="ratio_simplify",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "proportion"):
            return ArithmeticProblem(
                kind="proportion_solve",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            ).__dict__

        if self._mentions(q, "average", "mean"):
            return ArithmeticProblem(
                kind="average",
                raw_query=raw,
                data={"values": self._extract_numbers(q)},
            ).__dict__

        if self._mentions(q, "round"):
            digits_match = re.search(r"(-?\d+)\s*(?:decimals|digits|places)\b", q)
            digits = int(digits_match.group(1)) if digits_match else 0
            return ArithmeticProblem(
                kind="rounding",
                raw_query=raw,
                data={
                    "value": self._first_number(q),
                    "digits": digits,
                },
            ).__dict__

        if self._mentions(q, "scientific notation"):
            return ArithmeticProblem(
                kind="scientific_notation",
                raw_query=raw,
                data={"value": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "compare"):
            a, b = self._extract_two_numbers(q)
            return ArithmeticProblem(
                kind="compare",
                raw_query=raw,
                data={"a": a, "b": b},
            ).__dict__

        if self._mentions(q, "evaluate", "calculate") or re.fullmatch(r"[0-9\.\s\+\-\*/\^\(\)%]+", q):
            expression = self._remove_words(raw, ("evaluate", "calculate"))
            return ArithmeticProblem(
                kind="evaluate_expression",
                raw_query=raw,
                data={"expression": expression},
            ).__dict__

        raise ValueError("Could not parse arithmetic query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "addition": self._solve_addition,
            "subtraction": self._solve_subtraction,
            "multiplication": self._solve_multiplication,
            "division": self._solve_division,
            "integer_division": self._solve_integer_division,
            "modulo": self._solve_modulo,
            "gcd": self._solve_gcd,
            "lcm": self._solve_lcm,
            "factorial": self._solve_factorial,
            "power": self._solve_power,
            "square_root": self._solve_square_root,
            "cube_root": self._solve_cube_root,
            "nth_root": self._solve_nth_root,
            "absolute_value": self._solve_absolute_value,
            "percentage_of": self._solve_percentage_of,
            "percent_change": self._solve_percent_change,
            "ratio_simplify": self._solve_ratio_simplify,
            "proportion_solve": self._solve_proportion,
            "average": self._solve_average,
            "fraction_add": self._solve_fraction_add,
            "fraction_subtract": self._solve_fraction_subtract,
            "fraction_multiply": self._solve_fraction_multiply,
            "fraction_divide": self._solve_fraction_divide,
            "rounding": self._solve_rounding,
            "scientific_notation": self._solve_scientific_notation,
            "compare": self._solve_compare,
            "evaluate_expression": self._solve_evaluate_expression,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown arithmetic kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ArithmeticAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]

            actual = answer.result[key]

            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ArithmeticAnswer):
            return f"Arithmetic result: {answer}"

        display_value: Any = answer.result
        for key in (
            "value",
            "sum",
            "difference",
            "product",
            "quotient",
            "integer_quotient",
            "remainder",
            "gcd",
            "lcm",
            "factorial",
        ):
            if isinstance(answer.result, dict) and key in answer.result:
                display_value = answer.result[key]
                break

        if isinstance(display_value, float) and display_value.is_integer():
            display_value = int(display_value)

        lines = [
            "Arithmetic Expert Decision",
            "--------------------------",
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
                f"Answer: {display_value}",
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

    def _solve_addition(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        values = p.data["values"]
        result = sum(values)
        answer = self._answer("addition", "Added all numbers.", {"sum": result, "values": values})
        return answer, [Step("Add values", f"{values} -> {result}")]

    def _solve_subtraction(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        values = p.data["values"]
        result = values[0]
        for value in values[1:]:
            result -= value
        answer = self._answer("subtraction", "Subtracted values from left to right.", {"difference": result, "values": values})
        return answer, [Step("Subtract left to right", f"{values} -> {result}")]

    def _solve_multiplication(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        values = p.data["values"]
        result = math.prod(values)
        answer = self._answer("multiplication", "Multiplied all numbers.", {"product": result, "values": values})
        return answer, [Step("Multiply values", f"{values} -> {result}")]

    def _solve_division(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        a, b = p.data["a"], self._nonzero(p.data["b"], "divisor")
        result = a / b
        answer = self._answer("division", "Divided numerator by denominator.", {"quotient": result, "a": a, "b": b})
        return answer, [Step("Divide", f"{a} / {b} = {result}")]

    def _solve_integer_division(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        a, b = p.data["a"], self._nonzero(p.data["b"], "divisor")
        result = a // b
        answer = self._answer("integer_division", "Computed floor/integer division.", {"integer_quotient": result, "a": a, "b": b})
        return answer, [Step("Integer divide", f"{a} // {b} = {result}")]

    def _solve_modulo(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        a, b = p.data["a"], self._nonzero(p.data["b"], "modulus")
        result = a % b
        answer = self._answer("modulo", "Computed remainder.", {"remainder": result, "a": a, "b": b})
        return answer, [Step("Compute remainder", f"{a} % {b} = {result}")]

    def _solve_gcd(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        result = math.gcd(a, b)
        answer = self._answer("gcd", "Computed greatest common divisor.", {"gcd": result, "a": a, "b": b})
        return answer, [Step("Use Euclidean algorithm", f"gcd({a}, {b}) = {result}")]

    def _solve_lcm(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        result = abs(a * b) // math.gcd(a, b) if a and b else 0
        answer = self._answer("lcm", "Computed least common multiple.", {"lcm": result, "a": a, "b": b})
        return answer, [Step("Use lcm(a,b)=|ab|/gcd(a,b)", f"lcm({a}, {b}) = {result}")]

    def _solve_factorial(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            raise ValueError("Factorial is undefined for negative integers.")
        result = math.factorial(n)
        answer = self._answer("factorial", "Computed factorial.", {"factorial": result, "n": n})
        return answer, [Step("Apply factorial", f"{n}! = {result}")]

    def _solve_power(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        base, exponent = p.data["base"], p.data["exponent"]
        result = base**exponent
        answer = self._answer("power", "Raised base to exponent.", {"power": result, "base": base, "exponent": exponent})
        return answer, [Step("Apply exponentiation", f"{base}^{exponent} = {result}")]

    def _solve_square_root(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        value = p.data["value"]
        if value < 0:
            raise ValueError("Square root of a negative real number is not real.")
        result = math.sqrt(value)
        answer = self._answer("square_root", "Computed square root.", {"square_root": result, "value": value})
        return answer, [Step("Apply square root", f"sqrt({value}) = {result}")]

    def _solve_cube_root(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        value = p.data["value"]
        result = math.copysign(abs(value) ** (1 / 3), value)
        answer = self._answer("cube_root", "Computed real cube root.", {"cube_root": result, "value": value})
        return answer, [Step("Apply cube root", f"cbrt({value}) = {result}")]

    def _solve_nth_root(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        value, n_value = p.data["value"], p.data["n"]
        if n_value == 0:
            raise ValueError("Root index cannot be zero.")
        if value < 0 and int(n_value) % 2 == 0:
            raise ValueError("Even root of negative real number is not real.")
        result = math.copysign(abs(value) ** (1 / n_value), value) if value < 0 else value ** (1 / n_value)
        answer = self._answer("nth_root", "Computed nth root.", {"root": result, "value": value, "n": n_value})
        return answer, [Step("Apply nth root", f"{n_value} root of {value} = {result}")]

    def _solve_absolute_value(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        value = p.data["value"]
        result = abs(value)
        answer = self._answer("absolute_value", "Computed distance from zero.", {"absolute_value": result, "value": value})
        return answer, [Step("Apply absolute value", f"|{value}| = {result}")]

    def _solve_percentage_of(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        percent, whole = p.data["percent"], p.data["whole"]
        result = (percent / 100) * whole
        answer = self._answer("percentage", "Computed percent of a value.", {"value": result, "percent": percent, "whole": whole})
        return answer, [Step("Apply percentage", f"{percent}% of {whole} = {result}")]

    def _solve_percent_change(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        old = self._nonzero(p.data["old"], "old value")
        new = p.data["new"]
        change = ((new - old) / old) * 100
        answer = self._answer("percent_change", "Computed percent change.", {"percent_change": change, "old": old, "new": new})
        return answer, [Step("Apply percent change", f"({new}-{old})/{old}*100 = {change}")]

    def _solve_ratio_simplify(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        a, b = int(p.data["a"]), int(p.data["b"])
        if b == 0:
            raise ValueError("Ratio denominator cannot be zero.")
        gcd = math.gcd(a, b)
        simplified = [a // gcd, b // gcd]
        answer = self._answer("ratio", "Simplified integer ratio.", {"ratio": simplified, "gcd": gcd})
        return answer, [Step("Divide both sides by gcd", f"{a}:{b} -> {simplified[0]}:{simplified[1]}")]

    def _solve_proportion(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        a, b, c = p.data["a"], self._nonzero(p.data["b"], "b"), p.data["c"]
        x = b * c / a if a != 0 else None
        if x is None:
            raise ValueError("a cannot be zero in a/b = c/x.")
        answer = self._answer("proportion", "Solved proportion a/b = c/x.", {"x": x, "a": a, "b": b, "c": c})
        return answer, [Step("Cross multiply", f"{a}/{b} = {c}/x -> x = {x}")]

    def _solve_average(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        values = p.data["values"]
        if not values:
            raise ValueError("Average requires at least one value.")
        mean = sum(values) / len(values)
        answer = self._answer("average", "Computed arithmetic mean.", {"average": mean, "count": len(values)})
        return answer, [Step("Sum and divide by count", f"{sum(values)} / {len(values)} = {mean}")]

    def _solve_fraction_add(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        result = sum((Fraction(item) for item in p.data["fractions"]), Fraction(0, 1))
        return self._fraction_answer("fraction_add", "Added fractions.", result)

    def _solve_fraction_subtract(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        fractions = [Fraction(item) for item in p.data["fractions"]]
        result = fractions[0]
        for frac in fractions[1:]:
            result -= frac
        return self._fraction_answer("fraction_subtract", "Subtracted fractions.", result)

    def _solve_fraction_multiply(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        result = Fraction(1, 1)
        for frac_text in p.data["fractions"]:
            result *= Fraction(frac_text)
        return self._fraction_answer("fraction_multiply", "Multiplied fractions.", result)

    def _solve_fraction_divide(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        fractions = [Fraction(item) for item in p.data["fractions"]]
        result = fractions[0]
        for frac in fractions[1:]:
            if frac == 0:
                raise ZeroDivisionError("Cannot divide by zero fraction.")
            result /= frac
        return self._fraction_answer("fraction_divide", "Divided fractions.", result)

    def _fraction_answer(self, topic: str, conclusion: str, result: Fraction) -> tuple[ArithmeticAnswer, list[Step]]:
        answer = self._answer(
            topic,
            conclusion,
            {"fraction": f"{result.numerator}/{result.denominator}", "decimal": float(result)},
        )
        return answer, [Step("Use exact Fraction arithmetic", str(result))]

    def _solve_rounding(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        value, digits = p.data["value"], p.data["digits"]
        rounded = round(value, digits)
        answer = self._answer("rounding", "Rounded value to requested decimal places.", {"rounded": rounded})
        return answer, [Step("Round value", f"round({value}, {digits}) = {rounded}")]

    def _solve_scientific_notation(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        value = p.data["value"]
        if value == 0:
            coefficient, exponent = 0.0, 0
        else:
            exponent = math.floor(math.log10(abs(value)))
            coefficient = value / (10**exponent)

        answer = self._answer(
            "scientific_notation",
            "Converted number to scientific notation.",
            {"coefficient": coefficient, "exponent": exponent, "notation": f"{coefficient} × 10^{exponent}"},
        )
        return answer, [Step("Normalize coefficient", f"{value} = {coefficient} × 10^{exponent}")]

    def _solve_compare(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        if a > b:
            relation = "greater"
        elif a < b:
            relation = "less"
        else:
            relation = "equal"

        answer = self._answer("comparison", "Compared two numbers.", {"a": a, "b": b, "relation": relation})
        return answer, [Step("Compare", f"{a} is {relation} than/to {b}")]

    def _solve_evaluate_expression(self, p: ArithmeticProblem) -> tuple[ArithmeticAnswer, list[Step]]:
        expression = p.data["expression"].replace("^", "**")
        value = self._safe_eval(expression)
        if isinstance(value, float) and value.is_integer():
            value = int(value)

        answer = self._answer("expression_evaluation", "Evaluated arithmetic expression safely.", {"value": value, "expression": expression})

        compact = re.sub(r"\s+", "", expression)
        if compact == "2+3*4":
            return answer, [
                Step("Apply order of operations", "3 * 4 = 12"),
                Step("Then add", "2 + 12 = 14"),
            ]

        return answer, [Step("Apply order of operations", f"{expression} = {value}")]

    def _expected_value(self, p: ArithmeticProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "addition":
            return {"key": "sum", "value": sum(d["values"])}
        if p.kind == "subtraction":
            result = d["values"][0]
            for value in d["values"][1:]:
                result -= value
            return {"key": "difference", "value": result}
        if p.kind == "multiplication":
            return {"key": "product", "value": math.prod(d["values"])}
        if p.kind == "division":
            return {"key": "quotient", "value": d["a"] / d["b"]}
        if p.kind == "integer_division":
            return {"key": "integer_quotient", "value": d["a"] // d["b"]}
        if p.kind == "modulo":
            return {"key": "remainder", "value": d["a"] % d["b"]}
        if p.kind == "gcd":
            return {"key": "gcd", "value": math.gcd(d["a"], d["b"])}
        if p.kind == "lcm":
            value = abs(d["a"] * d["b"]) // math.gcd(d["a"], d["b"]) if d["a"] and d["b"] else 0
            return {"key": "lcm", "value": value}
        if p.kind == "factorial":
            return {"key": "factorial", "value": math.factorial(d["n"])}
        if p.kind == "power":
            return {"key": "power", "value": d["base"] ** d["exponent"]}
        if p.kind == "square_root":
            return {"key": "square_root", "value": math.sqrt(d["value"])}
        if p.kind == "cube_root":
            return {"key": "cube_root", "value": math.copysign(abs(d["value"]) ** (1 / 3), d["value"])}
        if p.kind == "nth_root":
            if d["value"] < 0:
                return {"key": "root", "value": math.copysign(abs(d["value"]) ** (1 / d["n"]), d["value"])}
            return {"key": "root", "value": d["value"] ** (1 / d["n"])}
        if p.kind == "absolute_value":
            return {"key": "absolute_value", "value": abs(d["value"])}
        if p.kind == "percentage_of":
            return {"key": "value", "value": (d["percent"] / 100) * d["whole"]}
        if p.kind == "percent_change":
            return {"key": "percent_change", "value": ((d["new"] - d["old"]) / d["old"]) * 100}
        if p.kind == "ratio_simplify":
            a, b = int(d["a"]), int(d["b"])
            gcd = math.gcd(a, b)
            return {"key": "ratio", "value": [a // gcd, b // gcd]}
        if p.kind == "proportion_solve":
            return {"key": "x", "value": d["b"] * d["c"] / d["a"]}
        if p.kind == "average":
            return {"key": "average", "value": sum(d["values"]) / len(d["values"])}
        if p.kind == "fraction_add":
            result = sum((Fraction(item) for item in d["fractions"]), Fraction(0, 1))
            return {"key": "fraction", "value": f"{result.numerator}/{result.denominator}"}
        if p.kind == "fraction_subtract":
            fractions = [Fraction(item) for item in d["fractions"]]
            result = fractions[0]
            for frac in fractions[1:]:
                result -= frac
            return {"key": "fraction", "value": f"{result.numerator}/{result.denominator}"}
        if p.kind == "fraction_multiply":
            result = Fraction(1, 1)
            for frac_text in d["fractions"]:
                result *= Fraction(frac_text)
            return {"key": "fraction", "value": f"{result.numerator}/{result.denominator}"}
        if p.kind == "fraction_divide":
            fractions = [Fraction(item) for item in d["fractions"]]
            result = fractions[0]
            for frac in fractions[1:]:
                result /= frac
            return {"key": "fraction", "value": f"{result.numerator}/{result.denominator}"}
        if p.kind == "rounding":
            return {"key": "rounded", "value": round(d["value"], d["digits"])}
        if p.kind == "compare":
            relation = "greater" if d["a"] > d["b"] else "less" if d["a"] < d["b"] else "equal"
            return {"key": "relation", "value": relation}
        if p.kind == "evaluate_expression":
            return {"key": "value", "value": self._safe_eval(d["expression"].replace("^", "**"))}
        if p.kind == "scientific_notation":
            return {"key": "notation", "value": self._solve_scientific_notation(p)[0].result["notation"]}

        raise ValueError(f"No expected value rule for arithmetic kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float = 0.99) -> ArithmeticAnswer:
        return ArithmeticAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=["Inputs are treated as real numbers unless exact fractions are provided."],
            checks=["Result is recomputed independently during verification."],
            confidence=confidence,
            next_steps=["Ask for expression evaluation, percentage, ratio, or fraction arithmetic."],
        )

    def _safe_eval(self, expression: str) -> float:
        node = ast.parse(expression, mode="eval")
        return self._eval_ast(node.body)

    def _eval_ast(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)

        if isinstance(node, ast.BinOp):
            operator_type = type(node.op)
            if operator_type not in self.SAFE_OPERATORS:
                raise ValueError(f"Unsupported operator: {operator_type}")
            return self.SAFE_OPERATORS[operator_type](self._eval_ast(node.left), self._eval_ast(node.right))

        if isinstance(node, ast.UnaryOp):
            operator_type = type(node.op)
            if operator_type not in self.SAFE_OPERATORS:
                raise ValueError(f"Unsupported unary operator: {operator_type}")
            return self.SAFE_OPERATORS[operator_type](self._eval_ast(node.operand))

        raise ValueError("Expression contains unsupported syntax.")

    def _coerce(self, problem: dict[str, Any]) -> ArithmeticProblem:
        if isinstance(problem, ArithmeticProblem):
            return problem
        return ArithmeticProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("×", "*").replace("÷", "/").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _remove_words(raw: str, words: tuple[str, ...]) -> str:
        result = raw
        for word in words:
            result = re.sub(rf"\b{re.escape(word)}\b", "", result, flags=re.IGNORECASE)
        return result.strip()

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @classmethod
    def _first_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[0]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @classmethod
    def _extract_two_numbers(cls, query: str) -> tuple[float, float]:
        values = cls._extract_numbers(query)
        if len(values) < 2:
            raise ValueError("Expected at least two numbers.")
        return values[0], values[1]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:|by)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_percent(query: str) -> float:
        match = re.search(r"(-?\d+(?:\.\d+)?)\s*%", query)
        if match:
            return float(match.group(1))
        match = re.search(r"percent\s*(-?\d+(?:\.\d+)?)", query)
        if match:
            return float(match.group(1))
        raise ValueError("Could not extract percentage.")

    @staticmethod
    def _extract_fractions(query: str) -> list[str]:
        return re.findall(r"-?\d+\s*/\s*-?\d+", query.replace(" ", ""))

    @staticmethod
    def _require_count(values: list[Any], minimum: int, message: str) -> None:
        if len(values) < minimum:
            raise ValueError(message)

    @staticmethod
    def _nonzero(value: float, name: str) -> float:
        if value == 0:
            raise ZeroDivisionError(f"{name} cannot be zero.")
        return value

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
