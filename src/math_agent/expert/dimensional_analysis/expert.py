"""Dimensional Analysis Expert Agent.

Complete dimensional-analysis reasoning subsystem.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for

Dimension = dict[str, float]


@dataclass(frozen=True)
class DimensionalAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DimensionalAnalysisAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DimensionalAnalysisExpert(ExpertModule):
    name = "dimensional_analysis"
    description = (
        "Dimensional analysis expert for base dimensions, dimensional homogeneity, "
        "derived dimensions, unit consistency, Buckingham Pi theorem, dimensionless "
        "numbers, scaling laws, and product/power dimension algebra."
    )

    BASE_KEYS = ("M", "L", "T", "I", "Theta", "N", "J")
    EPSILON = 1e-12

    NAMED_DIMENSIONS: dict[str, Dimension] = {
        "dimensionless": {},
        "mass": {"M": 1},
        "length": {"L": 1},
        "time": {"T": 1},
        "current": {"I": 1},
        "temperature": {"Theta": 1},
        "amount": {"N": 1},
        "luminous_intensity": {"J": 1},
        "area": {"L": 2},
        "volume": {"L": 3},
        "velocity": {"L": 1, "T": -1},
        "speed": {"L": 1, "T": -1},
        "acceleration": {"L": 1, "T": -2},
        "force": {"M": 1, "L": 1, "T": -2},
        "momentum": {"M": 1, "L": 1, "T": -1},
        "energy": {"M": 1, "L": 2, "T": -2},
        "work": {"M": 1, "L": 2, "T": -2},
        "power": {"M": 1, "L": 2, "T": -3},
        "pressure": {"M": 1, "L": -1, "T": -2},
        "stress": {"M": 1, "L": -1, "T": -2},
        "density": {"M": 1, "L": -3},
        "frequency": {"T": -1},
        "angular_frequency": {"T": -1},
        "charge": {"I": 1, "T": 1},
        "voltage": {"M": 1, "L": 2, "T": -3, "I": -1},
        "resistance": {"M": 1, "L": 2, "T": -3, "I": -2},
        "capacitance": {"M": -1, "L": -2, "T": 4, "I": 2},
        "magnetic_field": {"M": 1, "T": -2, "I": -1},
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define dimensional analysis",
            "dimension quantity force",
            "dimension quantity energy",
            "dimension multiply force length",
            "dimension divide energy time",
            "dimension power velocity exponent 2",
            "check same dimension force mass acceleration",
            "check equation left force right mass acceleration",
            "check equation left energy right force length",
            "is dimensionless quantity frequency time",
            "buckingham variables 6 base_dimensions 3",
            "reynolds check density velocity length viscosity",
            "froude check velocity gravity length",
            "mach check velocity speed",
            "scale ratio power_law base_ratio 2 exponent 3",
            "pendulum period dimension length gravity",
            "kinetic energy dimension mass velocity",
            "pressure dimension force area",
            "density dimension mass volume",
            "frequency dimension time",
            "parse dimension M1 L2 T-2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "dimensional analysis",
            "dimension quantity",
            "dimension multiply",
            "dimension divide",
            "dimension power",
            "check same dimension",
            "check equation",
            "dimensionless",
            "buckingham",
            "reynolds check",
            "froude check",
            "mach check",
            "scale ratio",
            "pendulum period dimension",
            "kinetic energy dimension",
            "pressure dimension",
            "density dimension",
            "frequency dimension",
            "parse dimension",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DimensionalAnalysisProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "dimension quantity"):
            return DimensionalAnalysisProblem(
                kind="dimension_quantity",
                raw_query=raw,
                data={"quantity": self._extract_word_after(q, "quantity")},
            ).__dict__

        if self._mentions(q, "dimension multiply"):
            return DimensionalAnalysisProblem(
                kind="dimension_multiply",
                raw_query=raw,
                data={"quantities": self._extract_words_after(q, "multiply")},
            ).__dict__

        if self._mentions(q, "dimension divide"):
            words = self._extract_words_after(q, "divide")
            if len(words) < 2:
                raise ValueError("Dimension divide requires numerator and denominator.")
            return DimensionalAnalysisProblem(
                kind="dimension_divide",
                raw_query=raw,
                data={"numerator": words[0], "denominator": words[1]},
            ).__dict__

        if self._mentions(q, "dimension power"):
            return DimensionalAnalysisProblem(
                kind="dimension_power",
                raw_query=raw,
                data={
                    "quantity": self._extract_word_after(q, "power"),
                    "exponent": self._extract_number_after(q, ("exponent",)),
                },
            ).__dict__

        if self._mentions(q, "check same dimension"):
            body = self._extract_expression_after(raw, "check same dimension")
            left, right = self._split_two_expressions(body)
            return DimensionalAnalysisProblem(
                kind="check_same_dimension",
                raw_query=raw,
                data={"left": left, "right": right},
            ).__dict__

        if self._mentions(q, "check equation"):
            return DimensionalAnalysisProblem(
                kind="check_equation_dimension",
                raw_query=raw,
                data={
                    "left": self._extract_expression_between(raw, "left", "right"),
                    "right": self._extract_expression_after(raw, "right"),
                },
            ).__dict__

        if self._mentions(q, "is dimensionless"):
            return DimensionalAnalysisProblem(
                kind="is_dimensionless",
                raw_query=raw,
                data={"expression": self._extract_expression_after(raw, "quantity")},
            ).__dict__

        if self._mentions(q, "buckingham"):
            return DimensionalAnalysisProblem(
                kind="buckingham_pi_count",
                raw_query=raw,
                data={
                    "variables": int(self._extract_positive_number_after(q, ("variables",))),
                    "base_dimensions": int(self._extract_nonnegative_number_after(q, ("base_dimensions",))),
                },
            ).__dict__

        if self._mentions(q, "reynolds check"):
            return DimensionalAnalysisProblem(kind="reynolds_dimensionless_check", raw_query=raw, data={}).__dict__

        if self._mentions(q, "froude check"):
            return DimensionalAnalysisProblem(kind="froude_dimensionless_check", raw_query=raw, data={}).__dict__

        if self._mentions(q, "mach check"):
            return DimensionalAnalysisProblem(kind="mach_dimensionless_check", raw_query=raw, data={}).__dict__

        if self._mentions(q, "scale ratio"):
            return DimensionalAnalysisProblem(
                kind="scale_ratio_power_law",
                raw_query=raw,
                data={
                    "base_ratio": self._extract_positive_number_after(q, ("base_ratio",)),
                    "exponent": self._extract_number_after(q, ("exponent",)),
                },
            ).__dict__

        if self._mentions(q, "pendulum period dimension"):
            return DimensionalAnalysisProblem(kind="pendulum_period_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "kinetic energy dimension"):
            return DimensionalAnalysisProblem(kind="kinetic_energy_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "pressure dimension"):
            return DimensionalAnalysisProblem(kind="pressure_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "density dimension"):
            return DimensionalAnalysisProblem(kind="density_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "frequency dimension"):
            return DimensionalAnalysisProblem(kind="frequency_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "parse dimension"):
            return DimensionalAnalysisProblem(
                kind="parse_dimension",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "parse dimension")},
            ).__dict__

        raise ValueError("Could not parse dimensional analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "dimension_quantity": self._solve_dimension_quantity,
            "dimension_multiply": self._solve_dimension_multiply,
            "dimension_divide": self._solve_dimension_divide,
            "dimension_power": self._solve_dimension_power,
            "check_same_dimension": self._solve_check_same_dimension,
            "check_equation_dimension": self._solve_check_equation_dimension,
            "is_dimensionless": self._solve_is_dimensionless,
            "buckingham_pi_count": self._solve_buckingham_pi_count,
            "reynolds_dimensionless_check": self._solve_reynolds_check,
            "froude_dimensionless_check": self._solve_froude_check,
            "mach_dimensionless_check": self._solve_mach_check,
            "scale_ratio_power_law": self._solve_scale_ratio_power_law,
            "pendulum_period_dimension": self._solve_pendulum_period_dimension,
            "kinetic_energy_dimension": self._solve_kinetic_energy_dimension,
            "pressure_dimension": self._solve_pressure_dimension,
            "density_dimension": self._solve_density_dimension,
            "frequency_dimension": self._solve_frequency_dimension,
            "parse_dimension": self._solve_parse_dimension,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown dimensional analysis kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DimensionalAnalysisAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DimensionalAnalysisAnswer):
            return f"Dimensional analysis result: {answer}"
        lines = [
            "Dimensional Analysis Expert Decision",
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

    def _solve_definition(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("dimensional_analysis"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_dimension_quantity(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._dimension_of_quantity(p.data["quantity"])
        answer = self._answer(
            "dimension_quantity",
            "Returned base-dimension vector for requested quantity.",
            {"dimension": self._format_dimension(dim), "raw": dim},
            0.99,
        )
        return answer, [Step("Look up named quantity dimension", self._format_dimension(dim))]

    def _solve_dimension_multiply(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        result: Dimension = {}
        for quantity in p.data["quantities"]:
            result = self._add_dimensions(result, self._dimension_of_quantity(quantity))
        answer = self._answer(
            "dimension_multiply",
            "Multiplied dimensions by adding exponents.",
            {"dimension": self._format_dimension(result), "raw": result},
            0.99,
        )
        return answer, [Step("Add dimension exponents across multiplied quantities", self._format_dimension(result))]

    def _solve_dimension_divide(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        numerator = self._dimension_of_quantity(p.data["numerator"])
        denominator = self._dimension_of_quantity(p.data["denominator"])
        result = self._subtract_dimensions(numerator, denominator)
        answer = self._answer(
            "dimension_divide",
            "Divided dimensions by subtracting denominator exponents.",
            {"dimension": self._format_dimension(result), "raw": result},
            0.99,
        )
        return answer, [Step("Subtract denominator dimension from numerator dimension", self._format_dimension(result))]

    def _solve_dimension_power(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._dimension_of_quantity(p.data["quantity"])
        result = self._scale_dimension(dim, p.data["exponent"])
        answer = self._answer(
            "dimension_power",
            "Raised dimension to power by multiplying exponents.",
            {"dimension": self._format_dimension(result), "raw": result},
            0.99,
        )
        return answer, [Step("Multiply every dimension exponent by requested power", self._format_dimension(result))]

    def _solve_check_same_dimension(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        left = self._dimension_of_expression(p.data["left"])
        right = self._dimension_of_expression(p.data["right"])
        same = self._same_dimension(left, right)
        answer = self._answer(
            "check_same_dimension",
            "Checked dimensional equivalence between two expressions.",
            {
                "same_dimension": same,
                "left_dimension": self._format_dimension(left),
                "right_dimension": self._format_dimension(right),
            },
            0.98,
        )
        return answer, [Step("Compare normalized base-dimension exponents", str(same))]

    def _solve_check_equation_dimension(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        left = self._dimension_of_expression(p.data["left"])
        right = self._dimension_of_expression(p.data["right"])
        homogeneous = self._same_dimension(left, right)
        answer = self._answer(
            "check_equation_dimension",
            "Checked dimensional homogeneity of equation.",
            {
                "homogeneous": homogeneous,
                "left_dimension": self._format_dimension(left),
                "right_dimension": self._format_dimension(right),
            },
            0.98,
        )
        return answer, [Step("Equation is dimensionally valid only when both sides match", str(homogeneous))]

    def _solve_is_dimensionless(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._dimension_of_expression(p.data["expression"])
        is_dimensionless = self._same_dimension(dim, {})
        answer = self._answer(
            "is_dimensionless",
            "Checked whether expression is dimensionless.",
            {"dimensionless": is_dimensionless, "dimension": self._format_dimension(dim)},
            0.98,
        )
        return answer, [Step("Dimensionless means all base exponents are zero", str(is_dimensionless))]

    def _solve_buckingham_pi_count(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        count = p.data["variables"] - p.data["base_dimensions"]
        if count < 0:
            raise ValueError("Buckingham Pi count cannot be negative.")
        answer = self._answer(
            "buckingham_pi_count",
            "Computed number of dimensionless groups using n-r.",
            {"pi_groups": count},
            0.99,
        )
        return answer, [Step("Use Buckingham Pi theorem: n-r", str(count))]

    def _solve_reynolds_check(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        numerator = self._dimension_of_expression("density velocity length")
        denominator = self._dimension_of_quantity("viscosity")
        dim = self._subtract_dimensions(numerator, denominator)
        answer = self._answer(
            "reynolds_dimensionless_check",
            "Checked Reynolds number dimension: rho*v*L/mu.",
            {"dimensionless": self._same_dimension(dim, {}), "dimension": self._format_dimension(dim)},
            0.99,
        )
        return answer, [Step("Compute [rho][v][L]/[mu]", self._format_dimension(dim))]

    def _solve_froude_check(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        velocity_squared = self._scale_dimension(self._dimension_of_quantity("velocity"), 2)
        gravity_length = self._add_dimensions(self._dimension_of_quantity("acceleration"), self._dimension_of_quantity("length"))
        dim = self._subtract_dimensions(velocity_squared, gravity_length)
        answer = self._answer(
            "froude_dimensionless_check",
            "Checked Froude number squared dimension: v^2/(gL).",
            {"dimensionless": self._same_dimension(dim, {}), "dimension": self._format_dimension(dim)},
            0.99,
        )
        return answer, [Step("Compute [v^2]/[gL]", self._format_dimension(dim))]

    def _solve_mach_check(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._subtract_dimensions(self._dimension_of_quantity("velocity"), self._dimension_of_quantity("speed"))
        answer = self._answer(
            "mach_dimensionless_check",
            "Checked Mach number dimension: velocity/speed of sound.",
            {"dimensionless": self._same_dimension(dim, {}), "dimension": self._format_dimension(dim)},
            0.99,
        )
        return answer, [Step("Compute [velocity]/[speed]", self._format_dimension(dim))]

    def _solve_scale_ratio_power_law(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        ratio = p.data["base_ratio"] ** p.data["exponent"]
        answer = self._answer(
            "scale_ratio_power_law",
            "Computed scaling ratio under power-law scaling.",
            {"scaled_ratio": ratio},
            0.99,
        )
        return answer, [Step("Use scaled_ratio = base_ratio^exponent", str(ratio))]

    def _solve_pendulum_period_dimension(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        length = self._dimension_of_quantity("length")
        gravity = self._dimension_of_quantity("acceleration")
        dim = self._scale_dimension(self._subtract_dimensions(length, gravity), 0.5)
        answer = self._answer(
            "pendulum_period_dimension",
            "Computed dimension of sqrt(length/gravity).",
            {"dimension": self._format_dimension(dim), "raw": dim},
            0.99,
        )
        return answer, [Step("Pendulum period scale is sqrt(L/g)", self._format_dimension(dim))]

    def _solve_kinetic_energy_dimension(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._add_dimensions(
            self._dimension_of_quantity("mass"),
            self._scale_dimension(self._dimension_of_quantity("velocity"), 2),
        )
        answer = self._answer(
            "kinetic_energy_dimension",
            "Computed dimension of m*v^2.",
            {"dimension": self._format_dimension(dim), "matches_energy": self._same_dimension(dim, self._dimension_of_quantity("energy"))},
            0.99,
        )
        return answer, [Step("Kinetic energy dimension is [M][L/T]^2", self._format_dimension(dim))]

    def _solve_pressure_dimension(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._subtract_dimensions(self._dimension_of_quantity("force"), self._dimension_of_quantity("area"))
        answer = self._answer(
            "pressure_dimension",
            "Computed pressure dimension as force divided by area.",
            {"dimension": self._format_dimension(dim), "raw": dim},
            0.99,
        )
        return answer, [Step("Pressure = force/area", self._format_dimension(dim))]

    def _solve_density_dimension(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._subtract_dimensions(self._dimension_of_quantity("mass"), self._dimension_of_quantity("volume"))
        answer = self._answer(
            "density_dimension",
            "Computed density dimension as mass divided by volume.",
            {"dimension": self._format_dimension(dim), "raw": dim},
            0.99,
        )
        return answer, [Step("Density = mass/volume", self._format_dimension(dim))]

    def _solve_frequency_dimension(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._subtract_dimensions({}, self._dimension_of_quantity("time"))
        answer = self._answer(
            "frequency_dimension",
            "Computed frequency dimension as reciprocal time.",
            {"dimension": self._format_dimension(dim), "raw": dim},
            0.99,
        )
        return answer, [Step("Frequency = 1/time", self._format_dimension(dim))]

    def _solve_parse_dimension(self, p: DimensionalAnalysisProblem) -> tuple[DimensionalAnalysisAnswer, list[Step]]:
        dim = self._parse_dimension_string(p.data["expr"])
        answer = self._answer(
            "parse_dimension",
            "Parsed base-dimension expression.",
            {"dimension": self._format_dimension(dim), "raw": dim},
            0.98,
        )
        return answer, [Step("Parse symbols like M1 L2 T-2 into exponent dictionary", self._format_dimension(dim))]

    def _expected_value(self, p: DimensionalAnalysisProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "dimension_quantity":
            return {"key": "dimension", "value": self._format_dimension(self._dimension_of_quantity(d["quantity"]))}
        if p.kind == "buckingham_pi_count":
            return {"key": "pi_groups", "value": d["variables"] - d["base_dimensions"]}
        if p.kind == "scale_ratio_power_law":
            return {"key": "scaled_ratio", "value": d["base_ratio"] ** d["exponent"]}
        if p.kind == "check_same_dimension":
            left = self._dimension_of_expression(d["left"])
            right = self._dimension_of_expression(d["right"])
            return {"key": "same_dimension", "value": self._same_dimension(left, right)}
        if p.kind == "is_dimensionless":
            return {"key": "dimensionless", "value": self._same_dimension(self._dimension_of_expression(d["expression"]), {})}
        if p.kind == "parse_dimension":
            return {"key": "dimension", "value": self._format_dimension(self._parse_dimension_string(d["expr"]))}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DimensionalAnalysisAnswer:
        return DimensionalAnalysisAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Base dimensions use M, L, T, I, Theta, N, and J.",
                "Named quantities use standard SI-style dimensional definitions.",
                "Numerical constants are treated as dimensionless.",
                "Products are represented by space-separated or '*' separated quantity names.",
                "This module checks dimensional consistency, not numerical correctness.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for full unit conversion, custom unit registry, Buckingham Pi group construction, nondimensionalization of equations, or physics-model dimension validation."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DimensionalAnalysisProblem:
        if isinstance(problem, DimensionalAnalysisProblem):
            return problem
        return DimensionalAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _dimension_of_quantity(self, quantity: str) -> Dimension:
        key = quantity.strip().lower().replace("-", "_")
        aliases = {
            "m": "mass",
            "kg": "mass",
            "meter": "length",
            "metre": "length",
            "second": "time",
            "s": "time",
            "v": "velocity",
            "vel": "velocity",
            "accel": "acceleration",
            "g": "acceleration",
            "gravity": "acceleration",
            "mu": "viscosity",
            "dynamic_viscosity": "viscosity",
        }
        key = aliases.get(key, key)
        if key == "viscosity":
            return {"M": 1, "L": -1, "T": -1}
        if key not in self.NAMED_DIMENSIONS:
            raise ValueError(f"Unknown quantity dimension: {quantity}")
        return dict(self.NAMED_DIMENSIONS[key])

    def _dimension_of_expression(self, expression: str) -> Dimension:
        expr = expression.lower().replace("*", " ").replace("/", " / ")
        tokens = [token for token in expr.split() if token]
        if not tokens:
            return {}
        result: Dimension = {}
        operation = "multiply"
        for token in tokens:
            if token == "/":
                operation = "divide"
                continue
            if re.fullmatch(r"-?\d+(?:\.\d+)?", token):
                continue
            quantity_dim = self._dimension_of_quantity(token)
            if operation == "multiply":
                result = self._add_dimensions(result, quantity_dim)
            else:
                result = self._subtract_dimensions(result, quantity_dim)
                operation = "multiply"
        return self._clean_dimension(result)

    def _parse_dimension_string(self, text: str) -> Dimension:
        result: Dimension = {}
        pattern = r"\b(Theta|M|L|T|I|N|J)\s*(-?\d+(?:\.\d+)?)?"
        for symbol, exponent in re.findall(pattern, text, flags=re.IGNORECASE):
            canonical = self._canonical_dimension_symbol(symbol)
            value = float(exponent) if exponent not in {"", None} else 1.0
            result[canonical] = result.get(canonical, 0.0) + value
        return self._clean_dimension(result)

    @staticmethod
    def _canonical_dimension_symbol(symbol: str) -> str:
        mapping = {
            "m": "M",
            "l": "L",
            "t": "T",
            "i": "I",
            "theta": "Theta",
            "n": "N",
            "j": "J",
        }
        return mapping[symbol.lower()]

    def _add_dimensions(self, a: Dimension, b: Dimension) -> Dimension:
        result = dict(a)
        for key, value in b.items():
            result[key] = result.get(key, 0.0) + value
        return self._clean_dimension(result)

    def _subtract_dimensions(self, a: Dimension, b: Dimension) -> Dimension:
        result = dict(a)
        for key, value in b.items():
            result[key] = result.get(key, 0.0) - value
        return self._clean_dimension(result)

    def _scale_dimension(self, dim: Dimension, factor: float) -> Dimension:
        return self._clean_dimension({key: value * factor for key, value in dim.items()})

    def _clean_dimension(self, dim: Dimension) -> Dimension:
        cleaned: Dimension = {}
        for key, value in dim.items():
            if abs(value) <= self.EPSILON:
                continue
            rounded = round(value)
            cleaned[key] = int(rounded) if abs(value - rounded) <= self.EPSILON else value
        return cleaned

    def _same_dimension(self, a: Dimension, b: Dimension) -> bool:
        return self._clean_dimension(a) == self._clean_dimension(b)

    def _format_dimension(self, dim: Dimension) -> str:
        clean = self._clean_dimension(dim)
        if not clean:
            return "1"
        parts = []
        for key in self.BASE_KEYS:
            if key in clean:
                parts.append(f"{key}^{clean[key]}")
        return " ".join(parts)

    @staticmethod
    def _split_two_expressions(body: str) -> tuple[str, str]:
        pieces = body.split()
        if len(pieces) < 2:
            raise ValueError("Need two dimensional expressions.")
        return pieces[0], " ".join(pieces[1:])

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("dimensional-analysis", "dimensional analysis")
            .replace("base dimensions", "base_dimensions")
            .replace("base-dimensions", "base_dimensions")
            .replace("dimension-less", "dimensionless")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw: str, phrase: str) -> str:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find expression phrase: {phrase}")
        expr = raw[idx + len(phrase) :].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))
        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract expression between {start} and {end}.")
        expr = raw[start_index + len(start) : end_index].strip(" :")
        if not expr:
            raise ValueError(f"Expression between {start} and {end} is empty.")
        return expr

    @staticmethod
    def _extract_word_after(query: str, phrase: str) -> str:
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)", query)
        if not match:
            raise ValueError(f"Could not extract word after {phrase}.")
        return match.group(1)

    @staticmethod
    def _extract_words_after(query: str, phrase: str) -> list[str]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find phrase: {phrase}")
        words = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", query[idx + len(phrase) :])
        stop = {"exponent", "power", "left", "right"}
        words = [word for word in words if word not in stop]
        if not words:
            raise ValueError(f"No quantity words found after {phrase}.")
        return words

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

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "dimensional analysis": "dimensional_analysis",
            "dimensional homogeneity": "dimensional_homogeneity",
            "buckingham": "buckingham_pi_theorem",
            "dimensionless": "dimensionless_quantity",
            "base dimension": "base_dimensions",
            "derived": "derived_dimensions",
            "scaling": "scaling_laws",
            "reynolds": "reynolds_number",
            "froude": "froude_number",
            "mach": "mach_number",
            "unit": "unit_consistency",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "dimensional_analysis"
