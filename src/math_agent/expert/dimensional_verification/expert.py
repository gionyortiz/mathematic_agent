"""Dimensional Verification Expert Agent.

Complete dimensional-verification reasoning subsystem.

Handles:
- equation dimensional verification
- left/right dimensional equality
- formula PASS/FAIL reports
- named physics-law verification
- term homogeneity checks
- dimensionless argument checks
- exponent/log/trig argument validation
- residual-dimension checks
- simulation variable schema checks
- engineering-model diagnostics
- dimensional confidence scoring
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for

Dimension = dict[str, float]


@dataclass(frozen=True)
class DimensionalVerificationProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DimensionalVerificationAnswer:
    topic: str
    verdict: str
    result: Any
    diagnostics: list[str]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DimensionalVerificationExpert(ExpertModule):
    name = "dimensional_verification"
    description = (
        "Dimensional verification expert for checking equation consistency, formula validity, "
        "dimensionless arguments, term homogeneity, simulation schemas, residual dimensions, "
        "and named physics-law dimensional correctness."
    )

    EPSILON = 1e-12
    BASE_KEYS = ("M", "L", "T", "I", "Theta", "N", "J")

    NAMED_DIMENSIONS: dict[str, Dimension] = {
        "dimensionless": {},
        "one": {},
        "scalar": {},
        "mass": {"M": 1},
        "length": {"L": 1},
        "time": {"T": 1},
        "area": {"L": 2},
        "volume": {"L": 3},
        "velocity": {"L": 1, "T": -1},
        "speed": {"L": 1, "T": -1},
        "acceleration": {"L": 1, "T": -2},
        "gravity": {"L": 1, "T": -2},
        "force": {"M": 1, "L": 1, "T": -2},
        "weight": {"M": 1, "L": 1, "T": -2},
        "momentum": {"M": 1, "L": 1, "T": -1},
        "impulse": {"M": 1, "L": 1, "T": -1},
        "energy": {"M": 1, "L": 2, "T": -2},
        "work": {"M": 1, "L": 2, "T": -2},
        "power": {"M": 1, "L": 2, "T": -3},
        "pressure": {"M": 1, "L": -1, "T": -2},
        "stress": {"M": 1, "L": -1, "T": -2},
        "density": {"M": 1, "L": -3},
        "frequency": {"T": -1},
        "angular_frequency": {"T": -1},
        "period": {"T": 1},
        "charge": {"I": 1, "T": 1},
        "current": {"I": 1},
        "voltage": {"M": 1, "L": 2, "T": -3, "I": -1},
        "resistance": {"M": 1, "L": 2, "T": -3, "I": -2},
        "capacitance": {"M": -1, "L": -2, "T": 4, "I": 2},
        "magnetic_field": {"M": 1, "T": -2, "I": -1},
        "dynamic_viscosity": {"M": 1, "L": -1, "T": -1},
        "viscosity": {"M": 1, "L": -1, "T": -1},
    }

    NAMED_LAWS: dict[str, tuple[str, str]] = {
        "newton_second_law": ("force", "mass acceleration"),
        "kinetic_energy": ("energy", "mass velocity^2"),
        "potential_energy": ("energy", "mass gravity length"),
        "power_from_energy_time": ("power", "energy / time"),
        "pressure_from_force_area": ("pressure", "force / area"),
        "density_from_mass_volume": ("density", "mass / volume"),
        "momentum": ("momentum", "mass velocity"),
        "ohms_law_voltage": ("voltage", "current resistance"),
        "wave_speed": ("velocity", "frequency length"),
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define dimensional verification",
            "verify equation left force right mass acceleration",
            "verify equation left energy right force length",
            "verify equation left power right force velocity",
            "verify equation left pressure right force volume",
            "verify terms terms force, mass acceleration, energy",
            "verify dimensionless expression velocity / speed",
            "verify dimensionless expression force",
            "verify exp argument expression frequency time",
            "verify log argument expression pressure",
            "verify sin argument expression angular_frequency time",
            "verify named law newton_second_law",
            "verify named law kinetic_energy",
            "verify named law pressure_from_force_area",
            "residual dimension expected force expression mass acceleration",
            "residual dimension expected energy expression mass velocity^2",
            "schema check variables mass:M1 length:L1 time:T1 velocity:L1 T-1",
            "parse dimension M1 L2 T-2",
            "compare dimension dim1 M1 L1 T-2 dim2 M1 L1 T-2",
            "compare dimension dim1 M1 L1 T-2 dim2 M1 L2 T-2",
            "audit formula name thrust_equation expected force expression mass acceleration",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "dimensional verification",
            "verify equation",
            "verify terms",
            "verify dimensionless",
            "verify exp argument",
            "verify log argument",
            "verify sin argument",
            "verify named law",
            "residual dimension",
            "schema check",
            "parse dimension",
            "compare dimension",
            "audit formula",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DimensionalVerificationProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "verify equation"):
            return DimensionalVerificationProblem(
                kind="verify_equation",
                raw_query=raw,
                data={
                    "left": self._extract_expression_between(raw, "left", "right"),
                    "right": self._extract_expression_after(raw, "right"),
                },
            ).__dict__

        if self._mentions(q, "verify terms"):
            return DimensionalVerificationProblem(
                kind="verify_term_homogeneity",
                raw_query=raw,
                data={"terms": self._extract_terms_after(raw, "terms")},
            ).__dict__

        if self._mentions(q, "verify dimensionless"):
            return DimensionalVerificationProblem(
                kind="verify_dimensionless",
                raw_query=raw,
                data={"expression": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "verify exp argument"):
            return DimensionalVerificationProblem(
                kind="verify_dimensionless_argument",
                raw_query=raw,
                data={"function": "exp", "expression": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "verify log argument"):
            return DimensionalVerificationProblem(
                kind="verify_dimensionless_argument",
                raw_query=raw,
                data={"function": "log", "expression": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "verify sin argument"):
            return DimensionalVerificationProblem(
                kind="verify_dimensionless_argument",
                raw_query=raw,
                data={"function": "sin", "expression": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "verify named law"):
            return DimensionalVerificationProblem(
                kind="verify_named_law",
                raw_query=raw,
                data={"law": self._extract_word_after(q, "law")},
            ).__dict__

        if self._mentions(q, "residual dimension"):
            return DimensionalVerificationProblem(
                kind="residual_dimension",
                raw_query=raw,
                data={
                    "expected": self._extract_expression_between(raw, "expected", "expression"),
                    "expression": self._extract_expression_after(raw, "expression"),
                },
            ).__dict__

        if self._mentions(q, "schema check"):
            return DimensionalVerificationProblem(
                kind="schema_check",
                raw_query=raw,
                data={"schema": self._extract_schema_after(raw, "variables")},
            ).__dict__

        if self._mentions(q, "parse dimension"):
            return DimensionalVerificationProblem(
                kind="parse_dimension",
                raw_query=raw,
                data={"dimension": self._extract_expression_after(raw, "parse dimension")},
            ).__dict__

        if self._mentions(q, "compare dimension"):
            return DimensionalVerificationProblem(
                kind="compare_dimension_strings",
                raw_query=raw,
                data={
                    "dim1": self._extract_expression_between(raw, "dim1", "dim2"),
                    "dim2": self._extract_expression_after(raw, "dim2"),
                },
            ).__dict__

        if self._mentions(q, "audit formula"):
            return DimensionalVerificationProblem(
                kind="audit_formula",
                raw_query=raw,
                data={
                    "name": self._extract_word_after(q, "name"),
                    "expected": self._extract_expression_between(raw, "expected", "expression"),
                    "expression": self._extract_expression_after(raw, "expression"),
                },
            ).__dict__

        raise ValueError("Could not parse dimensional verification query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "verify_equation": self._solve_verify_equation,
            "verify_term_homogeneity": self._solve_verify_terms,
            "verify_dimensionless": self._solve_verify_dimensionless,
            "verify_dimensionless_argument": self._solve_verify_dimensionless_argument,
            "verify_named_law": self._solve_verify_named_law,
            "residual_dimension": self._solve_residual_dimension,
            "schema_check": self._solve_schema_check,
            "parse_dimension": self._solve_parse_dimension,
            "compare_dimension_strings": self._solve_compare_dimension_strings,
            "audit_formula": self._solve_audit_formula,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown dimensional verification kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        if not isinstance(answer, DimensionalVerificationAnswer):
            return False, 0.0
        return answer.verdict in {"PASS", "INFO"}, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DimensionalVerificationAnswer):
            return f"Dimensional verification result: {answer}"

        lines = [
            "Dimensional Verification Expert Decision",
            "----------------------------------------",
            f"Topic: {answer.topic}",
            f"Verdict: {answer.verdict}",
            "",
            "Reasoning steps:",
        ]

        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
                "",
                "Diagnostics:",
                *[f"  - {item}" for item in answer.diagnostics],
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Result: {answer.result}",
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

    def _solve_definition(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("dimensional_verification", ""))
        answer = self._answer(
            topic=topic,
            verdict="INFO",
            result={"definition": definition},
            diagnostics=["Definition retrieved from dimensional-verification knowledge base."],
            confidence=0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_verify_equation(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        left_dim = self._dimension_of_expression(p.data["left"])
        right_dim = self._dimension_of_expression(p.data["right"])
        passed = self._same_dimension(left_dim, right_dim)

        answer = self._answer(
            topic="verify_equation",
            verdict="PASS" if passed else "FAIL",
            result={
                "left_dimension": self._format_dimension(left_dim),
                "right_dimension": self._format_dimension(right_dim),
                "homogeneous": passed,
            },
            diagnostics=self._equation_diagnostics(left_dim, right_dim),
            confidence=0.99,
        )
        return answer, [Step("Compare left and right dimensions", str(passed))]

    def _solve_verify_terms(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        terms = p.data["terms"]
        dimensions = [self._dimension_of_expression(term) for term in terms]
        reference = dimensions[0]
        passed = all(self._same_dimension(reference, dim) for dim in dimensions)
        formatted = [self._format_dimension(dim) for dim in dimensions]

        diagnostics = (
            ["All additive terms have the same dimension."]
            if passed
            else ["Additive terms do not share one common dimension.", f"Term dimensions: {formatted}"]
        )

        answer = self._answer(
            topic="verify_term_homogeneity",
            verdict="PASS" if passed else "FAIL",
            result={"terms": terms, "dimensions": formatted, "homogeneous": passed},
            diagnostics=diagnostics,
            confidence=0.98,
        )
        return answer, [Step("Check all additive terms against first term dimension", str(passed))]

    def _solve_verify_dimensionless(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        dim = self._dimension_of_expression(p.data["expression"])
        passed = self._same_dimension(dim, {})
        diagnostics = (
            ["Expression is dimensionless."]
            if passed
            else [f"Expression is not dimensionless. Found dimension {self._format_dimension(dim)}."]
        )

        answer = self._answer(
            topic="verify_dimensionless",
            verdict="PASS" if passed else "FAIL",
            result={"dimension": self._format_dimension(dim), "dimensionless": passed},
            diagnostics=diagnostics,
            confidence=0.98,
        )
        return answer, [Step("Check whether all base-dimension exponents cancel", str(passed))]

    def _solve_verify_dimensionless_argument(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        dim = self._dimension_of_expression(p.data["expression"])
        passed = self._same_dimension(dim, {})
        function = p.data["function"]

        diagnostics = (
            [f"{function} argument is dimensionless."]
            if passed
            else [f"{function} argument must be dimensionless, but found {self._format_dimension(dim)}."]
        )

        answer = self._answer(
            topic="verify_dimensionless_argument",
            verdict="PASS" if passed else "FAIL",
            result={"function": function, "argument_dimension": self._format_dimension(dim), "valid_argument": passed},
            diagnostics=diagnostics,
            confidence=0.98,
        )
        return answer, [Step("Arguments to exp/log/trig functions must be dimensionless", str(passed))]

    def _solve_verify_named_law(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        law = p.data["law"]
        if law not in self.NAMED_LAWS:
            raise ValueError(f"Unknown named law: {law}")

        left, right = self.NAMED_LAWS[law]
        left_dim = self._dimension_of_expression(left)
        right_dim = self._dimension_of_expression(right)
        passed = self._same_dimension(left_dim, right_dim)

        answer = self._answer(
            topic="verify_named_law",
            verdict="PASS" if passed else "FAIL",
            result={
                "law": law,
                "left": left,
                "right": right,
                "left_dimension": self._format_dimension(left_dim),
                "right_dimension": self._format_dimension(right_dim),
                "homogeneous": passed,
            },
            diagnostics=self._equation_diagnostics(left_dim, right_dim),
            confidence=0.99,
        )
        return answer, [Step("Look up law and verify left/right dimensions", law)]

    def _solve_residual_dimension(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        expected_dim = self._dimension_of_expression(p.data["expected"])
        actual_dim = self._dimension_of_expression(p.data["expression"])
        passed = self._same_dimension(expected_dim, actual_dim)

        answer = self._answer(
            topic="residual_dimension",
            verdict="PASS" if passed else "FAIL",
            result={
                "expected_dimension": self._format_dimension(expected_dim),
                "actual_dimension": self._format_dimension(actual_dim),
                "matches": passed,
            },
            diagnostics=self._equation_diagnostics(expected_dim, actual_dim),
            confidence=0.98,
        )
        return answer, [Step("Compare residual/model expression against expected output dimension", str(passed))]

    def _solve_schema_check(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        schema = p.data["schema"]
        parsed: dict[str, str] = {}
        diagnostics: list[str] = []
        passed = True

        for name, dim_text in schema.items():
            try:
                dim = self._parse_dimension_string(dim_text)
                parsed[name] = self._format_dimension(dim)
            except Exception as exc:  # pragma: no cover - defensive
                passed = False
                diagnostics.append(f"{name}: invalid dimension declaration '{dim_text}' ({exc})")

        if passed:
            diagnostics.append("All schema variables have parseable dimensions.")

        answer = self._answer(
            topic="schema_check",
            verdict="PASS" if passed else "FAIL",
            result={"parsed_schema": parsed},
            diagnostics=diagnostics,
            confidence=0.96,
        )
        return answer, [Step("Parse every variable dimension declaration", str(passed))]

    def _solve_parse_dimension(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        dim = self._parse_dimension_string(p.data["dimension"])
        answer = self._answer(
            topic="parse_dimension",
            verdict="PASS",
            result={"dimension": self._format_dimension(dim), "raw": dim},
            diagnostics=["Dimension string parsed successfully."],
            confidence=0.98,
        )
        return answer, [Step("Parse dimension symbols and exponents", self._format_dimension(dim))]

    def _solve_compare_dimension_strings(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        dim1 = self._parse_dimension_string(p.data["dim1"])
        dim2 = self._parse_dimension_string(p.data["dim2"])
        passed = self._same_dimension(dim1, dim2)

        answer = self._answer(
            topic="compare_dimension_strings",
            verdict="PASS" if passed else "FAIL",
            result={
                "dim1": self._format_dimension(dim1),
                "dim2": self._format_dimension(dim2),
                "same": passed,
            },
            diagnostics=self._equation_diagnostics(dim1, dim2),
            confidence=0.98,
        )
        return answer, [Step("Compare two explicit base-dimension strings", str(passed))]

    def _solve_audit_formula(self, p: DimensionalVerificationProblem) -> tuple[DimensionalVerificationAnswer, list[Step]]:
        expected_dim = self._dimension_of_expression(p.data["expected"])
        actual_dim = self._dimension_of_expression(p.data["expression"])
        passed = self._same_dimension(expected_dim, actual_dim)
        name = p.data["name"]

        diagnostics = self._equation_diagnostics(expected_dim, actual_dim)
        diagnostics.insert(0, f"Audited formula: {name}")

        answer = self._answer(
            topic="audit_formula",
            verdict="PASS" if passed else "FAIL",
            result={
                "name": name,
                "expected_dimension": self._format_dimension(expected_dim),
                "actual_dimension": self._format_dimension(actual_dim),
                "valid": passed,
            },
            diagnostics=diagnostics,
            confidence=0.98,
        )
        return answer, [Step("Audit named formula against expected output dimension", name)]

    def _answer(
        self,
        topic: str,
        verdict: str,
        result: dict[str, Any],
        diagnostics: list[str],
        confidence: float,
    ) -> DimensionalVerificationAnswer:
        return DimensionalVerificationAnswer(
            topic=topic,
            verdict=verdict,
            result=result,
            diagnostics=diagnostics,
            assumptions=[
                "Base dimensions use M, L, T, I, Theta, N, and J.",
                "Named quantities use SI-style physical dimensions.",
                "Numerical constants are dimensionless.",
                "Products can be written with spaces or *.",
                "Division can be written with /.",
                "Exponent syntax supports quantity^power, such as velocity^2.",
                "Verification checks dimensional consistency only, not numerical accuracy.",
            ],
            checks=["All reported dimensions are normalized before comparison."],
            confidence=confidence,
            next_steps=[
                "Ask for custom variable-dimension registration, full equation parser integration, "
                "simulation preflight validation, or automatic dimensional unit tests."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DimensionalVerificationProblem:
        if isinstance(problem, DimensionalVerificationProblem):
            return problem
        return DimensionalVerificationProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _equation_diagnostics(self, left: Dimension, right: Dimension) -> list[str]:
        if self._same_dimension(left, right):
            return ["Dimensional verification passed: both sides have matching dimensions."]

        return [
            "Dimensional verification failed: dimensions do not match.",
            f"Left/expected dimension: {self._format_dimension(left)}",
            f"Right/actual dimension: {self._format_dimension(right)}",
            "The formula needs a missing factor, denominator, coefficient with units, or corrected variable.",
        ]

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
            "rho": "density",
            "mu": "dynamic_viscosity",
            "g": "gravity",
        }
        key = aliases.get(key, key)

        if key not in self.NAMED_DIMENSIONS:
            raise ValueError(f"Unknown quantity dimension: {quantity}")

        return dict(self.NAMED_DIMENSIONS[key])

    def _dimension_of_expression(self, expression: str) -> Dimension:
        expr = (
            expression.lower()
            .replace("*", " ")
            .replace("/", " / ")
            .replace("(", " ")
            .replace(")", " ")
        )
        tokens = [token for token in expr.split() if token]
        result: Dimension = {}
        operation = "multiply"

        for token in tokens:
            if token == "/":
                operation = "divide"
                continue

            if re.fullmatch(r"-?\d+(?:\.\d+)?", token):
                continue

            base_token, exponent = self._parse_quantity_power(token)
            quantity_dim = self._scale_dimension(self._dimension_of_quantity(base_token), exponent)

            if operation == "multiply":
                result = self._add_dimensions(result, quantity_dim)
            else:
                result = self._subtract_dimensions(result, quantity_dim)
                operation = "multiply"

        return self._clean_dimension(result)

    @staticmethod
    def _parse_quantity_power(token: str) -> tuple[str, float]:
        if "^" not in token:
            return token, 1.0

        base, exponent = token.split("^", 1)
        return base, float(exponent)

    def _parse_dimension_string(self, text: str) -> Dimension:
        result: Dimension = {}

        for symbol, exponent in re.findall(r"\b(M|L|T|I|Theta|N|J)\s*(-?\d+(?:\.\d+)?)?", text, flags=re.IGNORECASE):
            canonical = self._canonical_dimension_symbol(symbol)
            value = float(exponent) if exponent not in {"", None} else 1.0
            result[canonical] = result.get(canonical, 0.0) + value

        if not result and text.strip() not in {"1", "dimensionless"}:
            raise ValueError("No valid base-dimension symbols found.")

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
            rounded = round(value)
            if abs(value - rounded) < self.EPSILON:
                value = float(rounded)
            if abs(value) >= self.EPSILON:
                cleaned[key] = value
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
                exponent = clean[key]
                exponent_text = str(int(exponent)) if float(exponent).is_integer() else str(exponent)
                parts.append(f"{key}^{exponent_text}")

        return " ".join(parts)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("dimensional-verification", "dimensional verification")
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
        expr = raw[idx + len(phrase):].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        if start_index == -1:
            raise ValueError(f"Could not find expression start phrase: {start}")
        end_index = low.find(end.lower(), start_index + len(start))
        if end_index == -1:
            raise ValueError(f"Could not find expression end phrase: {end}")
        expr = raw[start_index + len(start):end_index].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _extract_word_after(query: str, phrase: str) -> str:
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)", query)
        if not match:
            raise ValueError(f"Could not extract word after {phrase}.")
        return match.group(1)

    @staticmethod
    def _extract_terms_after(raw: str, phrase: str) -> list[str]:
        body = DimensionalVerificationExpert._extract_expression_after(raw, phrase)
        if body.lower().startswith("terms "):
            body = body[6:].strip()
        terms = [term.strip() for term in body.split(",") if term.strip()]
        if len(terms) < 2:
            terms = [term.strip() for term in body.split() if term.strip()]
        if len(terms) < 2:
            raise ValueError("At least two terms are required for term-homogeneity checks.")
        return terms

    @staticmethod
    def _extract_schema_after(raw: str, phrase: str) -> dict[str, str]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find schema phrase: {phrase}")

        body = raw[idx + len(phrase):].strip(" :")
        if not body:
            raise ValueError("No schema variable declarations found.")

        schema: dict[str, str] = {}
        pattern = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*:")
        matches = list(pattern.finditer(body))
        if not matches:
            raise ValueError("No schema variable declarations found. Use name:M1 L1 format.")

        for index, match in enumerate(matches):
            name = match.group(1)
            value_start = match.end()
            value_end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
            dim_text = body[value_start:value_end].strip().strip(",")
            if not dim_text:
                raise ValueError(f"Missing dimension declaration for {name}.")
            schema[name] = dim_text

        return schema

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "dimensional verification": "dimensional_verification",
            "verify equation": "equation_verification",
            "verify terms": "term_homogeneity",
            "dimensionless": "dimensionless_argument",
            "named law": "named_law_verification",
            "residual": "residual_dimension",
            "schema": "dimension_schema",
            "audit": "formula_audit",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "dimensional_verification"