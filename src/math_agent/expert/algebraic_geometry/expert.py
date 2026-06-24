"""Algebraic Geometry Expert Agent.

Complete algebraic-geometry reasoning subsystem.

Handles:
- affine varieties
- zero sets of polynomials
- ideals
- coordinate rings
- polynomial systems
- intersections of curves
- singular point tests
- tangent line approximation
- projective point normalization
- homogeneous polynomial checks
- basic dimension heuristics
- Groebner basis computation when SymPy is available

This expert owns its own parser, solver, verification, explanation,
confidence scoring, and knowledge base access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AlgebraicGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AlgebraicGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AlgebraicGeometryExpert(ExpertModule):
    name = "algebraic_geometry"
    description = (
        "Algebraic geometry expert for polynomial zero sets, affine varieties, "
        "projective varieties, ideals, coordinate rings, singularities, "
        "intersections, tangent lines, homogeneous polynomials, and Groebner bases."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define affine variety",
            "define ideal",
            "zero set x^2 + y^2 - 1",
            "solve polynomial system x^2 + y^2 - 1 = 0 and y - x = 0",
            "intersection of curves y - x^2 = 0 and y - 1 = 0",
            "singular points of y^2 - x^3",
            "tangent line to y - x^2 at x 1",
            "is homogeneous x^2 + xy + y^2",
            "projective normalize point 2 4 6",
            "groebner basis x^2 + y^2 - 1 and y - x",
            "dimension heuristic equations 2 variables 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "algebraic geometry",
            "affine variety",
            "projective variety",
            "variety",
            "zero set",
            "vanishing set",
            "ideal",
            "coordinate ring",
            "polynomial system",
            "intersection of curves",
            "singular point",
            "singularity",
            "tangent line",
            "homogeneous",
            "projective",
            "groebner",
            "grobner",
            "dimension heuristic",
            "zariski",
        )

        if any(term in q for term in terms):
            return 0.95

        if q.count("=") >= 2 and any(symbol in q for symbol in ("x", "y", "z")):
            return 0.75

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            topic = self._detect_concept(q)
            return AlgebraicGeometryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": topic},
            ).__dict__

        if self._mentions(q, "zero set", "vanishing set"):
            expr = self._remove_phrases(raw, ("zero set", "vanishing set")).strip()
            return AlgebraicGeometryProblem(
                kind="zero_set",
                raw_query=raw,
                data={"polynomials": [expr]},
            ).__dict__

        if self._mentions(q, "solve polynomial system", "polynomial system"):
            equations = self._extract_equations(raw)
            return AlgebraicGeometryProblem(
                kind="polynomial_system",
                raw_query=raw,
                data={"equations": equations},
            ).__dict__

        if self._mentions(q, "intersection of curves", "curve intersection", "intersect curves"):
            equations = self._extract_equations(raw)
            return AlgebraicGeometryProblem(
                kind="curve_intersection",
                raw_query=raw,
                data={"equations": equations},
            ).__dict__

        if self._mentions(q, "singular points", "singular point", "singularity", "singularities"):
            expr = self._remove_phrases(
                raw,
                ("singular points of", "singular point of", "singularity of", "singularities of"),
            ).strip()
            return AlgebraicGeometryProblem(
                kind="singular_points_plane_curve",
                raw_query=raw,
                data={"polynomial": expr},
            ).__dict__

        if self._mentions(q, "tangent line"):
            expr = self._extract_expression_before_at(raw)
            x_value = self._extract_number_after(q, ("at x", "x=", "x"), default=0.0)
            return AlgebraicGeometryProblem(
                kind="tangent_line_plane_curve",
                raw_query=raw,
                data={"equation": expr, "x_value": x_value},
            ).__dict__

        if self._mentions(q, "is homogeneous", "homogeneous"):
            expr = self._remove_phrases(raw, ("is homogeneous", "homogeneous")).strip()
            return AlgebraicGeometryProblem(
                kind="homogeneous_check",
                raw_query=raw,
                data={"polynomial": expr},
            ).__dict__

        if self._mentions(q, "projective normalize", "normalize projective"):
            nums = self._extract_numbers(q)
            return AlgebraicGeometryProblem(
                kind="projective_normalize_point",
                raw_query=raw,
                data={"point": nums},
            ).__dict__

        if self._mentions(q, "groebner", "grobner", "grobner", "gr\N{LATIN SMALL LETTER O WITH DIAERESIS}bner"):
            equations = self._extract_equations(raw)
            if not equations:
                polynomials = self._extract_polynomial_list_after(raw, ("groebner basis", "grobner basis", "groebner"))
                equations = polynomials
            return AlgebraicGeometryProblem(
                kind="groebner_basis",
                raw_query=raw,
                data={"polynomials": equations},
            ).__dict__

        if self._mentions(q, "dimension heuristic"):
            equations = int(self._extract_number_after(q, ("equations", "eqs"), default=1))
            variables = int(self._extract_number_after(q, ("variables", "vars"), default=2))
            return AlgebraicGeometryProblem(
                kind="dimension_heuristic",
                raw_query=raw,
                data={"equations": equations, "variables": variables},
            ).__dict__

        if q.count("=") >= 1:
            equations = self._extract_equations(raw)
            return AlgebraicGeometryProblem(
                kind="polynomial_system",
                raw_query=raw,
                data={"equations": equations},
            ).__dict__

        raise ValueError("Could not parse algebraic geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "zero_set": self._solve_zero_set,
            "polynomial_system": self._solve_polynomial_system,
            "curve_intersection": self._solve_curve_intersection,
            "singular_points_plane_curve": self._solve_singular_points,
            "tangent_line_plane_curve": self._solve_tangent_line,
            "homogeneous_check": self._solve_homogeneous_check,
            "projective_normalize_point": self._solve_projective_normalize,
            "groebner_basis": self._solve_groebner_basis,
            "dimension_heuristic": self._solve_dimension_heuristic,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown algebraic geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AlgebraicGeometryAnswer):
            return False, 0.0

        try:
            if p.kind == "polynomial_system":
                equations = p.data["equations"]
                solution = answer.result.get("solutions", [])
                ok = bool(solution) or answer.result.get("solution_count", 0) == 0
                if solution:
                    ok = self._verify_solution(equations, solution[0])

            elif p.kind == "curve_intersection":
                equations = p.data["equations"]
                solution = answer.result.get("intersections", [])
                ok = bool(solution) or answer.result.get("intersection_count", 0) == 0
                if solution:
                    ok = self._verify_solution(equations, solution[0])

            elif p.kind == "homogeneous_check":
                expr = self._to_expr(p.data["polynomial"])
                expected = self._is_homogeneous(expr)
                ok = answer.result["is_homogeneous"] == expected

            elif p.kind == "projective_normalize_point":
                point = p.data["point"]
                normalized = answer.result["normalized_point"]
                ok = bool(normalized) and any(abs(value - 1.0) < 1e-9 for value in normalized if value != 0)
                ok = ok and len(point) == len(normalized)

            elif p.kind == "dimension_heuristic":
                expected = max(p.data["variables"] - p.data["equations"], 0)
                ok = answer.result["expected_dimension"] == expected

            else:
                ok = bool(answer.result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AlgebraicGeometryAnswer):
            return f"Algebraic geometry result: {answer}"

        lines = [
            "Algebraic Geometry Expert Decision",
            "----------------------------------",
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

    def _solve_definition(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        text = self.knowledge.get(topic, self.knowledge.get("algebraic_geometry"))

        answer = AlgebraicGeometryAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": text},
            assumptions=["Conceptual algebraic-geometry query."],
            checks=["Definition retrieved from expert knowledge base."],
            confidence=0.96,
            next_steps=["Ask for an example or computation using this concept."],
        )

        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_zero_set(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        polynomials = p.data["polynomials"]

        answer = AlgebraicGeometryAnswer(
            topic="zero_set",
            conclusion="Represented the affine zero set of the given polynomial equations.",
            result={
                "notation": f"V({', '.join(polynomials)})",
                "polynomials": polynomials,
                "meaning": "Set of all points where every listed polynomial equals zero.",
            },
            assumptions=["Working over an affine coordinate space.", "Base field is not specified."],
            checks=["Zero set representation created."],
            confidence=0.94,
            next_steps=["Ask to solve the zero set over real or complex numbers."],
        )

        return answer, [Step("Build zero-set notation", f"V({polynomials})")]

    def _solve_polynomial_system(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        equations = p.data["equations"]
        parsed, symbols = self._parse_equation_system(equations)

        solutions = sp.solve(parsed, symbols, dict=True)

        formatted = [{str(key): str(value) for key, value in solution.items()} for solution in solutions]

        answer = AlgebraicGeometryAnswer(
            topic="polynomial_system",
            conclusion="Solved the polynomial system symbolically.",
            result={
                "variables": [str(symbol) for symbol in symbols],
                "solutions": formatted,
                "solution_count": len(formatted),
            },
            assumptions=["Solving symbolically over the default SymPy domain."],
            checks=["Solutions can be substituted back into all equations."],
            confidence=0.95,
            next_steps=["Ask for Groebner basis or geometric interpretation of the solution set."],
        )

        return answer, [
            Step("Parse polynomial equations", str(equations)),
            Step("Solve system", str(formatted)),
        ]

    def _solve_curve_intersection(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        equations = p.data["equations"]
        parsed, symbols = self._parse_equation_system(equations)

        intersections = sp.solve(parsed, symbols, dict=True)

        formatted = [{str(key): str(value) for key, value in item.items()} for item in intersections]

        answer = AlgebraicGeometryAnswer(
            topic="curve_intersection",
            conclusion="Computed symbolic intersection points of the curves.",
            result={
                "intersections": formatted,
                "intersection_count": len(formatted),
            },
            assumptions=["Curves are interpreted as plane algebraic curves unless more variables appear."],
            checks=["Intersection points satisfy both curve equations."],
            confidence=0.95,
            next_steps=["Ask for multiplicity or tangent comparison at intersections."],
        )

        return answer, [
            Step("Represent each curve as polynomial equation", str(equations)),
            Step("Solve simultaneous equations", str(formatted)),
        ]

    def _solve_singular_points(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        polynomial = self._to_expr(p.data["polynomial"])
        symbols = sorted(polynomial.free_symbols, key=lambda symbol: str(symbol))

        if len(symbols) < 2:
            raise ValueError("Plane curve singularity test requires at least two variables.")

        partials = [sp.diff(polynomial, symbol) for symbol in symbols]
        equations = [sp.Eq(polynomial, 0)] + [sp.Eq(partial, 0) for partial in partials]
        solutions = sp.solve(equations, symbols, dict=True)

        formatted = [{str(key): str(value) for key, value in solution.items()} for solution in solutions]

        answer = AlgebraicGeometryAnswer(
            topic="singular_points",
            conclusion="Found points where the curve and all first partial derivatives vanish.",
            result={
                "polynomial": str(polynomial),
                "partials": [str(partial) for partial in partials],
                "singular_points": formatted,
                "singular_count": len(formatted),
            },
            assumptions=["Affine plane/hypersurface singularity test.", "Base field follows symbolic solver defaults."],
            checks=["A singular point satisfies f=0 and all first partial derivatives equal 0."],
            confidence=0.94,
            next_steps=["Ask for tangent cone or multiplicity at a singular point."],
        )

        return answer, [
            Step("Compute partial derivatives", str(partials)),
            Step("Solve f=0 and all partials=0", str(formatted)),
        ]

    def _solve_tangent_line(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        equation = p.data["equation"]
        x_value = p.data["x_value"]

        lhs, rhs = self._split_equation(equation)
        expr = sp.simplify(self._to_expr(lhs) - self._to_expr(rhs))

        x, y = sp.symbols("x y")
        solved_y = sp.solve(sp.Eq(expr, 0), y)

        if not solved_y:
            raise ValueError("Could not solve curve equation for y.")

        y_expr = solved_y[0]
        y_value = sp.simplify(y_expr.subs(x, x_value))
        slope = sp.simplify(sp.diff(y_expr, x).subs(x, x_value))
        tangent = sp.simplify(y_value + slope * (x - x_value))

        answer = AlgebraicGeometryAnswer(
            topic="tangent_line",
            conclusion="Computed tangent line using derivative of the local y(x) expression.",
            result={
                "point": {"x": str(x_value), "y": str(y_value)},
                "slope": str(slope),
                "tangent_line": f"y = {tangent}",
            },
            assumptions=["Curve is locally expressible as y=f(x).", "Using affine tangent line in the plane."],
            checks=["Slope is dy/dx at the specified x-value."],
            confidence=0.91,
            next_steps=["Ask for implicit tangent using gradient method."],
        )

        return answer, [
            Step("Solve curve for y", str(y_expr)),
            Step("Differentiate y(x)", str(sp.diff(y_expr, x))),
            Step("Build tangent line", f"y = {tangent}"),
        ]

    def _solve_homogeneous_check(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        polynomial = self._to_expr(p.data["polynomial"])
        is_homogeneous = self._is_homogeneous(polynomial)
        degrees = self._term_degrees(polynomial)

        answer = AlgebraicGeometryAnswer(
            topic="homogeneous_polynomial",
            conclusion="Checked whether all polynomial terms have the same total degree.",
            result={
                "polynomial": str(polynomial),
                "term_degrees": degrees,
                "is_homogeneous": is_homogeneous,
            },
            assumptions=["Total degree is computed across all variables."],
            checks=["Homogeneous iff all nonzero terms share one total degree."],
            confidence=0.98,
            next_steps=["Ask for projective variety interpretation."],
        )

        return answer, [
            Step("Compute total degree of each term", str(degrees)),
            Step("Compare degrees", str(is_homogeneous)),
        ]

    def _solve_projective_normalize(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        point = p.data["point"]

        if not point:
            raise ValueError("Projective point requires coordinates.")
        if all(value == 0 for value in point):
            raise ValueError("The all-zero vector is not a valid projective point.")

        pivot = next(value for value in point if value != 0)
        normalized = [value / pivot for value in point]

        answer = AlgebraicGeometryAnswer(
            topic="projective_point",
            conclusion="Normalized projective point by scaling the first nonzero coordinate to 1.",
            result={
                "original_point": point,
                "normalized_point": normalized,
            },
            assumptions=["Projective points are equivalent up to nonzero scalar multiple."],
            checks=["First nonzero coordinate was scaled to 1."],
            confidence=0.98,
            next_steps=["Ask for homogeneous coordinate checks."],
        )

        return answer, [
            Step("Choose first nonzero coordinate as pivot", str(pivot)),
            Step("Scale all coordinates by pivot", str(normalized)),
        ]

    def _solve_groebner_basis(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        polynomial_texts = p.data["polynomials"]
        polynomials = [self._equation_to_polynomial(text) for text in polynomial_texts]
        symbols = sorted(set().union(*(poly.free_symbols for poly in polynomials)), key=lambda symbol: str(symbol))

        if not symbols:
            raise ValueError("Groebner basis requires variables.")

        basis = sp.groebner(polynomials, *symbols, order="lex")
        basis_list = [str(item) for item in basis.polys]

        answer = AlgebraicGeometryAnswer(
            topic="groebner_basis",
            conclusion="Computed a lexicographic Groebner basis.",
            result={
                "variables": [str(symbol) for symbol in symbols],
                "basis": basis_list,
                "order": "lex",
            },
            assumptions=["Lexicographic monomial order.", "Symbolic computation via SymPy."],
            checks=["Generated basis from the ideal spanned by the input polynomials."],
            confidence=0.92,
            next_steps=["Ask for elimination or solving using the Groebner basis."],
        )

        return answer, [
            Step("Convert equations to polynomials", str(polynomials)),
            Step("Compute Groebner basis", str(basis_list)),
        ]

    def _solve_dimension_heuristic(self, p: AlgebraicGeometryProblem) -> tuple[AlgebraicGeometryAnswer, list[Step]]:
        variables = p.data["variables"]
        equations = p.data["equations"]
        expected = max(variables - equations, 0)

        answer = AlgebraicGeometryAnswer(
            topic="dimension_heuristic",
            conclusion="Estimated expected dimension using variables minus independent equations.",
            result={
                "variables": variables,
                "equations": equations,
                "expected_dimension": expected,
            },
            assumptions=[
                "Equations are treated as generically independent.",
                "This is only a heuristic, not a rigorous dimension computation.",
            ],
            checks=["Expected dimension = max(number of variables - number of independent equations, 0)."],
            confidence=0.75,
            next_steps=["Use Groebner basis or algebraic dimension tools for stronger verification."],
        )

        return answer, [
            Step("Count variables and equations", f"{variables} variables, {equations} equations"),
            Step("Compute heuristic dimension", str(expected)),
        ]

    def _coerce(self, problem: dict[str, Any]) -> AlgebraicGeometryProblem:
        if isinstance(problem, AlgebraicGeometryProblem):
            return problem

        return AlgebraicGeometryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        normalized = expression.replace("^", "**")
        return parse_expr(
            normalized,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _parse_equation_system(self, equations: list[str]) -> tuple[list[Any], list[sp.Symbol]]:
        parsed = []
        symbols: set[sp.Symbol] = set()

        for equation in equations:
            lhs, rhs = self._split_equation(equation)
            poly = sp.simplify(self._to_expr(lhs) - self._to_expr(rhs))
            symbols.update(poly.free_symbols)
            parsed.append(sp.Eq(poly, 0))

        return parsed, sorted(symbols, key=lambda symbol: str(symbol))

    def _equation_to_polynomial(self, text: str) -> sp.Expr:
        lhs, rhs = self._split_equation(text)
        return sp.simplify(self._to_expr(lhs) - self._to_expr(rhs))

    def _verify_solution(self, equations: list[str], solution: dict[str, str]) -> bool:
        substitutions = {sp.Symbol(key): self._to_expr(value) for key, value in solution.items()}

        for equation in equations:
            poly = self._equation_to_polynomial(equation)
            if sp.simplify(poly.subs(substitutions)) != 0:
                return False

        return True

    @staticmethod
    def _split_equation(equation: str) -> tuple[str, str]:
        if "=" in equation:
            lhs, rhs = equation.split("=", 1)
            return lhs.strip(), rhs.strip()
        return equation.strip(), "0"

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("**", "^").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float = 0.0) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"{re.escape(anchor)}\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        return default

    @staticmethod
    def _remove_phrases(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(phrase, "", result, flags=re.IGNORECASE)
        return result.strip(" :")

    @staticmethod
    def _extract_equations(raw: str) -> list[str]:
        body = raw

        prefixes = (
            "solve polynomial system",
            "polynomial system",
            "intersection of curves",
            "curve intersection",
            "intersect curves",
            "groebner basis",
            "grobner basis",
            "groebner",
            "grobner",
        )

        for prefix in prefixes:
            body = re.sub(prefix, "", body, flags=re.IGNORECASE).strip(" :")

        pieces = re.split(r"\s+and\s+|[,;]", body, flags=re.IGNORECASE)
        equations = [piece.strip() for piece in pieces if piece.strip()]

        return equations

    @staticmethod
    def _extract_polynomial_list_after(raw: str, phrases: tuple[str, ...]) -> list[str]:
        body = raw
        for phrase in phrases:
            body = re.sub(phrase, "", body, flags=re.IGNORECASE).strip(" :")
        return [item.strip() for item in re.split(r"\s+and\s+|[,;]", body) if item.strip()]

    @staticmethod
    def _extract_expression_before_at(raw: str) -> str:
        body = re.sub("tangent line to", "", raw, flags=re.IGNORECASE).strip()
        if " at " in body.lower():
            expr, _ = re.split(r"\s+at\s+", body, maxsplit=1, flags=re.IGNORECASE)
            return expr.strip()
        return body

    @staticmethod
    def _detect_concept(query: str) -> str:
        concept_map = {
            "affine variety": "affine_variety",
            "projective variety": "projective_variety",
            "variety": "variety",
            "ideal": "ideal",
            "coordinate ring": "coordinate_ring",
            "zero set": "zero_set",
            "zariski": "zariski_topology",
            "groebner": "groebner_basis",
            "grobner": "groebner_basis",
            "singular": "singularity",
            "homogeneous": "homogeneous_polynomial",
            "projective": "projective_geometry",
        }

        for key, value in concept_map.items():
            if key in query:
                return value

        return "algebraic_geometry"

    @staticmethod
    def _term_degrees(expression: sp.Expr) -> list[int]:
        expanded = sp.Poly(sp.expand(expression))
        return [sum(monomial) for monomial in expanded.monoms()]

    @classmethod
    def _is_homogeneous(cls, expression: sp.Expr) -> bool:
        degrees = cls._term_degrees(expression)
        return len(set(degrees)) <= 1
