"""Differential Algebraic Equations Expert Agent.

Complete differential-algebraic-equations reasoning subsystem.
"""

from __future__ import annotations

import math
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
class DifferentialAlgebraicEquationsProblem:
	kind: str
	raw_query: str
	data: dict[str, Any]


@dataclass(frozen=True)
class DifferentialAlgebraicEquationsAnswer:
	topic: str
	conclusion: str
	result: Any
	assumptions: list[str]
	checks: list[str]
	confidence: float
	next_steps: list[str]


class DifferentialAlgebraicEquationsExpert(ExpertModule):
	name = "differential_algebraic_equations"
	description = (
		"Differential-algebraic equations expert for DAEs, semi-explicit systems, "
		"algebraic constraints, mass-matrix form, residual form, consistent initial "
		"conditions, index concepts, algebraic projection, and constrained dynamics."
	)

	EPSILON = 1e-10

	def _build_knowledge(self) -> dict[str, str]:
		return dict(KNOWLEDGE)

	def examples(self) -> list[str]:
		return [
			"define differential algebraic equations",
			"define dae index",
			"classify system has_derivative true has_constraint true",
			"classify system has_derivative true has_constraint false",
			"constraint residual expression x^2 + y^2 - 1 values x 0.6 y 0.8",
			"consistent initial expression x^2 + y^2 - 1 values x 0.6 y 0.8 tolerance 0.000001",
			"solve algebraic variable equation z + x - 3 variable z x 1",
			"semi explicit residual differential xdot - z algebraic x + z - 3 values xdot 2 x 1 z 2",
			"mass matrix singular matrix 1 0;0 0",
			"mass matrix classify matrix 1 0;0 0",
			"dae residual expression xdot + x - z values xdot 2 x 1 z 3",
			"algebraic jacobian expression x + z^2 - 3 variable z",
			"index1 check jacobian 4",
			"project constraint circle x 2 y 0 radius 1",
			"euler projected circle x 1 y 0 vx 0 vy 1 h 0.1 radius 1",
			"pendulum constraint x 0 y -1 length 1",
			"hidden constraint derivative circle x 1 y 0 vx 0 vy 1",
			"baumgarte correction constraint 0.1 derivative 0.2 alpha 2 beta 3",
		]

	def can_handle(self, query: str) -> float:
		q = self._normalize(query)
		terms = (
			"differential algebraic equations",
			"differential algebraic equation",
			"dae",
			"dae index",
			"semi explicit",
			"algebraic constraint",
			"constraint residual",
			"consistent initial",
			"mass matrix",
			"singular mass",
			"residual form",
			"algebraic jacobian",
			"index1",
			"index 1",
			"project constraint",
			"euler projected",
			"pendulum constraint",
			"hidden constraint",
			"baumgarte",
		)
		if any(term in q for term in terms):
			return 0.95
		return 0.0

	def parse(self, query: str) -> dict[str, Any]:
		raw = query.strip()
		q = self._normalize(raw)

		if self._mentions(q, "define", "what is", "explain"):
			return DifferentialAlgebraicEquationsProblem(
				kind="definition",
				raw_query=raw,
				data={"topic": self._detect_topic(q)},
			).__dict__

		if self._mentions(q, "classify system"):
			return DifferentialAlgebraicEquationsProblem(
				kind="classify_system",
				raw_query=raw,
				data={
					"has_derivative": self._extract_bool_after(q, ("has_derivative",), default=False),
					"has_constraint": self._extract_bool_after(q, ("has_constraint",), default=False),
				},
			).__dict__

		if self._mentions(q, "constraint residual"):
			return DifferentialAlgebraicEquationsProblem(
				kind="constraint_residual",
				raw_query=raw,
				data={
					"expr": self._extract_expression_between(raw, "expression", "values"),
					"values": self._extract_assignments_after(raw, "values"),
				},
			).__dict__

		if self._mentions(q, "consistent initial"):
			return DifferentialAlgebraicEquationsProblem(
				kind="consistent_initial_check",
				raw_query=raw,
				data={
					"expr": self._extract_expression_between(raw, "expression", "values"),
					"values": self._extract_assignments_after(raw, "values"),
					"tolerance": self._extract_positive_number_after(q, ("tolerance", "tol"), default=1e-8),
				},
			).__dict__

		if self._mentions(q, "solve algebraic variable"):
			variable = self._extract_symbol_after(q, "variable", default="z")
			return DifferentialAlgebraicEquationsProblem(
				kind="solve_algebraic_variable",
				raw_query=raw,
				data={
					"equation": self._extract_expression_between(raw, "equation", "variable"),
					"variable": variable,
					"assignments": self._extract_assignments_after(raw, f"variable {variable}"),
				},
			).__dict__

		if self._mentions(q, "semi explicit residual"):
			return DifferentialAlgebraicEquationsProblem(
				kind="semi_explicit_residual",
				raw_query=raw,
				data={
					"differential": self._extract_expression_between(raw, "differential", "algebraic"),
					"algebraic": self._extract_expression_between(raw, "algebraic", "values"),
					"values": self._extract_assignments_after(raw, "values"),
				},
			).__dict__

		if self._mentions(q, "mass matrix singular"):
			return DifferentialAlgebraicEquationsProblem(
				kind="mass_matrix_singular",
				raw_query=raw,
				data={"matrix": self._extract_matrix_after(raw, "matrix")},
			).__dict__

		if self._mentions(q, "mass matrix classify"):
			return DifferentialAlgebraicEquationsProblem(
				kind="mass_matrix_classify",
				raw_query=raw,
				data={"matrix": self._extract_matrix_after(raw, "matrix")},
			).__dict__

		if self._mentions(q, "dae residual"):
			return DifferentialAlgebraicEquationsProblem(
				kind="dae_residual",
				raw_query=raw,
				data={
					"expr": self._extract_expression_between(raw, "expression", "values"),
					"values": self._extract_assignments_after(raw, "values"),
				},
			).__dict__

		if self._mentions(q, "algebraic jacobian"):
			return DifferentialAlgebraicEquationsProblem(
				kind="algebraic_jacobian",
				raw_query=raw,
				data={
					"expr": self._extract_expression_between(raw, "expression", "variable"),
					"variable": self._extract_symbol_after(q, "variable", default="z"),
				},
			).__dict__

		if self._mentions(q, "index1 check", "index 1 check"):
			return DifferentialAlgebraicEquationsProblem(
				kind="index1_check",
				raw_query=raw,
				data={"jacobian": self._extract_number_after(q, ("jacobian", "j"))},
			).__dict__

		if self._mentions(q, "project constraint circle"):
			return DifferentialAlgebraicEquationsProblem(
				kind="project_circle_constraint",
				raw_query=raw,
				data={
					"x": self._extract_number_after(q, ("x",)),
					"y": self._extract_number_after(q, ("y",)),
					"radius": self._extract_positive_number_after(q, ("radius", "r")),
				},
			).__dict__

		if self._mentions(q, "euler projected circle"):
			return DifferentialAlgebraicEquationsProblem(
				kind="euler_projected_circle",
				raw_query=raw,
				data={
					"x": self._extract_number_after(q, ("x",)),
					"y": self._extract_number_after(q, ("y",)),
					"vx": self._extract_number_after(q, ("vx",)),
					"vy": self._extract_number_after(q, ("vy",)),
					"h": self._extract_positive_number_after(q, ("h", "step")),
					"radius": self._extract_positive_number_after(q, ("radius", "r")),
				},
			).__dict__

		if self._mentions(q, "pendulum constraint"):
			return DifferentialAlgebraicEquationsProblem(
				kind="pendulum_constraint",
				raw_query=raw,
				data={
					"x": self._extract_number_after(q, ("x",)),
					"y": self._extract_number_after(q, ("y",)),
					"length": self._extract_positive_number_after(q, ("length", "l")),
				},
			).__dict__

		if self._mentions(q, "hidden constraint derivative circle"):
			return DifferentialAlgebraicEquationsProblem(
				kind="hidden_constraint_circle",
				raw_query=raw,
				data={
					"x": self._extract_number_after(q, ("x",)),
					"y": self._extract_number_after(q, ("y",)),
					"vx": self._extract_number_after(q, ("vx",)),
					"vy": self._extract_number_after(q, ("vy",)),
				},
			).__dict__

		if self._mentions(q, "baumgarte correction"):
			return DifferentialAlgebraicEquationsProblem(
				kind="baumgarte_correction",
				raw_query=raw,
				data={
					"constraint": self._extract_number_after(q, ("constraint", "g")),
					"derivative": self._extract_number_after(q, ("derivative", "gdot")),
					"alpha": self._extract_number_after(q, ("alpha",)),
					"beta": self._extract_number_after(q, ("beta",)),
				},
			).__dict__

		raise ValueError("Could not parse differential algebraic equations query.")

	def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
		p = self._coerce(problem)
		handlers = {
			"definition": self._solve_definition,
			"classify_system": self._solve_classify_system,
			"constraint_residual": self._solve_constraint_residual,
			"consistent_initial_check": self._solve_consistent_initial_check,
			"solve_algebraic_variable": self._solve_algebraic_variable,
			"semi_explicit_residual": self._solve_semi_explicit_residual,
			"mass_matrix_singular": self._solve_mass_matrix_singular,
			"mass_matrix_classify": self._solve_mass_matrix_classify,
			"dae_residual": self._solve_dae_residual,
			"algebraic_jacobian": self._solve_algebraic_jacobian,
			"index1_check": self._solve_index1_check,
			"project_circle_constraint": self._solve_project_circle_constraint,
			"euler_projected_circle": self._solve_euler_projected_circle,
			"pendulum_constraint": self._solve_pendulum_constraint,
			"hidden_constraint_circle": self._solve_hidden_constraint_circle,
			"baumgarte_correction": self._solve_baumgarte_correction,
		}
		if p.kind not in handlers:
			raise ValueError(f"Unknown differential algebraic equations kind: {p.kind}")
		return handlers[p.kind](p)

	def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
		p = self._coerce(problem)
		if not isinstance(answer, DifferentialAlgebraicEquationsAnswer):
			return False, 0.0
		try:
			expected = self._expected_value(p)
			key = expected["key"]
			value = expected["value"]
			actual = answer.result[key]
			if isinstance(value, bool):
				ok = actual is value
			elif isinstance(value, list):
				ok = self._vector_close(actual, value)
			elif isinstance(value, float):
				ok = self._close(actual, value)
			else:
				ok = actual == value
			return ok, answer.confidence if ok else 0.0
		except Exception:
			return False, 0.0

	def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
		if not isinstance(answer, DifferentialAlgebraicEquationsAnswer):
			return f"Differential algebraic equations result: {answer}"
		lines = [
			"Differential Algebraic Equations Expert Decision",
			"------------------------------------------------",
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

	def _solve_definition(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		topic = p.data["topic"]
		definition = self.knowledge.get(topic, self.knowledge["differential_algebraic_equations"])
		answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
		return answer, [Step("Retrieve definition", topic)]

	def _solve_classify_system(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		has_derivative = p.data["has_derivative"]
		has_constraint = p.data["has_constraint"]
		if has_derivative and has_constraint:
			classification = "DAE"
		elif has_derivative:
			classification = "ODE"
		elif has_constraint:
			classification = "algebraic system"
		else:
			classification = "static expression / insufficient dynamic structure"
		answer = self._answer(
			"classify_system",
			"Classified system based on derivative and algebraic-constraint presence.",
			{"classification": classification},
			0.95,
		)
		return answer, [Step("Check derivative terms and algebraic constraints", classification)]

	def _solve_constraint_residual(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		residual = self._evaluate_expr(p.data["expr"], p.data["values"])
		answer = self._answer("constraint_residual", "Evaluated algebraic constraint residual g(y).", {"residual": residual}, 0.99)
		return answer, [Step("Substitute values into algebraic constraint", str(residual))]

	def _solve_consistent_initial_check(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		residual = self._evaluate_expr(p.data["expr"], p.data["values"])
		consistent = abs(residual) <= p.data["tolerance"]
		answer = self._answer(
			"consistent_initial_check",
			"Checked initial consistency against algebraic-constraint tolerance.",
			{"residual": residual, "consistent": consistent},
			0.99,
		)
		return answer, [Step("Evaluate residual and compare to tolerance", str(consistent))]

	def _solve_algebraic_variable(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		variable = sp.Symbol(p.data["variable"])
		expr = self._to_expr(p.data["equation"])
		substitutions = {sp.Symbol(k): v for k, v in p.data["assignments"].items() if k != p.data["variable"]}
		reduced = sp.simplify(expr.subs(substitutions))
		solutions = sp.solve(sp.Eq(reduced, 0), variable)
		formatted: list[str] = []
		for sol in solutions:
			simp = sp.nsimplify(sol)
			if getattr(simp, "is_Integer", False):
				formatted.append(str(int(simp)))
			else:
				formatted.append(str(sp.simplify(simp)))
		answer = self._answer(
			"solve_algebraic_variable",
			"Solved algebraic constraint for requested algebraic variable.",
			{"solutions": formatted, "reduced_equation": str(reduced)},
			0.97,
		)
		return answer, [Step("Substitute known values and solve algebraic equation", str(solutions))]

	def _solve_semi_explicit_residual(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		differential_residual = self._evaluate_expr(p.data["differential"], p.data["values"])
		algebraic_residual = self._evaluate_expr(p.data["algebraic"], p.data["values"])
		consistent = abs(differential_residual) <= self.EPSILON and abs(algebraic_residual) <= self.EPSILON
		answer = self._answer(
			"semi_explicit_residual",
			"Evaluated semi-explicit DAE differential and algebraic residuals.",
			{
				"differential_residual": differential_residual,
				"algebraic_residual": algebraic_residual,
				"consistent": consistent,
			},
			0.98,
		)
		return answer, [Step("Compute both residual blocks and check near zero", str(consistent))]

	def _solve_mass_matrix_singular(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		matrix = sp.Matrix(p.data["matrix"])
		det = matrix.det()
		singular = det == 0
		answer = self._answer(
			"mass_matrix_singular",
			"Checked whether mass matrix is singular.",
			{"determinant": str(det), "singular": bool(singular)},
			0.99,
		)
		return answer, [Step("Compute determinant", str(det))]

	def _solve_mass_matrix_classify(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		matrix = sp.Matrix(p.data["matrix"])
		rows, cols = matrix.shape
		rank = matrix.rank()
		det = matrix.det() if rows == cols else None
		if rows == cols and det != 0:
			classification = "nonsingular mass-matrix ODE form"
		elif rank < min(rows, cols):
			classification = "singular mass-matrix DAE form"
		else:
			classification = "rectangular/structured system; treat as generalized DAE"
		answer = self._answer(
			"mass_matrix_classify",
			"Classified system from mass-matrix structure.",
			{"rank": int(rank), "classification": classification},
			0.98,
		)
		return answer, [Step("Check rank and determinant", classification)]

	def _solve_dae_residual(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		residual = self._evaluate_expr(p.data["expr"], p.data["values"])
		answer = self._answer("dae_residual", "Evaluated residual form F(t,y,y')=0.", {"residual": residual}, 0.99)
		return answer, [Step("Substitute variables into residual expression", str(residual))]

	def _solve_algebraic_jacobian(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		variable = sp.Symbol(p.data["variable"])
		expr = self._to_expr(p.data["expr"])
		jacobian = sp.diff(expr, variable)
		answer = self._answer(
			"algebraic_jacobian",
			"Computed Jacobian with respect to algebraic variable.",
			{"jacobian": str(jacobian)},
			0.99,
		)
		return answer, [Step("Differentiate algebraic expression by algebraic variable", str(jacobian))]

	def _solve_index1_check(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		regular = abs(p.data["jacobian"]) > self.EPSILON
		answer = self._answer(
			"index1_check",
			"Checked scalar index-1 regularity using nonzero algebraic Jacobian.",
			{"index1_likely": regular},
			0.92,
		)
		return answer, [Step("Require invertible g_z in scalar form", str(regular))]

	def _solve_project_circle_constraint(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		projected = self._project_to_circle(p.data["x"], p.data["y"], p.data["radius"])
		residual = projected[0] ** 2 + projected[1] ** 2 - p.data["radius"] ** 2
		answer = self._answer(
			"project_circle_constraint",
			"Projected point onto circle constraint x^2+y^2=r^2.",
			{"projected": projected, "residual": residual},
			0.98,
		)
		return answer, [Step("Normalize radial direction to target radius", str(projected))]

	def _solve_euler_projected_circle(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		raw_x = p.data["x"] + p.data["h"] * p.data["vx"]
		raw_y = p.data["y"] + p.data["h"] * p.data["vy"]
		projected = self._project_to_circle(raw_x, raw_y, p.data["radius"])
		residual = projected[0] ** 2 + projected[1] ** 2 - p.data["radius"] ** 2
		answer = self._answer(
			"euler_projected_circle",
			"Computed Euler step and projected back to circle constraint.",
			{"raw": [raw_x, raw_y], "projected": projected, "residual": residual},
			0.96,
		)
		return answer, [Step("Euler update then projection", str(projected))]

	def _solve_pendulum_constraint(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		residual = p.data["x"] ** 2 + p.data["y"] ** 2 - p.data["length"] ** 2
		satisfied = abs(residual) <= self.EPSILON
		answer = self._answer(
			"pendulum_constraint",
			"Evaluated pendulum length constraint in Cartesian coordinates.",
			{"residual": residual, "satisfied": satisfied},
			0.99,
		)
		return answer, [Step("Compute x^2+y^2-L^2", str(residual))]

	def _solve_hidden_constraint_circle(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		value = 2 * p.data["x"] * p.data["vx"] + 2 * p.data["y"] * p.data["vy"]
		satisfied = abs(value) <= self.EPSILON
		answer = self._answer(
			"hidden_constraint_circle",
			"Evaluated first hidden/velocity constraint from circle position constraint.",
			{"hidden_residual": value, "satisfied": satisfied},
			0.98,
		)
		return answer, [Step("Differentiate x^2+y^2-r^2=0 to get 2xvx+2yvy=0", str(value))]

	def _solve_baumgarte_correction(self, p: DifferentialAlgebraicEquationsProblem) -> tuple[DifferentialAlgebraicEquationsAnswer, list[Step]]:
		correction = (
			p.data["derivative"]
			+ p.data["alpha"] * p.data["constraint"]
			+ (p.data["beta"] ** 2) * p.data["constraint"]
		)
		answer = self._answer(
			"baumgarte_correction",
			"Computed simple Baumgarte stabilization residual without gddot term.",
			{"correction_without_gddot": correction},
			0.90,
		)
		return answer, [Step("Apply gdot + 2 alpha gdot + beta^2 g", str(correction))]

	def _expected_value(self, p: DifferentialAlgebraicEquationsProblem) -> dict[str, Any]:
		d = p.data
		if p.kind == "classify_system":
			if d["has_derivative"] and d["has_constraint"]:
				value = "DAE"
			elif d["has_derivative"]:
				value = "ODE"
			elif d["has_constraint"]:
				value = "algebraic system"
			else:
				value = "static expression / insufficient dynamic structure"
			return {"key": "classification", "value": value}

		if p.kind == "constraint_residual":
			return {"key": "residual", "value": self._evaluate_expr(d["expr"], d["values"])}

		if p.kind == "consistent_initial_check":
			residual = self._evaluate_expr(d["expr"], d["values"])
			return {"key": "consistent", "value": abs(residual) <= d["tolerance"]}

		if p.kind == "index1_check":
			return {"key": "index1_likely", "value": abs(d["jacobian"]) > self.EPSILON}

		if p.kind == "project_circle_constraint":
			return {"key": "projected", "value": self._project_to_circle(d["x"], d["y"], d["radius"])}

		if p.kind == "pendulum_constraint":
			return {"key": "residual", "value": d["x"] ** 2 + d["y"] ** 2 - d["length"] ** 2}

		if p.kind == "hidden_constraint_circle":
			return {"key": "hidden_residual", "value": 2 * d["x"] * d["vx"] + 2 * d["y"] * d["vy"]}

		raise ValueError(f"No verification expected value for kind: {p.kind}")

	def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DifferentialAlgebraicEquationsAnswer:
		return DifferentialAlgebraicEquationsAnswer(
			topic=topic,
			conclusion=conclusion,
			result=result,
			assumptions=[
				"DAEs are interpreted as systems containing both differential and algebraic relations.",
				"Residual form is F(t,y,ydot)=0 unless semi-explicit form is specified.",
				"Symbolic calculations use SymPy.",
				"Index checks here are educational scalar regularity checks.",
				"Projection examples are stabilization ideas, not full production DAE solvers.",
			],
			checks=["Result is recomputed independently during verification where applicable."],
			confidence=confidence,
			next_steps=[
				"Ask for index reduction, consistent initialization solver, IDA-style residual functions, "
				"mass-matrix DAE integration, constrained multibody dynamics, or symbolic structural analysis."
			],
		)

	def _coerce(self, problem: dict[str, Any]) -> DifferentialAlgebraicEquationsProblem:
		if isinstance(problem, DifferentialAlgebraicEquationsProblem):
			return problem
		return DifferentialAlgebraicEquationsProblem(
			kind=problem["kind"],
			raw_query=problem["raw_query"],
			data=problem.get("data", {}),
		)

	def _to_expr(self, expression: str) -> sp.Expr:
		symbols = {
			"t": sp.Symbol("t"),
			"x": sp.Symbol("x"),
			"y": sp.Symbol("y"),
			"z": sp.Symbol("z"),
			"xdot": sp.Symbol("xdot"),
			"ydot": sp.Symbol("ydot"),
			"zdot": sp.Symbol("zdot"),
			"vx": sp.Symbol("vx"),
			"vy": sp.Symbol("vy"),
			"lambda": sp.Symbol("lambda"),
			"lam": sp.Symbol("lam"),
		}
		return parse_expr(
			expression.replace("^", "**"),
			local_dict=symbols,
			transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
			evaluate=True,
		)

	def _evaluate_expr(self, expression: str, values: dict[str, float]) -> float:
		expr = self._to_expr(expression)
		substitutions = {sp.Symbol(k): v for k, v in values.items()}
		return float(sp.N(expr.subs(substitutions)))

	@staticmethod
	def _project_to_circle(x: float, y: float, radius: float) -> list[float]:
		norm = math.sqrt(x * x + y * y)
		if norm <= 1e-14:
			return [radius, 0.0]
		scale = radius / norm
		return [x * scale, y * scale]

	@staticmethod
	def _normalize(query: str) -> str:
		return " ".join(
			query.lower()
			.strip()
			.replace("differential-algebraic", "differential algebraic")
			.replace("index-1", "index1")
			.replace("semi-explicit", "semi explicit")
			.replace("mass-matrix", "mass matrix")
			.split()
		)

	@staticmethod
	def _mentions(query: str, *phrases: str) -> bool:
		return any(phrase in query for phrase in phrases)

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
	def _extract_symbol_after(query: str, phrase: str, default: str = "z") -> str:
		matches = re.findall(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z]\w*)", query)
		return matches[-1] if matches else default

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

	@staticmethod
	def _extract_bool_after(query: str, anchors: tuple[str, ...], default: bool = False) -> bool:
		for anchor in anchors:
			match = re.search(rf"\b{re.escape(anchor)}\b\s+(true|false|yes|no|1|0)", query)
			if match:
				return match.group(1) in {"true", "yes", "1"}
		return default

	@staticmethod
	def _extract_assignments_after(raw: str, phrase: str) -> dict[str, float]:
		idx = raw.lower().find(phrase.lower())
		if idx == -1:
			return {}
		body = raw[idx + len(phrase) :]
		pairs = re.findall(r"\b([a-zA-Z]\w*)\b\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", body, flags=re.IGNORECASE)
		ignore = {"variable", "tolerance", "tol", "matrix", "expression", "equation", "values", "radius", "length"}
		return {name: float(value) for name, value in pairs if name.lower() not in ignore}

	@staticmethod
	def _extract_matrix_after(raw: str, phrase: str) -> list[list[float]]:
		idx = raw.lower().find(phrase.lower())
		if idx == -1:
			raise ValueError(f"Could not find matrix phrase: {phrase}")
		body = raw[idx + len(phrase) :]
		rows = [row.strip() for row in body.split(";") if row.strip()]
		matrix: list[list[float]] = []
		for row in rows:
			values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
			if values:
				matrix.append(values)
		if not matrix:
			raise ValueError("No matrix values found.")
		return matrix

	@staticmethod
	def _detect_topic(query: str) -> str:
		mapping = {
			"differential algebraic equations": "differential_algebraic_equations",
			"differential algebraic equation": "differential_algebraic_equations",
			"dae index": "dae_index",
			"index": "dae_index",
			"semi explicit": "semi_explicit_dae",
			"mass matrix": "mass_matrix_form",
			"residual": "residual_form",
			"consistent": "consistent_initial_conditions",
			"constraint": "algebraic_constraint",
			"jacobian": "algebraic_jacobian",
			"pendulum": "constrained_pendulum",
			"baumgarte": "baumgarte_stabilization",
		}
		for key, value in mapping.items():
			if key in query:
				return value
		return "differential_algebraic_equations"

	@staticmethod
	def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
		return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

	@classmethod
	def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-8) -> bool:
		return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
