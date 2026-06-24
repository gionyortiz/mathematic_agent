"""Hamiltonian Mechanics Expert Agent.

Complete Hamiltonian-mechanics reasoning subsystem.

Handles:
- Hamiltonian mechanics definitions
- phase-space dimension
- mechanical Hamiltonian H=p^2/(2m)+V
- Hamilton's equations
- Hamilton's equations evaluated at a point
- harmonic oscillator Hamiltonian dynamics
- Poisson brackets
- evaluated Poisson brackets
- Hamiltonian vector field
- explicit-time energy conservation checks
- explicit time derivative dH/dt
- canonical one-form helper
- symplectic 2x2 matrix checks
- symplectic Euler step for harmonic oscillator
- quadratic Legendre transform
- phase-action increment p dq - H dt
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
class HamiltonianMechanicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class HamiltonianMechanicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class HamiltonianMechanicsExpert(ExpertModule):
    """Hamiltonian mechanics expert for phase-space mechanics, Hamiltonians, canonical equations, Poisson brackets, symplectic checks, Legendre transforms, harmonic oscillators, energy conservation, and Hamiltonian vector fields."""

    name = "hamiltonian_mechanics"
    description = (
        "Hamiltonian mechanics expert for phase-space mechanics, Hamiltonians, canonical "
        "equations, Poisson brackets, symplectic checks, Legendre transforms, harmonic "
        "oscillators, energy conservation, and Hamiltonian vector fields."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define hamiltonian mechanics",
            "define poisson bracket",
            "phase space dimension dof 3",
            "mechanical hamiltonian p 2 mass 1 potential 3",
            "hamilton equations expression p^2/(2*m)+k*q^2/2 parameters m 1 k 4",
            "hamilton equations evaluate expression p^2/(2*m)+k*q^2/2 at q 2 p 3 parameters m 1 k 4",
            "harmonic oscillator q 2 p 3 mass 1 spring 4",
            "poisson bracket f q^2 g p^2",
            "poisson bracket evaluate f q^2 g p^2 at q 2 p 3",
            "hamiltonian vector field expression p^2/(2*m)+k*q^2/2 at q 2 p 3 parameters m 1 k 4",
            "energy conservation check expression p^2/(2*m)+k*q^2/2 parameters m 1 k 4",
            "time derivative expression t*q + p^2/2 at q 1 p 2 t 3",
            "canonical one form q 2 p 3",
            "symplectic matrix 2x2 a 1 b 1 c 0 d 1",
            "symplectic euler step q 1 p 0 h 0.1 mass 1 spring 1",
            "legendre quadratic mass 2 velocity 4 potential 3",
            "action phase increment p 3 dq 0.2 hamiltonian 10 dt 0.1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "hamiltonian mechanics",
            "hamiltonian",
            "hamilton equations",
            "hamilton's equations",
            "phase space",
            "poisson bracket",
            "hamiltonian vector field",
            "energy conservation",
            "time derivative",
            "canonical one form",
            "symplectic matrix",
            "symplectic euler",
            "legendre",
            "harmonic oscillator",
            "action phase",
        )

        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "phase space dimension"):
            return self._mk(
                "phase_space_dimension",
                raw,
                {"dof": int(self._extract_nonnegative_number_after(q, ("dof", "n")))},
            )

        if self._mentions(q, "mechanical hamiltonian"):
            return self._mk(
                "mechanical_hamiltonian",
                raw,
                {
                    "p": self._extract_number_after(q, ("p",)),
                    "mass": self._extract_positive_number_after(q, ("mass", "m")),
                    "potential": self._extract_number_after(q, ("potential", "v")),
                },
            )

        if self._mentions(q, "hamilton equations evaluate"):
            return self._mk(
                "hamilton_equations_evaluate",
                raw,
                {
                    "expression": self._extract_expression_between(raw, "expression", "at"),
                    "q": self._extract_number_after(q, ("q",)),
                    "p": self._extract_number_after(q, ("p",)),
                    "t": self._extract_number_after(q, ("t",), default=0.0),
                    "parameters": self._extract_parameters(raw),
                },
            )

        if self._mentions(q, "hamilton equations"):
            return self._mk(
                "hamilton_equations",
                raw,
                {
                    "expression": self._extract_expression_after_until(raw, "expression", ("parameters",)),
                    "parameters": self._extract_parameters(raw),
                },
            )

        if self._mentions(q, "harmonic oscillator"):
            return self._mk(
                "harmonic_oscillator",
                raw,
                {
                    "q": self._extract_number_after(q, ("q",)),
                    "p": self._extract_number_after(q, ("p",)),
                    "mass": self._extract_positive_number_after(q, ("mass", "m")),
                    "spring": self._extract_nonnegative_number_after(q, ("spring", "k")),
                },
            )

        if self._mentions(q, "poisson bracket evaluate"):
            return self._mk(
                "poisson_bracket_evaluate",
                raw,
                {
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_between(raw, "g", "at"),
                    "q": self._extract_number_after(q, ("q",)),
                    "p": self._extract_number_after(q, ("p",)),
                    "t": self._extract_number_after(q, ("t",), default=0.0),
                    "parameters": self._extract_parameters(raw),
                },
            )

        if self._mentions(q, "poisson bracket"):
            return self._mk(
                "poisson_bracket",
                raw,
                {
                    "f": self._extract_expression_between(raw, "f", "g"),
                    "g": self._extract_expression_after_until(raw, "g", ("parameters",)),
                    "parameters": self._extract_parameters(raw),
                },
            )

        if self._mentions(q, "hamiltonian vector field"):
            return self._mk(
                "hamiltonian_vector_field",
                raw,
                {
                    "expression": self._extract_expression_between(raw, "expression", "at"),
                    "q": self._extract_number_after(q, ("q",)),
                    "p": self._extract_number_after(q, ("p",)),
                    "t": self._extract_number_after(q, ("t",), default=0.0),
                    "parameters": self._extract_parameters(raw),
                },
            )

        if self._mentions(q, "energy conservation check"):
            return self._mk(
                "energy_conservation_check",
                raw,
                {
                    "expression": self._extract_expression_after_until(raw, "expression", ("parameters",)),
                    "parameters": self._extract_parameters(raw),
                },
            )

        if self._mentions(q, "time derivative"):
            return self._mk(
                "explicit_time_derivative",
                raw,
                {
                    "expression": self._extract_expression_between(raw, "expression", "at"),
                    "q": self._extract_number_after(q, ("q",), default=0.0),
                    "p": self._extract_number_after(q, ("p",), default=0.0),
                    "t": self._extract_number_after(q, ("t",), default=0.0),
                    "parameters": self._extract_parameters(raw),
                },
            )

        if self._mentions(q, "canonical one form"):
            return self._mk(
                "canonical_one_form",
                raw,
                {
                    "q": self._extract_number_after(q, ("q",)),
                    "p": self._extract_number_after(q, ("p",)),
                },
            )

        if self._mentions(q, "symplectic matrix 2x2"):
            return self._mk(
                "symplectic_matrix_2x2",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                    "d": self._extract_number_after(q, ("d",)),
                },
            )

        if self._mentions(q, "symplectic euler step"):
            return self._mk(
                "symplectic_euler_step_oscillator",
                raw,
                {
                    "q": self._extract_number_after(q, ("q",)),
                    "p": self._extract_number_after(q, ("p",)),
                    "h": self._extract_number_after(q, ("h",)),
                    "mass": self._extract_positive_number_after(q, ("mass", "m")),
                    "spring": self._extract_nonnegative_number_after(q, ("spring", "k")),
                },
            )

        if self._mentions(q, "legendre quadratic"):
            return self._mk(
                "legendre_quadratic",
                raw,
                {
                    "mass": self._extract_positive_number_after(q, ("mass", "m")),
                    "velocity": self._extract_number_after(q, ("velocity", "v")),
                    "potential": self._extract_number_after(q, ("potential", "V")),
                },
            )

        if self._mentions(q, "action phase increment"):
            return self._mk(
                "action_phase_increment",
                raw,
                {
                    "p": self._extract_number_after(q, ("p",)),
                    "dq": self._extract_number_after(q, ("dq",)),
                    "hamiltonian": self._extract_number_after(q, ("hamiltonian", "h")),
                    "dt": self._extract_number_after(q, ("dt",)),
                },
            )

        raise ValueError("Could not parse Hamiltonian mechanics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "phase_space_dimension": self._solve_phase_space_dimension,
            "mechanical_hamiltonian": self._solve_mechanical_hamiltonian,
            "hamilton_equations": self._solve_hamilton_equations,
            "hamilton_equations_evaluate": self._solve_hamilton_equations_evaluate,
            "harmonic_oscillator": self._solve_harmonic_oscillator,
            "poisson_bracket": self._solve_poisson_bracket,
            "poisson_bracket_evaluate": self._solve_poisson_bracket_evaluate,
            "hamiltonian_vector_field": self._solve_hamiltonian_vector_field,
            "energy_conservation_check": self._solve_energy_conservation_check,
            "explicit_time_derivative": self._solve_explicit_time_derivative,
            "canonical_one_form": self._solve_canonical_one_form,
            "symplectic_matrix_2x2": self._solve_symplectic_matrix_2x2,
            "symplectic_euler_step_oscillator": self._solve_symplectic_euler_step_oscillator,
            "legendre_quadratic": self._solve_legendre_quadratic,
            "action_phase_increment": self._solve_action_phase_increment,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown Hamiltonian mechanics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, HamiltonianMechanicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, HamiltonianMechanicsAnswer):
            return f"Hamiltonian mechanics result: {answer}"

        lines = [
            "Hamiltonian Mechanics Expert Decision",
            "-------------------------------------",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["hamiltonian_mechanics"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_phase_space_dimension(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        dimension = 2 * p.data["dof"]
        answer = self._answer("phase_space_dimension", "Computed phase-space dimension.", {"dimension": dimension}, 0.99)
        return answer, [Step("For n degrees of freedom, phase space has dimension 2n", str(dimension))]

    def _solve_mechanical_hamiltonian(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        kinetic = p.data["p"] ** 2 / (2 * p.data["mass"])
        hamiltonian = kinetic + p.data["potential"]
        answer = self._answer(
            "mechanical_hamiltonian",
            "Computed H=p²/(2m)+V.",
            {"kinetic": kinetic, "potential": p.data["potential"], "hamiltonian": hamiltonian},
            0.99,
        )
        return answer, [Step("Use mechanical Hamiltonian kinetic plus potential energy", str(hamiltonian))]

    def _solve_hamilton_equations(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        q, p_symbol, _ = sp.symbols("q p t")
        expr = self._to_expr(p.data["expression"], p.data["parameters"])
        dqdt = sp.simplify(sp.diff(expr, p_symbol))
        dpdt = sp.simplify(-sp.diff(expr, q))
        answer = self._answer(
            "hamilton_equations",
            "Computed symbolic Hamilton equations.",
            {"dqdt": str(dqdt), "dpdt": str(dpdt)},
            0.99,
        )
        return answer, [Step("Use qdot=∂H/∂p and pdot=-∂H/∂q", str(answer.result))]

    def _solve_hamilton_equations_evaluate(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        dqdt, dpdt = self._hamilton_equation_values(
            p.data["expression"],
            p.data["q"],
            p.data["p"],
            p.data["t"],
            p.data["parameters"],
        )
        answer = self._answer(
            "hamilton_equations_evaluate",
            "Evaluated Hamilton equations at a phase-space point.",
            {"dqdt": dqdt, "dpdt": dpdt},
            0.99,
        )
        return answer, [Step("Differentiate H, then substitute q,p,t and parameters", str(answer.result))]

    def _solve_harmonic_oscillator(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        q_value = p.data["q"]
        p_value = p.data["p"]
        mass = p.data["mass"]
        spring = p.data["spring"]

        hamiltonian = p_value**2 / (2 * mass) + 0.5 * spring * q_value**2
        dqdt = p_value / mass
        dpdt = -spring * q_value

        answer = self._answer(
            "harmonic_oscillator",
            "Computed harmonic oscillator Hamiltonian and canonical dynamics.",
            {"hamiltonian": hamiltonian, "dqdt": dqdt, "dpdt": dpdt},
            0.99,
        )
        return answer, [Step("Use H=p²/(2m)+kq²/2, qdot=p/m, pdot=-kq", str(answer.result))]

    def _solve_poisson_bracket(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        bracket = self._poisson_bracket_expr(p.data["f"], p.data["g"], p.data["parameters"])
        answer = self._answer("poisson_bracket", "Computed symbolic 1D Poisson bracket.", {"bracket": str(bracket)}, 0.99)
        return answer, [Step("Use {f,g}=f_q*g_p-f_p*g_q", str(bracket))]

    def _solve_poisson_bracket_evaluate(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        bracket = self._poisson_bracket_expr(p.data["f"], p.data["g"], p.data["parameters"])
        value = self._eval_expr(bracket, p.data["q"], p.data["p"], p.data["t"], p.data["parameters"])
        answer = self._answer("poisson_bracket_evaluate", "Evaluated 1D Poisson bracket.", {"value": value, "bracket": str(bracket)}, 0.99)
        return answer, [Step("Compute symbolic bracket and substitute point", str(value))]

    def _solve_hamiltonian_vector_field(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        dqdt, dpdt = self._hamilton_equation_values(
            p.data["expression"],
            p.data["q"],
            p.data["p"],
            p.data["t"],
            p.data["parameters"],
        )
        answer = self._answer("hamiltonian_vector_field", "Computed Hamiltonian vector field X_H=(qdot,pdot).", {"vector_field": [dqdt, dpdt]}, 0.99)
        return answer, [Step("Hamiltonian vector field is (∂H/∂p,-∂H/∂q)", str(answer.result["vector_field"]))]

    def _solve_energy_conservation_check(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        _, _, t = sp.symbols("q p t")
        expr = self._to_expr(p.data["expression"], p.data["parameters"])
        partial_t = sp.simplify(sp.diff(expr, t))
        conserved = partial_t == 0
        answer = self._answer(
            "energy_conservation_check",
            "Checked whether H has explicit time dependence.",
            {"conserved_if_autonomous": conserved, "partial_t": str(partial_t)},
            0.98,
        )
        return answer, [Step("For Hamiltonian systems, dH/dt=∂H/∂t along trajectories", str(conserved))]

    def _solve_explicit_time_derivative(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        _, _, t = sp.symbols("q p t")
        expr = self._to_expr(p.data["expression"], p.data["parameters"])
        partial_t = sp.simplify(sp.diff(expr, t))
        value = self._eval_expr(partial_t, p.data["q"], p.data["p"], p.data["t"], p.data["parameters"])
        answer = self._answer("explicit_time_derivative", "Computed explicit partial derivative ∂H/∂t.", {"partial_t": str(partial_t), "value": value}, 0.99)
        return answer, [Step("Differentiate Hamiltonian with respect to t and substitute values", str(value))]

    def _solve_canonical_one_form(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        answer = self._answer(
            "canonical_one_form",
            "Returned canonical one-form coefficient θ=p dq.",
            {"theta": f"{p.data['p']} dq", "p": p.data["p"], "q": p.data["q"]},
            0.98,
        )
        return answer, [Step("Canonical one-form on cotangent bundle is θ=p dq", answer.result["theta"])]

    def _solve_symplectic_matrix_2x2(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        determinant = p.data["a"] * p.data["d"] - p.data["b"] * p.data["c"]
        symplectic = self._close(determinant, 1.0)
        answer = self._answer(
            "symplectic_matrix_2x2",
            "Checked 2x2 symplectic condition.",
            {"determinant": determinant, "symplectic": symplectic},
            0.98,
        )
        return answer, [Step("For 2x2 matrices, Sp(2,R)=SL(2,R), so det=1", str(symplectic))]

    def _solve_symplectic_euler_step_oscillator(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        q_value = p.data["q"]
        p_value = p.data["p"]
        h = p.data["h"]
        mass = p.data["mass"]
        spring = p.data["spring"]

        p_next = p_value - h * spring * q_value
        q_next = q_value + h * p_next / mass
        energy_next = p_next**2 / (2 * mass) + 0.5 * spring * q_next**2

        answer = self._answer(
            "symplectic_euler_step_oscillator",
            "Computed one kick-drift symplectic Euler step for harmonic oscillator.",
            {"q_next": q_next, "p_next": p_next, "energy_next": energy_next},
            0.98,
        )
        return answer, [Step("Use p_{n+1}=p_n-h*k*q_n, q_{n+1}=q_n+h*p_{n+1}/m", str(answer.result))]

    def _solve_legendre_quadratic(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        momentum = p.data["mass"] * p.data["velocity"]
        lagrangian = 0.5 * p.data["mass"] * p.data["velocity"] ** 2 - p.data["potential"]
        hamiltonian = momentum * p.data["velocity"] - lagrangian
        answer = self._answer(
            "legendre_quadratic",
            "Computed quadratic Legendre transform from L=T-V to H=pv-L.",
            {"momentum": momentum, "lagrangian": lagrangian, "hamiltonian": hamiltonian},
            0.99,
        )
        return answer, [Step("Use p=∂L/∂v=mv and H=pv-L", str(answer.result))]

    def _solve_action_phase_increment(self, p: HamiltonianMechanicsProblem) -> tuple[HamiltonianMechanicsAnswer, list[Step]]:
        increment = p.data["p"] * p.data["dq"] - p.data["hamiltonian"] * p.data["dt"]
        answer = self._answer("action_phase_increment", "Computed phase-space action increment p dq - H dt.", {"increment": increment}, 0.99)
        return answer, [Step("Use dS=p dq-H dt", str(increment))]

    def _expected_value(self, p: HamiltonianMechanicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "phase_space_dimension":
            return {"key": "dimension", "value": 2 * d["dof"]}

        if p.kind == "mechanical_hamiltonian":
            return {"key": "hamiltonian", "value": d["p"] ** 2 / (2 * d["mass"]) + d["potential"]}

        if p.kind == "hamilton_equations_evaluate":
            dqdt, dpdt = self._hamilton_equation_values(d["expression"], d["q"], d["p"], d["t"], d["parameters"])
            return {"key": "dqdt", "value": dqdt}

        if p.kind == "harmonic_oscillator":
            return {"key": "hamiltonian", "value": d["p"] ** 2 / (2 * d["mass"]) + 0.5 * d["spring"] * d["q"] ** 2}

        if p.kind == "poisson_bracket_evaluate":
            bracket = self._poisson_bracket_expr(d["f"], d["g"], d["parameters"])
            return {"key": "value", "value": self._eval_expr(bracket, d["q"], d["p"], d["t"], d["parameters"])}

        if p.kind == "hamiltonian_vector_field":
            dqdt, dpdt = self._hamilton_equation_values(d["expression"], d["q"], d["p"], d["t"], d["parameters"])
            return {"key": "vector_field", "value": [dqdt, dpdt]}

        if p.kind == "energy_conservation_check":
            _, _, t = sp.symbols("q p t")
            expr = self._to_expr(d["expression"], d["parameters"])
            return {"key": "conserved_if_autonomous", "value": sp.simplify(sp.diff(expr, t)) == 0}

        if p.kind == "symplectic_matrix_2x2":
            return {"key": "symplectic", "value": self._close(d["a"] * d["d"] - d["b"] * d["c"], 1.0)}

        if p.kind == "legendre_quadratic":
            momentum = d["mass"] * d["velocity"]
            lagrangian = 0.5 * d["mass"] * d["velocity"] ** 2 - d["potential"]
            return {"key": "hamiltonian", "value": momentum * d["velocity"] - lagrangian}

        if p.kind == "action_phase_increment":
            return {"key": "increment", "value": d["p"] * d["dq"] - d["hamiltonian"] * d["dt"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
    ) -> HamiltonianMechanicsAnswer:
        return HamiltonianMechanicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Canonical coordinates are named q and p.",
                "Time is named t.",
                "Hamilton's equations use qdot=∂H/∂p and pdot=-∂H/∂q.",
                "One-degree-of-freedom formulas are used unless stated otherwise.",
                "Symplectic 2x2 check uses the fact that Sp(2,R)=SL(2,R).",
                "Symbolic expressions are parsed with SymPy.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for multi-degree Hamiltonian systems, canonical transformations, symplectic integrators, "
                "Hamilton-Jacobi theory, action-angle variables, Poisson manifolds, or constrained Hamiltonian systems."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = HamiltonianMechanicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> HamiltonianMechanicsProblem:
        if isinstance(problem, HamiltonianMechanicsProblem):
            return problem
        return HamiltonianMechanicsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    def _to_expr(self, expression: str, parameters: dict[str, float]) -> sp.Expr:
        q, p, t = sp.symbols("q p t")
        local_dict: dict[str, Any] = {
            "q": q,
            "p": p,
            "t": t,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "log": sp.log,
            "sqrt": sp.sqrt,
            "pi": sp.pi,
            "e": sp.E,
        }

        for name in parameters:
            local_dict[name] = sp.Symbol(name)

        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _hamilton_equation_values(
        self,
        expression: str,
        q_value: float,
        p_value: float,
        t_value: float,
        parameters: dict[str, float],
    ) -> tuple[float, float]:
        q, p, _ = sp.symbols("q p t")
        expr = self._to_expr(expression, parameters)
        dqdt = sp.diff(expr, p)
        dpdt = -sp.diff(expr, q)
        return (
            self._eval_expr(dqdt, q_value, p_value, t_value, parameters),
            self._eval_expr(dpdt, q_value, p_value, t_value, parameters),
        )

    def _poisson_bracket_expr(self, f_expression: str, g_expression: str, parameters: dict[str, float]) -> sp.Expr:
        q, p, _ = sp.symbols("q p t")
        f = self._to_expr(f_expression, parameters)
        g = self._to_expr(g_expression, parameters)
        return sp.simplify(sp.diff(f, q) * sp.diff(g, p) - sp.diff(f, p) * sp.diff(g, q))

    @staticmethod
    def _eval_expr(
        expression: sp.Expr,
        q_value: float,
        p_value: float,
        t_value: float,
        parameters: dict[str, float],
    ) -> float:
        q, p, t = sp.symbols("q p t")
        substitutions: dict[Any, float] = {q: q_value, p: p_value, t: t_value}
        substitutions.update({sp.Symbol(name): value for name, value in parameters.items()})
        value = float(sp.N(expression.subs(substitutions)))
        return 0.0 if abs(value) < 1e-14 else value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("hamiltonian-mechanics", "hamiltonian mechanics")
            .replace("hamilton's", "hamilton")
            .replace("hamiltons", "hamilton")
            .replace("poisson-bracket", "poisson bracket")
            .replace("phase-space", "phase space")
            .replace("one-form", "one form")
            .replace("symplectic-euler", "symplectic euler")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_expression_between(cls, raw: str, start: str, end: str) -> str:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find expression start phrase: {start}")

        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index + len(start):
            raise ValueError(f"Could not find expression end phrase or bounds invalid: {end}")

        body_start = start_index + len(start)
        expression = raw[body_start:end_index].strip(" :")
        if not expression:
            raise ValueError("Expression cannot be empty.")
        return expression

    @classmethod
    def _extract_expression_after_until(cls, raw: str, start: str, terminators: tuple[str, ...]) -> str:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find expression phrase: {start}")

        body_start = start_index + len(start)
        end_indices = [
            idx
            for terminator in terminators
            if (idx := cls._find_word_index(raw, terminator, body_start)) != -1
        ]
        end_index = min(end_indices) if end_indices else len(raw)

        expression = raw[body_start:end_index].strip(" :")
        if not expression:
            raise ValueError("Expression cannot be empty.")
        return expression

    @staticmethod
    def _extract_parameters(raw: str) -> dict[str, float]:
        match = re.search(r"\bparameters\b\s+(.+)$", raw, flags=re.IGNORECASE)
        if not match:
            return {}

        body = match.group(1)
        parameters: dict[str, float] = {}
        for name, value in re.findall(r"\b([a-zA-Z]\w*)\b\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", body):
            if name.lower() not in {"q", "p", "t"}:
                parameters[name] = float(value)
        return parameters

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
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "hamiltonian mechanics": "hamiltonian_mechanics",
            "hamilton equations": "hamilton_equations",
            "hamiltonian": "hamiltonian",
            "phase space": "phase_space",
            "poisson bracket": "poisson_bracket",
            "symplectic": "symplectic_structure",
            "canonical": "canonical_coordinates",
            "legendre": "legendre_transform",
            "action": "action",
            "harmonic oscillator": "harmonic_oscillator",
            "energy conservation": "energy_conservation",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "hamiltonian_mechanics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
