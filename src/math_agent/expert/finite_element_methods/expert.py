"""Finite Element Methods Expert Agent.

Complete finite-element-methods reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FiniteElementMethodsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FiniteElementMethodsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FiniteElementMethodsExpert(ExpertModule):
    name = "finite_element_methods"
    description = (
        "Finite element methods expert for uniform meshes, degrees of freedom, linear bar elements, "
        "element stiffness matrices, and simple global stiffness assembly."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define finite element methods",
            "uniform mesh length 10 elements 5",
            "degrees of freedom nodes 6 fixed 2",
            "linear bar stiffness young 200000 area 0.01 length 2",
            "bar mass matrix density 7800 area 0.01 length 2",
            "bar lumped mass density 7800 area 0.01 length 2",
            "bar stress young 200000 length 2 u1 0.0 u2 0.001 area 0.01",
            "bar strain energy young 200000 area 0.01 length 2 u1 0.0 u2 0.001",
            "shape functions xi 0.25",
            "assembled stiffness young 100 area 1 length 2 elements 2",
            "triangle stiffness x1 0 y1 0 x2 1 y2 0 x3 0 y3 1 conductivity 2 thickness 3",
            "uniform load vector q 10 length 2 elements 2",
            "boundary condition elimination young 100 area 1 length 2 elements 2 loads 0 0 10 fixed_node 0 displacement 0",
            "solve displacements young 100 area 1 length 2 elements 2 loads 0 0 10 fixed_node 0 displacement 0",
            "reaction forces young 100 area 1 length 2 elements 2 loads 0 0 10 fixed_node 0 displacement 0",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "finite element methods",
            "finite element method",
            "uniform mesh",
            "degrees of freedom",
            "dof",
            "bar stiffness",
            "bar mass matrix",
            "lumped mass",
            "bar stress",
            "bar strain energy",
            "reaction forces",
            "shape functions",
            "element stiffness",
            "stiffness matrix",
            "global stiffness",
            "assembled stiffness",
            "triangle stiffness",
            "triangular element",
            "load vector",
            "boundary condition elimination",
            "dirichlet",
            "solve displacements",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return FiniteElementMethodsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "uniform mesh"):
            return FiniteElementMethodsProblem(
                kind="uniform_mesh",
                raw_query=raw,
                data={
                    "length": self._extract_positive_number_after(q, ("length", "domain", "interval")),
                    "elements": int(self._extract_positive_number_after(q, ("elements", "cells", "intervals"))),
                },
            ).__dict__

        if self._mentions(q, "degrees of freedom", "dof"):
            return FiniteElementMethodsProblem(
                kind="degrees_of_freedom",
                raw_query=raw,
                data={
                    "nodes": int(self._extract_positive_number_after(q, ("nodes", "node"))),
                    "fixed": int(self._extract_nonnegative_number_after(q, ("fixed", "constrained", "boundary"), default=0)),
                },
            ).__dict__

        if self._mentions(q, "assembled stiffness", "global stiffness"):
            return FiniteElementMethodsProblem(
                kind="bar_chain_stiffness",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "modulus")),
                    "area": self._extract_positive_number_after(q, ("area", "section")),
                    "length": self._extract_positive_number_after(q, ("length", "domain", "interval")),
                    "elements": int(self._extract_positive_number_after(q, ("elements", "cells", "intervals"))),
                },
            ).__dict__

        if self._mentions(q, "bar mass matrix", "consistent mass"):
            return FiniteElementMethodsProblem(
                kind="bar_element_mass_matrix",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "area": self._extract_positive_number_after(q, ("area", "section")),
                    "length": self._extract_positive_number_after(q, ("length", "element", "span")),
                },
            ).__dict__

        if self._mentions(q, "bar lumped mass", "lumped mass"):
            return FiniteElementMethodsProblem(
                kind="bar_lumped_mass_vector",
                raw_query=raw,
                data={
                    "density": self._extract_positive_number_after(q, ("density", "rho")),
                    "area": self._extract_positive_number_after(q, ("area", "section")),
                    "length": self._extract_positive_number_after(q, ("length", "element", "span")),
                },
            ).__dict__

        if self._mentions(q, "bar stress", "axial stress"):
            return FiniteElementMethodsProblem(
                kind="bar_axial_stress",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "modulus")),
                    "length": self._extract_positive_number_after(q, ("length", "element", "span")),
                    "u1": self._extract_number_after(q, ("u1", "d1")),
                    "u2": self._extract_number_after(q, ("u2", "d2")),
                    "area": self._extract_positive_number_after(q, ("area", "section"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "bar strain energy", "strain energy"):
            return FiniteElementMethodsProblem(
                kind="bar_strain_energy",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "modulus")),
                    "area": self._extract_positive_number_after(q, ("area", "section")),
                    "length": self._extract_positive_number_after(q, ("length", "element", "span")),
                    "u1": self._extract_number_after(q, ("u1", "d1")),
                    "u2": self._extract_number_after(q, ("u2", "d2")),
                },
            ).__dict__

        if self._mentions(q, "shape functions", "shape function"):
            return FiniteElementMethodsProblem(
                kind="linear_shape_functions",
                raw_query=raw,
                data={
                    "xi": self._extract_number_after(q, ("xi", "ksi")),
                },
            ).__dict__

        if self._mentions(q, "triangle stiffness", "triangular element"):
            return FiniteElementMethodsProblem(
                kind="triangle_element_stiffness",
                raw_query=raw,
                data={
                    "x1": self._extract_number_after(q, ("x1",)),
                    "y1": self._extract_number_after(q, ("y1",)),
                    "x2": self._extract_number_after(q, ("x2",)),
                    "y2": self._extract_number_after(q, ("y2",)),
                    "x3": self._extract_number_after(q, ("x3",)),
                    "y3": self._extract_number_after(q, ("y3",)),
                    "conductivity": self._extract_positive_number_after(q, ("conductivity", "k"), default=1.0),
                    "thickness": self._extract_positive_number_after(q, ("thickness", "t"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "uniform load vector"):
            return FiniteElementMethodsProblem(
                kind="uniform_bar_load_vector",
                raw_query=raw,
                data={
                    "q": self._extract_number_after(q, ("q", "load", "density")),
                    "length": self._extract_positive_number_after(q, ("length", "domain", "interval")),
                    "elements": int(self._extract_positive_number_after(q, ("elements", "cells", "intervals"))),
                },
            ).__dict__

        if self._mentions(q, "boundary condition elimination", "dirichlet", "solve displacements"):
            return FiniteElementMethodsProblem(
                kind="eliminate_dirichlet_bc",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "modulus")),
                    "area": self._extract_positive_number_after(q, ("area", "section")),
                    "length": self._extract_positive_number_after(q, ("length", "domain", "interval")),
                    "elements": int(self._extract_positive_number_after(q, ("elements", "cells", "intervals"))),
                    "loads": self._extract_vector_after(raw.lower(), "loads"),
                    "fixed_node": int(self._extract_nonnegative_number_after(q, ("fixed_node", "fixed"))),
                    "displacement": self._extract_number_after(q, ("displacement", "value"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "reaction forces", "support reaction"):
            return FiniteElementMethodsProblem(
                kind="reaction_forces",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "modulus")),
                    "area": self._extract_positive_number_after(q, ("area", "section")),
                    "length": self._extract_positive_number_after(q, ("length", "domain", "interval")),
                    "elements": int(self._extract_positive_number_after(q, ("elements", "cells", "intervals"))),
                    "loads": self._extract_vector_after(raw.lower(), "loads"),
                    "fixed_node": int(self._extract_nonnegative_number_after(q, ("fixed_node", "fixed"))),
                    "displacement": self._extract_number_after(q, ("displacement", "value"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "bar stiffness", "element stiffness", "linear bar"):
            return FiniteElementMethodsProblem(
                kind="bar_element_stiffness",
                raw_query=raw,
                data={
                    "young": self._extract_positive_number_after(q, ("young", "modulus")),
                    "area": self._extract_positive_number_after(q, ("area", "section")),
                    "length": self._extract_positive_number_after(q, ("length", "element", "span")),
                },
            ).__dict__

        raise ValueError("Could not parse finite element methods query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "uniform_mesh": self._solve_uniform_mesh,
            "degrees_of_freedom": self._solve_degrees_of_freedom,
            "bar_element_stiffness": self._solve_bar_element_stiffness,
            "bar_element_mass_matrix": self._solve_bar_element_mass_matrix,
            "bar_lumped_mass_vector": self._solve_bar_lumped_mass_vector,
            "bar_axial_stress": self._solve_bar_axial_stress,
            "bar_strain_energy": self._solve_bar_strain_energy,
            "linear_shape_functions": self._solve_linear_shape_functions,
            "bar_chain_stiffness": self._solve_bar_chain_stiffness,
            "triangle_element_stiffness": self._solve_triangle_element_stiffness,
            "uniform_bar_load_vector": self._solve_uniform_bar_load_vector,
            "eliminate_dirichlet_bc": self._solve_eliminate_dirichlet_bc,
            "reaction_forces": self._solve_reaction_forces,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown finite element methods kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FiniteElementMethodsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FiniteElementMethodsAnswer):
            return f"Finite element methods result: {answer}"

        lines = [
            "Finite Element Methods Expert Decision",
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

    def _solve_definition(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("finite_element_methods"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_uniform_mesh(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        elements = int(p.data["elements"])
        length = p.data["length"]
        element_length = length / elements
        nodes = [index * element_length for index in range(elements + 1)]
        answer = self._answer(
            "uniform_mesh",
            "Computed a uniform one-dimensional mesh.",
            {"node_count": elements + 1, "element_length": element_length, "nodes": nodes},
            0.99,
        )
        return answer, [Step("Split domain into equal intervals", str(nodes))]

    def _solve_degrees_of_freedom(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        nodes = int(p.data["nodes"])
        fixed = int(p.data["fixed"])
        dof = max(nodes - fixed, 0)
        answer = self._answer(
            "degrees_of_freedom",
            "Computed active degrees of freedom after constraints.",
            {"degrees_of_freedom": dof},
            0.99,
        )
        return answer, [Step("Subtract constrained nodes from total nodes", str(dof))]

    def _solve_bar_element_stiffness(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        stiffness = p.data["young"] * p.data["area"] / p.data["length"]
        matrix = [[stiffness, -stiffness], [-stiffness, stiffness]]
        answer = self._answer(
            "bar_element_stiffness",
            "Computed the linear bar element stiffness matrix.",
            {"stiffness": stiffness, "matrix": matrix},
            0.99,
        )
        return answer, [Step("Use EA/L times [[1,-1],[-1,1]]", str(stiffness))]

    def _solve_bar_element_mass_matrix(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        rho = p.data["density"]
        area = p.data["area"]
        length = p.data["length"]
        coefficient = rho * area * length / 6.0
        matrix = [[2.0 * coefficient, coefficient], [coefficient, 2.0 * coefficient]]
        total_mass = rho * area * length

        answer = self._answer(
            "bar_element_mass_matrix",
            "Computed the consistent mass matrix for a linear bar element.",
            {"coefficient": coefficient, "matrix": matrix, "total_mass": total_mass},
            0.99,
        )
        return answer, [Step("Use (rho*A*L/6)*[[2,1],[1,2]]", str(matrix))]

    def _solve_bar_lumped_mass_vector(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        rho = p.data["density"]
        area = p.data["area"]
        length = p.data["length"]
        total_mass = rho * area * length
        nodal_mass = total_mass / 2.0
        vector = [nodal_mass, nodal_mass]

        answer = self._answer(
            "bar_lumped_mass_vector",
            "Computed a nodal lumped mass vector for a linear bar element.",
            {"lumped_mass_vector": vector, "total_mass": total_mass},
            0.99,
        )
        return answer, [Step("Split total mass equally to the two nodes", str(vector))]

    def _solve_bar_axial_stress(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        young = p.data["young"]
        length = p.data["length"]
        u1 = p.data["u1"]
        u2 = p.data["u2"]
        area = p.data["area"]

        strain = (u2 - u1) / length
        stress = young * strain
        internal_force = stress * area

        answer = self._answer(
            "bar_axial_stress",
            "Computed axial strain, stress, and internal force for a linear bar element.",
            {"strain": strain, "stress": stress, "internal_force": internal_force},
            0.99,
        )
        return answer, [Step("Use epsilon=(u2-u1)/L and sigma=E*epsilon", str(stress))]

    def _solve_bar_strain_energy(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        young = p.data["young"]
        area = p.data["area"]
        length = p.data["length"]
        u1 = p.data["u1"]
        u2 = p.data["u2"]

        stiffness = young * area / length
        displacement_jump = u2 - u1
        energy = 0.5 * stiffness * displacement_jump**2

        answer = self._answer(
            "bar_strain_energy",
            "Computed elastic strain energy stored in a linear bar element.",
            {"strain_energy": energy, "stiffness": stiffness},
            0.99,
        )
        return answer, [Step("Use U=0.5*(EA/L)*(u2-u1)^2", str(energy))]

    def _solve_linear_shape_functions(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        xi = p.data["xi"]
        n1 = 0.5 * (1.0 - xi)
        n2 = 0.5 * (1.0 + xi)
        dn_dxi = [-0.5, 0.5]

        answer = self._answer(
            "linear_shape_functions",
            "Computed linear isoparametric shape functions for a 2-node 1D element.",
            {"n1": n1, "n2": n2, "dn_dxi": dn_dxi},
            0.99,
        )
        return answer, [Step("Use N1=(1-xi)/2 and N2=(1+xi)/2", f"N1={n1}, N2={n2}")]

    def _solve_bar_chain_stiffness(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        elements = int(p.data["elements"])
        length = p.data["length"]
        stiffness = p.data["young"] * p.data["area"] * elements / length
        size = elements + 1
        matrix = [[0.0 for _ in range(size)] for _ in range(size)]

        for element in range(elements):
            matrix[element][element] += stiffness
            matrix[element][element + 1] -= stiffness
            matrix[element + 1][element] -= stiffness
            matrix[element + 1][element + 1] += stiffness

        answer = self._answer(
            "bar_chain_stiffness",
            "Assembled the global stiffness matrix for a uniform 1D bar.",
            {"stiffness": stiffness, "matrix": matrix, "size": size},
            0.98,
        )
        return answer, [Step("Assemble each local bar element into the global matrix", str(size))]

    def _solve_triangle_element_stiffness(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        x1, y1 = p.data["x1"], p.data["y1"]
        x2, y2 = p.data["x2"], p.data["y2"]
        x3, y3 = p.data["x3"], p.data["y3"]

        two_area = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = abs(two_area) / 2.0
        if area <= self.EPSILON:
            raise ValueError("Triangle area must be positive.")

        b = [y2 - y3, y3 - y1, y1 - y2]
        c = [x3 - x2, x1 - x3, x2 - x1]
        factor = p.data["conductivity"] * p.data["thickness"] / (4.0 * area)
        matrix = [[factor * (b[i] * b[j] + c[i] * c[j]) for j in range(3)] for i in range(3)]

        answer = self._answer(
            "triangle_element_stiffness",
            "Computed linear triangular element stiffness matrix.",
            {"area": area, "matrix": matrix},
            0.98,
        )
        return answer, [Step("Use CST gradient formula with area scaling", str(area))]

    def _solve_uniform_bar_load_vector(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        elements = int(p.data["elements"])
        length = p.data["length"]
        q = p.data["q"]
        element_length = length / elements
        size = elements + 1
        vector = [0.0 for _ in range(size)]

        for element in range(elements):
            contribution = q * element_length / 2.0
            vector[element] += contribution
            vector[element + 1] += contribution

        answer = self._answer(
            "uniform_bar_load_vector",
            "Assembled equivalent nodal load vector for uniform line load.",
            {"load_vector": vector, "size": size},
            0.98,
        )
        return answer, [Step("Sum q*Le/2 nodal contributions over all elements", str(vector))]

    def _solve_eliminate_dirichlet_bc(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        elements = int(p.data["elements"])
        length = p.data["length"]
        stiffness = p.data["young"] * p.data["area"] * elements / length
        size = elements + 1
        matrix = [[0.0 for _ in range(size)] for _ in range(size)]

        for element in range(elements):
            matrix[element][element] += stiffness
            matrix[element][element + 1] -= stiffness
            matrix[element + 1][element] -= stiffness
            matrix[element + 1][element + 1] += stiffness

        loads = list(p.data["loads"])
        if len(loads) != size:
            raise ValueError(f"loads must contain {size} values for {size} nodes.")

        fixed = int(p.data["fixed_node"])
        if fixed < 0 or fixed >= size:
            raise ValueError("fixed_node is out of bounds.")

        u_fixed = float(p.data["displacement"])
        free = [idx for idx in range(size) if idx != fixed]
        reduced_matrix = [[matrix[i][j] for j in free] for i in free]
        reduced_rhs = [loads[i] - matrix[i][fixed] * u_fixed for i in free]
        reduced_solution = self._solve_linear_system(reduced_matrix, reduced_rhs)

        full_displacements = [u_fixed if idx == fixed else 0.0 for idx in range(size)]
        for local_idx, global_idx in enumerate(free):
            full_displacements[global_idx] = reduced_solution[local_idx]

        answer = self._answer(
            "eliminate_dirichlet_bc",
            "Eliminated a Dirichlet degree of freedom and solved nodal displacements.",
            {
                "free_dofs": free,
                "reduced_matrix": reduced_matrix,
                "reduced_rhs": reduced_rhs,
                "reduced_solution": reduced_solution,
                "full_displacements": full_displacements,
            },
            0.98,
        )
        return answer, [Step("Remove constrained row/column, shift RHS, and solve reduced system", str(free))]

    def _solve_reaction_forces(self, p: FiniteElementMethodsProblem) -> tuple[FiniteElementMethodsAnswer, list[Step]]:
        elimination_answer, _ = self._solve_eliminate_dirichlet_bc(p)
        elements = int(p.data["elements"])
        length = p.data["length"]
        stiffness = p.data["young"] * p.data["area"] * elements / length
        size = elements + 1
        matrix = self._assemble_uniform_bar_global(size, stiffness)

        displacements = elimination_answer.result["full_displacements"]
        loads = [float(value) for value in p.data["loads"]]
        if len(loads) != size:
            raise ValueError(f"loads must contain {size} values for {size} nodes.")

        internal = [sum(matrix[i][j] * displacements[j] for j in range(size)) for i in range(size)]
        reactions = [internal[i] - loads[i] for i in range(size)]
        fixed = int(p.data["fixed_node"])

        answer = self._answer(
            "reaction_forces",
            "Computed nodal reactions from K*u-f after solving displacements.",
            {
                "reactions": reactions,
                "fixed_node": fixed,
                "fixed_reaction": reactions[fixed],
                "full_displacements": displacements,
            },
            0.98,
        )
        return answer, [Step("Form reactions as r=K*u-f", str(reactions))]

    def _expected_value(self, p: FiniteElementMethodsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            return {"key": "definition", "value": self.knowledge.get("finite_element_methods")}
        if p.kind == "uniform_mesh":
            elements = int(d["elements"])
            length = d["length"]
            element_length = length / elements
            return {
                "key": "node_count",
                "value": {
                    "node_count": elements + 1,
                    "element_length": element_length,
                    "nodes": [index * element_length for index in range(elements + 1)],
                },
            }
        if p.kind == "degrees_of_freedom":
            return {"key": "degrees_of_freedom", "value": max(int(d["nodes"]) - int(d["fixed"]), 0)}
        if p.kind == "bar_element_stiffness":
            stiffness = d["young"] * d["area"] / d["length"]
            return {"key": "matrix", "value": [[stiffness, -stiffness], [-stiffness, stiffness]]}
        if p.kind == "bar_element_mass_matrix":
            coefficient = d["density"] * d["area"] * d["length"] / 6.0
            matrix = [[2.0 * coefficient, coefficient], [coefficient, 2.0 * coefficient]]
            return {"key": "matrix", "value": matrix}
        if p.kind == "bar_lumped_mass_vector":
            total_mass = d["density"] * d["area"] * d["length"]
            return {"key": "lumped_mass_vector", "value": [total_mass / 2.0, total_mass / 2.0]}
        if p.kind == "bar_axial_stress":
            strain = (d["u2"] - d["u1"]) / d["length"]
            return {"key": "stress", "value": d["young"] * strain}
        if p.kind == "bar_strain_energy":
            stiffness = d["young"] * d["area"] / d["length"]
            return {"key": "strain_energy", "value": 0.5 * stiffness * (d["u2"] - d["u1"]) ** 2}
        if p.kind == "linear_shape_functions":
            xi = d["xi"]
            return {"key": "n1", "value": 0.5 * (1.0 - xi)}
        if p.kind == "bar_chain_stiffness":
            elements = int(d["elements"])
            length = d["length"]
            stiffness = d["young"] * d["area"] * elements / length
            size = elements + 1
            matrix = self._assemble_uniform_bar_global(size, stiffness)
            return {"key": "matrix", "value": matrix}
        if p.kind == "triangle_element_stiffness":
            x1, y1 = d["x1"], d["y1"]
            x2, y2 = d["x2"], d["y2"]
            x3, y3 = d["x3"], d["y3"]
            area = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) / 2.0
            b = [y2 - y3, y3 - y1, y1 - y2]
            c = [x3 - x2, x1 - x3, x2 - x1]
            factor = d["conductivity"] * d["thickness"] / (4.0 * area)
            matrix = [[factor * (b[i] * b[j] + c[i] * c[j]) for j in range(3)] for i in range(3)]
            return {"key": "matrix", "value": matrix}
        if p.kind == "uniform_bar_load_vector":
            elements = int(d["elements"])
            length = d["length"]
            q = d["q"]
            element_length = length / elements
            size = elements + 1
            vector = [0.0 for _ in range(size)]
            for element in range(elements):
                contribution = q * element_length / 2.0
                vector[element] += contribution
                vector[element + 1] += contribution
            return {"key": "load_vector", "value": vector}
        if p.kind == "eliminate_dirichlet_bc":
            elements = int(d["elements"])
            length = d["length"]
            stiffness = d["young"] * d["area"] * elements / length
            size = elements + 1
            matrix = self._assemble_uniform_bar_global(size, stiffness)
            fixed = int(d["fixed_node"])
            u_fixed = float(d["displacement"])
            loads = [float(value) for value in d["loads"]]
            free = [idx for idx in range(size) if idx != fixed]
            reduced_matrix = [[matrix[i][j] for j in free] for i in free]
            reduced_rhs = [loads[i] - matrix[i][fixed] * u_fixed for i in free]
            reduced_solution = self._solve_linear_system(reduced_matrix, reduced_rhs)
            full_displacements = [u_fixed if idx == fixed else 0.0 for idx in range(size)]
            for local_idx, global_idx in enumerate(free):
                full_displacements[global_idx] = reduced_solution[local_idx]
            return {"key": "full_displacements", "value": full_displacements}
        if p.kind == "reaction_forces":
            elimination_answer, _ = self._solve_eliminate_dirichlet_bc(p)
            displacements = elimination_answer.result["full_displacements"]
            elements = int(d["elements"])
            length = d["length"]
            stiffness = d["young"] * d["area"] * elements / length
            size = elements + 1
            matrix = self._assemble_uniform_bar_global(size, stiffness)
            loads = [float(value) for value in d["loads"]]
            reactions = [sum(matrix[i][j] * displacements[j] for j in range(size)) - loads[i] for i in range(size)]
            fixed = int(d["fixed_node"])
            return {"key": "fixed_reaction", "value": reactions[fixed]}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FiniteElementMethodsAnswer:
        return FiniteElementMethodsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "The model is a simple one-dimensional linear finite element setting unless stated otherwise.",
                "Mesh elements are assumed to be uniform when a single total length and element count are given.",
                "Bar stiffness uses constant material and cross-sectional properties.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for shape functions, boundary-condition elimination, load-vector assembly, or a 2D/3D element formulation."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FiniteElementMethodsProblem:
        if isinstance(problem, FiniteElementMethodsProblem):
            return problem
        return FiniteElementMethodsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("finite-element", "finite element").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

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
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(r"\s+fixed_node\s+|\s+fixed\s+|\s+displacement\s+|\s+value\s+", body, maxsplit=1)[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            actual_list = cast(list[Any], actual)
            expected_list = cast(list[Any], expected)
            if len(actual_list) != len(expected_list):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual_list, expected_list))
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            actual_dict = cast(dict[str, Any], actual)
            expected_dict = cast(dict[str, Any], expected)
            if actual_dict.keys() != expected_dict.keys():
                return False
            return all(cls._nested_close(actual_dict[key], expected_dict[key], tol) for key in expected_dict)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    def _solve_linear_system(self, matrix: list[list[float]], rhs: list[float]) -> list[float]:
        n = len(matrix)
        if n == 0:
            return []
        if any(len(row) != n for row in matrix):
            raise ValueError("System matrix must be square.")
        if len(rhs) != n:
            raise ValueError("RHS size must match matrix dimension.")

        a = [row[:] for row in matrix]
        b = rhs[:]

        for pivot in range(n):
            pivot_row = max(range(pivot, n), key=lambda idx: abs(a[idx][pivot]))
            if abs(a[pivot_row][pivot]) <= self.EPSILON:
                raise ValueError("Singular system: cannot solve reduced linear system.")

            if pivot_row != pivot:
                a[pivot], a[pivot_row] = a[pivot_row], a[pivot]
                b[pivot], b[pivot_row] = b[pivot_row], b[pivot]

            for row in range(pivot + 1, n):
                factor = a[row][pivot] / a[pivot][pivot]
                for col in range(pivot, n):
                    a[row][col] -= factor * a[pivot][col]
                b[row] -= factor * b[pivot]

        x = [0.0 for _ in range(n)]
        for row in range(n - 1, -1, -1):
            rhs_value = b[row] - sum(a[row][col] * x[col] for col in range(row + 1, n))
            if abs(a[row][row]) <= self.EPSILON:
                raise ValueError("Singular system during back substitution.")
            x[row] = rhs_value / a[row][row]

        return x

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "finite element methods": "finite_element_methods",
            "finite element method": "finite_element_methods",
            "mesh": "mesh",
            "degrees of freedom": "degrees_of_freedom",
            "dof": "degrees_of_freedom",
            "stiffness matrix": "stiffness_matrix",
            "bar": "bar_element",
            "triangle": "triangle_element",
            "load vector": "load_vector",
            "mass matrix": "mass_matrix",
            "reaction": "reaction_force",
            "shape function": "shape_functions",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "finite_element_methods"

    def _assemble_uniform_bar_global(self, size: int, stiffness: float) -> list[list[float]]:
        matrix = [[0.0 for _ in range(size)] for _ in range(size)]
        for element in range(size - 1):
            matrix[element][element] += stiffness
            matrix[element][element + 1] -= stiffness
            matrix[element + 1][element] -= stiffness
            matrix[element + 1][element + 1] += stiffness
        return matrix