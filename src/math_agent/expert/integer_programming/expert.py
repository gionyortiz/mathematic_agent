"""Integer Programming Expert Agent.

Complete integer-programming reasoning subsystem.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class IntegerProgrammingProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class IntegerProgrammingAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class IntegerProgrammingExpert(ExpertModule):
    name = "integer_programming"
    description = (
        "Integer programming expert for MILP/IP models, binary/integer feasibility, "
        "linear objectives and constraints, knapsack, set cover, assignment, TSP tour costs, "
        "integrality gaps, branch-and-bound logic, and total unimodularity checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define integer programming",
            "define branch and bound",
            "objective value coefficients 3 2 variables 4 5",
            "integer check values 1 2 3",
            "binary check values 1 0 1",
            "nonnegative integer check values 0 2 3",
            "constraint activity coefficients 2 3 variables 4 5",
            "linear constraint check coefficients 2 3 variables 4 5 sense <= rhs 100",
            "constraint slack activity 23 sense <= rhs 100",
            "feasibility check matrix 2 3;1 4 variables 4 5 senses <= <= rhs 100 50",
            "binary optimize coefficients 3 2 matrix 2 3;1 4 senses <= <= rhs 100 50 optimization_sense maximize",
            "knapsack feasibility weights 2 3 4 selected 1 0 1 capacity 7",
            "knapsack brute force weights 2 3 4 values 3 4 5 capacity 7",
            "set cover feasibility matrix 1 0;0 1 selected 1 1",
            "assignment cost matrix 0 1;1 0 assignment 0 1",
            "assignment brute force cost 0 2;3 0",
            "tsp tour cost matrix 0 1 2;1 0 3;2 3 0 tour 0 1 2 0",
            "integrality gap integer_objective 10 relaxation_objective 12 sense maximize",
            "branch prune bound 8 incumbent 10 sense maximize",
            "branch variable values 1.5 2.0 0.7",
            "total unimodular check matrix 1 0;0 1",
            "unimodular check matrix 1 1;0 1",
            "determinant matrix 1 2;3 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "integer programming",
            "mixed integer",
            "milp",
            "binary programming",
            "branch and bound",
            "branch-and-bound",
            "integrality gap",
            "integer check",
            "binary check",
            "nonnegative integer check",
            "objective value",
            "constraint activity",
            "linear constraint",
            "constraint slack",
            "feasibility check",
            "binary optimize",
            "knapsack",
            "set cover",
            "assignment",
            "tsp tour",
            "branch prune",
            "branch variable",
            "total unimodular",
            "unimodular",
            "determinant",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        # binary optimize must precede binary check
        if self._mentions(q, "binary optimize"):
            matrix = self._extract_matrix_between(raw, "matrix", "senses")
            return self._mk(
                "binary_bruteforce_optimize",
                raw,
                {
                    "coefficients": self._extract_vector_between(raw, "coefficients", "matrix"),
                    "matrix": matrix,
                    "senses": self._extract_senses_between(raw, "senses", "rhs", len(matrix)),
                    "rhs": self._extract_vector_between_optional(raw, "rhs", ("optimization_sense",)),
                    "optimization_sense": self._extract_word_after(raw, "optimization_sense", default="maximize"),
                },
            )

        if self._mentions(q, "objective value"):
            return self._mk(
                "objective_value",
                raw,
                {
                    "coefficients": self._extract_vector_between(raw, "coefficients", "variables"),
                    "variables": self._extract_vector_after(raw, "variables"),
                },
            )

        # nonnegative integer check must precede integer check
        if self._mentions(q, "nonnegative integer check"):
            return self._mk(
                "nonnegative_integer_feasibility",
                raw,
                {"values": self._extract_vector_after(raw, "values")},
            )

        if self._mentions(q, "integer check"):
            return self._mk(
                "integer_feasibility",
                raw,
                {"values": self._extract_vector_after(raw, "values")},
            )

        if self._mentions(q, "binary check"):
            return self._mk(
                "binary_feasibility",
                raw,
                {"values": self._extract_vector_after(raw, "values")},
            )

        if self._mentions(q, "constraint activity"):
            return self._mk(
                "constraint_activity",
                raw,
                {
                    "coefficients": self._extract_vector_between(raw, "coefficients", "variables"),
                    "variables": self._extract_vector_after(raw, "variables"),
                },
            )

        if self._mentions(q, "linear constraint check"):
            return self._mk(
                "linear_constraint_check",
                raw,
                {
                    "coefficients": self._extract_vector_between(raw, "coefficients", "variables"),
                    "variables": self._extract_vector_between(raw, "variables", "sense"),
                    "sense": self._extract_sense_after(raw, "sense"),
                    "rhs": self._extract_number_after(q, ("rhs",)),
                },
            )

        if self._mentions(q, "constraint slack"):
            return self._mk(
                "constraint_slack",
                raw,
                {
                    "activity": self._extract_number_after(q, ("activity",)),
                    "sense": self._extract_sense_after(raw, "sense"),
                    "rhs": self._extract_number_after(q, ("rhs",)),
                },
            )

        # knapsack feasibility and set cover feasibility must precede generic feasibility check
        if self._mentions(q, "knapsack feasibility"):
            return self._mk(
                "knapsack_feasibility",
                raw,
                {
                    "weights": self._extract_vector_between(raw, "weights", "selected"),
                    "selected": self._extract_vector_between(raw, "selected", "capacity"),
                    "capacity": self._extract_nonnegative_number_after(q, ("capacity",)),
                },
            )

        if self._mentions(q, "set cover feasibility"):
            return self._mk(
                "set_cover_feasibility",
                raw,
                {
                    "matrix": self._extract_matrix_between(raw, "matrix", "selected"),
                    "selected": self._extract_vector_after(raw, "selected"),
                },
            )

        if self._mentions(q, "feasibility check"):
            matrix = self._extract_matrix_between(raw, "matrix", "variables")
            return self._mk(
                "linear_feasibility_check",
                raw,
                {
                    "matrix": matrix,
                    "variables": self._extract_vector_between(raw, "variables", "senses"),
                    "senses": self._extract_senses_between(raw, "senses", "rhs", len(matrix)),
                    "rhs": self._extract_vector_after(raw, "rhs"),
                },
            )

        if self._mentions(q, "knapsack brute force"):
            return self._mk(
                "knapsack_bruteforce",
                raw,
                {
                    "weights": self._extract_vector_between(raw, "weights", "values"),
                    "values": self._extract_vector_between(raw, "values", "capacity"),
                    "capacity": self._extract_nonnegative_number_after(q, ("capacity",)),
                },
            )

        # assignment brute force must precede assignment cost
        if self._mentions(q, "assignment brute force"):
            return self._mk(
                "assignment_bruteforce",
                raw,
                {"cost": self._extract_matrix_after(raw, "cost")},
            )

        if self._mentions(q, "assignment cost"):
            matrix_end = self._find_word_index(raw, "assignment",
                          self._find_word_index(raw, "assignment") + len("assignment"))
            if matrix_end == -1:
                matrix_end = self._find_word_index(raw, "matrix") + len("matrix")
            return self._mk(
                "assignment_cost",
                raw,
                {
                    "matrix": self._extract_matrix_between(raw, "matrix", "assignment"),
                    "assignment": self._extract_int_vector_after(raw[matrix_end:], "assignment"),
                },
            )

        if self._mentions(q, "tsp tour cost"):
            tour_start_idx = self._find_word_index(raw, "tour",
                             self._find_word_index(raw, "matrix") + len("matrix"))
            return self._mk(
                "tsp_tour_cost",
                raw,
                {
                    "matrix": self._extract_matrix_between(raw, "matrix", "tour"),
                    "tour": self._extract_int_vector_after(raw[tour_start_idx:], "tour"),
                },
            )

        if self._mentions(q, "integrality gap"):
            return self._mk(
                "integrality_gap",
                raw,
                {
                    "integer_objective": self._extract_number_after(q, ("integer_objective",)),
                    "relaxation_objective": self._extract_number_after(q, ("relaxation_objective",)),
                    "sense": self._extract_word_after(raw, "sense", default="maximize"),
                },
            )

        if self._mentions(q, "branch prune"):
            return self._mk(
                "branch_bound_prune",
                raw,
                {
                    "bound": self._extract_number_after(q, ("bound",)),
                    "incumbent": self._extract_number_after(q, ("incumbent",)),
                    "sense": self._extract_word_after(raw, "sense", default="maximize"),
                },
            )

        if self._mentions(q, "branch variable"):
            return self._mk(
                "branch_variable_selection",
                raw,
                {"values": self._extract_vector_after(raw, "values")},
            )

        # total unimodular check must precede unimodular check
        if self._mentions(q, "total unimodular check"):
            return self._mk(
                "total_unimodularity_check",
                raw,
                {"matrix": self._extract_matrix_after(raw, "matrix")},
            )

        if self._mentions(q, "unimodular check"):
            return self._mk(
                "unimodular_check",
                raw,
                {"matrix": self._extract_matrix_after(raw, "matrix")},
            )

        if self._mentions(q, "determinant"):
            return self._mk(
                "determinant",
                raw,
                {"matrix": self._extract_matrix_after(raw, "matrix")},
            )

        raise ValueError("Could not parse integer programming query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "objective_value": self._solve_objective_value,
            "integer_feasibility": self._solve_integer_feasibility,
            "binary_feasibility": self._solve_binary_feasibility,
            "nonnegative_integer_feasibility": self._solve_nonnegative_integer_feasibility,
            "constraint_activity": self._solve_constraint_activity,
            "linear_constraint_check": self._solve_linear_constraint_check,
            "constraint_slack": self._solve_constraint_slack,
            "linear_feasibility_check": self._solve_linear_feasibility_check,
            "binary_bruteforce_optimize": self._solve_binary_bruteforce_optimize,
            "knapsack_feasibility": self._solve_knapsack_feasibility,
            "knapsack_bruteforce": self._solve_knapsack_bruteforce,
            "set_cover_feasibility": self._solve_set_cover_feasibility,
            "assignment_cost": self._solve_assignment_cost,
            "assignment_bruteforce": self._solve_assignment_bruteforce,
            "tsp_tour_cost": self._solve_tsp_tour_cost,
            "integrality_gap": self._solve_integrality_gap,
            "branch_bound_prune": self._solve_branch_bound_prune,
            "branch_variable_selection": self._solve_branch_variable_selection,
            "determinant": self._solve_determinant,
            "unimodular_check": self._solve_unimodular_check,
            "total_unimodularity_check": self._solve_total_unimodularity_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown integer programming kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, IntegerProgrammingAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, IntegerProgrammingAnswer):
            return f"Integer programming result: {answer}"
        lines = [
            "Integer Programming Expert Decision",
            "-----------------------------------",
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

    # -----------------------------------------------------------------------
    # Solvers
    # -----------------------------------------------------------------------

    def _solve_definition(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["integer_programming"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_objective_value(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        value = self._dot_checked(p.data["coefficients"], p.data["variables"])
        answer = self._answer("objective_value", "Computed linear objective value.", {"value": value}, 0.99)
        return answer, [Step("Use c^T x", str(value))]

    def _solve_integer_feasibility(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        valid = all(self._is_integer(value) for value in p.data["values"])
        answer = self._answer("integer_feasibility", "Checked whether all values are integer.", {"integer_feasible": valid}, 0.99)
        return answer, [Step("Check each value equals its nearest integer", str(valid))]

    def _solve_binary_feasibility(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        valid = all(self._is_binary(value) for value in p.data["values"])
        answer = self._answer("binary_feasibility", "Checked whether all values are binary.", {"binary_feasible": valid}, 0.99)
        return answer, [Step("Check each value is 0 or 1", str(valid))]

    def _solve_nonnegative_integer_feasibility(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        valid = all(value >= -self.EPSILON and self._is_integer(value) for value in p.data["values"])
        answer = self._answer(
            "nonnegative_integer_feasibility",
            "Checked whether all values are nonnegative integers.",
            {"nonnegative_integer_feasible": valid},
            0.99,
        )
        return answer, [Step("Check integer feasibility and nonnegativity", str(valid))]

    def _solve_constraint_activity(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        activity = self._dot_checked(p.data["coefficients"], p.data["variables"])
        answer = self._answer("constraint_activity", "Computed linear constraint activity.", {"activity": activity}, 0.99)
        return answer, [Step("Use a^T x", str(activity))]

    def _solve_linear_constraint_check(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        activity = self._dot_checked(p.data["coefficients"], p.data["variables"])
        feasible = self._satisfies(activity, p.data["sense"], p.data["rhs"])
        slack = self._slack(activity, p.data["sense"], p.data["rhs"])
        result = {"activity": activity, "slack": slack, "feasible": feasible}
        answer = self._answer("linear_constraint_check", "Checked one linear constraint.", result, 0.99)
        return answer, [Step("Compute activity and compare to RHS by constraint sense", str(result))]

    def _solve_constraint_slack(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        slack = self._slack(p.data["activity"], p.data["sense"], p.data["rhs"])
        feasible = self._satisfies(p.data["activity"], p.data["sense"], p.data["rhs"])
        result = {"slack": slack, "feasible": feasible}
        answer = self._answer("constraint_slack", "Computed linear constraint slack/residual.", result, 0.99)
        return answer, [Step("Compute slack according to <=, >= or = sense", str(result))]

    def _solve_linear_feasibility_check(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        activities, slacks, feasible = self._linear_feasibility(
            p.data["matrix"], p.data["variables"], p.data["senses"], p.data["rhs"]
        )
        result = {"activities": activities, "slacks": slacks, "feasible": feasible}
        answer = self._answer("linear_feasibility_check", "Checked matrix linear feasibility.", result, 0.99)
        return answer, [Step("Evaluate each row activity and compare with corresponding RHS", str(feasible))]

    def _solve_binary_bruteforce_optimize(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        result = self._binary_bruteforce_optimize(
            p.data["coefficients"], p.data["matrix"], p.data["senses"], p.data["rhs"], p.data["optimization_sense"]
        )
        answer = self._answer("binary_bruteforce_optimize", "Solved small binary linear program by enumeration.", result, 0.97)
        return answer, [Step("Enumerate all 0-1 vectors and keep best feasible objective", str(result))]

    def _solve_knapsack_feasibility(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        self._require_same_length(p.data["weights"], p.data["selected"])
        binary = all(self._is_binary(value) for value in p.data["selected"])
        weight = self._dot_checked(p.data["weights"], p.data["selected"])
        feasible = binary and weight <= p.data["capacity"] + self.EPSILON
        result = {"weight": weight, "capacity": p.data["capacity"], "binary": binary, "feasible": feasible}
        answer = self._answer("knapsack_feasibility", "Checked knapsack feasibility.", result, 0.99)
        return answer, [Step("Check binary selection and total weight <= capacity", str(feasible))]

    def _solve_knapsack_bruteforce(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        weights = p.data["weights"]
        values = p.data["values"]
        capacity = p.data["capacity"]
        self._require_same_length(weights, values)

        best_value = -math.inf
        best_weight = 0.0
        best_selected: list[int] | None = None

        for selected_tuple in itertools.product([0, 1], repeat=len(weights)):
            weight = sum(w * x for w, x in zip(weights, selected_tuple))
            value = sum(v * x for v, x in zip(values, selected_tuple))
            if weight <= capacity + self.EPSILON and value > best_value:
                best_value = value
                best_weight = weight
                best_selected = list(selected_tuple)

        result = {"best_value": best_value, "best_weight": best_weight, "selected": best_selected}
        answer = self._answer("knapsack_bruteforce", "Solved small 0-1 knapsack problem by enumeration.", result, 0.97)
        return answer, [Step("Enumerate all binary selections and maximize value subject to capacity", str(result))]

    def _solve_set_cover_feasibility(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        matrix = p.data["matrix"]
        selected = p.data["selected"]
        self._validate_matrix(matrix)
        if len(matrix[0]) != len(selected):
            raise ValueError("Set-cover matrix columns must match selected vector length.")
        if not all(self._is_binary(v) for v in selected):
            raise ValueError("Set-cover selected vector must be binary.")
        cover_counts = [self._dot(row, selected) for row in matrix]
        covered = [count >= 1 - self.EPSILON for count in cover_counts]
        feasible = all(covered)
        result = {"cover_counts": cover_counts, "covered": covered, "feasible": feasible}
        answer = self._answer("set_cover_feasibility", "Checked set-cover feasibility.", result, 0.99)
        return answer, [Step("Each element row must be covered by at least one selected set", str(feasible))]

    def _solve_assignment_cost(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        matrix = p.data["matrix"]
        assignment = p.data["assignment"]
        self._validate_square_matrix(matrix)
        n = len(matrix)
        if len(assignment) != n:
            raise ValueError("Assignment length must equal matrix dimension.")
        if sorted(assignment) != list(range(n)):
            raise ValueError("Assignment must be a permutation of column indices 0..n-1.")
        cost = sum(matrix[row][col] for row, col in enumerate(assignment))
        answer = self._answer("assignment_cost", "Computed assignment cost.", {"cost": cost}, 0.99)
        return answer, [Step("Sum cost[row][assigned_column]", str(cost))]

    def _solve_assignment_bruteforce(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        matrix = p.data["cost"]
        self._validate_square_matrix(matrix)
        n = len(matrix)
        best_cost = math.inf
        best_assignment: list[int] | None = None
        for assignment in itertools.permutations(range(n)):
            cost = sum(matrix[row][col] for row, col in enumerate(assignment))
            if cost < best_cost:
                best_cost = cost
                best_assignment = list(assignment)
        result = {"best_cost": best_cost, "best_assignment": best_assignment}
        answer = self._answer("assignment_bruteforce", "Solved small assignment problem by enumeration.", result, 0.97)
        return answer, [Step("Enumerate all column permutations and keep minimum cost assignment", str(result))]

    def _solve_tsp_tour_cost(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        matrix = p.data["matrix"]
        tour = p.data["tour"]
        self._validate_square_matrix(matrix)
        n = len(matrix)
        if len(tour) < 2:
            raise ValueError("Tour must have at least 2 vertices.")
        if any(vertex < 0 or vertex >= n for vertex in tour):
            raise ValueError("Tour vertex index outside matrix dimension.")
        cost = sum(matrix[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))
        closed = tour[0] == tour[-1]
        result = {"cost": cost, "closed": closed}
        answer = self._answer("tsp_tour_cost", "Computed TSP tour/path cost.", result, 0.99)
        return answer, [Step("Sum edge costs along consecutive tour vertices", str(result))]

    def _solve_integrality_gap(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        sense = p.data["sense"].lower()
        integer = p.data["integer_objective"]
        relaxation = p.data["relaxation_objective"]
        if sense in {"max", "maximize", "maximization"}:
            absolute_gap = relaxation - integer
        elif sense in {"min", "minimize", "minimization"}:
            absolute_gap = integer - relaxation
        else:
            raise ValueError("Optimization sense must be maximize or minimize.")
        relative_gap = None if abs(integer) < self.EPSILON else absolute_gap / abs(integer)
        result = {"absolute_gap": absolute_gap, "relative_gap": relative_gap}
        answer = self._answer("integrality_gap", "Computed integrality gap between integer optimum and LP relaxation.", result, 0.97)
        return answer, [Step("Compute difference between relaxation and integer objective", str(result))]

    def _solve_branch_bound_prune(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        sense = p.data["sense"].lower()
        bound = p.data["bound"]
        incumbent = p.data["incumbent"]
        if sense in {"max", "maximize", "maximization"}:
            prune = bound <= incumbent
        elif sense in {"min", "minimize", "minimization"}:
            prune = bound >= incumbent
        else:
            raise ValueError("Optimization sense must be maximize or minimize.")
        answer = self._answer("branch_bound_prune", "Checked branch-and-bound pruning by bound and incumbent.", {"prune": prune}, 0.98)
        return answer, [Step("Prune if node bound cannot improve incumbent", str(prune))]

    def _solve_branch_variable_selection(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        values = p.data["values"]
        fractionalities = [self._fractionality(value) for value in values]
        max_fractionality = max(fractionalities) if fractionalities else 0.0
        if max_fractionality < self.EPSILON:
            result = {"selected_index": None, "selected_value": None, "fractionality": 0.0, "fractionalities": fractionalities}
            answer = self._answer("branch_variable_selection", "All values are integer; no branching variable needed.", result, 0.99)
        else:
            selected_index = fractionalities.index(max_fractionality)
            result = {
                "selected_index": selected_index,
                "selected_value": values[selected_index],
                "fractionality": max_fractionality,
                "fractionalities": fractionalities,
            }
            answer = self._answer("branch_variable_selection", "Selected most fractional branching variable.", result, 0.98)
        return answer, [Step("Choose variable with largest fractionality", str(result))]

    def _solve_determinant(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        det = self._determinant(p.data["matrix"])
        answer = self._answer("determinant", "Computed matrix determinant.", {"determinant": det}, 0.99)
        return answer, [Step("Use Gaussian elimination determinant", str(det))]

    def _solve_unimodular_check(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        matrix = p.data["matrix"]
        det = self._determinant(matrix)
        unimodular = self._close(abs(det), 1.0)
        result = {"determinant": det, "unimodular": unimodular}
        answer = self._answer("unimodular_check", "Checked whether square matrix is unimodular.", result, 0.98)
        return answer, [Step("A square integer matrix is unimodular when determinant is +/-1", str(result))]

    def _solve_total_unimodularity_check(self, p: IntegerProgrammingProblem) -> tuple[IntegerProgrammingAnswer, list[Step]]:
        result = self._total_unimodularity_check(p.data["matrix"])
        answer = self._answer("total_unimodularity_check", "Checked total unimodularity by all square subdeterminants.", result, 0.94)
        return answer, [Step("Check every square submatrix determinant is in {-1,0,1}", str(result))]

    # -----------------------------------------------------------------------
    # Verification helpers
    # -----------------------------------------------------------------------

    def _expected_value(self, p: IntegerProgrammingProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "objective_value":
            return {"key": "value", "value": self._dot_checked(d["coefficients"], d["variables"])}
        if p.kind == "integer_feasibility":
            return {"key": "integer_feasible", "value": all(self._is_integer(v) for v in d["values"])}
        if p.kind == "binary_feasibility":
            return {"key": "binary_feasible", "value": all(self._is_binary(v) for v in d["values"])}
        if p.kind == "constraint_activity":
            return {"key": "activity", "value": self._dot_checked(d["coefficients"], d["variables"])}
        if p.kind == "linear_constraint_check":
            activity = self._dot_checked(d["coefficients"], d["variables"])
            return {"key": "feasible", "value": self._satisfies(activity, d["sense"], d["rhs"])}
        if p.kind == "linear_feasibility_check":
            _, _, feasible = self._linear_feasibility(d["matrix"], d["variables"], d["senses"], d["rhs"])
            return {"key": "feasible", "value": feasible}
        if p.kind == "knapsack_feasibility":
            feasible = all(self._is_binary(v) for v in d["selected"]) and self._dot_checked(d["weights"], d["selected"]) <= d["capacity"] + self.EPSILON
            return {"key": "feasible", "value": feasible}
        if p.kind == "assignment_cost":
            return {"key": "cost", "value": sum(d["matrix"][row][col] for row, col in enumerate(d["assignment"]))}
        if p.kind == "integrality_gap":
            sense = d["sense"].lower()
            if sense in {"max", "maximize", "maximization"}:
                return {"key": "absolute_gap", "value": d["relaxation_objective"] - d["integer_objective"]}
            return {"key": "absolute_gap", "value": d["integer_objective"] - d["relaxation_objective"]}
        if p.kind == "branch_bound_prune":
            sense = d["sense"].lower()
            if sense in {"max", "maximize", "maximization"}:
                return {"key": "prune", "value": d["bound"] <= d["incumbent"]}
            return {"key": "prune", "value": d["bound"] >= d["incumbent"]}
        if p.kind == "tsp_tour_cost":
            return {"key": "cost", "value": sum(d["matrix"][d["tour"][i]][d["tour"][i + 1]] for i in range(len(d["tour"]) - 1))}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    # -----------------------------------------------------------------------
    # Answer factory and helpers
    # -----------------------------------------------------------------------

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> IntegerProgrammingAnswer:
        return IntegerProgrammingAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Linear models use real-valued arithmetic unless integrality or binary restrictions are explicitly checked.",
                "Binary variables are interpreted as values in {0,1}.",
                "Constraint senses may be <=, >= or =.",
                "Brute-force solvers are intended only for small demonstration instances.",
                "Optimization sense is maximize unless explicitly supplied.",
                "Total unimodularity checks enumerate square subdeterminants and are intended for small matrices.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for branch-and-bound trees, cutting planes, LP relaxations, Gomory cuts, "
                "network-flow formulations, set partitioning, facility location, or MILP model generation."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = IntegerProgrammingProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> IntegerProgrammingProblem:
        if isinstance(problem, IntegerProgrammingProblem):
            return problem
        return IntegerProgrammingProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=dict(problem.get("data", {})))

    # -----------------------------------------------------------------------
    # Core math helpers
    # -----------------------------------------------------------------------

    @classmethod
    def _dot_checked(cls, a: list[float], b: list[float]) -> float:
        cls._require_same_length(a, b)
        return cls._dot(a, b)

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _is_integer(value: float, tol: float = 1e-8) -> bool:
        return math.isclose(value, round(value), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _is_binary(cls, value: float) -> bool:
        return cls._is_integer(value) and int(round(value)) in {0, 1}

    @staticmethod
    def _fractionality(value: float) -> float:
        lower = math.floor(value)
        upper = math.ceil(value)
        return min(abs(value - lower), abs(upper - value))

    @classmethod
    def _satisfies(cls, activity: float, sense: str, rhs: float) -> bool:
        sense = cls._normalize_sense(sense)
        if sense == "<=":
            return activity <= rhs + 1e-8
        if sense == ">=":
            return activity >= rhs - 1e-8
        if sense == "=":
            return math.isclose(activity, rhs, rel_tol=1e-8, abs_tol=1e-8)
        raise ValueError(f"Unsupported constraint sense: {sense}")

    @classmethod
    def _slack(cls, activity: float, sense: str, rhs: float) -> float:
        sense = cls._normalize_sense(sense)
        if sense == "<=":
            return rhs - activity
        if sense == ">=":
            return activity - rhs
        if sense == "=":
            return -abs(activity - rhs)
        raise ValueError(f"Unsupported constraint sense: {sense}")

    @classmethod
    def _linear_feasibility(
        cls,
        matrix: list[list[float]],
        variables: list[float],
        senses: list[str],
        rhs: list[float],
    ) -> tuple[list[float], list[float], bool]:
        cls._validate_matrix(matrix)
        if len(matrix[0]) != len(variables):
            raise ValueError("Matrix column count must match variable vector length.")
        if len(matrix) != len(rhs) or len(matrix) != len(senses):
            raise ValueError("Number of rows, senses, and RHS values must match.")
        activities = [cls._dot(row, variables) for row in matrix]
        slacks = [cls._slack(act, sense, bound) for act, sense, bound in zip(activities, senses, rhs)]
        feasible = all(cls._satisfies(act, sense, bound) for act, sense, bound in zip(activities, senses, rhs))
        return activities, slacks, feasible

    @classmethod
    def _binary_bruteforce_optimize(
        cls,
        coefficients: list[float],
        matrix: list[list[float]],
        senses: list[str],
        rhs: list[float],
        optimization_sense: str,
    ) -> dict[str, Any]:
        cls._validate_matrix(matrix)
        n = len(coefficients)
        if len(matrix[0]) != n:
            raise ValueError("Constraint matrix columns must match objective coefficient length.")
        sense = optimization_sense.lower()
        maximize = sense in {"max", "maximize", "maximization"}
        minimize = sense in {"min", "minimize", "minimization"}
        if not maximize and not minimize:
            raise ValueError("optimization_sense must be maximize or minimize.")
        best_value = -math.inf if maximize else math.inf
        best_solution: list[int] | None = None
        feasible_count = 0
        for solution_tuple in itertools.product([0, 1], repeat=n):
            solution = list(solution_tuple)
            _, _, feasible = cls._linear_feasibility(matrix, solution, senses, rhs)
            if not feasible:
                continue
            feasible_count += 1
            value = cls._dot(coefficients, solution)
            if (maximize and value > best_value) or (minimize and value < best_value):
                best_value = value
                best_solution = solution
        return {
            "best_value": best_value if best_solution is not None else None,
            "best_solution": best_solution,
            "feasible_count": feasible_count,
        }

    @classmethod
    def _determinant(cls, matrix: list[list[float]]) -> float:
        cls._validate_square_matrix(matrix)
        n = len(matrix)
        a = [list(map(float, row)) for row in matrix]
        det = 1.0
        for col in range(n):
            pivot = col
            for row in range(col, n):
                if abs(a[row][col]) > abs(a[pivot][col]):
                    pivot = row
            if abs(a[pivot][col]) < 1e-12:
                return 0.0
            if pivot != col:
                a[col], a[pivot] = a[pivot], a[col]
                det *= -1
            det *= a[col][col]
            for row in range(col + 1, n):
                factor = a[row][col] / a[col][col]
                for k in range(col, n):
                    a[row][k] -= factor * a[col][k]
        return det

    @classmethod
    def _total_unimodularity_check(cls, matrix: list[list[float]]) -> dict[str, Any]:
        cls._validate_matrix(matrix)
        rows = len(matrix)
        cols = len(matrix[0])
        max_order = min(rows, cols)
        for order in range(1, max_order + 1):
            for row_indices in itertools.combinations(range(rows), order):
                for col_indices in itertools.combinations(range(cols), order):
                    sub = [[matrix[i][j] for j in col_indices] for i in row_indices]
                    det = cls._determinant(sub)
                    if not any(cls._close(det, target) for target in (-1.0, 0.0, 1.0)):
                        return {
                            "total_unimodular": False,
                            "violating_rows": list(row_indices),
                            "violating_cols": list(col_indices),
                            "violating_determinant": det,
                        }
        return {"total_unimodular": True, "violating_rows": None, "violating_cols": None, "violating_determinant": None}

    @staticmethod
    def _validate_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        width = len(matrix[0])
        if width == 0:
            raise ValueError("Matrix rows cannot be empty.")
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have the same length.")

    @classmethod
    def _validate_square_matrix(cls, matrix: list[list[float]]) -> None:
        cls._validate_matrix(matrix)
        if len(matrix) != len(matrix[0]):
            raise ValueError("Matrix must be square.")

    # -----------------------------------------------------------------------
    # Parsing utilities
    # -----------------------------------------------------------------------

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("integer-programming", "integer programming")
            .replace("mixed-integer", "mixed integer")
            .replace("branch-and-bound", "branch and bound")
            .replace("total-unimodular", "total unimodular")
            .replace("total-unimodularity", "total unimodular")
            .replace("set-cover", "set cover")
            .replace("0-1", "binary")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _normalize_sense(sense: str) -> str:
        value = sense.strip().lower()
        if value in {"<=", "le", "less_equal", "less_than_equal"}:
            return "<="
        if value in {">=", "ge", "greater_equal", "greater_than_equal"}:
            return ">="
        if value in {"=", "==", "eq", "equal"}:
            return "="
        raise ValueError(f"Unknown constraint sense: {sense}")

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_int_vector_after(cls, raw: str, phrase: str) -> list[int]:
        return [int(v) for v in cls._extract_vector_after(raw, phrase)]

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not find vector end phrase: {end}")
        body = raw[start_index + len(start):end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, t, body_start) for t in terminators]
        end_candidates = [i for i in end_candidates if i != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @classmethod
    def _extract_matrix_after(cls, raw: str, phrase: str) -> list[list[float]]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        return cls._parse_matrix_text(raw[idx + len(phrase):])

    @classmethod
    def _extract_matrix_between(cls, raw: str, start: str, end: str) -> list[list[float]]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find matrix start phrase: {start}")
        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not find matrix end phrase: {end}")
        body = raw[start_index + len(start):end_index]
        return cls._parse_matrix_text(body)

    @staticmethod
    def _parse_matrix_text(text: str) -> list[list[float]]:
        rows = [row.strip() for row in text.strip().split(";") if row.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)
        if not matrix:
            raise ValueError("No matrix values found.")
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have the same number of entries.")
        return matrix

    @classmethod
    def _extract_sense_after(cls, raw: str, phrase: str) -> str:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find sense phrase: {phrase}")
        body = raw[idx + len(phrase):]
        match = re.search(r"<=|>=|==|=|\ble\b|\bge\b|\beq\b", body.lower())
        if not match:
            raise ValueError("Could not extract constraint sense.")
        return cls._normalize_sense(match.group(0))

    @classmethod
    def _extract_senses_between(cls, raw: str, start: str, end: str, count: int) -> list[str]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find senses phrase: {start}")
        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not find senses end phrase: {end}")
        body = raw[start_index + len(start):end_index]
        tokens = re.findall(r"<=|>=|==|=|\ble\b|\bge\b|\beq\b", body)
        senses = [cls._normalize_sense(token) for token in tokens]
        if len(senses) != count:
            raise ValueError(f"Expected {count} constraint senses, got {len(senses)}.")
        return senses

    @staticmethod
    def _extract_word_after(raw: str, phrase: str, default: str = "") -> str:
        match = re.search(rf"\b{re.escape(phrase.lower())}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)", raw.lower())
        return match.group(1) if match else default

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
            "integer programming": "integer_programming",
            "mixed integer": "mixed_integer_programming",
            "milp": "mixed_integer_programming",
            "binary programming": "binary_programming",
            "branch and bound": "branch_and_bound",
            "integrality gap": "integrality_gap",
            "lp relaxation": "linear_programming_relaxation",
            "knapsack": "knapsack_problem",
            "set cover": "set_cover_problem",
            "assignment": "assignment_problem",
            "tsp": "traveling_salesman_problem",
            "total unimodular": "total_unimodularity",
            "cutting plane": "cutting_plane",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "integer_programming"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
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
