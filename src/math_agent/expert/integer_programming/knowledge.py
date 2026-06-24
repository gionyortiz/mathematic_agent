"""Knowledge base for the Integer Programming Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "integer_programming": (
        "Integer programming optimizes a linear or nonlinear objective subject to constraints where some or all variables "
        "must take integer values."
    ),
    "mixed_integer_programming": (
        "Mixed-integer programming has both continuous and integer-constrained variables, often with linear constraints and objectives."
    ),
    "binary_programming": (
        "Binary programming restricts decision variables to values 0 or 1."
    ),
    "linear_programming_relaxation": (
        "The LP relaxation of an integer program removes integrality restrictions while keeping linear constraints."
    ),
    "integrality_gap": (
        "The integrality gap measures the difference between the integer optimum and the relaxation bound."
    ),
    "branch_and_bound": (
        "Branch-and-bound solves integer programs by splitting fractional solutions into subproblems and pruning nodes using bounds."
    ),
    "branching_variable": (
        "A branching variable is often chosen from variables with fractional values in the LP relaxation."
    ),
    "cutting_plane": (
        "A cutting plane removes fractional relaxation solutions while preserving all feasible integer solutions."
    ),
    "knapsack_problem": (
        "The 0-1 knapsack problem chooses items to maximize value subject to a capacity constraint."
    ),
    "set_cover_problem": (
        "Set cover selects subsets so every element is covered at least once, usually at minimum cost."
    ),
    "assignment_problem": (
        "The assignment problem assigns each row to exactly one column and each column to exactly one row at minimum cost."
    ),
    "traveling_salesman_problem": (
        "The traveling salesman problem seeks a minimum-cost tour visiting each city exactly once and returning to the start."
    ),
    "total_unimodularity": (
        "A matrix is totally unimodular if every square submatrix has determinant -1, 0, or 1."
    ),
    "unimodular_matrix": (
        "A square integer matrix is unimodular when its determinant is +1 or -1."
    ),
    "linear_constraint": (
        "A linear constraint compares a row activity a^T x with a right-hand side using <=, >=, or =."
    ),
    "objective_function": (
        "A linear objective has form c^T x."
    ),
    "feasibility": (
        "A solution is feasible if it satisfies all constraints and variable-domain restrictions."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["integer_programming", "branch_and_bound", "linear_programming_relaxation"],
    "objective_value": ["objective_function"],
    "integer_feasibility": ["feasibility", "integer_programming"],
    "binary_feasibility": ["binary_programming", "feasibility"],
    "nonnegative_integer_feasibility": ["integer_programming", "feasibility"],
    "constraint_activity": ["linear_constraint"],
    "linear_constraint_check": ["linear_constraint", "feasibility"],
    "constraint_slack": ["linear_constraint"],
    "linear_feasibility_check": ["linear_constraint", "feasibility"],
    "binary_bruteforce_optimize": ["binary_programming"],
    "knapsack_feasibility": ["knapsack_problem", "feasibility"],
    "knapsack_bruteforce": ["knapsack_problem", "binary_programming"],
    "set_cover_feasibility": ["set_cover_problem", "feasibility"],
    "assignment_cost": ["assignment_problem"],
    "assignment_bruteforce": ["assignment_problem"],
    "tsp_tour_cost": ["traveling_salesman_problem"],
    "integrality_gap": ["integrality_gap", "linear_programming_relaxation"],
    "branch_bound_prune": ["branch_and_bound"],
    "branch_variable_selection": ["branching_variable", "branch_and_bound"],
    "determinant": ["unimodular_matrix"],
    "unimodular_check": ["unimodular_matrix"],
    "total_unimodularity_check": ["total_unimodularity"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "integer_programming"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
