"""Knowledge base for the Combinatorial Optimization Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "combinatorial_optimization": (
        "Combinatorial optimization studies how to find the best solution from a finite or countable "
        "set of discrete possibilities, often involving graphs, sets, permutations, or integer decisions."
    ),
    "discrete_optimization": (
        "Discrete optimization optimizes over variables that take discrete values, such as binary or integer choices."
    ),
    "knapsack_problem": (
        "The knapsack problem selects items with values and weights to maximize value under a capacity constraint."
    ),
    "assignment_problem": ("The assignment problem matches agents to tasks with minimum cost or maximum profit."),
    "traveling_salesman_problem": (
        "The traveling salesman problem asks for the shortest tour visiting each city once and returning to the start."
    ),
    "shortest_path": ("Shortest path problems find minimum-cost paths between nodes in a graph."),
    "minimum_spanning_tree": (
        "A minimum spanning tree connects all graph vertices with minimum total edge weight and no cycles."
    ),
    "set_cover": ("Set cover selects the smallest or cheapest collection of sets whose union covers the universe."),
    "vertex_cover": ("A vertex cover is a set of vertices touching every edge in a graph."),
    "independent_set": ("An independent set is a set of vertices with no edge between any two selected vertices."),
    "graph_coloring": ("Graph coloring assigns colors to vertices so adjacent vertices have different colors."),
    "greedy_algorithm": (
        "A greedy algorithm repeatedly makes the locally best choice. It is exact for some problems and approximate for others."
    ),
    "dynamic_programming": ("Dynamic programming solves problems by combining solutions to overlapping subproblems."),
    "branch_and_bound": (
        "Branch and bound searches decision trees while pruning branches that cannot beat the best known solution."
    ),
    "integer_programming": (
        "Integer programming optimizes a linear or nonlinear objective with integer-valued decision variables."
    ),
    "np_hardness": (
        "An NP-hard problem is at least as hard as every problem in NP; no polynomial-time exact algorithm is known in general."
    ),
    "np_completeness": ("An NP-complete problem is both in NP and NP-hard."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["combinatorial_optimization", "discrete_optimization", "np_hardness"],
    "zero_one_knapsack": ["knapsack_problem", "dynamic_programming"],
    "fractional_knapsack": ["knapsack_problem", "greedy_algorithm"],
    "assignment_bruteforce": ["assignment_problem"],
    "tsp_bruteforce": ["traveling_salesman_problem", "np_hardness"],
    "shortest_path_dijkstra": ["shortest_path", "greedy_algorithm"],
    "minimum_spanning_tree": ["minimum_spanning_tree", "greedy_algorithm"],
    "set_cover_greedy": ["set_cover", "greedy_algorithm", "np_hardness"],
    "maximum_independent_set_bruteforce": ["independent_set", "np_hardness"],
    "minimum_vertex_cover_bruteforce": ["vertex_cover", "np_hardness"],
    "graph_coloring_bruteforce": ["graph_coloring", "np_hardness"],
    "activity_selection_greedy": ["greedy_algorithm"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "combinatorial_optimization"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
