"""Knowledge base for the Dynamic Programming Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "dynamic_programming": (
        "Dynamic programming solves problems by breaking them into overlapping subproblems, "
        "storing subproblem answers, and combining them using recurrence relations."
    ),
    "overlapping_subproblems": "Overlapping subproblems occur when the same smaller problem is solved many times in a naive recursive solution.",
    "optimal_substructure": "Optimal substructure means an optimal solution can be built from optimal solutions to smaller subproblems.",
    "memoization": "Memoization is top-down DP that caches recursive calls.",
    "tabulation": "Tabulation is bottom-up DP that fills a table from base cases upward.",
    "state": "A DP state represents the information needed to describe a subproblem.",
    "transition": "A DP transition defines how to compute a state from smaller or earlier states.",
    "base_case": "Base cases initialize the DP and stop recursion.",
    "fibonacci_dp": "Fibonacci DP uses F[n]=F[n-1]+F[n-2] with base cases F[0]=0 and F[1]=1.",
    "grid_paths": "Grid path DP counts paths using dp[i][j]=dp[i-1][j]+dp[i][j-1].",
    "minimum_path_sum": "Minimum path sum DP uses dp[i][j]=grid[i][j]+min(dp[i-1][j],dp[i][j-1]).",
    "knapsack": "0/1 knapsack chooses each item at most once to maximize value under capacity.",
    "coin_change": "Coin change DP can count combinations or minimize number of coins for a target amount.",
    "longest_common_subsequence": "LCS DP finds the longest sequence appearing in two strings without requiring contiguity.",
    "edit_distance": "Edit distance DP computes minimum insertions, deletions, and substitutions to transform one string into another.",
    "rod_cutting": "Rod cutting DP maximizes revenue by choosing the best first cut and solving the remaining rod.",
    "subset_sum": "Subset sum DP checks which target sums are reachable from a set of numbers.",
    "maximum_subarray": "Maximum subarray DP (Kadane) tracks the best sum ending at the current position.",
    "house_robber": "House robber DP maximizes non-adjacent sum using dp[i]=max(dp[i-1],dp[i-2]+value).",
    "complexity": "DP time complexity is often number of states multiplied by transition cost.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["dynamic_programming", "overlapping_subproblems", "optimal_substructure"],
    "fibonacci_dp": ["fibonacci_dp", "tabulation"],
    "climbing_stairs": ["fibonacci_dp", "state", "transition"],
    "grid_paths": ["grid_paths"],
    "minimum_path_sum": ["minimum_path_sum"],
    "zero_one_knapsack": ["knapsack"],
    "coin_change_ways": ["coin_change"],
    "coin_change_min": ["coin_change"],
    "longest_common_subsequence": ["longest_common_subsequence"],
    "edit_distance": ["edit_distance"],
    "rod_cutting": ["rod_cutting"],
    "subset_sum": ["subset_sum"],
    "maximum_subarray": ["maximum_subarray"],
    "house_robber": ["house_robber"],
    "fibonacci_table": ["fibonacci_dp", "tabulation"],
    "dp_complexity": ["complexity", "state", "transition"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "dynamic_programming"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
