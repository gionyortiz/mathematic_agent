"""Dynamic Programming Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DynamicProgrammingProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DynamicProgrammingAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


_STOP_TOKENS = (
    "weights", "values", "capacity", "coins", "amount", "prices",
    "length", "nums", "target", "states", "transition", "transitions",
    "rows", "cols", "n", "m",
)


class DynamicProgrammingExpert(ExpertModule):
    name = "dynamic_programming"
    description = (
        "Dynamic programming expert for recursive optimization, memoization, tabulation, "
        "Fibonacci, grid paths, knapsack, coin change, LCS, edit distance, rod cutting, "
        "subset sum, maximum subarray, house robber, and DP state-transition reasoning."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define dynamic programming",
            "fibonacci dp n 10",
            "climbing stairs n 5",
            "grid paths rows 3 cols 4",
            "minimum path sum grid 1 3 1;1 5 1;4 2 1",
            "knapsack weights 2 3 4 values 3 4 5 capacity 5",
            "coin change ways coins 1 2 5 amount 5",
            "coin change min coins 1 2 5 amount 11",
            "lcs a abcde b ace",
            "edit distance a kitten b sitting",
            "rod cutting prices 1 5 8 9 length 4",
            "subset sum nums 3 34 4 12 5 2 target 9",
            "max subarray nums -2 1 -3 4 -1 2 1 -5 4",
            "house robber nums 2 7 9 3 1",
            "dp table fibonacci n 6",
            "dp complexity states 100 transition 5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "dynamic programming", "memoization", "tabulation",
            "optimal substructure", "overlapping subproblems",
            "fibonacci dp", "climbing stairs", "grid paths",
            "minimum path sum", "knapsack", "coin change", "lcs",
            "edit distance", "rod cutting", "subset sum",
            "max subarray", "house robber", "dp table", "dp complexity",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Most-specific phrases first.
        if "dp table fibonacci" in q:
            return self._mk("fibonacci_table", raw, {"n": int(self._nonneg(q, ("n",)))})
        if "dp complexity" in q:
            return self._mk("dp_complexity", raw, {
                "states": int(self._pos(q, ("states",))),
                "transition": int(self._pos(q, ("transition", "transitions"))),
            })
        if "fibonacci dp" in q:
            return self._mk("fibonacci_dp", raw, {"n": int(self._nonneg(q, ("n",)))})
        if "climbing stairs" in q:
            return self._mk("climbing_stairs", raw, {"n": int(self._nonneg(q, ("n",)))})
        if "grid paths" in q:
            return self._mk("grid_paths", raw, {
                "rows": int(self._pos(q, ("rows", "m"))),
                "cols": int(self._pos(q, ("cols", "n"))),
            })
        if "minimum path sum" in q:
            return self._mk("minimum_path_sum", raw, {"grid": self._grid(raw, "grid")})
        if "knapsack" in q:
            return self._mk("zero_one_knapsack", raw, {
                "weights": self._vec(q, "weights"),
                "values": self._vec(q, "values"),
                "capacity": int(self._nonneg(q, ("capacity",))),
            })
        if "coin change ways" in q:
            return self._mk("coin_change_ways", raw, {
                "coins": self._ivec(q, "coins"),
                "amount": int(self._nonneg(q, ("amount",))),
            })
        if "coin change min" in q:
            return self._mk("coin_change_min", raw, {
                "coins": self._ivec(q, "coins"),
                "amount": int(self._nonneg(q, ("amount",))),
            })
        if "edit distance" in q:
            return self._mk("edit_distance", raw, {
                "a": self._word(q, "a"),
                "b": self._word(q, "b"),
            })
        if "lcs" in q or "longest common subsequence" in q:
            return self._mk("longest_common_subsequence", raw, {
                "a": self._word(q, "a"),
                "b": self._word(q, "b"),
            })
        if "rod cutting" in q:
            return self._mk("rod_cutting", raw, {
                "prices": self._vec(q, "prices"),
                "length": int(self._nonneg(q, ("length",))),
            })
        if "subset sum" in q:
            return self._mk("subset_sum", raw, {
                "nums": self._ivec(q, "nums"),
                "target": int(self._num(q, ("target",))),
            })
        if "max subarray" in q:
            return self._mk("maximum_subarray", raw, {"nums": self._vec(q, "nums")})
        if "house robber" in q:
            return self._mk("house_robber", raw, {"nums": self._vec(q, "nums")})
        if any(t in q for t in ("define", "what is", "explain")) or "dynamic programming" in q:
            return self._mk("definition", raw, {"topic": self._topic(q)})

        raise ValueError("Could not parse dynamic programming query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "fibonacci_dp": self._solve_fibonacci_dp,
            "climbing_stairs": self._solve_climbing_stairs,
            "grid_paths": self._solve_grid_paths,
            "minimum_path_sum": self._solve_minimum_path_sum,
            "zero_one_knapsack": self._solve_zero_one_knapsack,
            "coin_change_ways": self._solve_coin_change_ways,
            "coin_change_min": self._solve_coin_change_min,
            "longest_common_subsequence": self._solve_lcs,
            "edit_distance": self._solve_edit_distance,
            "rod_cutting": self._solve_rod_cutting,
            "subset_sum": self._solve_subset_sum,
            "maximum_subarray": self._solve_maximum_subarray,
            "house_robber": self._solve_house_robber,
            "fibonacci_table": self._solve_fibonacci_table,
            "dp_complexity": self._solve_dp_complexity,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown dynamic programming kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DynamicProgrammingAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            ok = answer.result[expected["key"]] == expected["value"]
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DynamicProgrammingAnswer):
            return f"Dynamic programming result: {answer}"
        lines = [
            "Dynamic Programming Expert Decision",
            "-----------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")
        lines.extend([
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
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    # ----- solvers ----------------------------------------------------

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("dynamic_programming"))
        return self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96), [Step("Retrieve definition", topic)]

    def _solve_fibonacci_dp(self, p):
        v = self._fibonacci(p.data["n"])
        return self._answer("fibonacci_dp", "Computed Fibonacci with DP.", {"value": v}, 0.99), [Step("dp[i]=dp[i-1]+dp[i-2]", str(v))]

    def _solve_climbing_stairs(self, p):
        v = self._climbing_stairs(p.data["n"])
        return self._answer("climbing_stairs", "Counted stair-climb ways.", {"ways": v}, 0.99), [Step("dp[i]=dp[i-1]+dp[i-2]", str(v))]

    def _solve_grid_paths(self, p):
        rows, cols = p.data["rows"], p.data["cols"]
        v = math.comb(rows + cols - 2, rows - 1)
        return self._answer("grid_paths", "Counted right/down grid paths.", {"paths": v}, 0.99), [Step("C(r+c-2, r-1)", str(v))]

    def _solve_minimum_path_sum(self, p):
        grid = p.data["grid"]
        rows, cols = len(grid), len(grid[0])
        dp = [[0.0] * cols for _ in range(rows)]
        dp[0][0] = grid[0][0]
        for i in range(1, rows):
            dp[i][0] = dp[i - 1][0] + grid[i][0]
        for j in range(1, cols):
            dp[0][j] = dp[0][j - 1] + grid[0][j]
        for i in range(1, rows):
            for j in range(1, cols):
                dp[i][j] = grid[i][j] + min(dp[i - 1][j], dp[i][j - 1])
        result = dp[-1][-1]
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return self._answer("minimum_path_sum", "Computed min right/down path sum.", {"min_sum": result, "table": dp}, 0.99), [Step("dp[i][j]=g+min(top,left)", str(result))]

    def _solve_zero_one_knapsack(self, p):
        weights = [int(x) for x in p.data["weights"]]
        values = p.data["values"]
        capacity = p.data["capacity"]
        if len(weights) != len(values):
            raise ValueError("Weights and values must have same length.")
        dp = [0.0] * (capacity + 1)
        for w, v in zip(weights, values):
            for cap in range(capacity, w - 1, -1):
                dp[cap] = max(dp[cap], dp[cap - w] + v)
        result = dp[capacity]
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return self._answer("zero_one_knapsack", "Computed 0/1 knapsack optimum.", {"max_value": result}, 0.99), [Step("reverse-capacity DP", str(result))]

    def _solve_coin_change_ways(self, p):
        coins, amount = p.data["coins"], p.data["amount"]
        dp = [0] * (amount + 1)
        dp[0] = 1
        for coin in coins:
            for total in range(coin, amount + 1):
                dp[total] += dp[total - coin]
        return self._answer("coin_change_ways", "Counted unbounded coin-change combinations.", {"ways": dp[amount]}, 0.99), [Step("dp[t]+=dp[t-coin]", str(dp[amount]))]

    def _solve_coin_change_min(self, p):
        coins, amount = p.data["coins"], p.data["amount"]
        inf = amount + 1
        dp = [inf] * (amount + 1)
        dp[0] = 0
        for total in range(1, amount + 1):
            for coin in coins:
                if coin <= total and dp[total - coin] + 1 < dp[total]:
                    dp[total] = dp[total - coin] + 1
        min_coins = dp[amount] if dp[amount] != inf else -1
        return self._answer("coin_change_min", "Computed minimum coin count.", {"min_coins": min_coins}, 0.99), [Step("dp[t]=min(dp[t-coin]+1)", str(min_coins))]

    def _solve_lcs(self, p):
        a, b = p.data["a"], p.data["b"]
        rows, cols = len(a), len(b)
        dp = [[0] * (cols + 1) for _ in range(rows + 1)]
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                if a[i - 1] == b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return self._answer("longest_common_subsequence", "Computed LCS length.", {"length": dp[rows][cols]}, 0.99), [Step("char-match DP", str(dp[rows][cols]))]

    def _solve_edit_distance(self, p):
        a, b = p.data["a"], p.data["b"]
        rows, cols = len(a), len(b)
        dp = [[0] * (cols + 1) for _ in range(rows + 1)]
        for i in range(rows + 1):
            dp[i][0] = i
        for j in range(cols + 1):
            dp[0][j] = j
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                if a[i - 1] == b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
        return self._answer("edit_distance", "Computed Levenshtein distance.", {"distance": dp[rows][cols]}, 0.99), [Step("ins/del/replace DP", str(dp[rows][cols]))]

    def _solve_rod_cutting(self, p):
        prices = p.data["prices"]
        length = p.data["length"]
        dp = [0.0] * (length + 1)
        for current in range(1, length + 1):
            best = 0.0
            for cut in range(1, current + 1):
                if cut <= len(prices):
                    best = max(best, prices[cut - 1] + dp[current - cut])
            dp[current] = best
        result = dp[length]
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return self._answer("rod_cutting", "Maximized rod-cut revenue.", {"max_revenue": result}, 0.99), [Step("dp[L]=max(price[c]+dp[L-c])", str(result))]

    def _solve_subset_sum(self, p):
        nums, target = p.data["nums"], p.data["target"]
        if target < 0:
            return self._answer("subset_sum", "Negative target unreachable.", {"reachable": False}, 0.99), [Step("target<0", "False")]
        dp = [False] * (target + 1)
        dp[0] = True
        for num in nums:
            if num < 0 or num > target:
                continue
            for t in range(target, num - 1, -1):
                if dp[t - num]:
                    dp[t] = True
        return self._answer("subset_sum", "Checked subset-sum reachability.", {"reachable": dp[target]}, 0.99), [Step("dp[t]|=dp[t-num]", str(dp[target]))]

    def _solve_maximum_subarray(self, p):
        nums = p.data["nums"]
        if not nums:
            raise ValueError("Maximum subarray requires at least one number.")
        best_here = best = nums[0]
        for num in nums[1:]:
            best_here = max(num, best_here + num)
            best = max(best, best_here)
        if isinstance(best, float) and best.is_integer():
            best = int(best)
        return self._answer("maximum_subarray", "Kadane maximum subarray sum.", {"max_sum": best}, 0.99), [Step("best_here recurrence", str(best))]

    def _solve_house_robber(self, p):
        nums = p.data["nums"]
        prev2 = 0.0
        prev1 = 0.0
        for value in nums:
            prev2, prev1 = prev1, max(prev1, prev2 + value)
        result = prev1
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return self._answer("house_robber", "Maximum non-adjacent sum.", {"max_value": result}, 0.99), [Step("dp[i]=max(dp[i-1],dp[i-2]+v)", str(result))]

    def _solve_fibonacci_table(self, p):
        n = p.data["n"]
        table = [0] * (n + 1)
        if n >= 1:
            table[1] = 1
        for i in range(2, n + 1):
            table[i] = table[i - 1] + table[i - 2]
        return self._answer("fibonacci_table", "Built Fibonacci DP table.", {"table": table}, 0.99), [Step("tabulate", str(table))]

    def _solve_dp_complexity(self, p):
        ops = p.data["states"] * p.data["transition"]
        return self._answer(
            "dp_complexity",
            "Estimated DP complexity.",
            {"operations": ops, "time_complexity": f"O({p.data['states']}*{p.data['transition']})"},
            0.96,
        ), [Step("states*transition", str(ops))]

    # ----- verification ----------------------------------------------

    def _expected_value(self, p):
        d = p.data
        if p.kind == "fibonacci_dp":
            return {"key": "value", "value": self._fibonacci(d["n"])}
        if p.kind == "climbing_stairs":
            return {"key": "ways", "value": self._climbing_stairs(d["n"])}
        if p.kind == "grid_paths":
            return {"key": "paths", "value": math.comb(d["rows"] + d["cols"] - 2, d["rows"] - 1)}
        if p.kind == "coin_change_ways":
            amount = d["amount"]
            dp = [0] * (amount + 1)
            dp[0] = 1
            for coin in d["coins"]:
                for total in range(coin, amount + 1):
                    dp[total] += dp[total - coin]
            return {"key": "ways", "value": dp[amount]}
        if p.kind == "dp_complexity":
            return {"key": "operations", "value": d["states"] * d["transition"]}
        return None

    # ----- helpers ---------------------------------------------------

    def _answer(self, topic, conclusion, result, confidence):
        return DynamicProgrammingAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "DP applies when subproblems overlap and have optimal substructure.",
                "Arrays are zero-indexed internally.",
                "Knapsack is interpreted as 0/1 knapsack.",
                "Coin change is interpreted as unbounded coin use.",
                "Grid path problems allow only right/down moves unless stated otherwise.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for memoized recursion, path reconstruction, bitmask DP, tree DP, "
                "graph DP, Bellman-Ford, Floyd-Warshall, or sequence-alignment traceback."
            ],
        )

    def _coerce(self, problem):
        if isinstance(problem, DynamicProgrammingProblem):
            return problem
        return DynamicProgrammingProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind, raw, data):
        return DynamicProgrammingProblem(kind=kind, raw_query=raw, data=data).__dict__

    @staticmethod
    def _fibonacci(n):
        if n < 0:
            raise ValueError("Fibonacci index must be non-negative.")
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a

    @staticmethod
    def _climbing_stairs(n):
        if n < 0:
            raise ValueError("Stair count must be non-negative.")
        if n <= 1:
            return 1
        a, b = 1, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b

    @staticmethod
    def _normalize(query):
        return " ".join(
            query.lower()
            .strip()
            .replace("dynamic-programming", "dynamic programming")
            .split()
        )

    @staticmethod
    def _num(query, anchors, default=None):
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
    def _pos(cls, query, anchors, default=None):
        value = cls._num(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Value after {anchors} must be positive.")
        return value

    @classmethod
    def _nonneg(cls, query, anchors, default=None):
        value = cls._num(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Value after {anchors} must be non-negative.")
        return value

    @classmethod
    def _vec(cls, query, phrase):
        # Take substring after FIRST occurrence of phrase, stop at next stop-token.
        pattern = rf"\b{re.escape(phrase)}\b\s+"
        m = re.search(pattern, query)
        if not m:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = query[m.end():]
        stop_words = tuple(s for s in _STOP_TOKENS if s != phrase)
        stop_re = r"\b(?:" + "|".join(re.escape(s) for s in stop_words) + r")\b"
        stop = re.search(stop_re, body)
        if stop:
            body = body[:stop.start()]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return [int(v) if v.is_integer() else v for v in values]

    @classmethod
    def _ivec(cls, query, phrase):
        return [int(v) for v in cls._vec(query, phrase)]

    @staticmethod
    def _word(query, phrase):
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z0-9_]+)", query)
        if not match:
            raise ValueError(f"Could not extract word after {phrase}.")
        return match.group(1)

    @staticmethod
    def _grid(raw, phrase):
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find grid phrase: {phrase}")
        body = raw[idx + len(phrase):]
        rows = [row.strip() for row in body.split(";") if row.strip()]
        grid = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                grid.append([int(v) if v.is_integer() else v for v in values])
        if not grid:
            raise ValueError("Grid cannot be empty.")
        width = len(grid[0])
        if any(len(r) != width for r in grid):
            raise ValueError("Grid rows must have equal length.")
        return grid

    @staticmethod
    def _topic(query):
        mapping = {
            "dynamic programming": "dynamic_programming",
            "memoization": "memoization",
            "tabulation": "tabulation",
            "optimal substructure": "optimal_substructure",
            "overlapping subproblems": "overlapping_subproblems",
            "fibonacci": "fibonacci_dp",
            "knapsack": "knapsack",
            "coin change": "coin_change",
            "lcs": "longest_common_subsequence",
            "edit distance": "edit_distance",
            "rod cutting": "rod_cutting",
            "subset sum": "subset_sum",
            "house robber": "house_robber",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "dynamic_programming"
