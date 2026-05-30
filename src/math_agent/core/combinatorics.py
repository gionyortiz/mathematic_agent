"""Combinatorics: counting, arrangements, partitions."""

from __future__ import annotations

import math
from typing import Iterable, List, Tuple
from itertools import combinations as _combinations
from itertools import permutations as _permutations

import sympy as sp


class Combinatorics:
    """Counting principles and enumeration."""

    def factorial(self, n: int) -> int:
        return math.factorial(n)

    def permutations_count(self, n: int, r: int) -> int:
        """Number of ordered arrangements P(n, r)."""
        return math.perm(n, r)

    def combinations_count(self, n: int, r: int) -> int:
        """Number of unordered selections C(n, r)."""
        return math.comb(n, r)

    def list_permutations(self, items: Iterable, r: int | None = None) -> List[Tuple]:
        return list(_permutations(items, r))

    def list_combinations(self, items: Iterable, r: int) -> List[Tuple]:
        return list(_combinations(items, r))

    def partitions(self, n: int) -> int:
        """Number of integer partitions of n."""
        return int(sp.npartitions(n))

    def binomial(self, n: int, k: int) -> int:
        return int(sp.binomial(n, k))
