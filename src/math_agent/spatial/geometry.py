"""Geometry: distances, angles, areas in 2D/3D."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Point = Sequence[float]


class Geometry:
    """Euclidean geometry helpers."""

    def distance(self, p1: Point, p2: Point) -> float:
        return math.dist(p1, p2)

    def angle_between(self, v1: Point, v2: Point) -> float:
        """Angle in radians between two vectors."""
        dot = sum(a * b for a, b in zip(v1, v2))
        n1 = math.sqrt(sum(a * a for a in v1))
        n2 = math.sqrt(sum(b * b for b in v2))
        if n1 == 0 or n2 == 0:
            raise ValueError("Zero-length vector has no defined angle.")
        cosine = max(-1.0, min(1.0, dot / (n1 * n2)))
        return math.acos(cosine)

    def polygon_area(self, vertices: List[Point]) -> float:
        """Area of a simple polygon via the shoelace formula (2D)."""
        n = len(vertices)
        if n < 3:
            raise ValueError("A polygon needs at least 3 vertices.")
        area = 0.0
        for i in range(n):
            x1, y1 = vertices[i]
            x2, y2 = vertices[(i + 1) % n]
            area += x1 * y2 - x2 * y1
        return abs(area) / 2.0

    def triangle_area(self, a: Point, b: Point, c: Point) -> float:
        return self.polygon_area([a, b, c])

    def circle(self, radius: float) -> Tuple[float, float]:
        """Return (circumference, area) of a circle."""
        return (2 * math.pi * radius, math.pi * radius * radius)

    def sphere(self, radius: float) -> Tuple[float, float]:
        """Return (surface_area, volume) of a sphere."""
        return (4 * math.pi * radius ** 2, (4 / 3) * math.pi * radius ** 3)
