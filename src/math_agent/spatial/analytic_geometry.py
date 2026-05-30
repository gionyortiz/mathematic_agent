"""Analytic geometry: conics, coordinate transforms, 3D trajectories.

This was Katherine Johnson's specialty — mapping spacecraft paths through space.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class AnalyticGeometry:
    """Coordinate geometry, conic sections and trajectory modeling."""

    def conic_classify(self, a: float, b: float, c: float) -> str:
        """Classify a conic Ax^2 + Bxy + Cy^2 + ... by its discriminant B^2 - 4AC."""
        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            return "ellipse" if a != c or b != 0 else "circle"
        if discriminant == 0:
            return "parabola"
        return "hyperbola"

    def line_intersection(
        self, line1: Tuple[float, float, float], line2: Tuple[float, float, float]
    ) -> Optional[Tuple[float, float]]:
        """Intersect two lines given as (a, b, c) for a*x + b*y = c."""
        a1, b1, c1 = line1
        a2, b2, c2 = line2
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-12:
            return None  # Parallel or coincident.
        x = (c1 * b2 - c2 * b1) / det
        y = (a1 * c2 - a2 * c1) / det
        return (x, y)

    def rotate_2d(self, point: Sequence[float], angle_rad: float) -> Tuple[float, float]:
        """Rotate a 2D point about the origin."""
        x, y = point
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        return (x * cos_a - y * sin_a, x * sin_a + y * cos_a)

    def trajectory_3d(
        self,
        position: Sequence[float],
        velocity: Sequence[float],
        acceleration: Sequence[float],
        duration: float,
        steps: int = 100,
    ) -> List[Dict[str, List[float]]]:
        """Compute a parabolic 3D trajectory under constant acceleration.

        Models projectile / ballistic paths: r(t) = r0 + v0*t + 0.5*a*t^2.
        """
        r0 = np.array(position, dtype=float)
        v0 = np.array(velocity, dtype=float)
        acc = np.array(acceleration, dtype=float)
        times = np.linspace(0.0, duration, steps)
        path = []
        for t in times:
            r = r0 + v0 * t + 0.5 * acc * t * t
            v = v0 + acc * t
            path.append({"t": float(t), "position": r.tolist(), "velocity": v.tolist()})
        return path

    def ellipse_point(self, a: float, b: float, theta: float) -> Tuple[float, float]:
        """Point on an ellipse with semi-axes a, b at parameter theta."""
        return (a * math.cos(theta), b * math.sin(theta))
