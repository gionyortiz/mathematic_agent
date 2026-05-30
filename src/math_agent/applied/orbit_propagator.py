"""Numerical orbit propagation using velocity-Verlet integration.

Where `orbital_mechanics.py` gives closed-form two-body relations, this module
*propagates* an orbit step-by-step under Newtonian gravity, producing the full
position/velocity history — the kind of numerical integration NASA used to verify
trajectories. Velocity-Verlet is symplectic, so orbital energy stays stable over
many revolutions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .orbital_mechanics import EARTH_MU, EARTH_RADIUS


@dataclass
class OrbitState:
    """The result of propagating an orbit."""

    times: np.ndarray
    positions: np.ndarray  # shape (N, 2), meters
    velocities: np.ndarray  # shape (N, 2), m/s
    energy: np.ndarray  # specific orbital energy per step (J/kg)

    @property
    def apoapsis(self) -> float:
        return float(np.max(np.linalg.norm(self.positions, axis=1)))

    @property
    def periapsis(self) -> float:
        return float(np.min(np.linalg.norm(self.positions, axis=1)))

    def as_dict(self) -> dict:
        return {
            "steps": int(self.times.size),
            "apoapsis_m": self.apoapsis,
            "periapsis_m": self.periapsis,
            "energy_drift": float(abs(self.energy[-1] - self.energy[0])),
        }


@dataclass
class OrbitPropagator:
    """Propagate a 2D orbit about a central body via velocity-Verlet."""

    mu: float = EARTH_MU
    radius: float = EARTH_RADIUS

    def _acceleration(self, position: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(position)
        if r == 0:
            raise ValueError("Position coincides with the central body center.")
        return -self.mu * position / r ** 3

    def _specific_energy(self, position: np.ndarray, velocity: np.ndarray) -> float:
        r = np.linalg.norm(position)
        v = np.linalg.norm(velocity)
        return 0.5 * v * v - self.mu / r

    def propagate(
        self,
        position: Tuple[float, float],
        velocity: Tuple[float, float],
        dt: float,
        steps: int,
    ) -> OrbitState:
        """Integrate from an initial state for `steps` of size `dt` seconds."""
        pos = np.array(position, dtype=float)
        vel = np.array(velocity, dtype=float)
        acc = self._acceleration(pos)

        times = np.empty(steps + 1)
        positions = np.empty((steps + 1, 2))
        velocities = np.empty((steps + 1, 2))
        energy = np.empty(steps + 1)

        times[0] = 0.0
        positions[0] = pos
        velocities[0] = vel
        energy[0] = self._specific_energy(pos, vel)

        for i in range(1, steps + 1):
            pos = pos + vel * dt + 0.5 * acc * dt * dt
            new_acc = self._acceleration(pos)
            vel = vel + 0.5 * (acc + new_acc) * dt
            acc = new_acc

            times[i] = i * dt
            positions[i] = pos
            velocities[i] = vel
            energy[i] = self._specific_energy(pos, vel)

        return OrbitState(times=times, positions=positions, velocities=velocities, energy=energy)

    def circular_orbit(self, altitude: float, dt: float = 10.0, steps: int = 600) -> OrbitState:
        """Convenience: propagate a circular orbit at a given altitude."""
        r = self.radius + altitude
        v = float(np.sqrt(self.mu / r))
        return self.propagate(position=(r, 0.0), velocity=(0.0, v), dt=dt, steps=steps)
