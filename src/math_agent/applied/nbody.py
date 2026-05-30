"""N-body gravitational simulator using velocity-Verlet integration.

Extends the single-body Verlet propagator to an arbitrary number of mutually
attracting masses in 2D/3D. Velocity-Verlet is symplectic, so total mechanical
energy stays bounded over long integrations — the property that makes it the
workhorse for orbital and molecular dynamics.

Includes four preset systems:
  * earth_moon            — two-body Earth + Moon
  * sun_earth_moon        — hierarchical three-body
  * earth_moon_satellite  — Earth + Moon + an LEO (ISS-class) satellite
  * figure_eight          — Chenciner-Montgomery equal-mass choreography
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

# Universal gravitational constant (m^3 kg^-1 s^-2).
G = 6.67430e-11

# Handy astronomical constants (SI).
M_SUN = 1.98892e30
M_EARTH = 5.97219e24
M_MOON = 7.342e22
EARTH_MOON_DIST = 3.844e8
AU = 1.495978707e11
EARTH_RADIUS = 6.371e6


@dataclass
class Body:
    """A point mass with a name, mass, position and velocity vectors."""

    name: str
    mass: float
    position: Sequence[float]
    velocity: Sequence[float]


@dataclass
class SimulationResult:
    """Time history of an N-body integration."""

    times: np.ndarray              # (T,)
    positions: np.ndarray          # (T, N, D)
    velocities: np.ndarray         # (T, N, D)
    energy: np.ndarray             # (T,) total mechanical energy
    names: List[str] = field(default_factory=list)

    @property
    def num_bodies(self) -> int:
        return self.positions.shape[1]

    @property
    def dimensions(self) -> int:
        return self.positions.shape[2]

    def body_path(self, index: int) -> np.ndarray:
        """Trajectory of one body as an (T, D) array."""
        return self.positions[:, index, :]

    def separation(self, i: int, j: int) -> np.ndarray:
        """Distance between bodies i and j over time, shape (T,)."""
        return np.linalg.norm(self.positions[:, i, :] - self.positions[:, j, :], axis=1)

    @property
    def energy_drift(self) -> float:
        """Relative drift in total energy across the run (0 == perfect)."""
        e0 = self.energy[0]
        if e0 == 0:
            return float(np.max(np.abs(self.energy - e0)))
        return float(np.max(np.abs((self.energy - e0) / e0)))

    def as_dict(self) -> dict:
        return {
            "bodies": self.names,
            "steps": int(self.times.size),
            "dimensions": self.dimensions,
            "duration_s": float(self.times[-1]),
            "energy_drift": self.energy_drift,
        }


class NBodySimulator:
    """Velocity-Verlet integrator for a system of gravitating bodies."""

    def __init__(self, bodies: Sequence[Body], g: float = G, softening: float = 0.0):
        if len(bodies) < 2:
            raise ValueError("Need at least two bodies for an N-body simulation.")
        self.g = g
        self.softening = softening
        self.names = [b.name for b in bodies]
        self.masses = np.array([b.mass for b in bodies], dtype=float)
        self._initial_positions = np.array([b.position for b in bodies], dtype=float)
        self._initial_velocities = np.array([b.velocity for b in bodies], dtype=float)
        if self._initial_positions.shape != self._initial_velocities.shape:
            raise ValueError("Position and velocity dimensions must match.")

    def _accelerations(self, positions: np.ndarray) -> np.ndarray:
        """Pairwise gravitational accelerations, shape (N, D)."""
        n = positions.shape[0]
        acc = np.zeros_like(positions)
        eps2 = self.softening ** 2
        for i in range(n):
            diff = positions - positions[i]          # (N, D)
            dist2 = np.sum(diff * diff, axis=1) + eps2
            dist2[i] = np.inf                         # skip self-interaction
            inv_r3 = dist2 ** -1.5
            acc[i] = self.g * np.sum((diff.T * (self.masses * inv_r3)).T, axis=0)
        return acc

    def _total_energy(self, positions: np.ndarray, velocities: np.ndarray) -> float:
        kinetic = 0.5 * np.sum(self.masses * np.sum(velocities ** 2, axis=1))
        potential = 0.0
        n = positions.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                r = np.linalg.norm(positions[i] - positions[j])
                if r > 0:
                    potential -= self.g * self.masses[i] * self.masses[j] / r
        return float(kinetic + potential)

    def simulate(self, dt: float, steps: int, record_every: int = 1) -> SimulationResult:
        """Integrate the system for `steps` of size `dt` seconds.

        `record_every` thins the stored history to keep memory reasonable on
        long runs (every step is still integrated; only storage is sampled).
        """
        pos = self._initial_positions.copy()
        vel = self._initial_velocities.copy()
        acc = self._accelerations(pos)

        recorded = list(range(0, steps + 1, record_every))
        if recorded[-1] != steps:
            recorded.append(steps)
        n_rec = len(recorded)
        n, d = pos.shape

        times = np.empty(n_rec)
        positions = np.empty((n_rec, n, d))
        velocities = np.empty((n_rec, n, d))
        energy = np.empty(n_rec)

        rec_set = set(recorded)
        idx = 0
        if 0 in rec_set:
            times[idx] = 0.0
            positions[idx] = pos
            velocities[idx] = vel
            energy[idx] = self._total_energy(pos, vel)
            idx += 1

        for step in range(1, steps + 1):
            pos = pos + vel * dt + 0.5 * acc * dt * dt
            new_acc = self._accelerations(pos)
            vel = vel + 0.5 * (acc + new_acc) * dt
            acc = new_acc
            if step in rec_set:
                times[idx] = step * dt
                positions[idx] = pos
                velocities[idx] = vel
                energy[idx] = self._total_energy(pos, vel)
                idx += 1

        return SimulationResult(
            times=times, positions=positions, velocities=velocities,
            energy=energy, names=list(self.names),
        )


# --------------------------------------------------------------------------- #
# Preset systems
# --------------------------------------------------------------------------- #

def _circular_velocity(central_mass: float, radius: float, g: float = G) -> float:
    return float(np.sqrt(g * central_mass / radius))


def earth_moon() -> NBodySimulator:
    """Earth-Moon two-body system, barycentric, in 2D."""
    r = EARTH_MOON_DIST
    total = M_EARTH + M_MOON
    # Place barycenter at origin.
    earth_x = -r * M_MOON / total
    moon_x = r * M_EARTH / total
    v_moon = _circular_velocity(total, r) * M_EARTH / total
    v_earth = _circular_velocity(total, r) * M_MOON / total
    bodies = [
        Body("Earth", M_EARTH, [earth_x, 0.0], [0.0, -v_earth]),
        Body("Moon", M_MOON, [moon_x, 0.0], [0.0, v_moon]),
    ]
    return NBodySimulator(bodies)


def sun_earth_moon() -> NBodySimulator:
    """Hierarchical Sun-Earth-Moon system in 2D (heliocentric frame)."""
    v_earth = _circular_velocity(M_SUN, AU)
    v_moon_rel = _circular_velocity(M_EARTH, EARTH_MOON_DIST)
    bodies = [
        Body("Sun", M_SUN, [0.0, 0.0], [0.0, 0.0]),
        Body("Earth", M_EARTH, [AU, 0.0], [0.0, v_earth]),
        Body("Moon", M_MOON, [AU + EARTH_MOON_DIST, 0.0], [0.0, v_earth + v_moon_rel]),
    ]
    return NBodySimulator(bodies)


def earth_moon_satellite(altitude: float = 4.0e5) -> NBodySimulator:
    """Earth + Moon + an LEO (ISS-class) satellite in 2D."""
    r = EARTH_MOON_DIST
    total = M_EARTH + M_MOON
    v_moon = _circular_velocity(total, r)
    sat_r = EARTH_RADIUS + altitude
    v_sat = _circular_velocity(M_EARTH, sat_r)
    bodies = [
        Body("Earth", M_EARTH, [0.0, 0.0], [0.0, 0.0]),
        Body("Moon", M_MOON, [r, 0.0], [0.0, v_moon]),
        Body("Satellite", 420000.0, [sat_r, 0.0], [0.0, v_sat]),
    ]
    return NBodySimulator(bodies)


def figure_eight() -> NBodySimulator:
    """Chenciner-Montgomery equal-mass figure-eight choreography.

    Dimensionless units with G = 1 and unit masses. The three bodies chase one
    another around a single figure-eight curve — a famous stable 3-body solution.
    """
    x1, y1 = 0.97000436, -0.24308753
    vx, vy = 0.93240737, 0.86473146  # velocity of the central body
    bodies = [
        Body("A", 1.0, [x1, y1], [vx / 2, vy / 2]),
        Body("B", 1.0, [-x1, -y1], [vx / 2, vy / 2]),
        Body("C", 1.0, [0.0, 0.0], [-vx, -vy]),
    ]
    return NBodySimulator(bodies, g=1.0)


PRESETS = {
    "earth_moon": earth_moon,
    "sun_earth_moon": sun_earth_moon,
    "earth_moon_satellite": earth_moon_satellite,
    "figure_eight": figure_eight,
}


def load_preset(name: str) -> NBodySimulator:
    """Instantiate a preset system by name."""
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Choose from {sorted(PRESETS)}.")
    return PRESETS[name]()
