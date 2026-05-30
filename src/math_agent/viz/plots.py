"""Matplotlib plotting for trajectories, orbits and functions.

Uses the non-interactive 'Agg' backend so it runs headless (CI, servers,
Streamlit). Every function returns a `matplotlib.figure.Figure`.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..applied.orbit_propagator import OrbitState  # noqa: E402


def plot_orbit(state: OrbitState, body_radius: float, title: str = "Orbit") -> "plt.Figure":
    """Plot a propagated 2D orbit with the central body."""
    fig, ax = plt.subplots(figsize=(6, 6))
    pos_km = state.positions / 1000.0
    ax.plot(pos_km[:, 0], pos_km[:, 1], lw=1.2, color="#1f77b4", label="trajectory")
    ax.plot(pos_km[0, 0], pos_km[0, 1], "go", label="start")

    body = plt.Circle((0, 0), body_radius / 1000.0, color="#8c564b", alpha=0.6, label="body")
    ax.add_patch(body)

    ax.set_aspect("equal", "box")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_energy_drift(state: OrbitState, title: str = "Energy conservation") -> "plt.Figure":
    """Plot specific orbital energy over time (flat line = good integrator)."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(state.times / 60.0, state.energy, color="#d62728")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("specific energy (J/kg)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_trajectory_2d(points: Sequence[Tuple[float, float]], title: str = "Trajectory") -> "plt.Figure":
    """Generic 2D trajectory plot (e.g. projectile path)."""
    arr = np.array(points, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(arr[:, 0], arr[:, 1], color="#2ca02c")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_solver_comparison(
    series: List[Tuple[str, Sequence[Tuple[float, float]]]],
    title: str = "Numerical solver comparison",
) -> "plt.Figure":
    """Overlay several (t, y) solver outputs to compare accuracy."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, data in series:
        arr = np.array(data, dtype=float)
        ax.plot(arr[:, 0], arr[:, 1], label=label, lw=1.4)
    ax.set_xlabel("t")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def save_figure(fig: "plt.Figure", path: str) -> str:
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
