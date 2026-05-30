"""Matplotlib plots for N-body simulations (headless / Agg).

Every function returns a `matplotlib.figure.Figure` so the same code works in
CI, a REST server, or the Streamlit dashboard. Use `math_agent.viz.plots.save_figure`
to write any figure to disk.
"""

from __future__ import annotations

from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..applied.nbody import SimulationResult  # noqa: E402

_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def _scale(result: SimulationResult) -> tuple[float, str]:
    """Pick a sensible length unit from the trajectory magnitude."""
    span = float(np.max(np.abs(result.positions)))
    if span > 1e10:
        return 1.495978707e11, "AU"
    if span > 1e6:
        return 1.0e3, "km"
    return 1.0, "units"


def plot_trajectories_2d(result: SimulationResult, title: str = "N-body trajectories") -> "plt.Figure":
    """2D trajectories of every body."""
    scale, unit = _scale(result)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for i in range(result.num_bodies):
        path = result.body_path(i) / scale
        color = _COLORS[i % len(_COLORS)]
        ax.plot(path[:, 0], path[:, 1], lw=1.1, color=color, label=result.names[i])
        ax.plot(path[-1, 0], path[-1, 1], "o", color=color, ms=6)
    ax.set_aspect("equal", "box")
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_trajectories_3d(result: SimulationResult, title: str = "N-body trajectories (3D)") -> "plt.Figure":
    """3D trajectories (falls back gracefully for 2D data by adding a z=0 plane)."""
    scale, unit = _scale(result)
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    for i in range(result.num_bodies):
        path = result.body_path(i) / scale
        z = path[:, 2] if result.dimensions >= 3 else np.zeros(path.shape[0])
        color = _COLORS[i % len(_COLORS)]
        ax.plot(path[:, 0], path[:, 1], z, lw=1.0, color=color, label=result.names[i])
        ax.scatter(path[-1, 0], path[-1, 1], z[-1], color=color, s=30)
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    ax.set_zlabel(f"z ({unit})")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_energy_conservation(result: SimulationResult, title: str = "Energy conservation") -> "plt.Figure":
    """Total mechanical energy over time (a flat line means a healthy integrator)."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    days = result.times / 86400.0
    ax.plot(days, result.energy, color="#d62728")
    ax.set_xlabel("time (days)")
    ax.set_ylabel("total energy (J)")
    ax.set_title(f"{title} — drift {result.energy_drift:.2e}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_separation(result: SimulationResult, i: int, j: int, title: Optional[str] = None) -> "plt.Figure":
    """Distance between two bodies versus time."""
    scale, unit = _scale(result)
    sep = result.separation(i, j) / scale
    days = result.times / 86400.0
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(days, sep, color="#1f77b4")
    ax.set_xlabel("time (days)")
    ax.set_ylabel(f"separation ({unit})")
    ax.set_title(title or f"{result.names[i]}–{result.names[j]} separation")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_overview(result: SimulationResult, title: str = "N-body overview") -> "plt.Figure":
    """Dashboard: trajectories + energy + first-pair separation in one figure."""
    scale, unit = _scale(result)
    fig = plt.figure(figsize=(11, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    for i in range(result.num_bodies):
        path = result.body_path(i) / scale
        color = _COLORS[i % len(_COLORS)]
        ax1.plot(path[:, 0], path[:, 1], lw=1.0, color=color, label=result.names[i])
        ax1.plot(path[-1, 0], path[-1, 1], "o", color=color, ms=5)
    ax1.set_aspect("equal", "box")
    ax1.set_xlabel(f"x ({unit})")
    ax1.set_ylabel(f"y ({unit})")
    ax1.set_title("Trajectories")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(result.times / 86400.0, result.energy, color="#d62728")
    ax2.set_title("Total energy")
    ax2.set_xlabel("days")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 4)
    ax3.plot(result.times / 86400.0, result.separation(0, 1) / scale, color="#1f77b4")
    ax3.set_title(f"{result.names[0]}–{result.names[1]} separation ({unit})")
    ax3.set_xlabel("days")
    ax3.grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    return fig
