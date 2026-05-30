"""Tests for the Phase 2 N-body Verlet simulator."""

import numpy as np
import pytest

from math_agent import MathAgent
from math_agent.applied import nbody
from math_agent.applied.nbody import (
    Body,
    NBodySimulator,
    earth_moon,
    figure_eight,
    load_preset,
)


class TestConstruction:
    def test_requires_two_bodies(self):
        with pytest.raises(ValueError):
            NBodySimulator([Body("solo", 1.0, [0, 0], [0, 0])])

    def test_preset_names(self):
        assert set(nbody.PRESETS) == {
            "earth_moon",
            "sun_earth_moon",
            "earth_moon_satellite",
            "figure_eight",
        }

    def test_load_unknown_preset(self):
        with pytest.raises(KeyError):
            load_preset("black_hole")


class TestEnergyConservation:
    def test_earth_moon_energy_bounded(self):
        sim = earth_moon()
        result = sim.simulate(dt=60.0, steps=2000, record_every=20)
        # Symplectic integrator: relative energy drift stays small.
        assert result.energy_drift < 5e-3

    def test_figure_eight_energy_bounded(self):
        sim = figure_eight()
        result = sim.simulate(dt=1e-3, steps=6280, record_every=20)
        assert result.energy_drift < 1e-2


class TestKeplerPeriod:
    def test_moon_returns_near_start(self):
        """After ~one lunar period the Moon should be near its start position."""
        sim = earth_moon()
        # Lunar sidereal period ~27.32 days.
        period = 27.32 * 86400.0
        steps = 4000
        dt = period / steps
        result = sim.simulate(dt=dt, steps=steps, record_every=50)
        start = result.body_path(1)[0]
        end = result.body_path(1)[-1]
        sep = np.linalg.norm(end - start)
        # Within 8% of the Earth-Moon distance after one full period.
        assert sep < 0.08 * nbody.EARTH_MOON_DIST


class TestSatelliteBounded:
    def test_satellite_stays_in_leo(self):
        sim = load_preset("earth_moon_satellite")
        result = sim.simulate(dt=5.0, steps=2000, record_every=10)
        earth = result.body_path(0)
        sat = result.body_path(2)
        radius = np.linalg.norm(sat - earth, axis=1)
        # Satellite radius should stay within a tight LEO band.
        assert radius.min() > nbody.EARTH_RADIUS
        assert radius.max() < nbody.EARTH_RADIUS + 1.0e6


class TestFigureEight:
    def test_choreography_stays_bounded(self):
        sim = figure_eight()
        result = sim.simulate(dt=1e-3, steps=6280, record_every=10)
        # All three bodies trace a compact figure-eight (order-unity extent).
        assert np.max(np.abs(result.positions)) < 2.0

    def test_center_of_mass_is_stationary(self):
        sim = figure_eight()
        result = sim.simulate(dt=1e-3, steps=3000, record_every=10)
        masses = sim.masses[:, None]
        com = np.sum(result.positions * masses, axis=1) / masses.sum()
        assert np.max(np.abs(com)) < 1e-2


class TestResultApi:
    def test_summary_keys(self):
        result = earth_moon().simulate(dt=60.0, steps=200, record_every=10)
        summary = result.as_dict()
        assert {"bodies", "steps", "dimensions", "duration_s", "energy_drift"} <= summary.keys()
        assert summary["dimensions"] == 2

    def test_separation_symmetry(self):
        result = earth_moon().simulate(dt=60.0, steps=100, record_every=10)
        assert np.allclose(result.separation(0, 1), result.separation(1, 0))


class TestAgentIntegration:
    def test_agent_loads_system(self):
        agent = MathAgent()
        sim = agent.load_system("earth_moon")
        assert isinstance(sim, NBodySimulator)
        result = sim.simulate(dt=60.0, steps=100, record_every=10)
        assert result.num_bodies == 2


class TestPlots:
    def test_plot_functions_return_figures(self):
        from math_agent.viz import nbody_plots

        result = earth_moon().simulate(dt=60.0, steps=200, record_every=10)
        assert nbody_plots.plot_trajectories_2d(result) is not None
        assert nbody_plots.plot_trajectories_3d(result) is not None
        assert nbody_plots.plot_energy_conservation(result) is not None
        assert nbody_plots.plot_separation(result, 0, 1) is not None
        assert nbody_plots.plot_overview(result) is not None
