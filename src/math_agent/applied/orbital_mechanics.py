"""Orbital mechanics: the 'Katherine Johnson' brain.

Implements Kepler/Newton two-body relations used to plan launches, transfers and
reentry. Constants default to Earth but can be overridden for any central body.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

# Standard gravitational parameter mu = G*M (m^3 / s^2).
EARTH_MU = 3.986004418e14
EARTH_RADIUS = 6.371e6  # meters


@dataclass
class Body:
    mu: float = EARTH_MU
    radius: float = EARTH_RADIUS


class OrbitalMechanics:
    """Two-body orbital calculations."""

    def __init__(self, body: Body | None = None) -> None:
        self.body = body or Body()

    def orbital_velocity(self, radius: float) -> float:
        """Circular orbital speed at a given orbital radius (from body center)."""
        return math.sqrt(self.body.mu / radius)

    def orbital_period(self, semi_major_axis: float) -> float:
        """Kepler's third law: T = 2*pi*sqrt(a^3 / mu)."""
        return 2 * math.pi * math.sqrt(semi_major_axis ** 3 / self.body.mu)

    def escape_velocity(self, radius: float) -> float:
        """Speed needed to escape the body's gravity from a given radius."""
        return math.sqrt(2 * self.body.mu / radius)

    def vis_viva(self, radius: float, semi_major_axis: float) -> float:
        """Orbital speed at radius r on an orbit of semi-major axis a."""
        return math.sqrt(self.body.mu * (2 / radius - 1 / semi_major_axis))

    def hohmann_transfer(self, r1: float, r2: float) -> Dict[str, float]:
        """Minimum-energy transfer between two circular orbits.

        Returns the two burns (delta-v) and the transfer time.
        """
        mu = self.body.mu
        a_transfer = (r1 + r2) / 2.0
        v1 = math.sqrt(mu / r1)
        v2 = math.sqrt(mu / r2)
        v_peri = self.vis_viva(r1, a_transfer)
        v_apo = self.vis_viva(r2, a_transfer)
        dv1 = abs(v_peri - v1)
        dv2 = abs(v2 - v_apo)
        transfer_time = math.pi * math.sqrt(a_transfer ** 3 / mu)
        return {
            "delta_v1": dv1,
            "delta_v2": dv2,
            "total_delta_v": dv1 + dv2,
            "transfer_time_s": transfer_time,
        }

    def reentry_angle(self, velocity: float, altitude: float, flight_path_angle_deg: float) -> Dict[str, float]:
        """Summarize reentry conditions for a capsule.

        Provides the orbital energy and a simple ballistic estimate of horizontal
        and vertical velocity components at the entry interface.
        """
        r = self.body.radius + altitude
        gamma = math.radians(flight_path_angle_deg)
        specific_energy = velocity ** 2 / 2 - self.body.mu / r
        return {
            "horizontal_velocity": velocity * math.cos(gamma),
            "vertical_velocity": velocity * math.sin(gamma),
            "specific_orbital_energy": specific_energy,
            "flight_path_angle_deg": flight_path_angle_deg,
        }

    def launch_window_phase_angle(self, r_target: float, r_park: float) -> float:
        """Required phase angle (degrees) between chaser and target for a Hohmann rendezvous."""
        a_transfer = (r_park + r_target) / 2.0
        transfer_time = math.pi * math.sqrt(a_transfer ** 3 / self.body.mu)
        target_period = self.orbital_period(r_target)
        target_sweep = 360.0 * (transfer_time / target_period)
        return 180.0 - target_sweep
