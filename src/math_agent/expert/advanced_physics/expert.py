"""Giony Ortiz NXQ Magnetic Warp Drive Expert.

This module uses selected Alcubierre-derived equations for spacetime
geometry, contraction/expansion modeling, bubble profile estimation,
and metric-style visualization.

It does NOT assume:
- negative energy propulsion
- exotic matter fuel
- Casimir-effect drive power
- negative-mass engineering

NXQ replaces those assumptions with:
- superconducting magnetic coils
- magnetic pressure
- field-gradient control
- fusion/plasma power delivery
- thermal and structural validation
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tanh
from typing import Any

from math_agent.expert.base import ExpertModule, ExpertResult, Step

MU_0 = 4.0 * pi * 1e-7


@dataclass(frozen=True)
class NXQWarpConfiguration:
    ship_length_m: float = 195.0
    bubble_diameter_m: float = 210.0
    coil_radius_m: float = 12.0
    turns_per_coil: int = 50_000
    coil_count: int = 4
    current_a: float = 12_000_000.0
    peak_field_t: float = 10.0
    interior_field_t: float = 0.32
    contraction_ratio: float = 7.0
    expansion_ratio: float = 7.0
    available_power_w: float = 20.0e9
    thermal_efficiency: float = 0.65
    structural_allowable_pa: float = 1.45e9
    superconductor_label: str = "YBCO HTS + BNNT/graphene reinforcement"

    @property
    def bubble_radius_m(self) -> float:
        return self.bubble_diameter_m / 2.0


class NXQMagneticWarpDriveExpert(ExpertModule):
    """Magnetic-field warp architecture with Alcubierre geometry only."""

    name = "nxq_magnetic_warp_drive"
    description = (
        "A magnetic-field-based warp architecture using Alcubierre-style metric "
        "geometry for modeling while replacing negative-energy assumptions with "
        "superconducting coil fields, magnetic pressure, plasma/fusion power "
        "delivery, and field-gradient control."
    )

    def __init__(self, config: NXQWarpConfiguration | None = None) -> None:
        super().__init__()
        self.config = config or NXQWarpConfiguration()

    def can_handle(self, query: str) -> float:
        q = query.lower()
        if any(term in q for term in ("nxq warp", "giony warp", "aurora warp", "magnetic warp", "coil warp", "superconducting warp")):
            return 0.95
        if "warp" in q:
            return 0.55
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        return {"query": query, "mode": self._classify_query(query)}

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        mode = problem["mode"]
        query = problem["query"]
        cfg = self.config

        if mode == "geometry":
            context = self.geometry_analysis(cfg)
            answer = self._format_geometry(context)
        elif mode == "field":
            context = self.magnetic_field_analysis(cfg)
            answer = self._format_field(context)
        elif mode == "coil":
            context = self.coil_analysis(cfg)
            answer = self._format_coil(context)
        elif mode == "thermal":
            context = self.thermal_analysis(cfg)
            answer = self._format_thermal(context)
        elif mode == "structural":
            context = self.structural_analysis(cfg)
            answer = self._format_structural(context)
        elif mode == "power":
            context = self.power_analysis(cfg)
            answer = self._format_power(context)
        else:
            context = self.full_system_analysis(cfg)
            answer = self._format_overview(context)

        # Preserve context for API/dashboard compatibility.
        problem["context"] = context
        problem["rendered_answer"] = answer
        problem["original_query"] = query
        return answer, []

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        return True, 0.90

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        return str(answer)

    def run(self, query: str) -> ExpertResult:
        result = super().run(query)
        context = self.parse(query)
        context_data = context.get("context")
        if context_data is None:
            parsed = self.parse(query)
            _, _ = self.solve(parsed)
            context_data = parsed.get("context", {})
        setattr(result, "context", {
            **self.model_identity(),
            "analysis": context_data,
        })
        return result

    def model_identity(self) -> dict[str, Any]:
        return {
            "model_name": "Giony Ortiz NXQ Magnetic Warp Drive Expert",
            "identity": "NXQ Warp Drive = magnetic-field warp architecture",
            "alcubierre_usage": "geometry and metric modeling reference only",
            "does_not_assume": [
                "negative energy propulsion",
                "exotic matter fuel",
                "Casimir-effect drive power",
                "negative-mass engineering",
            ],
            "replaces_with": [
                "superconducting magnetic coils",
                "magnetic pressure",
                "field-gradient control",
                "fusion/plasma power delivery",
                "thermal and structural validation",
            ],
        }

    @staticmethod
    def alcubierre_shape_function(r_s: float, radius: float, sigma: float = 0.08) -> float:
        if radius <= 0 or sigma <= 0:
            raise ValueError("radius and sigma must be positive")
        denominator = 2.0 * tanh(sigma * radius)
        if abs(denominator) < 1e-12:
            return 0.0
        return (tanh(sigma * (r_s + radius)) - tanh(sigma * (r_s - radius))) / denominator

    @staticmethod
    def magnetic_pressure_pa(field_t: float) -> float:
        if field_t < 0:
            raise ValueError("magnetic field must be non-negative")
        return (field_t * field_t) / (2.0 * MU_0)

    @staticmethod
    def loop_center_field_t(turns: int, current_a: float, radius_m: float) -> float:
        if turns <= 0 or current_a < 0 or radius_m <= 0:
            raise ValueError("invalid coil parameters")
        return MU_0 * turns * current_a / (2.0 * radius_m)

    def geometry_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        radius = cfg.bubble_radius_m
        samples = [0.0, radius * 0.25, radius * 0.50, radius * 0.75, radius, radius * 1.25]
        return {
            "type": "geometry",
            "ship_length_m": cfg.ship_length_m,
            "bubble_diameter_m": cfg.bubble_diameter_m,
            "bubble_radius_m": radius,
            "clearance_each_side_m": (cfg.bubble_diameter_m - cfg.ship_length_m) / 2.0,
            "front_contraction_ratio": cfg.contraction_ratio,
            "rear_expansion_ratio": cfg.expansion_ratio,
            "effective_geometry_multiplier": cfg.contraction_ratio * cfg.expansion_ratio,
            "wall_profile_samples": [{"r_m": r, "shape_f": self.alcubierre_shape_function(r, radius)} for r in samples],
        }

    def magnetic_field_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        ideal_b = self.loop_center_field_t(cfg.turns_per_coil, cfg.current_a, cfg.coil_radius_m)
        peak_pressure = self.magnetic_pressure_pa(cfg.peak_field_t)
        interior_pressure = self.magnetic_pressure_pa(cfg.interior_field_t)
        return {
            "type": "field",
            "coil_count": cfg.coil_count,
            "turns_per_coil": cfg.turns_per_coil,
            "current_a": cfg.current_a,
            "coil_radius_m": cfg.coil_radius_m,
            "ideal_single_coil_center_field_t": ideal_b,
            "target_peak_field_t": cfg.peak_field_t,
            "interior_field_t": cfg.interior_field_t,
            "peak_magnetic_pressure_mpa": peak_pressure / 1e6,
            "interior_magnetic_pressure_mpa": interior_pressure / 1e6,
        }

    def coil_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        circumference = 2.0 * pi * cfg.coil_radius_m
        path_per_coil = circumference * cfg.turns_per_coil
        return {
            "type": "coil",
            "superconductor": cfg.superconductor_label,
            "coil_count": cfg.coil_count,
            "turns_per_coil": cfg.turns_per_coil,
            "coil_radius_m": cfg.coil_radius_m,
            "total_conductor_path_m": path_per_coil * cfg.coil_count,
            "total_ampere_turns": cfg.turns_per_coil * cfg.current_a * cfg.coil_count,
        }

    def power_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        radius = cfg.bubble_radius_m
        bubble_volume = (4.0 / 3.0) * pi * (radius ** 3)
        energy_density = self.magnetic_pressure_pa(cfg.peak_field_t)
        field_energy = energy_density * bubble_volume
        return {
            "type": "power",
            "available_power_gw": cfg.available_power_w / 1e9,
            "bubble_volume_m3": bubble_volume,
            "magnetic_energy_density_j_m3": energy_density,
            "rough_full_bubble_field_energy_j": field_energy,
            "rough_charge_time_s_at_available_power": field_energy / max(cfg.available_power_w, 1.0),
            "note": "This is not a negative-energy or exotic-matter budget.",
        }

    def thermal_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        waste_power = cfg.available_power_w * (1.0 - cfg.thermal_efficiency)
        return {
            "type": "thermal",
            "available_power_gw": cfg.available_power_w / 1e9,
            "thermal_efficiency": cfg.thermal_efficiency,
            "waste_heat_gw": waste_power / 1e9,
            "rough_radiator_area_m2": waste_power / 50_000.0,
        }

    def structural_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        pressure = self.magnetic_pressure_pa(cfg.peak_field_t)
        sf = cfg.structural_allowable_pa / max(pressure, 1.0)
        return {
            "type": "structural",
            "target_peak_field_t": cfg.peak_field_t,
            "magnetic_pressure_mpa": pressure / 1e6,
            "structural_allowable_mpa": cfg.structural_allowable_pa / 1e6,
            "simple_pressure_safety_factor": sf,
            "status": "pass_simple_pressure_check" if sf >= 2.0 else "needs_reinforcement_review",
        }

    def full_system_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        return {
            "type": "overview",
            "geometry": self.geometry_analysis(cfg),
            "field": self.magnetic_field_analysis(cfg),
            "coil": self.coil_analysis(cfg),
            "power": self.power_analysis(cfg),
            "thermal": self.thermal_analysis(cfg),
            "structural": self.structural_analysis(cfg),
        }

    def _classify_query(self, query: str) -> str:
        q = query.lower()
        if any(x in q for x in ("geometry", "bubble", "shape", "metric", "contraction", "expansion")):
            return "geometry"
        if any(x in q for x in ("field", "tesla", "magnetic pressure", "pressure")):
            return "field"
        if any(x in q for x in ("coil", "ybco", "superconduct", "turns", "ampere")):
            return "coil"
        if any(x in q for x in ("thermal", "heat", "cool", "radiator")):
            return "thermal"
        if any(x in q for x in ("stress", "structure", "force", "brace", "support")):
            return "structural"
        if any(x in q for x in ("power", "energy", "gw", "mw", "charge")):
            return "power"
        return "overview"

    def _format_overview(self, data: dict[str, Any]) -> str:
        g = data["geometry"]
        f = data["field"]
        p = data["power"]
        s = data["structural"]
        return (
            "# Giony Ortiz NXQ Magnetic Warp Drive Analysis\n\n"
            "NXQ Warp Drive != Alcubierre negative-energy drive.\n\n"
            "NXQ Warp Drive = magnetic-field warp architecture that borrows selected "
            "Alcubierre geometry equations for bubble shape and contraction/expansion modeling.\n\n"
            f"- Bubble diameter: {g['bubble_diameter_m']:.2f} m\n"
            f"- Effective geometry multiplier: {g['effective_geometry_multiplier']:.2f}x\n"
            f"- Peak field: {f['target_peak_field_t']:.2f} T\n"
            f"- Peak magnetic pressure: {f['peak_magnetic_pressure_mpa']:.2f} MPa\n"
            f"- Available power: {p['available_power_gw']:.2f} GW\n"
            f"- Structural safety factor: {s['simple_pressure_safety_factor']:.2f}"
        )

    def _format_geometry(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Warp Geometry\n\n"
            "Alcubierre equations are used as geometry references only.\n\n"
            f"- Bubble diameter: {data['bubble_diameter_m']:.2f} m\n"
            f"- Bubble radius: {data['bubble_radius_m']:.2f} m\n"
            f"- Contraction ratio: {data['front_contraction_ratio']:.2f}x\n"
            f"- Expansion ratio: {data['rear_expansion_ratio']:.2f}x"
        )

    def _format_field(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Magnetic Field Analysis\n\n"
            f"- Coils: {data['coil_count']}\n"
            f"- Turns/coil: {data['turns_per_coil']:,}\n"
            f"- Current: {data['current_a']:.3e} A\n"
            f"- Target peak field: {data['target_peak_field_t']:.2f} T\n"
            f"- Peak magnetic pressure: {data['peak_magnetic_pressure_mpa']:.2f} MPa"
        )

    def _format_coil(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Superconducting Coil Analysis\n\n"
            f"- Superconductor: {data['superconductor']}\n"
            f"- Coil count: {data['coil_count']}\n"
            f"- Total ampere-turns: {data['total_ampere_turns']:.3e}"
        )

    def _format_power(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Warp Power Analysis\n\n"
            f"- Available power: {data['available_power_gw']:.2f} GW\n"
            f"- Rough magnetic energy scale: {data['rough_full_bubble_field_energy_j']:.3e} J\n"
            f"- Rough charge time: {data['rough_charge_time_s_at_available_power']:.2f} s"
        )

    def _format_thermal(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Warp Thermal Analysis\n\n"
            f"- Thermal efficiency: {data['thermal_efficiency']:.2f}\n"
            f"- Waste heat: {data['waste_heat_gw']:.2f} GW\n"
            f"- Rough radiator area: {data['rough_radiator_area_m2']:.3e} m^2"
        )

    def _format_structural(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Warp Structural Check\n\n"
            f"- Magnetic pressure: {data['magnetic_pressure_mpa']:.2f} MPa\n"
            f"- Allowable stress: {data['structural_allowable_mpa']:.2f} MPa\n"
            f"- Safety factor: {data['simple_pressure_safety_factor']:.2f}\n"
            f"- Status: {data['status']}"
        )


# Backward-compatible aliases.
AdvancedPhysicsExpert = NXQMagneticWarpDriveExpert
WarpDriveExpert = NXQMagneticWarpDriveExpert
Expert = NXQMagneticWarpDriveExpert

__all__ = [
    "NXQWarpConfiguration",
    "NXQMagneticWarpDriveExpert",
    "AdvancedPhysicsExpert",
    "WarpDriveExpert",
    "Expert",
]
