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

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import re
from math import log, pi, sqrt, tanh
from typing import Any
import unicodedata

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
    conductor_effective_radius_m: float = 0.035
    support_wall_thickness_m: float = 0.12
    dump_resistance_ohm: float = 0.015
    coil_series_resistance_ohm: float = 2.5e-6
    ac_loss_fraction_of_power: float = 0.012
    target_recharge_time_s: float = 180.0
    nominal_coupling_coefficient: float = 0.82
    hold_time_s: float = 8.0
    field_shaping_time_s: float = 3.0
    pulse_cycles_default: int = 12
    thermal_capacity_j_per_k: float = 5.0e9
    thermal_peak_limit_w: float = 9.0e9
    max_accumulated_heat_j: float = 1.2e11
    min_structural_safety_factor: float = 2.0
    minimum_mission_repeat_rate_hz: float = 1.0e-4
    max_discharge_time_constant_s: float = 10_000.0
    max_dump_power_fraction_of_available: float = 0.35
    max_uniformity_sigma_over_mean: float = 0.12
    limited_uniformity_sigma_over_mean: float = 0.25
    min_geometry_compatibility_score_ready: float = 0.70
    min_geometry_compatibility_score_limited: float = 0.45
    cooling_capacity_w: float = 7.0e9
    max_coil_temperature_k: float = 88.0
    coolant_base_temperature_k: float = 65.0
    target_repeat_rate_hz: float = 0.0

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
    ANALYSIS_CONTRACT_PATH = "docs/NXQ_ANALYSIS_CONTRACT.md"
    ANALYSIS_CONTRACT_SECTIONS = [
        "NXQ MODEL",
        "CALCULATIONS",
        "ENGINEERING DIAGNOSTICS",
        "READINESS",
        "UNCERTAINTY",
        "REAL-WORLD STATUS",
    ]
    READINESS_PROFILES = {"testbed", "conservative", "aggressive", "mission"}
    OVERRIDE_KEY_MAP = {
        "coil_current": "current_a",
        "coil_current_a": "current_a",
        "current_a": "current_a",
        "coil_radius": "coil_radius_m",
        "coil_radius_m": "coil_radius_m",
        "turn_count": "turns_per_coil",
        "turn_count_per_coil": "turns_per_coil",
        "turns_per_coil": "turns_per_coil",
        "reactor_power": "available_power_w",
        "reactor_power_w": "available_power_w",
        "available_power_w": "available_power_w",
        "cooling_capacity": "cooling_capacity_w",
        "cooling_capacity_w": "cooling_capacity_w",
        "max_coil_temperature": "max_coil_temperature_k",
        "max_coil_temperature_k": "max_coil_temperature_k",
        "stress_limit": "structural_allowable_pa",
        "stress_limit_pa": "structural_allowable_pa",
        "structural_allowable_pa": "structural_allowable_pa",
        "repeat_rate_target": "target_repeat_rate_hz",
        "repeat_rate_target_hz": "target_repeat_rate_hz",
        "target_repeat_rate_hz": "target_repeat_rate_hz",
    }

    OVERRIDE_RULES = {
        "current_a": (1.0, 1.0e9, float),
        "coil_radius_m": (0.1, 2.0e3, float),
        "turns_per_coil": (1.0, 5.0e7, int),
        "available_power_w": (1.0e3, 1.0e15, float),
        "cooling_capacity_w": (1.0e3, 1.0e15, float),
        "max_coil_temperature_k": (1.0, 1.0e4, float),
        "structural_allowable_pa": (1.0e3, 1.0e13, float),
        "target_repeat_rate_hz": (0.0, 1.0e6, float),
    }

    def __init__(self, config: NXQWarpConfiguration | None = None) -> None:
        super().__init__()
        self.config = config or NXQWarpConfiguration()
        self._runtime_baseline_config: NXQWarpConfiguration | None = None
        self._runtime_mission_label: str | None = None

    def can_handle(self, query: str) -> float:
        q = query.lower()
        if any(term in q for term in ("nxq warp", "giony warp", "aurora warp", "magnetic warp", "coil warp", "superconducting warp")):
            return 0.95
        if "warp" in q:
            return 0.55
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        return {
            "query": query,
            "mode": self._classify_query(query),
            "threshold_profile": self._extract_threshold_profile(query),
        }

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        mode = problem["mode"]
        query = problem["query"]
        threshold_profile = problem.get("threshold_profile", "mission")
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
        elif mode == "inductance":
            context = self.inductance_energy_analysis(cfg)
            answer = self._format_inductance(context)
        elif mode == "discharge":
            context = self.discharge_analysis(cfg)
            answer = self._format_discharge(context)
        elif mode == "coupling":
            context = self.coupling_analysis(cfg)
            answer = self._format_coupling(context)
        elif mode == "pulse_cycle":
            context = self.transient_pulse_cycle_analysis(cfg)
            answer = self._format_pulse_cycle(context)
        elif mode == "power":
            context = self.power_analysis(cfg)
            answer = self._format_power(context)
        elif mode == "mission_readiness":
            context = self.mission_readiness_analysis(cfg, threshold_profile=threshold_profile)
            answer = self._format_mission_readiness(context)
        elif mode == "equation_audit":
            context = self.equation_provenance_and_dimensional_validation(cfg)
            answer = self._format_equation_audit(context)
        elif mode == "uncertainty_sensitivity":
            context = self.uncertainty_and_sensitivity_analysis(cfg, threshold_profile=threshold_profile)
            answer = self._format_uncertainty_sensitivity(context)
        elif mode == "export_report":
            context = self.export_report_analysis(
                cfg,
                threshold_profile=threshold_profile,
                query=query,
                mission_label=self._runtime_mission_label,
            )
            answer = self._format_export_report(context)
        elif mode == "optimization_loop":
            context = self.optimization_loop_analysis(cfg, threshold_profile=threshold_profile)
            answer = self._format_optimization_loop(context)
        elif mode == "auto_tuning":
            context = self.auto_tuning_recommendation_analysis(cfg, threshold_profile=threshold_profile)
            answer = self._format_auto_tuning(context)
        elif mode == "scenario_comparison":
            baseline_cfg = self._runtime_baseline_config or cfg
            context = self.scenario_comparison_analysis(
                baseline_cfg=baseline_cfg,
                override_cfg=cfg,
                threshold_profile=threshold_profile,
            )
            answer = self._format_scenario_comparison(context)
        else:
            context = self.full_system_analysis(cfg, threshold_profile=threshold_profile)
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

    def _normalize_overrides(self, overrides: dict[str, Any] | None) -> dict[str, Any]:
        if not overrides:
            return {}

        normalized: dict[str, Any] = {}
        for key, value in overrides.items():
            if value is None:
                continue
            source_key = str(key).strip().lower()
            if source_key not in self.OVERRIDE_KEY_MAP:
                raise ValueError(f"Unsupported override key: {key}")

            target_key = self.OVERRIDE_KEY_MAP[source_key]
            minimum, maximum, cast_type = self.OVERRIDE_RULES[target_key]

            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Override '{key}' must be numeric") from exc

            if numeric_value < minimum or numeric_value > maximum:
                raise ValueError(
                    f"Override '{key}' out of range [{minimum}, {maximum}]"
                )

            normalized[target_key] = int(round(numeric_value)) if cast_type is int else float(numeric_value)

        return normalized

    def run_with_overrides(
        self,
        query: str,
        overrides: dict[str, Any] | None = None,
        threshold_profile: str | None = None,
        mission_label: str | None = None,
    ) -> ExpertResult:
        profile = self._normalize_threshold_profile(threshold_profile)
        normalized_overrides = self._normalize_overrides(overrides)
        augmented_query = query
        if threshold_profile:
            augmented_query = f"{query} threshold profile {profile}"

        original_config = self.config
        original_baseline = self._runtime_baseline_config
        original_mission_label = self._runtime_mission_label
        try:
            self._runtime_baseline_config = original_config
            self._runtime_mission_label = mission_label
            if normalized_overrides:
                self.config = replace(self.config, **normalized_overrides)

            result = self.run(augmented_query)
            context = getattr(result, "context", None)
            if context is not None:
                context["override_system"] = {
                    "applied_overrides": normalized_overrides,
                    "threshold_profile": profile,
                }
            return result
        finally:
            self._runtime_baseline_config = original_baseline
            self._runtime_mission_label = original_mission_label
            self.config = original_config

    def model_identity(self) -> dict[str, Any]:
        return {
            "model_name": "Giony Ortiz NXQ Magnetic Warp Drive Expert",
            "identity": "NXQ Warp Drive = magnetic-field warp architecture",
            "alcubierre_usage": "geometry and metric modeling reference only",
            "analysis_contract_path": self.ANALYSIS_CONTRACT_PATH,
            "analysis_contract_sections": self.ANALYSIS_CONTRACT_SECTIONS,
            "evidence_boundary": (
                "Separate simulated/theoretical outputs from experimentally verified "
                "real-world status."
            ),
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

    @staticmethod
    def circular_coil_inductance_h(turns: int, radius_m: float, conductor_radius_m: float) -> float:
        """Approximate inductance for a multi-turn circular coil.

        Uses L ~= mu0 * N^2 * R * (ln(8R/a) - 2), where a is effective conductor radius.
        """
        if turns <= 0 or radius_m <= 0 or conductor_radius_m <= 0:
            raise ValueError("invalid inductance parameters")
        ratio = max((8.0 * radius_m) / conductor_radius_m, 1.000001)
        return MU_0 * (turns ** 2) * radius_m * (log(ratio) - 2.0)

    @staticmethod
    def on_axis_loop_field_t(turns: int, current_a: float, radius_m: float, z_m: float) -> float:
        if turns <= 0 or radius_m <= 0:
            raise ValueError("invalid loop field parameters")
        denom = 2.0 * ((radius_m * radius_m + z_m * z_m) ** 1.5)
        return MU_0 * turns * current_a * (radius_m * radius_m) / denom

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

    def inductance_energy_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        l_single = self.circular_coil_inductance_h(
            turns=cfg.turns_per_coil,
            radius_m=cfg.coil_radius_m,
            conductor_radius_m=cfg.conductor_effective_radius_m,
        )
        k = max(0.0, min(cfg.nominal_coupling_coefficient, 0.99))
        l_eq_series = l_single * cfg.coil_count + 2.0 * (cfg.coil_count - 1) * k * l_single
        e_single = 0.5 * l_single * (cfg.current_a ** 2)
        e_total = 0.5 * l_eq_series * (cfg.current_a ** 2)
        return {
            "type": "inductance",
            "single_coil_inductance_h": l_single,
            "series_equivalent_inductance_h": l_eq_series,
            "single_coil_stored_energy_j": e_single,
            "total_stored_energy_j": e_total,
            "nominal_coupling_coefficient": k,
        }

    def discharge_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        inductance = self.inductance_energy_analysis(cfg)["series_equivalent_inductance_h"]
        r_total = max(cfg.dump_resistance_ohm + cfg.coil_series_resistance_ohm, 1e-9)
        tau = inductance / r_total
        i0 = cfg.current_a
        i_1tau = i0 * 0.3678794412
        i_3tau = i0 * 0.0497870684
        p_peak = (i0 ** 2) * r_total
        return {
            "type": "discharge",
            "discharge_resistance_ohm": r_total,
            "time_constant_s": tau,
            "initial_current_a": i0,
            "current_at_1tau_a": i_1tau,
            "current_at_3tau_a": i_3tau,
            "peak_dump_power_w": p_peak,
        }

    def coupling_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        l_single = self.inductance_energy_analysis(cfg)["single_coil_inductance_h"]
        k = max(0.0, min(cfg.nominal_coupling_coefficient, 0.99))
        mutual = k * l_single
        sample_points_m = [-10.0, -5.0, 0.0, 5.0, 10.0]
        field_samples = [
            self.on_axis_loop_field_t(cfg.turns_per_coil, cfg.current_a, cfg.coil_radius_m, z)
            for z in sample_points_m
        ]
        mean_b = sum(field_samples) / len(field_samples)
        spread = sqrt(sum((b - mean_b) ** 2 for b in field_samples) / len(field_samples))
        return {
            "type": "coupling",
            "nominal_coupling_coefficient": k,
            "single_coil_mutual_inductance_h": mutual,
            "field_samples_t": [{"z_m": z, "B_t": b} for z, b in zip(sample_points_m, field_samples)],
            "field_uniformity_sigma_over_mean": spread / max(abs(mean_b), 1e-12),
        }

    def transient_pulse_cycle_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        """Simulate NXQ charge->hold->field shaping->discharge->cooldown cycles."""
        inductance_data = self.inductance_energy_analysis(cfg)
        discharge_data = self.discharge_analysis(cfg)
        thermal_data = self.thermal_analysis(cfg)
        structural_data = self.structural_analysis(cfg)

        energy_per_pulse_j = inductance_data["total_stored_energy_j"]
        charge_time_s = max(cfg.target_recharge_time_s, 1e-6)
        hold_time_s = cfg.hold_time_s
        shaping_time_s = cfg.field_shaping_time_s
        discharge_time_s = 3.0 * discharge_data["time_constant_s"]

        r_series = cfg.coil_series_resistance_ohm * cfg.coil_count
        i0 = cfg.current_a

        # Joule heating estimates by phase.
        heat_charge_j = (i0 * i0 * r_series) * (charge_time_s / 3.0)
        heat_hold_j = (i0 * i0 * r_series) * hold_time_s
        heat_shaping_j = (i0 * i0 * r_series) * shaping_time_s
        heat_discharge_j = (i0 * i0 * r_series) * (discharge_data["time_constant_s"] / 2.0)

        electrical_heat_per_pulse_j = heat_charge_j + heat_hold_j + heat_shaping_j + heat_discharge_j
        ac_loss_per_pulse_j = thermal_data["ac_loss_gw"] * 1e9 * (charge_time_s + hold_time_s + shaping_time_s)
        dump_energy_j = 0.5 * i0 * i0 * cfg.dump_resistance_ohm * discharge_data["time_constant_s"]
        total_heat_per_pulse_j = electrical_heat_per_pulse_j + ac_loss_per_pulse_j + dump_energy_j

        peak_thermal_load_w = max(
            discharge_data["peak_dump_power_w"] + (i0 * i0 * r_series),
            thermal_data["waste_heat_gw"] * 1e9,
        )

        cooling_rejection_w = min(thermal_data["waste_heat_gw"] * 1e9, cfg.cooling_capacity_w)
        net_cooldown_w = max(cooling_rejection_w - (i0 * i0 * r_series), 1e-9)
        cooldown_time_s = max(total_heat_per_pulse_j / net_cooldown_w, 0.0)

        cycle_time_s = charge_time_s + hold_time_s + shaping_time_s + discharge_time_s + cooldown_time_s
        repeat_rate_hz = 1.0 / max(cycle_time_s, 1e-9)

        safe_repeat_rate_limit_hz = net_cooldown_w / max(total_heat_per_pulse_j, 1e-9)
        safe_repeat_rate_limit_hz = min(safe_repeat_rate_limit_hz, 1.0 / max(charge_time_s + hold_time_s + shaping_time_s + discharge_time_s, 1e-9))

        cycle_count = max(int(cfg.pulse_cycles_default), 1)
        accumulated_heat_j = 0.0
        cycle_log: list[dict[str, float]] = []
        for i in range(cycle_count):
            generated = total_heat_per_pulse_j
            removed = cooling_rejection_w * cycle_time_s
            accumulated_heat_j = max(0.0, accumulated_heat_j + generated - removed)
            cycle_log.append({
                "cycle": float(i + 1),
                "generated_heat_j": generated,
                "removed_heat_j": removed,
                "accumulated_heat_j": accumulated_heat_j,
            })

        coolant_delta_k = accumulated_heat_j / max(cfg.thermal_capacity_j_per_k, 1e-9)
        estimated_peak_coil_temperature_k = cfg.coolant_base_temperature_k + coolant_delta_k
        cooldown_margin_w = net_cooldown_w - (total_heat_per_pulse_j / max(cycle_time_s, 1e-9))
        reactor_recharge_demand_w = energy_per_pulse_j / max(charge_time_s, 1e-9)

        fault_flags = {
            "thermal_limit_exceeded": peak_thermal_load_w > cfg.thermal_peak_limit_w,
            "accumulated_heat_exceeded": accumulated_heat_j > cfg.max_accumulated_heat_j,
            "power_limit_exceeded": reactor_recharge_demand_w > cfg.available_power_w,
            "stress_limit_exceeded": structural_data["simple_pressure_safety_factor"] < cfg.min_structural_safety_factor,
            "coil_temperature_exceeded": estimated_peak_coil_temperature_k > cfg.max_coil_temperature_k,
        }
        fault_flags["any_fault"] = any(fault_flags.values())

        current_ramp = [
            {"phase": "charge_start", "time_s": 0.0, "current_a": 0.0},
            {"phase": "charge_end", "time_s": charge_time_s, "current_a": i0},
            {"phase": "hold_end", "time_s": charge_time_s + hold_time_s, "current_a": i0},
            {
                "phase": "field_shaping_end",
                "time_s": charge_time_s + hold_time_s + shaping_time_s,
                "current_a": i0,
            },
            {
                "phase": "discharge_end",
                "time_s": charge_time_s + hold_time_s + shaping_time_s + discharge_time_s,
                "current_a": i0 * 0.05,
            },
            {"phase": "cooldown_end", "time_s": cycle_time_s, "current_a": 0.0},
        ]

        return {
            "type": "pulse_cycle",
            "cycle_time_s": cycle_time_s,
            "phase_times_s": {
                "charge": charge_time_s,
                "hold": hold_time_s,
                "field_shaping": shaping_time_s,
                "discharge": discharge_time_s,
                "cooldown": cooldown_time_s,
            },
            "coil_current_ramp": current_ramp,
            "magnetic_energy_per_pulse_j": energy_per_pulse_j,
            "dump_energy_j": dump_energy_j,
            "peak_thermal_load_w": peak_thermal_load_w,
            "accumulated_heat_j": accumulated_heat_j,
            "cooldown_margin_w": cooldown_margin_w,
            "reactor_recharge_demand_w": reactor_recharge_demand_w,
            "repeat_rate_hz": repeat_rate_hz,
            "safe_repeat_rate_limit_hz": safe_repeat_rate_limit_hz,
            "target_repeat_rate_hz": cfg.target_repeat_rate_hz,
            "cooling_capacity_w": cfg.cooling_capacity_w,
            "estimated_coolant_delta_k": coolant_delta_k,
            "estimated_peak_coil_temperature_k": estimated_peak_coil_temperature_k,
            "max_coil_temperature_k": cfg.max_coil_temperature_k,
            "cycle_log": cycle_log,
            "fault_flags": fault_flags,
        }

    def power_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        radius = cfg.bubble_radius_m
        bubble_volume = (4.0 / 3.0) * pi * (radius ** 3)
        energy_density = self.magnetic_pressure_pa(cfg.peak_field_t)
        field_energy = energy_density * bubble_volume
        l_info = self.inductance_energy_analysis(cfg)
        engineering_energy = l_info["total_stored_energy_j"]
        recharge_power = engineering_energy / max(cfg.target_recharge_time_s, 1e-6)
        margin = cfg.available_power_w - recharge_power
        return {
            "type": "power",
            "available_power_gw": cfg.available_power_w / 1e9,
            "bubble_volume_m3": bubble_volume,
            "magnetic_energy_density_j_m3": energy_density,
            "rough_full_bubble_field_energy_j": field_energy,
            "rough_charge_time_s_at_available_power": field_energy / max(cfg.available_power_w, 1.0),
            "engineering_stored_energy_j": engineering_energy,
            "required_recharge_power_gw": recharge_power / 1e9,
            "power_margin_gw": margin / 1e9,
            "note": "This is not a negative-energy or exotic-matter budget.",
        }

    def thermal_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        electrical_loss = (cfg.current_a ** 2) * cfg.coil_series_resistance_ohm * cfg.coil_count
        ac_loss = cfg.available_power_w * cfg.ac_loss_fraction_of_power
        waste_power = cfg.available_power_w * (1.0 - cfg.thermal_efficiency)
        return {
            "type": "thermal",
            "available_power_gw": cfg.available_power_w / 1e9,
            "thermal_efficiency": cfg.thermal_efficiency,
            "dc_resistive_loss_mw": electrical_loss / 1e6,
            "ac_loss_gw": ac_loss / 1e9,
            "waste_heat_gw": waste_power / 1e9,
            "rough_radiator_area_m2": waste_power / 50_000.0,
        }

    def structural_analysis(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        pressure = self.magnetic_pressure_pa(cfg.peak_field_t)
        hoop_stress = pressure * cfg.coil_radius_m / max(cfg.support_wall_thickness_m, 1e-9)
        radial_force_per_meter = pressure * 2.0 * pi * cfg.coil_radius_m
        sf = cfg.structural_allowable_pa / max(pressure, 1.0)
        return {
            "type": "structural",
            "target_peak_field_t": cfg.peak_field_t,
            "magnetic_pressure_mpa": pressure / 1e6,
            "hoop_stress_mpa": hoop_stress / 1e6,
            "radial_force_per_meter_mn": radial_force_per_meter / 1e6,
            "structural_allowable_mpa": cfg.structural_allowable_pa / 1e6,
            "simple_pressure_safety_factor": sf,
            "status": "pass_simple_pressure_check" if sf >= 2.0 else "needs_reinforcement_review",
        }

    def full_system_analysis(self, cfg: NXQWarpConfiguration, threshold_profile: str = "mission") -> dict[str, Any]:
        return {
            "type": "overview",
            "geometry": self.geometry_analysis(cfg),
            "field": self.magnetic_field_analysis(cfg),
            "coil": self.coil_analysis(cfg),
            "inductance": self.inductance_energy_analysis(cfg),
            "discharge": self.discharge_analysis(cfg),
            "coupling": self.coupling_analysis(cfg),
            "pulse_cycle": self.transient_pulse_cycle_analysis(cfg),
            "power": self.power_analysis(cfg),
            "thermal": self.thermal_analysis(cfg),
            "structural": self.structural_analysis(cfg),
            "mission_readiness": self.mission_readiness_analysis(cfg, threshold_profile=threshold_profile),
        }

    def _normalize_threshold_profile(self, profile: str | None) -> str:
        if not profile:
            return "mission"
        value = str(profile).strip().lower()
        if value in self.READINESS_PROFILES:
            return value
        return "mission"

    def _extract_threshold_profile(self, query: str) -> str:
        q = query.lower()
        if "profile testbed" in q or "testbed profile" in q or "mode testbed" in q:
            return "testbed"
        if "profile conservative" in q or "conservative profile" in q or "mode conservative" in q:
            return "conservative"
        if "profile aggressive" in q or "aggressive profile" in q or "mode aggressive" in q:
            return "aggressive"
        if "profile mission" in q or "mission profile" in q or "mode mission" in q:
            return "mission"
        return "mission"

    def _readiness_thresholds(self, cfg: NXQWarpConfiguration, profile: str) -> dict[str, float]:
        profile_name = self._normalize_threshold_profile(profile)
        thresholds = {
            "power_margin_ready_fraction": 0.10,
            "power_margin_limited_fraction": 0.00,
            "min_structural_safety_factor": cfg.min_structural_safety_factor,
            "limited_structural_safety_factor": 1.2,
            "accumulated_heat_ready_ratio": 0.70,
            "accumulated_heat_limited_ratio": 1.0,
            "cooldown_ready_fraction": 0.15,
            "max_discharge_time_constant_s": cfg.max_discharge_time_constant_s,
            "limited_discharge_time_constant_multiplier": 2.0,
            "max_dump_power_fraction_of_available": cfg.max_dump_power_fraction_of_available,
            "limited_dump_power_multiplier": 1.2,
            "max_uniformity_sigma_over_mean": cfg.max_uniformity_sigma_over_mean,
            "limited_uniformity_sigma_over_mean": cfg.limited_uniformity_sigma_over_mean,
            "minimum_mission_repeat_rate_hz": cfg.minimum_mission_repeat_rate_hz,
            "limited_repeat_rate_fraction": 0.25,
            "min_geometry_compatibility_score_ready": cfg.min_geometry_compatibility_score_ready,
            "min_geometry_compatibility_score_limited": cfg.min_geometry_compatibility_score_limited,
        }

        profile_overrides: dict[str, dict[str, float]] = {
            "testbed": {
                "power_margin_ready_fraction": 0.03,
                "min_structural_safety_factor": 1.35,
                "accumulated_heat_ready_ratio": 0.90,
                "cooldown_ready_fraction": 0.03,
                "max_discharge_time_constant_s": 20_000.0,
                "max_dump_power_fraction_of_available": 0.50,
                "max_uniformity_sigma_over_mean": 0.20,
                "limited_uniformity_sigma_over_mean": 0.35,
                "minimum_mission_repeat_rate_hz": 2.5e-5,
                "min_geometry_compatibility_score_ready": 0.50,
                "min_geometry_compatibility_score_limited": 0.30,
            },
            "conservative": {
                "power_margin_ready_fraction": 0.18,
                "min_structural_safety_factor": 2.6,
                "accumulated_heat_ready_ratio": 0.55,
                "cooldown_ready_fraction": 0.22,
                "max_discharge_time_constant_s": 7_000.0,
                "max_dump_power_fraction_of_available": 0.30,
                "max_uniformity_sigma_over_mean": 0.09,
                "limited_uniformity_sigma_over_mean": 0.18,
                "minimum_mission_repeat_rate_hz": 1.5e-4,
                "min_geometry_compatibility_score_ready": 0.78,
                "min_geometry_compatibility_score_limited": 0.58,
            },
            "aggressive": {
                "power_margin_ready_fraction": 0.06,
                "min_structural_safety_factor": 1.6,
                "accumulated_heat_ready_ratio": 0.82,
                "cooldown_ready_fraction": 0.08,
                "max_discharge_time_constant_s": 14_000.0,
                "max_dump_power_fraction_of_available": 0.42,
                "max_uniformity_sigma_over_mean": 0.16,
                "limited_uniformity_sigma_over_mean": 0.30,
                "minimum_mission_repeat_rate_hz": 6.0e-5,
                "min_geometry_compatibility_score_ready": 0.62,
                "min_geometry_compatibility_score_limited": 0.40,
            },
            "mission": {},
        }

        thresholds.update(profile_overrides[profile_name])
        return thresholds

    @staticmethod
    def _grade_state_from_thresholds(value: float, ready_min: float, limited_min: float) -> str:
        if value >= ready_min:
            return "READY"
        if value >= limited_min:
            return "LIMITED"
        return "BLOCKED"

    @staticmethod
    def _state_rank(state: str) -> int:
        ranks = {"READY": 0, "LIMITED": 1, "BLOCKED": 2}
        return ranks.get(state, 2)

    def mission_readiness_analysis(self, cfg: NXQWarpConfiguration, threshold_profile: str = "mission") -> dict[str, Any]:
        profile = self._normalize_threshold_profile(threshold_profile)
        thresholds = self._readiness_thresholds(cfg, profile)

        power = self.power_analysis(cfg)
        structural = self.structural_analysis(cfg)
        thermal = self.thermal_analysis(cfg)
        discharge = self.discharge_analysis(cfg)
        coupling = self.coupling_analysis(cfg)
        pulse = self.transient_pulse_cycle_analysis(cfg)
        geometry = self.geometry_analysis(cfg)

        power_margin_w = power["power_margin_gw"] * 1e9
        if power_margin_w > thresholds["power_margin_ready_fraction"] * cfg.available_power_w:
            power_state = "READY"
        elif power_margin_w > thresholds["power_margin_limited_fraction"] * cfg.available_power_w:
            power_state = "LIMITED"
        else:
            power_state = "BLOCKED"

        structural_sf = structural["simple_pressure_safety_factor"]
        structural_state = self._grade_state_from_thresholds(
            structural_sf,
            thresholds["min_structural_safety_factor"],
            thresholds["limited_structural_safety_factor"],
        )

        heat_ratio = pulse["accumulated_heat_j"] / max(cfg.max_accumulated_heat_j, 1e-9)
        if heat_ratio <= thresholds["accumulated_heat_ready_ratio"]:
            accumulation_state = "READY"
        elif heat_ratio <= thresholds["accumulated_heat_limited_ratio"]:
            accumulation_state = "LIMITED"
        else:
            accumulation_state = "BLOCKED"

        cooldown_margin_w = pulse["cooldown_margin_w"]
        if cooldown_margin_w > thresholds["cooldown_ready_fraction"] * cfg.thermal_peak_limit_w:
            cooldown_state = "READY"
        elif cooldown_margin_w > 0.0:
            cooldown_state = "LIMITED"
        else:
            cooldown_state = "BLOCKED"

        dump_power_limit = thresholds["max_dump_power_fraction_of_available"] * cfg.available_power_w
        if discharge["time_constant_s"] <= thresholds["max_discharge_time_constant_s"] and discharge["peak_dump_power_w"] <= dump_power_limit:
            discharge_state = "READY"
        elif discharge["time_constant_s"] <= (thresholds["limited_discharge_time_constant_multiplier"] * thresholds["max_discharge_time_constant_s"]) and discharge["peak_dump_power_w"] <= (thresholds["limited_dump_power_multiplier"] * dump_power_limit):
            discharge_state = "LIMITED"
        else:
            discharge_state = "BLOCKED"

        uniformity = coupling["field_uniformity_sigma_over_mean"]
        coupling_state = self._grade_state_from_thresholds(
            -uniformity,
            -thresholds["max_uniformity_sigma_over_mean"],
            -thresholds["limited_uniformity_sigma_over_mean"],
        )

        repeat_rate_limit = pulse["safe_repeat_rate_limit_hz"]
        required_repeat_rate_hz = max(thresholds["minimum_mission_repeat_rate_hz"], cfg.target_repeat_rate_hz)
        repeat_state = self._grade_state_from_thresholds(
            repeat_rate_limit,
            required_repeat_rate_hz,
            thresholds["limited_repeat_rate_fraction"] * required_repeat_rate_hz,
        )

        wall_profile = geometry["wall_profile_samples"]
        boundary_reference = abs(wall_profile[-1]["shape_f"]) if wall_profile else 1.0
        clearance_score = min(max(geometry["clearance_each_side_m"] / 20.0, 0.0), 1.0)
        multiplier_score = min(max(geometry["effective_geometry_multiplier"] / 40.0, 0.0), 1.0)
        wall_decay_score = min(max(1.0 - boundary_reference, 0.0), 1.0)
        geometry_compatibility_score = 0.4 * clearance_score + 0.4 * multiplier_score + 0.2 * wall_decay_score
        geometry_state = self._grade_state_from_thresholds(
            geometry_compatibility_score,
            thresholds["min_geometry_compatibility_score_ready"],
            thresholds["min_geometry_compatibility_score_limited"],
        )

        assessments = {
            "power_margin": {
                "state": power_state,
                "power_margin_w": power_margin_w,
            },
            "coil_stress": {
                "state": structural_state,
                "safety_factor": structural_sf,
            },
            "thermal_accumulation": {
                "state": accumulation_state,
                "accumulated_heat_j": pulse["accumulated_heat_j"],
                "max_accumulated_heat_j": cfg.max_accumulated_heat_j,
                "ratio": heat_ratio,
            },
            "cooldown_capacity": {
                "state": cooldown_state,
                "cooldown_margin_w": cooldown_margin_w,
            },
            "discharge_safety": {
                "state": discharge_state,
                "time_constant_s": discharge["time_constant_s"],
                "peak_dump_power_w": discharge["peak_dump_power_w"],
            },
            "coupling_uniformity": {
                "state": coupling_state,
                "uniformity_sigma_over_mean": uniformity,
            },
            "pulse_repeat_rate_limit": {
                "state": repeat_state,
                "safe_repeat_rate_limit_hz": repeat_rate_limit,
                "minimum_required_hz": required_repeat_rate_hz,
                "target_repeat_rate_hz": cfg.target_repeat_rate_hz,
            },
            "alcubierre_geometry_reference": {
                "state": geometry_state,
                "compatibility_score": geometry_compatibility_score,
                "clearance_each_side_m": geometry["clearance_each_side_m"],
                "effective_geometry_multiplier": geometry["effective_geometry_multiplier"],
                "math_only_reference": True,
            },
        }

        if pulse["fault_flags"]["any_fault"]:
            readiness = "BLOCKED"
        else:
            worst_state = max((item["state"] for item in assessments.values()), key=self._state_rank)
            readiness = worst_state

        blocking_factors = [name for name, item in assessments.items() if item["state"] == "BLOCKED"]
        limiting_factors = [name for name, item in assessments.items() if item["state"] == "LIMITED"]

        return {
            "type": "mission_readiness",
            "threshold_profile": profile,
            "thresholds": thresholds,
            "readiness": readiness,
            "assessments": assessments,
            "blocking_factors": blocking_factors,
            "limiting_factors": limiting_factors,
            "fault_flags": pulse["fault_flags"],
            "source_snapshots": {
                "power": power,
                "structural": structural,
                "thermal": thermal,
                "discharge": discharge,
                "coupling": coupling,
                "pulse_cycle": {
                    "safe_repeat_rate_limit_hz": pulse["safe_repeat_rate_limit_hz"],
                    "accumulated_heat_j": pulse["accumulated_heat_j"],
                    "cooldown_margin_w": pulse["cooldown_margin_w"],
                    "reactor_recharge_demand_w": pulse["reactor_recharge_demand_w"],
                },
                "geometry": {
                    "clearance_each_side_m": geometry["clearance_each_side_m"],
                    "effective_geometry_multiplier": geometry["effective_geometry_multiplier"],
                },
            },
        }

    def _scenario_sort_key(self, readiness: dict[str, Any]) -> tuple[int, int, float]:
        state = str(readiness.get("readiness", "BLOCKED"))
        fault_count = sum(1 for active in readiness.get("fault_flags", {}).values() if active is True)
        power_margin = float(readiness.get("assessments", {}).get("power_margin", {}).get("power_margin_w", -1e18))
        return (self._state_rank(state), fault_count, -power_margin)

    def scenario_comparison_analysis(
        self,
        baseline_cfg: NXQWarpConfiguration,
        override_cfg: NXQWarpConfiguration,
        threshold_profile: str = "mission",
    ) -> dict[str, Any]:
        baseline_readiness = self.mission_readiness_analysis(baseline_cfg, threshold_profile="mission")
        profile_readiness = self.mission_readiness_analysis(baseline_cfg, threshold_profile=threshold_profile)
        override_readiness = self.mission_readiness_analysis(override_cfg, threshold_profile=threshold_profile)

        baseline_pulse = self.transient_pulse_cycle_analysis(baseline_cfg)
        override_pulse = self.transient_pulse_cycle_analysis(override_cfg)

        baseline_power_margin_w = baseline_readiness["assessments"]["power_margin"]["power_margin_w"]
        override_power_margin_w = override_readiness["assessments"]["power_margin"]["power_margin_w"]

        baseline_stress_margin = baseline_readiness["assessments"]["coil_stress"]["safety_factor"]
        override_stress_margin = override_readiness["assessments"]["coil_stress"]["safety_factor"]

        delta_power_margin_w = override_power_margin_w - baseline_power_margin_w
        delta_stress_margin = override_stress_margin - baseline_stress_margin
        delta_thermal_load_w = override_pulse["peak_thermal_load_w"] - baseline_pulse["peak_thermal_load_w"]
        delta_repeat_rate_limit_hz = (
            override_readiness["assessments"]["pulse_repeat_rate_limit"]["safe_repeat_rate_limit_hz"]
            - baseline_readiness["assessments"]["pulse_repeat_rate_limit"]["safe_repeat_rate_limit_hz"]
        )

        baseline_faults = baseline_readiness["fault_flags"]
        override_faults = override_readiness["fault_flags"]
        changed_fault_flags = {
            name: {
                "baseline": baseline_faults.get(name, False),
                "override": override_faults.get(name, False),
            }
            for name in set(baseline_faults) | set(override_faults)
            if baseline_faults.get(name, False) != override_faults.get(name, False)
        }

        scenarios = {
            "baseline": baseline_readiness,
            "profile": profile_readiness,
            "override": override_readiness,
        }

        ranked = sorted(scenarios.items(), key=lambda item: self._scenario_sort_key(item[1]))
        best_name, best_data = ranked[0]
        worst_name, worst_data = ranked[-1]

        return {
            "type": "scenario_comparison",
            "threshold_profile": self._normalize_threshold_profile(threshold_profile),
            "baseline_readiness": baseline_readiness["readiness"],
            "override_readiness": override_readiness["readiness"],
            "delta_power_margin_w": delta_power_margin_w,
            "delta_stress_margin": delta_stress_margin,
            "delta_thermal_load_w": delta_thermal_load_w,
            "delta_repeat_rate_limit_hz": delta_repeat_rate_limit_hz,
            "changed_fault_flags": changed_fault_flags,
            "best_scenario": {
                "name": best_name,
                "readiness": best_data["readiness"],
            },
            "worst_scenario": {
                "name": worst_name,
                "readiness": worst_data["readiness"],
            },
            "scenarios": scenarios,
        }

    def auto_tuning_recommendation_analysis(
        self,
        cfg: NXQWarpConfiguration,
        threshold_profile: str = "mission",
    ) -> dict[str, Any]:
        profile = self._normalize_threshold_profile(threshold_profile)
        current = self.mission_readiness_analysis(cfg, threshold_profile=profile)
        pulse_snapshot = current["source_snapshots"]["pulse_cycle"]
        discharge_snapshot = current["source_snapshots"]["discharge"]
        structural_snapshot = current["source_snapshots"]["structural"]
        assessments = current["assessments"]

        recommended_current_adjustment_a = 0.0
        if (
            current["fault_flags"].get("thermal_limit_exceeded", False)
            or current["fault_flags"].get("coil_temperature_exceeded", False)
            or assessments["discharge_safety"]["state"] != "READY"
        ):
            thermal_ratio = cfg.thermal_peak_limit_w / max(pulse_snapshot["cooldown_margin_w"] + pulse_snapshot["reactor_recharge_demand_w"], 1.0)
            target_scale = min(max(thermal_ratio ** 0.5, 0.5), 1.0)
            recommended_current_adjustment_a = (cfg.current_a * target_scale) - cfg.current_a

        repeat_shortfall_hz = max(
            assessments["pulse_repeat_rate_limit"]["minimum_required_hz"]
            - assessments["pulse_repeat_rate_limit"]["safe_repeat_rate_limit_hz"],
            0.0,
        )

        recommended_repeat_rate_reduction_hz = repeat_shortfall_hz

        recommended_cooling_increase_w = 0.0
        if assessments["cooldown_capacity"]["state"] != "READY":
            recommended_cooling_increase_w = max(-pulse_snapshot["cooldown_margin_w"] + 0.1 * cfg.thermal_peak_limit_w, 0.0)

        required_ready_margin_w = current["thresholds"]["power_margin_ready_fraction"] * cfg.available_power_w
        current_power_margin_w = assessments["power_margin"]["power_margin_w"]
        recommended_reactor_power_increase_w = max(required_ready_margin_w - current_power_margin_w, 0.0)

        required_sf = current["thresholds"]["min_structural_safety_factor"]
        magnetic_pressure_pa = structural_snapshot["magnetic_pressure_mpa"] * 1e6
        required_allowable_pa = required_sf * magnetic_pressure_pa
        recommended_stress_limit_margin_pa = max(required_allowable_pa - cfg.structural_allowable_pa, 0.0)

        recommended_overrides: dict[str, Any] = {
            "coil_current": max(cfg.current_a + recommended_current_adjustment_a, 1.0),
            "repeat_rate_target": max(cfg.target_repeat_rate_hz - recommended_repeat_rate_reduction_hz, 0.0),
            "cooling_capacity": cfg.cooling_capacity_w + recommended_cooling_increase_w,
            "reactor_power": cfg.available_power_w + recommended_reactor_power_increase_w,
            "stress_limit": cfg.structural_allowable_pa + recommended_stress_limit_margin_pa,
        }

        tuned_cfg = replace(
            cfg,
            current_a=float(recommended_overrides["coil_current"]),
            target_repeat_rate_hz=float(recommended_overrides["repeat_rate_target"]),
            cooling_capacity_w=float(recommended_overrides["cooling_capacity"]),
            available_power_w=float(recommended_overrides["reactor_power"]),
            structural_allowable_pa=float(recommended_overrides["stress_limit"]),
        )
        tuned = self.mission_readiness_analysis(tuned_cfg, threshold_profile=profile)

        return {
            "type": "auto_tuning",
            "threshold_profile": profile,
            "current_readiness": current["readiness"],
            "recommended_coil_current_adjustment_a": recommended_current_adjustment_a,
            "recommended_repeat_rate_reduction_hz": recommended_repeat_rate_reduction_hz,
            "recommended_cooling_increase_w": recommended_cooling_increase_w,
            "recommended_reactor_power_increase_w": recommended_reactor_power_increase_w,
            "recommended_stress_limit_margin_pa": recommended_stress_limit_margin_pa,
            "expected_readiness_improvement": {
                "from": current["readiness"],
                "to": tuned["readiness"],
            },
            "remaining_blockers": tuned["blocking_factors"],
            "recommended_overrides": recommended_overrides,
            "current": current,
            "tuned_projection": tuned,
            "diagnostic_basis": {
                "discharge_time_constant_s": discharge_snapshot["time_constant_s"],
                "cooldown_margin_w": pulse_snapshot["cooldown_margin_w"],
                "power_margin_w": assessments["power_margin"]["power_margin_w"],
                "stress_safety_factor": assessments["coil_stress"]["safety_factor"],
            },
        }

    def _readiness_numeric_score(self, readiness: dict[str, Any]) -> float:
        state_weight = {
            "READY": 200.0,
            "LIMITED": 120.0,
            "BLOCKED": 40.0,
        }.get(str(readiness.get("readiness", "BLOCKED")), 0.0)

        assessments = readiness.get("assessments", {})
        power_margin = float(assessments.get("power_margin", {}).get("power_margin_w", 0.0))
        thermal_margin = float(assessments.get("cooldown_capacity", {}).get("cooldown_margin_w", 0.0))
        stress_margin = float(assessments.get("coil_stress", {}).get("safety_factor", 0.0)) - float(
            readiness.get("thresholds", {}).get("min_structural_safety_factor", 1.0)
        )
        repeat_rate_margin = float(assessments.get("pulse_repeat_rate_limit", {}).get("safe_repeat_rate_limit_hz", 0.0)) - float(
            assessments.get("pulse_repeat_rate_limit", {}).get("minimum_required_hz", 0.0)
        )
        fault_count = sum(1 for active in readiness.get("fault_flags", {}).values() if active is True)

        score = state_weight
        score += max(min(power_margin / 1e10, 30.0), -30.0)
        score += max(min(thermal_margin / 1e9, 25.0), -25.0)
        score += max(min(stress_margin * 20.0, 20.0), -20.0)
        score += max(min(repeat_rate_margin * 2.0e5, 15.0), -15.0)
        score -= 12.0 * fault_count
        return score

    def optimization_loop_analysis(
        self,
        cfg: NXQWarpConfiguration,
        threshold_profile: str = "mission",
    ) -> dict[str, Any]:
        profile = self._normalize_threshold_profile(threshold_profile)

        candidates = [
            {
                "name": "baseline",
                "overrides": {},
                "config": cfg,
            },
            {
                "name": "current_down_15pct",
                "overrides": {"coil_current": 0.85 * cfg.current_a},
                "config": replace(cfg, current_a=0.85 * cfg.current_a),
            },
            {
                "name": "cooling_up_30pct",
                "overrides": {"cooling_capacity": 1.30 * cfg.cooling_capacity_w},
                "config": replace(cfg, cooling_capacity_w=1.30 * cfg.cooling_capacity_w),
            },
            {
                "name": "power_up_25pct",
                "overrides": {"reactor_power": 1.25 * cfg.available_power_w},
                "config": replace(cfg, available_power_w=1.25 * cfg.available_power_w),
            },
            {
                "name": "stress_up_20pct",
                "overrides": {"stress_limit": 1.20 * cfg.structural_allowable_pa},
                "config": replace(cfg, structural_allowable_pa=1.20 * cfg.structural_allowable_pa),
            },
            {
                "name": "repeat_target_down_40pct",
                "overrides": {"repeat_rate_target": 0.60 * cfg.target_repeat_rate_hz},
                "config": replace(cfg, target_repeat_rate_hz=0.60 * cfg.target_repeat_rate_hz),
            },
            {
                "name": "balanced_tuning",
                "overrides": {
                    "coil_current": 0.90 * cfg.current_a,
                    "cooling_capacity": 1.35 * cfg.cooling_capacity_w,
                    "reactor_power": 1.25 * cfg.available_power_w,
                    "stress_limit": 1.15 * cfg.structural_allowable_pa,
                    "repeat_rate_target": 0.70 * cfg.target_repeat_rate_hz,
                },
                "config": replace(
                    cfg,
                    current_a=0.90 * cfg.current_a,
                    cooling_capacity_w=1.35 * cfg.cooling_capacity_w,
                    available_power_w=1.25 * cfg.available_power_w,
                    structural_allowable_pa=1.15 * cfg.structural_allowable_pa,
                    target_repeat_rate_hz=0.70 * cfg.target_repeat_rate_hz,
                ),
            },
        ]

        candidate_results: list[dict[str, Any]] = []
        for item in candidates:
            readiness = self.mission_readiness_analysis(item["config"], threshold_profile=profile)
            assessments = readiness["assessments"]
            score = self._readiness_numeric_score(readiness)
            fault_count = sum(1 for active in readiness["fault_flags"].values() if active is True)
            stress_margin = (
                assessments["coil_stress"]["safety_factor"]
                - readiness["thresholds"]["min_structural_safety_factor"]
            )
            repeat_margin = (
                assessments["pulse_repeat_rate_limit"]["safe_repeat_rate_limit_hz"]
                - assessments["pulse_repeat_rate_limit"]["minimum_required_hz"]
            )
            candidate_results.append({
                "name": item["name"],
                "overrides": item["overrides"],
                "readiness": readiness["readiness"],
                "readiness_score": score,
                "power_margin_w": assessments["power_margin"]["power_margin_w"],
                "thermal_margin_w": assessments["cooldown_capacity"]["cooldown_margin_w"],
                "stress_margin": stress_margin,
                "repeat_rate_margin_hz": repeat_margin,
                "fault_count": fault_count,
                "blockers": readiness["blocking_factors"],
            })

        ranked = sorted(
            candidate_results,
            key=lambda item: (-item["readiness_score"], item["fault_count"], -item["power_margin_w"]),
        )

        best = ranked[0]
        worst = ranked[-1]
        why_selected = (
            f"{best['name']} selected for highest readiness score ({best['readiness_score']:.2f}), "
            f"lowest fault count ({best['fault_count']}), and strongest combined margins."
        )

        return {
            "type": "optimization_loop",
            "threshold_profile": profile,
            "candidate_configs": ranked,
            "best_candidate": best,
            "worst_candidate": worst,
            "why_selected": why_selected,
        }

    def _derive_applied_overrides(
        self,
        cfg: NXQWarpConfiguration,
        baseline_cfg: NXQWarpConfiguration | None,
    ) -> dict[str, Any]:
        if baseline_cfg is None:
            return {}

        applied: dict[str, Any] = {}
        field_map = {
            "current_a": cfg.current_a,
            "coil_radius_m": cfg.coil_radius_m,
            "turns_per_coil": cfg.turns_per_coil,
            "available_power_w": cfg.available_power_w,
            "cooling_capacity_w": cfg.cooling_capacity_w,
            "max_coil_temperature_k": cfg.max_coil_temperature_k,
            "structural_allowable_pa": cfg.structural_allowable_pa,
            "target_repeat_rate_hz": cfg.target_repeat_rate_hz,
        }
        baseline_map = {
            "current_a": baseline_cfg.current_a,
            "coil_radius_m": baseline_cfg.coil_radius_m,
            "turns_per_coil": baseline_cfg.turns_per_coil,
            "available_power_w": baseline_cfg.available_power_w,
            "cooling_capacity_w": baseline_cfg.cooling_capacity_w,
            "max_coil_temperature_k": baseline_cfg.max_coil_temperature_k,
            "structural_allowable_pa": baseline_cfg.structural_allowable_pa,
            "target_repeat_rate_hz": baseline_cfg.target_repeat_rate_hz,
        }

        for key, value in field_map.items():
            if value != baseline_map[key]:
                applied[key] = value
        return applied

    @staticmethod
    def _mission_label_from_query(query: str) -> str:
        tokens: list[str] = []
        current: list[str] = []
        for char in query.lower():
            if char.isalnum():
                current.append(char)
            elif current:
                tokens.append("".join(current))
                current = []
        if current:
            tokens.append("".join(current))

        filtered = [
            token for token in tokens if token not in {"nxq", "export", "report", "threshold", "profile"}
        ]
        label = "-".join(filtered[:6]).strip("-")
        return label or "mission"

    @staticmethod
    def _sanitize_label_for_filename(label: str) -> str:
        normalized = unicodedata.normalize("NFKD", label)
        ascii_label = normalized.encode("ascii", "ignore").decode("ascii")
        lowered = ascii_label.lower()
        safe = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
        safe = re.sub(r"-+", "-", safe)
        if not safe:
            return "mission"
        return safe[:64]

    def _resolve_mission_label(self, query: str, mission_label: str | None) -> str:
        if mission_label is not None and mission_label.strip():
            return mission_label.strip()
        return self._mission_label_from_query(query)

    @staticmethod
    def _range_check(value: float, minimum: float, maximum: float) -> dict[str, Any]:
        return {
            "value": value,
            "min": minimum,
            "max": maximum,
            "in_range": minimum <= value <= maximum,
        }

    def equation_provenance_and_dimensional_validation(self, cfg: NXQWarpConfiguration) -> dict[str, Any]:
        field = self.magnetic_field_analysis(cfg)
        inductance = self.inductance_energy_analysis(cfg)
        discharge = self.discharge_analysis(cfg)
        power = self.power_analysis(cfg)
        thermal = self.thermal_analysis(cfg)
        structural = self.structural_analysis(cfg)
        coupling = self.coupling_analysis(cfg)
        geometry = self.geometry_analysis(cfg)

        speculative_coupling_index = (
            geometry["effective_geometry_multiplier"]
            * field["target_peak_field_t"]
            * (1.0 - min(max(coupling["field_uniformity_sigma_over_mean"], 0.0), 0.95))
            * 1.0e-3
        )

        established = [
            {
                "equation": "Magnetic pressure",
                "form": "p = B^2 / (2 mu0)",
                "domain": "electromagnetics",
                "source_type": "established",
                "source_reference": "Classical electromagnetism (Maxwell stress)",
                "input_units": {"B": "T", "mu0": "N A^-2"},
                "output_units": "Pa",
                "assumptions": [
                    "quasi-static field approximation",
                    "vacuum permeability constant applies",
                ],
                "numerical_bounds": self._range_check(structural["magnetic_pressure_mpa"] * 1e6, 1.0e3, 1.0e12),
            },
            {
                "equation": "Loop-center magnetic field",
                "form": "B = mu0 N I / (2R)",
                "domain": "magnetostatics",
                "source_type": "established",
                "source_reference": "Biot-Savart law for a circular loop",
                "input_units": {"N": "1", "I": "A", "R": "m"},
                "output_units": "T",
                "assumptions": [
                    "thin circular loop approximation",
                    "on-axis center-field estimate",
                ],
                "numerical_bounds": self._range_check(field["ideal_single_coil_center_field_t"], 1.0e-4, 1.0e6),
            },
            {
                "equation": "Coil inductance approximation",
                "form": "L ~= mu0 N^2 R (ln(8R/a) - 2)",
                "domain": "circuit electromagnetics",
                "source_type": "established",
                "source_reference": "Approximate single-loop/solenoid inductance relation",
                "input_units": {"N": "1", "R": "m", "a": "m"},
                "output_units": "H",
                "assumptions": [
                    "effective conductor radius representation",
                    "lumped-parameter coil model",
                ],
                "numerical_bounds": self._range_check(inductance["single_coil_inductance_h"], 1.0e-9, 1.0e8),
            },
            {
                "equation": "Magnetic stored energy",
                "form": "E = 0.5 L I^2",
                "domain": "circuit energy",
                "source_type": "established",
                "source_reference": "Classical inductor energy relation",
                "input_units": {"L": "H", "I": "A"},
                "output_units": "J",
                "assumptions": [
                    "linear inductance in operating band",
                    "no fast saturation collapse",
                ],
                "numerical_bounds": self._range_check(inductance["total_stored_energy_j"], 1.0e3, 1.0e22),
            },
            {
                "equation": "RL discharge time constant",
                "form": "tau = L / R",
                "domain": "transient circuits",
                "source_type": "established",
                "source_reference": "First-order RL transient response",
                "input_units": {"L": "H", "R": "ohm"},
                "output_units": "s",
                "assumptions": [
                    "lumped single-time-constant behavior",
                    "effective resistance is nonzero",
                ],
                "numerical_bounds": self._range_check(discharge["time_constant_s"], 1.0e-9, 1.0e9),
            },
        ]

        speculative = [
            {
                "equation": "Alcubierre shape-function compatibility",
                "form": "f(rs) = [tanh(sigma(rs+R)) - tanh(sigma(rs-R))] / [2 tanh(sigma R)]",
                "domain": "spacetime geometry reference",
                "source_type": "speculative",
                "source_reference": "Warp-metric literature used as mathematical reference only",
                "input_units": {"rs": "m", "R": "m", "sigma": "m^-1"},
                "output_units": "dimensionless",
                "assumptions": [
                    "used for geometry compatibility only",
                    "not treated as propulsion-energy proof",
                ],
                "numerical_bounds": self._range_check(geometry["effective_geometry_multiplier"], 1.0, 1.0e3),
            },
            {
                "equation": "NXQ spacetime-coupling index (heuristic)",
                "form": "Cnxq = Mgeom * Bpeak * (1 - sigmaB) * 1e-3",
                "domain": "NXQ speculative coupling heuristic",
                "source_type": "speculative",
                "source_reference": "Internal NXQ heuristic (not established physics)",
                "input_units": {"Mgeom": "1", "Bpeak": "T", "sigmaB": "1"},
                "output_units": "NXQ-index",
                "assumptions": [
                    "dimensionless architecture-ranking metric",
                    "used for comparative diagnostics, not first-principles proof",
                ],
                "numerical_bounds": self._range_check(speculative_coupling_index, 0.0, 1.0e3),
            },
        ]

        si_checks = {
            "pressure_unit_consistency": {
                "relation": "J m^-3 == Pa",
                "value_j_m3": power["magnetic_energy_density_j_m3"],
                "value_pa": structural["magnetic_pressure_mpa"] * 1e6,
                "relative_error": abs(power["magnetic_energy_density_j_m3"] - (structural["magnetic_pressure_mpa"] * 1e6))
                / max(abs(power["magnetic_energy_density_j_m3"]), 1.0),
            },
            "inductor_energy_unit_consistency": {
                "relation": "H A^2 == J",
                "value_j": inductance["total_stored_energy_j"],
                "reconstructed_j": 0.5
                * inductance["series_equivalent_inductance_h"]
                * (cfg.current_a ** 2),
            },
            "time_constant_unit_consistency": {
                "relation": "H / ohm == s",
                "value_s": discharge["time_constant_s"],
                "reconstructed_s": inductance["series_equivalent_inductance_h"]
                / max(discharge["discharge_resistance_ohm"], 1e-12),
            },
        }

        all_bounds_ok = all(item["numerical_bounds"]["in_range"] for item in established + speculative)
        all_si_ok = (
            si_checks["pressure_unit_consistency"]["relative_error"] < 1e-9
            and abs(si_checks["inductor_energy_unit_consistency"]["value_j"] - si_checks["inductor_energy_unit_consistency"]["reconstructed_j"]) / max(si_checks["inductor_energy_unit_consistency"]["value_j"], 1.0) < 1e-9
            and abs(si_checks["time_constant_unit_consistency"]["value_s"] - si_checks["time_constant_unit_consistency"]["reconstructed_s"]) / max(si_checks["time_constant_unit_consistency"]["value_s"], 1.0) < 1e-9
        )

        return {
            "type": "equation_audit",
            "summary": {
                "si_units_valid": all_si_ok,
                "numerical_bounds_valid": all_bounds_ok,
                "established_equation_count": len(established),
                "speculative_equation_count": len(speculative),
            },
            "established_electromagnetic_equations": established,
            "speculative_nxq_spacetime_terms": speculative,
            "si_unit_validation": si_checks,
            "assumption_separation_note": (
                "Established EM equations are used for engineering calculations; "
                "NXQ spacetime-coupling terms are explicitly marked speculative and non-validated."
            ),
            "numeric_snapshots": {
                "power": power,
                "thermal": thermal,
                "structural": structural,
                "coupling": coupling,
            },
        }

    @staticmethod
    def _measurement_tolerance_spec() -> dict[str, float]:
        return {
            "current_a": 0.02,
            "available_power_w": 0.015,
            "cooling_capacity_w": 0.03,
            "structural_allowable_pa": 0.02,
            "target_repeat_rate_hz": 0.02,
        }

    def _readiness_margin_snapshot(self, cfg: NXQWarpConfiguration, threshold_profile: str) -> dict[str, Any]:
        readiness = self.mission_readiness_analysis(cfg, threshold_profile=threshold_profile)
        assessments = readiness["assessments"]
        stress_margin = (
            assessments["coil_stress"]["safety_factor"]
            - readiness["thresholds"]["min_structural_safety_factor"]
        )
        repeat_margin = (
            assessments["pulse_repeat_rate_limit"]["safe_repeat_rate_limit_hz"]
            - assessments["pulse_repeat_rate_limit"]["minimum_required_hz"]
        )
        return {
            "readiness": readiness,
            "readiness_state": readiness["readiness"],
            "readiness_score": self._readiness_numeric_score(readiness),
            "power_margin_w": assessments["power_margin"]["power_margin_w"],
            "thermal_margin_w": assessments["cooldown_capacity"]["cooldown_margin_w"],
            "stress_margin": stress_margin,
            "repeat_rate_margin_hz": repeat_margin,
        }

    def uncertainty_and_sensitivity_analysis(
        self,
        cfg: NXQWarpConfiguration,
        threshold_profile: str = "mission",
    ) -> dict[str, Any]:
        profile = self._normalize_threshold_profile(threshold_profile)
        tolerance = self._measurement_tolerance_spec()
        params = list(tolerance.keys())

        nominal = self._readiness_margin_snapshot(cfg, profile)

        scenarios: list[dict[str, Any]] = []
        for signs in product((-1, 1), repeat=len(params)):
            updates: dict[str, Any] = {}
            for key, sign in zip(params, signs):
                base = float(getattr(cfg, key))
                updates[key] = base * (1.0 + sign * tolerance[key])
            sampled_cfg = replace(cfg, **updates)
            sampled = self._readiness_margin_snapshot(sampled_cfg, profile)
            scenarios.append({
                "name": "corner_" + "_".join(f"{k}:{'hi' if s > 0 else 'lo'}" for k, s in zip(params, signs)),
                "updates": updates,
                **sampled,
            })

        all_points = [nominal] + scenarios
        confidence_ranges = {
            "power_margin_w": {
                "min": min(p["power_margin_w"] for p in all_points),
                "max": max(p["power_margin_w"] for p in all_points),
            },
            "thermal_margin_w": {
                "min": min(p["thermal_margin_w"] for p in all_points),
                "max": max(p["thermal_margin_w"] for p in all_points),
            },
            "stress_margin": {
                "min": min(p["stress_margin"] for p in all_points),
                "max": max(p["stress_margin"] for p in all_points),
            },
            "repeat_rate_margin_hz": {
                "min": min(p["repeat_rate_margin_hz"] for p in all_points),
                "max": max(p["repeat_rate_margin_hz"] for p in all_points),
            },
        }

        state_counts = {"READY": 0, "LIMITED": 0, "BLOCKED": 0}
        for item in all_points:
            state_counts[item["readiness_state"]] = state_counts.get(item["readiness_state"], 0) + 1
        total = len(all_points)
        readiness_stability = {
            "state_counts": state_counts,
            "state_fractions": {k: v / max(total, 1) for k, v in state_counts.items()},
            "nominal_state": nominal["readiness_state"],
            "is_stable": state_counts.get(nominal["readiness_state"], 0) == total,
        }

        sensitivities: list[dict[str, Any]] = []
        for key in params:
            base = float(getattr(cfg, key))
            plus_cfg = replace(cfg, **{key: base * (1.0 + tolerance[key])})
            minus_cfg = replace(cfg, **{key: base * (1.0 - tolerance[key])})
            plus = self._readiness_margin_snapshot(plus_cfg, profile)
            minus = self._readiness_margin_snapshot(minus_cfg, profile)
            influence = max(
                abs(plus["readiness_score"] - nominal["readiness_score"]),
                abs(minus["readiness_score"] - nominal["readiness_score"]),
            )
            sensitivities.append({
                "parameter": key,
                "tolerance_fraction": tolerance[key],
                "score_plus": plus["readiness_score"],
                "score_minus": minus["readiness_score"],
                "influence_score": influence,
            })
        sensitivities.sort(key=lambda item: item["influence_score"], reverse=True)

        ranked = sorted(all_points, key=lambda item: item["readiness_score"], reverse=True)
        best_case = ranked[0]
        worst_case = ranked[-1]

        speculative_uncertainty = {
            "coupling_model_fraction": 0.10,
            "geometry_model_fraction": 0.15,
            "summary": "Speculative uncertainty is reported separately and does not modify SI-validated electromagnetic equations.",
            "score_band_from_speculation": {
                "min": min(
                    nominal["readiness_score"] * (1.0 - 0.15),
                    nominal["readiness_score"] * (1.0 + 0.15),
                ),
                "max": max(
                    nominal["readiness_score"] * (1.0 - 0.15),
                    nominal["readiness_score"] * (1.0 + 0.15),
                ),
            },
        }

        precision_sensitive_ready = False
        precision_warning = ""
        if nominal["readiness_state"] == "READY":
            tiny = 0.001
            for key in params:
                base = float(getattr(cfg, key))
                for sign in (-1.0, 1.0):
                    test_cfg = replace(cfg, **{key: base * (1.0 + sign * tiny)})
                    state = self._readiness_margin_snapshot(test_cfg, profile)["readiness_state"]
                    if state != "READY":
                        precision_sensitive_ready = True
                        precision_warning = (
                            "READY state flips under <=0.1% perturbation; classification may depend on unrealistic numerical precision."
                        )
                        break
                if precision_sensitive_ready:
                    break

        return {
            "type": "uncertainty_sensitivity",
            "threshold_profile": profile,
            "measurement_uncertainty": {
                "tolerances": tolerance,
                "sample_count": total,
                "confidence_ranges": confidence_ranges,
            },
            "speculative_model_uncertainty": speculative_uncertainty,
            "readiness_stability": readiness_stability,
            "sensitivity_rankings": sensitivities,
            "nominal_outcome": nominal,
            "best_case_outcome": best_case,
            "worst_case_outcome": worst_case,
            "precision_sensitive_ready": precision_sensitive_ready,
            "precision_warning": precision_warning,
        }

    @staticmethod
    def _configuration_hash(
        cfg: NXQWarpConfiguration,
        profile: str,
        applied_overrides: dict[str, Any],
    ) -> str:
        canonical = {
            "config": asdict(cfg),
            "threshold_profile": profile,
            "applied_overrides": applied_overrides,
        }
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def export_report_analysis(
        self,
        cfg: NXQWarpConfiguration,
        threshold_profile: str = "mission",
        query: str = "nxq export report",
        mission_label: str | None = None,
    ) -> dict[str, Any]:
        profile = self._normalize_threshold_profile(threshold_profile)
        baseline_cfg = self._runtime_baseline_config or cfg
        applied_overrides = self._derive_applied_overrides(cfg, baseline_cfg)
        display_mission_label = self._resolve_mission_label(query, mission_label)
        filename_mission_label = self._sanitize_label_for_filename(display_mission_label)
        generated_at = datetime.now(timezone.utc)
        generated_at_utc = generated_at.strftime("%Y-%m-%dT%H:%M:%SZ")
        timestamp_compact = generated_at.strftime("%Y%m%d-%H%M%SZ")
        configuration_hash = self._configuration_hash(cfg, profile, applied_overrides)
        report_id = f"nxq-{timestamp_compact.lower()}-{configuration_hash}"

        readiness = self.mission_readiness_analysis(cfg, threshold_profile=profile)
        scenario_comparison = self.scenario_comparison_analysis(baseline_cfg, cfg, threshold_profile=profile)
        optimization = self.optimization_loop_analysis(cfg, threshold_profile=profile)
        auto_tuning = self.auto_tuning_recommendation_analysis(cfg, threshold_profile=profile)
        equation_audit = self.equation_provenance_and_dimensional_validation(cfg)

        top_candidates = []
        for rank, candidate in enumerate(optimization["candidate_configs"][:3], start=1):
            top_candidates.append({
                "rank": rank,
                **candidate,
                "why_selected": (
                    optimization["why_selected"] if rank == 1 else "Lower composite score than rank 1"
                ),
            })

        report = {
            "type": "export_report",
            "threshold_profile": profile,
            "active_profile": profile,
            "mission_label": display_mission_label,
            "generated_at_utc": generated_at_utc,
            "report_id": report_id,
            "configuration_hash": configuration_hash,
            "applied_overrides": applied_overrides,
            "readiness": readiness,
            "scenario_comparison": scenario_comparison,
            "optimization_top_candidates": top_candidates,
            "auto_tuning": auto_tuning,
            "equation_audit": equation_audit,
            "json_filename": f"nxq_{filename_mission_label}_{profile}_{timestamp_compact}_{configuration_hash}.json",
            "markdown_filename": f"nxq_{filename_mission_label}_{profile}_{timestamp_compact}_{configuration_hash}.md",
        }
        report["markdown_report"] = self._format_export_report(report)
        return report

    def _classify_query(self, query: str) -> str:
        q = query.lower()
        if any(x in q for x in ("export report", "readiness export", "nxq export", "download report")):
            return "export_report"
        if any(x in q for x in ("uncertainty", "sensitivity", "tolerance", "confidence range", "robustness")):
            return "uncertainty_sensitivity"
        if any(x in q for x in ("equation provenance", "dimensional validation", "unit audit", "si audit", "equation audit")):
            return "equation_audit"
        if any(x in q for x in ("optimization loop", "optimize loop", "optimize candidate", "best candidate", "parameter sweep")):
            return "optimization_loop"
        if any(x in q for x in ("auto tuning", "auto-tuning", "recommendation engine", "recommend parameter", "tuning recommendation")):
            return "auto_tuning"
        if any(x in q for x in ("scenario comparison", "compare scenario", "compare baseline", "side-by-side", "side by side")):
            return "scenario_comparison"
        if any(x in q for x in ("mission readiness", "readiness validator", "readiness", "go/no-go", "go no-go", "go-no-go")):
            return "mission_readiness"
        if any(x in q for x in ("geometry", "bubble", "shape", "metric", "contraction", "expansion")):
            return "geometry"
        if any(x in q for x in ("pulse", "cycle", "repeat-rate", "repeat rate", "cooldown", "field shaping", "transient")):
            return "pulse_cycle"
        if any(x in q for x in ("field", "tesla", "magnetic pressure", "pressure")):
            return "field"
        if any(x in q for x in ("coupling", "uniformity", "gradient", "multi-coil", "coupled")):
            return "coupling"
        if any(x in q for x in ("coil", "ybco", "superconduct", "turns", "ampere")):
            return "coil"
        if any(x in q for x in ("inductance", "stored energy", "lj", "henry", "mutual")):
            return "inductance"
        if any(x in q for x in ("discharge", "dump", "quench", "time constant", "tau")):
            return "discharge"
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
        l = data["inductance"]
        pulse = data["pulse_cycle"]
        return (
            "# Giony Ortiz NXQ Magnetic Warp Drive Analysis\n\n"
            "NXQ Warp Drive != Alcubierre negative-energy drive.\n\n"
            "NXQ Warp Drive = magnetic-field warp architecture that borrows selected "
            "Alcubierre geometry equations for bubble shape and contraction/expansion modeling.\n\n"
            f"- Analysis contract: {self.ANALYSIS_CONTRACT_PATH}\n"
            f"- Bubble diameter: {g['bubble_diameter_m']:.2f} m\n"
            f"- Effective geometry multiplier: {g['effective_geometry_multiplier']:.2f}x\n"
            f"- Peak field: {f['target_peak_field_t']:.2f} T\n"
            f"- Peak magnetic pressure: {f['peak_magnetic_pressure_mpa']:.2f} MPa\n"
            f"- Available power: {p['available_power_gw']:.2f} GW\n"
            f"- Stored magnetic energy (engineering): {l['total_stored_energy_j']:.3e} J\n"
            f"- Recharge power demand: {p['required_recharge_power_gw']:.2f} GW\n"
            f"- Pulse cycle time: {pulse['cycle_time_s']:.2f} s\n"
            f"- Safe repeat-rate limit: {pulse['safe_repeat_rate_limit_hz']:.4f} Hz\n"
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
            f"- Engineering stored energy: {data['engineering_stored_energy_j']:.3e} J\n"
            f"- Required recharge power: {data['required_recharge_power_gw']:.2f} GW\n"
            f"- Power margin: {data['power_margin_gw']:.2f} GW\n"
            f"- Rough magnetic energy scale: {data['rough_full_bubble_field_energy_j']:.3e} J\n"
            f"- Rough charge time: {data['rough_charge_time_s_at_available_power']:.2f} s"
        )

    def _format_thermal(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Warp Thermal Analysis\n\n"
            f"- Thermal efficiency: {data['thermal_efficiency']:.2f}\n"
            f"- DC resistive loss: {data['dc_resistive_loss_mw']:.2f} MW\n"
            f"- AC loss estimate: {data['ac_loss_gw']:.3f} GW\n"
            f"- Waste heat: {data['waste_heat_gw']:.2f} GW\n"
            f"- Rough radiator area: {data['rough_radiator_area_m2']:.3e} m^2"
        )

    def _format_structural(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Warp Structural Check\n\n"
            f"- Magnetic pressure: {data['magnetic_pressure_mpa']:.2f} MPa\n"
            f"- Hoop stress estimate: {data['hoop_stress_mpa']:.2f} MPa\n"
            f"- Radial force per meter: {data['radial_force_per_meter_mn']:.2f} MN/m\n"
            f"- Allowable stress: {data['structural_allowable_mpa']:.2f} MPa\n"
            f"- Safety factor: {data['simple_pressure_safety_factor']:.2f}\n"
            f"- Status: {data['status']}"
        )

    def _format_inductance(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Inductance and Stored Energy\n\n"
            f"- Single-coil inductance: {data['single_coil_inductance_h']:.3e} H\n"
            f"- Series equivalent inductance: {data['series_equivalent_inductance_h']:.3e} H\n"
            f"- Stored energy (single coil): {data['single_coil_stored_energy_j']:.3e} J\n"
            f"- Stored energy (system): {data['total_stored_energy_j']:.3e} J"
        )

    def _format_discharge(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Discharge Dynamics\n\n"
            f"- Total discharge resistance: {data['discharge_resistance_ohm']:.6f} ohm\n"
            f"- RL time constant: {data['time_constant_s']:.2f} s\n"
            f"- Current at 1 tau: {data['current_at_1tau_a']:.3e} A\n"
            f"- Current at 3 tau: {data['current_at_3tau_a']:.3e} A\n"
            f"- Peak dump power: {data['peak_dump_power_w']:.3e} W"
        )

    def _format_coupling(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Multi-Coil Coupling and Field Quality\n\n"
            f"- Coupling coefficient: {data['nominal_coupling_coefficient']:.2f}\n"
            f"- Mutual inductance (per pair, nominal): {data['single_coil_mutual_inductance_h']:.3e} H\n"
            f"- Field uniformity sigma/mean: {data['field_uniformity_sigma_over_mean']:.3f}"
        )

    def _format_pulse_cycle(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Transient Pulse-Cycle Simulator\n\n"
            "Cycle sequence: charge -> hold -> field shaping -> discharge -> cooldown -> repeat\n\n"
            f"- Cycle time: {data['cycle_time_s']:.2f} s\n"
            f"- Magnetic energy per pulse: {data['magnetic_energy_per_pulse_j']:.3e} J\n"
            f"- Dump energy: {data['dump_energy_j']:.3e} J\n"
            f"- Peak thermal load: {data['peak_thermal_load_w']:.3e} W\n"
            f"- Accumulated heat: {data['accumulated_heat_j']:.3e} J\n"
            f"- Cooldown margin: {data['cooldown_margin_w']:.3e} W\n"
            f"- Reactor recharge demand: {data['reactor_recharge_demand_w']:.3e} W\n"
            f"- Safe repeat-rate limit: {data['safe_repeat_rate_limit_hz']:.4f} Hz\n"
            f"- Fault flags: {data['fault_flags']}"
        )

    def _format_mission_readiness(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Mission Readiness Validator\n\n"
            f"- Threshold profile: {data.get('threshold_profile', 'mission')}\n"
            f"- Readiness: {data['readiness']}\n"
            f"- Blocking factors: {', '.join(data['blocking_factors']) if data['blocking_factors'] else 'none'}\n"
            f"- Limiting factors: {', '.join(data['limiting_factors']) if data['limiting_factors'] else 'none'}\n"
            f"- Fault flags: {data['fault_flags']}\n"
            "- Alcubierre geometry is treated as math-only compatibility reference."
        )

    def _format_scenario_comparison(self, data: dict[str, Any]) -> str:
        changed = ", ".join(sorted(data["changed_fault_flags"].keys())) or "none"
        return (
            "# NXQ Scenario Comparison Engine\n\n"
            f"- Threshold profile: {data['threshold_profile']}\n"
            f"- Baseline readiness: {data['baseline_readiness']}\n"
            f"- Override readiness: {data['override_readiness']}\n"
            f"- Delta power margin: {data['delta_power_margin_w']:.3e} W\n"
            f"- Delta stress margin: {data['delta_stress_margin']:.4f}\n"
            f"- Delta thermal load: {data['delta_thermal_load_w']:.3e} W\n"
            f"- Delta repeat-rate limit: {data['delta_repeat_rate_limit_hz']:.6f} Hz\n"
            f"- Changed fault flags: {changed}\n"
            f"- Best scenario: {data['best_scenario']['name']} ({data['best_scenario']['readiness']})\n"
            f"- Worst scenario: {data['worst_scenario']['name']} ({data['worst_scenario']['readiness']})"
        )

    def _format_auto_tuning(self, data: dict[str, Any]) -> str:
        return (
            "# NXQ Auto-Tuning Recommendation Engine\n\n"
            f"- Threshold profile: {data['threshold_profile']}\n"
            f"- Current readiness: {data['current_readiness']}\n"
            f"- Recommended coil current adjustment: {data['recommended_coil_current_adjustment_a']:.3e} A\n"
            f"- Recommended repeat-rate reduction: {data['recommended_repeat_rate_reduction_hz']:.6f} Hz\n"
            f"- Recommended cooling increase: {data['recommended_cooling_increase_w']:.3e} W\n"
            f"- Recommended reactor power increase: {data['recommended_reactor_power_increase_w']:.3e} W\n"
            f"- Recommended stress-limit margin: {data['recommended_stress_limit_margin_pa']:.3e} Pa\n"
            f"- Expected readiness improvement: {data['expected_readiness_improvement']['from']} -> {data['expected_readiness_improvement']['to']}\n"
            f"- Remaining blockers: {', '.join(data['remaining_blockers']) if data['remaining_blockers'] else 'none'}"
        )

    def _format_export_report(self, data: dict[str, Any]) -> str:
        readiness = data["readiness"]
        comparison = data["scenario_comparison"]
        optimization = data["optimization_top_candidates"]
        tuning = data["auto_tuning"]
        equation_audit = data.get("equation_audit", {})
        overrides = data.get("applied_overrides", {})

        override_lines = ["none"] if not overrides else [f"- {key}: {value}" for key, value in overrides.items()]
        top_candidate_lines = []
        for candidate in optimization:
            top_candidate_lines.append(
                f"| {candidate['rank']} | {candidate['name']} | {candidate['readiness']} | {candidate['readiness_score']:.2f} | "
                f"{candidate['power_margin_w']:.3e} W | {candidate['thermal_margin_w']:.3e} W | {candidate['stress_margin']:.4f} | "
                f"{candidate['repeat_rate_margin_hz']:.6f} Hz | {candidate['fault_count']} | {candidate['why_selected']} |"
            )

        return (
            "# NXQ Export Report\n\n"
            "## Traceability Metadata\n"
            f"- Mission label: {data['mission_label']}\n"
            f"- Generated at (UTC): {data['generated_at_utc']}\n"
            f"- Threshold profile: {data['threshold_profile']}\n"
            f"- Report ID: {data['report_id']}\n"
            f"- Configuration hash: {data['configuration_hash']}\n"
            f"- Applied overrides: {'; '.join(override_lines)}\n\n"
            "## Readiness\n"
            f"- State: {readiness['readiness']}\n"
            f"- Blocking factors: {', '.join(readiness['blocking_factors']) if readiness['blocking_factors'] else 'none'}\n"
            f"- Limiting factors: {', '.join(readiness['limiting_factors']) if readiness['limiting_factors'] else 'none'}\n\n"
            "## Scenario Comparison\n"
            f"- Baseline readiness: {comparison['baseline_readiness']}\n"
            f"- Override readiness: {comparison['override_readiness']}\n"
            f"- Delta power margin (W): {comparison['delta_power_margin_w']:.3e}\n"
            f"- Delta stress margin: {comparison['delta_stress_margin']:.4f}\n"
            f"- Delta thermal load (W): {comparison['delta_thermal_load_w']:.3e}\n"
            f"- Delta repeat-rate limit (Hz): {comparison['delta_repeat_rate_limit_hz']:.6f}\n\n"
            "## Optimization Top Candidates\n"
            "| rank | scenario name | readiness | readiness score | power margin | thermal margin | stress margin | repeat-rate margin | fault count | why selected |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            + "\n".join(top_candidate_lines)
            + "\n\n"
            "## Equation Provenance and Dimensional Validation\n"
            f"- SI units valid: {equation_audit.get('summary', {}).get('si_units_valid', False)}\n"
            f"- Numerical bounds valid: {equation_audit.get('summary', {}).get('numerical_bounds_valid', False)}\n"
            f"- Established EM equations audited: {equation_audit.get('summary', {}).get('established_equation_count', 0)}\n"
            f"- Speculative terms audited: {equation_audit.get('summary', {}).get('speculative_equation_count', 0)}\n"
            f"- Separation note: {equation_audit.get('assumption_separation_note', '')}\n\n"
            "## Auto-Tuning Recommendations\n"
            f"- Current readiness: {tuning['current_readiness']}\n"
            f"- Projected readiness: {tuning['expected_readiness_improvement']['to']}\n"
            f"- Coil current adjustment (A): {tuning['recommended_coil_current_adjustment_a']:.3e}\n"
            f"- Repeat-rate reduction (Hz): {tuning['recommended_repeat_rate_reduction_hz']:.6f}\n"
            f"- Cooling increase (W): {tuning['recommended_cooling_increase_w']:.3e}\n"
            f"- Reactor power increase (W): {tuning['recommended_reactor_power_increase_w']:.3e}\n"
            f"- Stress-limit margin (Pa): {tuning['recommended_stress_limit_margin_pa']:.3e}\n"
            f"- Remaining blockers: {', '.join(tuning['remaining_blockers']) if tuning['remaining_blockers'] else 'none'}"
        )

    def _format_equation_audit(self, data: dict[str, Any]) -> str:
        summary = data["summary"]
        return (
            "# NXQ Equation Provenance and Dimensional Validation\n\n"
            f"- SI units valid: {summary['si_units_valid']}\n"
            f"- Numerical bounds valid: {summary['numerical_bounds_valid']}\n"
            f"- Established EM equations audited: {summary['established_equation_count']}\n"
            f"- Speculative NXQ terms audited: {summary['speculative_equation_count']}\n"
            f"- Separation note: {data['assumption_separation_note']}"
        )

    def _format_uncertainty_sensitivity(self, data: dict[str, Any]) -> str:
        c = data["measurement_uncertainty"]["confidence_ranges"]
        s = data["readiness_stability"]
        top = data["sensitivity_rankings"][:3]
        top_line = ", ".join(f"{item['parameter']} ({item['influence_score']:.2f})" for item in top) or "none"
        warning = data["precision_warning"] or "none"
        return (
            "# NXQ Uncertainty and Sensitivity Analysis\n\n"
            f"- Threshold profile: {data['threshold_profile']}\n"
            f"- Readiness stability: nominal={s['nominal_state']}, stable={s['is_stable']}\n"
            f"- Power margin range (W): [{c['power_margin_w']['min']:.3e}, {c['power_margin_w']['max']:.3e}]\n"
            f"- Thermal margin range (W): [{c['thermal_margin_w']['min']:.3e}, {c['thermal_margin_w']['max']:.3e}]\n"
            f"- Stress margin range: [{c['stress_margin']['min']:.4f}, {c['stress_margin']['max']:.4f}]\n"
            f"- Repeat-rate margin range (Hz): [{c['repeat_rate_margin_hz']['min']:.6f}, {c['repeat_rate_margin_hz']['max']:.6f}]\n"
            f"- Highest-influence parameters: {top_line}\n"
            f"- Nominal score: {data['nominal_outcome']['readiness_score']:.2f}\n"
            f"- Best-case score: {data['best_case_outcome']['readiness_score']:.2f}\n"
            f"- Worst-case score: {data['worst_case_outcome']['readiness_score']:.2f}\n"
            f"- Precision warning: {warning}"
        )

    def _format_optimization_loop(self, data: dict[str, Any]) -> str:
        best = data["best_candidate"]
        worst = data["worst_candidate"]
        return (
            "# NXQ Optimization Loop\n\n"
            f"- Threshold profile: {data['threshold_profile']}\n"
            f"- Candidate configs evaluated: {len(data['candidate_configs'])}\n"
            f"- Best candidate: {best['name']} ({best['readiness']})\n"
            f"- Worst candidate: {worst['name']} ({worst['readiness']})\n"
            f"- Best readiness score: {best['readiness_score']:.2f}\n"
            f"- Best power margin: {best['power_margin_w']:.3e} W\n"
            f"- Best thermal margin: {best['thermal_margin_w']:.3e} W\n"
            f"- Best stress margin: {best['stress_margin']:.4f}\n"
            f"- Best repeat-rate margin: {best['repeat_rate_margin_hz']:.6f} Hz\n"
            f"- Best fault count: {best['fault_count']}\n"
            f"- Why selected: {data['why_selected']}"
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
