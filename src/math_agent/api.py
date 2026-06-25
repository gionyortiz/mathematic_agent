"""FastAPI REST interface for the Math Agent.

Run with:
    uvicorn math_agent.api:app --reload
"""

from __future__ import annotations

from typing import Any, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .integration.agent import MathAgent

app = FastAPI(title="Mathematical Intelligence System", version="1.0.0")
agent = MathAgent()


class SolveRequest(BaseModel):
    query: str
    mode: Optional[str] = None


class ExprRequest(BaseModel):
    expression: str
    symbol: str = "x"
    order: int = 1


class IntegralRequest(BaseModel):
    expression: str
    symbol: str = "x"
    lower: Optional[float] = None
    upper: Optional[float] = None


class OrbitRequest(BaseModel):
    radius: float


class HohmannRequest(BaseModel):
    r1: float
    r2: float


class RSARequest(BaseModel):
    text: str
    bits: int = 256


class MonteCarloPiRequest(BaseModel):
    samples: int = 100000
    seed: Optional[int] = None


class MonteCarloIntegralRequest(BaseModel):
    expression: str
    a: float
    b: float
    samples: int = 100000
    seed: Optional[int] = None


class MonteCarloWalkRequest(BaseModel):
    steps: int = 100
    trials: int = 10000
    seed: Optional[int] = None


class MonteCarloAntitheticIntegralRequest(BaseModel):
    expression: str
    a: float
    b: float
    pairs: int = 50000
    seed: Optional[int] = None


class MonteCarlo2DWalkRequest(BaseModel):
    steps: int = 100
    trials: int = 10000
    sample_paths: int = 25
    seed: Optional[int] = None


class BrownianRequest(BaseModel):
    horizon: float = 1.0
    steps: int = 500
    paths: int = 2000
    sample_paths: int = 25
    seed: Optional[int] = None


class OptionPricingRequest(BaseModel):
    s0: float
    strike: float
    maturity: float
    rate: float
    sigma: float
    paths: int = 200000
    option_type: str = "call"
    antithetic: bool = True
    seed: Optional[int] = None


@app.get("/")
def root() -> dict:
    return {"agent": "Mathematical Intelligence System", "version": "1.0.0", "status": "online"}


@app.post("/solve")
def solve(req: SolveRequest) -> dict:
    if req.mode:
        agent.set_mode(req.mode)
    return {"result": agent.solve(req.query), "routing": agent.classify(req.query)}


@app.post("/calculus/derivative")
def derivative(req: ExprRequest) -> dict:
    try:
        return {"derivative": agent.calculus.derivative(req.expression, req.symbol, req.order)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/calculus/integral")
def integral(req: IntegralRequest) -> dict:
    try:
        return {"integral": agent.calculus.integral(req.expression, req.symbol, req.lower, req.upper)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/orbit/velocity")
def orbit_velocity(req: OrbitRequest) -> dict:
    return {"orbital_velocity_m_s": agent.orbital.orbital_velocity(req.radius)}


@app.post("/orbit/hohmann")
def orbit_hohmann(req: HohmannRequest) -> dict:
    return agent.orbital.hohmann_transfer(req.r1, req.r2)


@app.post("/rsa/demo")
def rsa_demo(req: RSARequest) -> dict:
    keys = agent.rsa.generate_keys(bits=req.bits)
    cipher: List[int] = agent.rsa.encrypt_text(req.text, keys.public)
    recovered = agent.rsa.decrypt_text(cipher, keys.private)
    return {"public_key": keys.public, "cipher": cipher, "recovered": recovered}


@app.post("/monte-carlo/pi")
def monte_carlo_pi(req: MonteCarloPiRequest) -> dict:
    return agent.monte_carlo.estimate_pi(samples=req.samples, seed=req.seed)


@app.post("/monte-carlo/integral")
def monte_carlo_integral(req: MonteCarloIntegralRequest) -> dict:
    return agent.monte_carlo.integrate(
        expression=req.expression,
        a=req.a,
        b=req.b,
        samples=req.samples,
        seed=req.seed,
    )


@app.post("/monte-carlo/random-walk")
def monte_carlo_random_walk(req: MonteCarloWalkRequest) -> dict:
    return agent.monte_carlo.random_walk_1d(steps=req.steps, trials=req.trials, seed=req.seed)


@app.post("/monte-carlo/integral-antithetic")
def monte_carlo_integral_antithetic(req: MonteCarloAntitheticIntegralRequest) -> dict:
    return agent.monte_carlo.integrate_antithetic(
        expression=req.expression,
        a=req.a,
        b=req.b,
        pairs=req.pairs,
        seed=req.seed,
    )


@app.post("/monte-carlo/random-walk-2d")
def monte_carlo_random_walk_2d(req: MonteCarlo2DWalkRequest) -> dict:
    return agent.monte_carlo.random_walk_2d_diagnostics(
        steps=req.steps,
        trials=req.trials,
        sample_paths=req.sample_paths,
        seed=req.seed,
    )


@app.post("/monte-carlo/brownian-1d")
def monte_carlo_brownian_1d(req: BrownianRequest) -> dict:
    return agent.monte_carlo.brownian_motion_1d(
        horizon=req.horizon,
        steps=req.steps,
        paths=req.paths,
        sample_paths=req.sample_paths,
        seed=req.seed,
    )


@app.post("/monte-carlo/option-price")
def monte_carlo_option_price(req: OptionPricingRequest) -> dict:
    return agent.monte_carlo.black_scholes_option_price_mc(
        s0=req.s0,
        strike=req.strike,
        maturity=req.maturity,
        rate=req.rate,
        sigma=req.sigma,
        paths=req.paths,
        option_type=req.option_type,
        antithetic=req.antithetic,
        seed=req.seed,
    )


class WarpDriveQuery(BaseModel):
    query: str


class NXQParameterOverrides(BaseModel):
    coil_current: Optional[float] = None
    coil_radius: Optional[float] = None
    turn_count: Optional[int] = None
    reactor_power: Optional[float] = None
    cooling_capacity: Optional[float] = None
    max_coil_temperature: Optional[float] = None
    stress_limit: Optional[float] = None
    repeat_rate_target: Optional[float] = None


class NXQWarpRequest(BaseModel):
    query: Optional[str] = None
    profile: Optional[str] = None
    overrides: Optional[NXQParameterOverrides] = None


class WarpReadinessRequest(BaseModel):
    query: Optional[str] = None
    profile: str = "mission"
    overrides: Optional[NXQParameterOverrides] = None


class WarpScenarioCompareRequest(BaseModel):
    query: Optional[str] = None
    profile: str = "mission"
    overrides: Optional[NXQParameterOverrides] = None


class WarpAutoTuneRequest(BaseModel):
    query: Optional[str] = None
    profile: str = "mission"
    overrides: Optional[NXQParameterOverrides] = None


class WarpOptimizationRequest(BaseModel):
    query: Optional[str] = None
    profile: str = "mission"
    overrides: Optional[NXQParameterOverrides] = None


class WarpUncertaintyRequest(BaseModel):
    query: Optional[str] = None
    profile: str = "mission"
    overrides: Optional[NXQParameterOverrides] = None


class WarpExportRequest(BaseModel):
    query: Optional[str] = None
    profile: str = "mission"
    overrides: Optional[NXQParameterOverrides] = None
    mission_label: Optional[str] = None


def _validate_threshold_profile(profile: str | None) -> str:
    if not profile:
        return "mission"
    normalized = profile.strip().lower()
    if normalized not in {"testbed", "conservative", "aggressive", "mission"}:
        raise HTTPException(status_code=400, detail="Invalid profile. Use testbed, conservative, aggressive, or mission.")
    return normalized


def _resolve_overrides(overrides: NXQParameterOverrides | None) -> dict[str, Any] | None:
    if not overrides:
        return None
    payload = overrides.model_dump(exclude_none=True)
    return payload or None


def _expert_payload(result: Any) -> dict:
    context = getattr(result, "context", None)
    if context is None and hasattr(result, "as_dict"):
        context = result.as_dict()
    return {
        "ok": getattr(result, "ok", True),
        "answer": str(getattr(result, "answer", result)),
        "context": context or {},
    }


@app.post("/warp-drive/nxq")
def warp_drive_nxq(req: NXQWarpRequest) -> dict:
    profile = _validate_threshold_profile(req.profile)
    overrides = _resolve_overrides(req.overrides)
    query = req.query or "nxq magnetic warp overview"
    try:
        result = agent.nxq_magnetic_warp_drive.run_with_overrides(
            query=query,
            overrides=overrides,
            threshold_profile=profile,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _expert_payload(result)


@app.post("/warp-drive/academic")
def warp_drive_academic(req: WarpDriveQuery) -> dict:
    result = agent.academic_warp_theory.run(req.query or "alcubierre warp theory")
    return _expert_payload(result)


@app.post("/warp-drive/alcubierre")
def warp_drive_alcubierre(req: WarpDriveQuery) -> dict:
    result = agent.academic_warp_theory.run(req.query or "alcubierre metric")
    return _expert_payload(result)


@app.post("/warp-drive/energy")
def warp_drive_energy(req: WarpDriveQuery) -> dict:
    result = agent.academic_warp_theory.run(req.query or "negative energy density")
    return _expert_payload(result)


@app.post("/warp-drive/stability")
def warp_drive_stability(req: WarpDriveQuery) -> dict:
    result = agent.academic_warp_theory.run(req.query or "hawking radiation stability")
    return _expert_payload(result)


@app.post("/warp-drive/geometry")
def warp_drive_geometry(req: WarpDriveQuery) -> dict:
    result = agent.nxq_magnetic_warp_drive.run(req.query or "nxq warp bubble geometry")
    return _expert_payload(result)


@app.post("/warp-drive/overview")
def warp_drive_overview(req: WarpDriveQuery) -> dict:
    result = agent.nxq_magnetic_warp_drive.run(req.query or "nxq warp drive overview")
    return _expert_payload(result)


@app.post("/warp-drive/nxq/readiness")
def warp_drive_nxq_readiness(req: WarpReadinessRequest) -> dict:
    profile = _validate_threshold_profile(req.profile)
    overrides = _resolve_overrides(req.overrides)
    base_query = req.query or "nxq mission readiness validator"
    try:
        result = agent.nxq_magnetic_warp_drive.run_with_overrides(
            query=base_query,
            overrides=overrides,
            threshold_profile=profile,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    payload = _expert_payload(result)
    analysis = payload.get("context", {}).get("analysis", {})

    if analysis.get("type") == "mission_readiness":
        payload["readiness"] = {
            "state": analysis.get("readiness", "BLOCKED"),
            "threshold_profile": analysis.get("threshold_profile", profile),
            "blocking_factors": analysis.get("blocking_factors", []),
            "limiting_factors": analysis.get("limiting_factors", []),
            "fault_flags": analysis.get("fault_flags", {}),
        }

    return payload


@app.post("/warp-drive/nxq/compare")
def warp_drive_nxq_compare(req: WarpScenarioCompareRequest) -> dict:
    profile = _validate_threshold_profile(req.profile)
    overrides = _resolve_overrides(req.overrides)
    compare_query = req.query or "nxq scenario comparison engine"
    try:
        result = agent.nxq_magnetic_warp_drive.run_with_overrides(
            query=compare_query,
            overrides=overrides,
            threshold_profile=profile,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    payload = _expert_payload(result)
    analysis = payload.get("context", {}).get("analysis", {})

    if analysis.get("type") == "scenario_comparison":
        payload["comparison"] = {
            "baseline_readiness": analysis.get("baseline_readiness"),
            "override_readiness": analysis.get("override_readiness"),
            "delta_power_margin_w": analysis.get("delta_power_margin_w"),
            "delta_stress_margin": analysis.get("delta_stress_margin"),
            "delta_thermal_load_w": analysis.get("delta_thermal_load_w"),
            "delta_repeat_rate_limit_hz": analysis.get("delta_repeat_rate_limit_hz"),
            "changed_fault_flags": analysis.get("changed_fault_flags", {}),
            "best_scenario": analysis.get("best_scenario", {}),
            "worst_scenario": analysis.get("worst_scenario", {}),
            "threshold_profile": analysis.get("threshold_profile", profile),
        }

    return payload


@app.post("/warp-drive/nxq/autotune")
def warp_drive_nxq_autotune(req: WarpAutoTuneRequest) -> dict:
    profile = _validate_threshold_profile(req.profile)
    overrides = _resolve_overrides(req.overrides)
    query = req.query or "nxq auto tuning recommendation engine"
    try:
        result = agent.nxq_magnetic_warp_drive.run_with_overrides(
            query=query,
            overrides=overrides,
            threshold_profile=profile,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    payload = _expert_payload(result)
    analysis = payload.get("context", {}).get("analysis", {})

    if analysis.get("type") == "auto_tuning":
        payload["recommendations"] = {
            "recommended_coil_current_adjustment_a": analysis.get("recommended_coil_current_adjustment_a", 0.0),
            "recommended_repeat_rate_reduction_hz": analysis.get("recommended_repeat_rate_reduction_hz", 0.0),
            "recommended_cooling_increase_w": analysis.get("recommended_cooling_increase_w", 0.0),
            "recommended_reactor_power_increase_w": analysis.get("recommended_reactor_power_increase_w", 0.0),
            "recommended_stress_limit_margin_pa": analysis.get("recommended_stress_limit_margin_pa", 0.0),
            "expected_readiness_improvement": analysis.get("expected_readiness_improvement", {}),
            "remaining_blockers": analysis.get("remaining_blockers", []),
            "threshold_profile": analysis.get("threshold_profile", profile),
        }

    return payload


@app.post("/warp-drive/nxq/optimize")
def warp_drive_nxq_optimize(req: WarpOptimizationRequest) -> dict:
    profile = _validate_threshold_profile(req.profile)
    overrides = _resolve_overrides(req.overrides)
    query = req.query or "nxq optimization loop"
    try:
        result = agent.nxq_magnetic_warp_drive.run_with_overrides(
            query=query,
            overrides=overrides,
            threshold_profile=profile,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    payload = _expert_payload(result)
    analysis = payload.get("context", {}).get("analysis", {})

    if analysis.get("type") == "optimization_loop":
        payload["optimization"] = {
            "threshold_profile": analysis.get("threshold_profile", profile),
            "candidate_configs": analysis.get("candidate_configs", []),
            "best_candidate": analysis.get("best_candidate", {}),
            "worst_candidate": analysis.get("worst_candidate", {}),
            "why_selected": analysis.get("why_selected", ""),
        }

    return payload


@app.post("/warp-drive/nxq/uncertainty")
def warp_drive_nxq_uncertainty(req: WarpUncertaintyRequest) -> dict:
    profile = _validate_threshold_profile(req.profile)
    overrides = _resolve_overrides(req.overrides)
    query = req.query or "nxq uncertainty and sensitivity analysis"
    try:
        result = agent.nxq_magnetic_warp_drive.run_with_overrides(
            query=query,
            overrides=overrides,
            threshold_profile=profile,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    payload = _expert_payload(result)
    analysis = payload.get("context", {}).get("analysis", {})

    if analysis.get("type") == "uncertainty_sensitivity":
        payload["uncertainty"] = {
            "threshold_profile": analysis.get("threshold_profile", profile),
            "measurement_uncertainty": analysis.get("measurement_uncertainty", {}),
            "speculative_model_uncertainty": analysis.get("speculative_model_uncertainty", {}),
            "readiness_stability": analysis.get("readiness_stability", {}),
            "sensitivity_rankings": analysis.get("sensitivity_rankings", []),
            "nominal_outcome": analysis.get("nominal_outcome", {}),
            "best_case_outcome": analysis.get("best_case_outcome", {}),
            "worst_case_outcome": analysis.get("worst_case_outcome", {}),
            "precision_sensitive_ready": analysis.get("precision_sensitive_ready", False),
            "precision_warning": analysis.get("precision_warning", ""),
        }

    return payload


@app.post("/warp-drive/nxq/export")
def warp_drive_nxq_export(req: WarpExportRequest) -> dict:
    profile = _validate_threshold_profile(req.profile)
    overrides = _resolve_overrides(req.overrides)
    query = req.query or "nxq export report"
    try:
        result = agent.nxq_magnetic_warp_drive.run_with_overrides(
            query=query,
            overrides=overrides,
            threshold_profile=profile,
            mission_label=req.mission_label,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    payload = _expert_payload(result)
    analysis = payload.get("context", {}).get("analysis", {})

    if analysis.get("type") == "export_report":
        payload["export"] = {
            "threshold_profile": analysis.get("threshold_profile", profile),
            "active_profile": analysis.get("active_profile", profile),
            "mission_label": analysis.get("mission_label", "mission"),
            "generated_at_utc": analysis.get("generated_at_utc", ""),
            "report_id": analysis.get("report_id", ""),
            "configuration_hash": analysis.get("configuration_hash", ""),
            "applied_overrides": analysis.get("applied_overrides", {}),
            "readiness": analysis.get("readiness", {}),
            "scenario_comparison": analysis.get("scenario_comparison", {}),
            "optimization_top_candidates": analysis.get("optimization_top_candidates", []),
            "auto_tuning": analysis.get("auto_tuning", {}),
            "equation_audit": analysis.get("equation_audit", {}),
            "json_filename": analysis.get("json_filename", "nxq_export_report.json"),
            "markdown_filename": analysis.get("markdown_filename", "nxq_export_report.md"),
            "markdown_report": analysis.get("markdown_report", ""),
        }

    return payload
