"""Streamlit dashboard for the Mathematical Intelligence System.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib.pyplot as plt
import streamlit as st
import sympy as sp

# Ensure dashboard uses local workspace package code from src/.
ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from math_agent import MathAgent
from math_agent.viz import plots

st.set_page_config(page_title="Mathematical Intelligence System", page_icon="🚀", layout="wide")

agent = MathAgent()


def _extract_mission_readiness(context: dict | None) -> dict | None:
    if not context:
        return None
    analysis = context.get("analysis", {})
    if analysis.get("type") == "mission_readiness":
        return analysis
    if analysis.get("type") == "overview":
        mission = analysis.get("mission_readiness", {})
        if isinstance(mission, dict) and mission.get("type") == "mission_readiness":
            return mission
    return None


def _extract_scenario_comparison(context: dict | None) -> dict | None:
    if not context:
        return None
    analysis = context.get("analysis", {})
    if analysis.get("type") == "scenario_comparison":
        return analysis
    return None


def _extract_auto_tuning(context: dict | None) -> dict | None:
    if not context:
        return None
    analysis = context.get("analysis", {})
    if analysis.get("type") == "auto_tuning":
        return analysis
    return None


def _extract_optimization(context: dict | None) -> dict | None:
    if not context:
        return None
    analysis = context.get("analysis", {})
    if analysis.get("type") == "optimization_loop":
        return analysis
    return None


def _extract_export_report(context: dict | None) -> dict | None:
    if not context:
        return None
    analysis = context.get("analysis", {})
    if analysis.get("type") == "export_report":
        return analysis
    return None


def _extract_uncertainty(context: dict | None) -> dict | None:
    if not context:
        return None
    analysis = context.get("analysis", {})
    if analysis.get("type") == "uncertainty_sensitivity":
        return analysis
    return None


def _render_readiness_summary_card(readiness: dict) -> None:
    state = str(readiness.get("readiness", "BLOCKED")).upper()
    profile = str(readiness.get("threshold_profile", "mission"))
    color = {
        "READY": "green",
        "LIMITED": "orange",
        "BLOCKED": "red",
    }.get(state, "red")

    st.markdown("### NXQ Mission Readiness Summary")
    st.caption(f"Threshold profile: {profile}")
    st.markdown(f"**Status:** :{color}[{state}]")

    c1, c2, c3 = st.columns(3)
    c1.metric("Blocking factors", len(readiness.get("blocking_factors", [])))
    c2.metric("Limiting factors", len(readiness.get("limiting_factors", [])))
    c3.metric("Fault flags active", sum(1 for v in readiness.get("fault_flags", {}).values() if v is True))

    blocking = readiness.get("blocking_factors", [])
    limiting = readiness.get("limiting_factors", [])
    fault_flags = readiness.get("fault_flags", {})

    if blocking:
        st.error(f"Blocking factors: {', '.join(blocking)}")
    else:
        st.success("Blocking factors: none")

    if limiting:
        st.warning(f"Limiting factors: {', '.join(limiting)}")
    else:
        st.info("Limiting factors: none")

    active_faults = [name for name, active in fault_flags.items() if active is True]
    if active_faults:
        st.error(f"Active fault flags: {', '.join(active_faults)}")
    else:
        st.success("Active fault flags: none")


def _render_scenario_comparison_card(comparison: dict) -> None:
    st.markdown("### NXQ Scenario Comparison Summary")
    st.caption(f"Threshold profile: {comparison.get('threshold_profile', 'mission')}")

    c1, c2 = st.columns(2)
    c1.metric("Baseline readiness", comparison.get("baseline_readiness", "unknown"))
    c2.metric("Override readiness", comparison.get("override_readiness", "unknown"))

    c3, c4 = st.columns(2)
    c3.metric("Delta power margin (W)", f"{comparison.get('delta_power_margin_w', 0.0):.3e}")
    c4.metric("Delta stress margin", f"{comparison.get('delta_stress_margin', 0.0):.4f}")

    c5, c6 = st.columns(2)
    c5.metric("Delta thermal load (W)", f"{comparison.get('delta_thermal_load_w', 0.0):.3e}")
    c6.metric("Delta repeat-rate (Hz)", f"{comparison.get('delta_repeat_rate_limit_hz', 0.0):.6f}")

    changed_faults = sorted(comparison.get("changed_fault_flags", {}).keys())
    st.info(f"Changed fault flags: {', '.join(changed_faults) if changed_faults else 'none'}")

    best = comparison.get("best_scenario", {})
    worst = comparison.get("worst_scenario", {})
    st.success(f"Best scenario: {best.get('name', 'unknown')} ({best.get('readiness', 'unknown')})")
    st.warning(f"Worst scenario: {worst.get('name', 'unknown')} ({worst.get('readiness', 'unknown')})")


def _render_auto_tuning_card(tuning: dict) -> None:
    st.markdown("### NXQ Auto-Tuning Recommendations")
    st.caption(f"Threshold profile: {tuning.get('threshold_profile', 'mission')}")

    c1, c2 = st.columns(2)
    c1.metric("Current readiness", tuning.get("current_readiness", "unknown"))
    improvement = tuning.get("expected_readiness_improvement", {})
    c2.metric("Projected readiness", improvement.get("to", "unknown"))

    c3, c4 = st.columns(2)
    c3.metric("Coil current adjustment (A)", f"{tuning.get('recommended_coil_current_adjustment_a', 0.0):.3e}")
    c4.metric("Repeat-rate reduction (Hz)", f"{tuning.get('recommended_repeat_rate_reduction_hz', 0.0):.6f}")

    c5, c6 = st.columns(2)
    c5.metric("Cooling increase (W)", f"{tuning.get('recommended_cooling_increase_w', 0.0):.3e}")
    c6.metric("Reactor power increase (W)", f"{tuning.get('recommended_reactor_power_increase_w', 0.0):.3e}")

    st.metric("Stress-limit margin (Pa)", f"{tuning.get('recommended_stress_limit_margin_pa', 0.0):.3e}")

    blockers = tuning.get("remaining_blockers", [])
    if blockers:
        st.warning(f"Remaining blockers: {', '.join(blockers)}")
    else:
        st.success("Remaining blockers: none")


def _render_optimization_card(optimization: dict) -> None:
    st.markdown("### NXQ Optimization Loop Summary")
    st.caption(f"Threshold profile: {optimization.get('threshold_profile', 'mission')}")

    best = optimization.get("best_candidate", {})
    worst = optimization.get("worst_candidate", {})
    candidates = optimization.get("candidate_configs", [])

    c1, c2, c3 = st.columns(3)
    c1.metric("Candidates", len(candidates))
    c2.metric("Best candidate", best.get("name", "unknown"))
    c3.metric("Best readiness", best.get("readiness", "unknown"))

    c4, c5 = st.columns(2)
    c4.metric("Best readiness score", f"{best.get('readiness_score', 0.0):.2f}")
    c5.metric("Best fault count", f"{best.get('fault_count', 0)}")

    c6, c7 = st.columns(2)
    c6.metric("Best power margin (W)", f"{best.get('power_margin_w', 0.0):.3e}")
    c7.metric("Best thermal margin (W)", f"{best.get('thermal_margin_w', 0.0):.3e}")

    c8, c9 = st.columns(2)
    c8.metric("Best stress margin", f"{best.get('stress_margin', 0.0):.4f}")
    c9.metric("Best repeat-rate margin (Hz)", f"{best.get('repeat_rate_margin_hz', 0.0):.6f}")

    top_candidates = candidates[:3]
    ranking_rows = []
    for rank, candidate in enumerate(top_candidates, start=1):
        if rank == 1:
            reason = optimization.get("why_selected", "")
        else:
            reason = "Lower composite readiness score than top candidate."
        ranking_rows.append({
            "rank": rank,
            "scenario name": candidate.get("name", "unknown"),
            "readiness": candidate.get("readiness", "unknown"),
            "readiness score": f"{candidate.get('readiness_score', 0.0):.2f}",
            "power margin": f"{candidate.get('power_margin_w', 0.0):.3e} W",
            "thermal margin": f"{candidate.get('thermal_margin_w', 0.0):.3e} W",
            "stress margin": f"{candidate.get('stress_margin', 0.0):.4f}",
            "repeat-rate margin": f"{candidate.get('repeat_rate_margin_hz', 0.0):.6f} Hz",
            "fault count": candidate.get("fault_count", 0),
            "why selected": reason,
        })

    st.markdown("#### Top 3 Candidate Ranking")
    st.dataframe(ranking_rows, use_container_width=True, hide_index=True)

    st.success(f"Best candidate: {best.get('name', 'unknown')} ({best.get('readiness', 'unknown')})")
    st.warning(f"Worst candidate: {worst.get('name', 'unknown')} ({worst.get('readiness', 'unknown')})")
    st.info(f"Why selected: {optimization.get('why_selected', '')}")


def _render_export_report_card(report: dict) -> None:
    st.markdown("### NXQ Export Report")
    st.caption(f"Active profile: {report.get('active_profile', 'mission')}")

    meta1, meta2, meta3 = st.columns(3)
    meta1.metric("Mission label", report.get("mission_label", "mission"))
    meta2.metric("Threshold profile", report.get("threshold_profile", "mission"))
    meta3.metric("Config hash", report.get("configuration_hash", "unknown"))

    st.write(
        f"Generated at (UTC): {report.get('generated_at_utc', 'unknown')} | "
        f"Report ID: {report.get('report_id', 'unknown')}"
    )

    applied_overrides = report.get("applied_overrides", {})
    if applied_overrides:
        st.info(f"Applied overrides: {json.dumps(applied_overrides, sort_keys=True)}")
    else:
        st.info("Applied overrides: none")

    readiness = report.get("readiness", {})
    comparison = report.get("scenario_comparison", {})
    optimization = report.get("optimization_top_candidates", [])
    tuning = report.get("auto_tuning", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Readiness", readiness.get("readiness", "unknown"))
    c2.metric("Best candidate", optimization[0].get("name", "unknown") if optimization else "unknown")
    c3.metric("Projected readiness", tuning.get("expected_readiness_improvement", {}).get("to", "unknown"))

    st.write("**Scenario comparison**")
    st.write(
        f"Baseline: {comparison.get('baseline_readiness', 'unknown')} | "
        f"Override: {comparison.get('override_readiness', 'unknown')} | "
        f"Delta power margin: {comparison.get('delta_power_margin_w', 0.0):.3e} W"
    )

    st.write("**Top 3 optimization candidates**")
    if optimization:
        st.dataframe(
            [
                {
                    "rank": candidate.get("rank", index + 1),
                    "scenario name": candidate.get("name", "unknown"),
                    "readiness": candidate.get("readiness", "unknown"),
                    "readiness score": f"{candidate.get('readiness_score', 0.0):.2f}",
                    "power margin": f"{candidate.get('power_margin_w', 0.0):.3e} W",
                    "thermal margin": f"{candidate.get('thermal_margin_w', 0.0):.3e} W",
                    "stress margin": f"{candidate.get('stress_margin', 0.0):.4f}",
                    "repeat-rate margin": f"{candidate.get('repeat_rate_margin_hz', 0.0):.6f} Hz",
                    "fault count": candidate.get("fault_count", 0),
                    "why selected": candidate.get("why_selected", "Lower composite score than rank 1"),
                }
                for index, candidate in enumerate(optimization[:3])
            ],
            use_container_width=True,
            hide_index=True,
        )

    markdown_report = report.get("markdown_report", "")
    if markdown_report:
        st.download_button(
            "Download Markdown Report",
            data=markdown_report,
            file_name=report.get("markdown_filename", "nxq_export_report.md"),
            mime="text/markdown",
            key="nxq_export_md",
        )
    st.download_button(
        "Download JSON Report",
        data=json.dumps(report, indent=2, sort_keys=True),
        file_name=report.get("json_filename", "nxq_export_report.json"),
        mime="application/json",
        key="nxq_export_json",
    )


def _render_uncertainty_card(uncertainty: dict) -> None:
    st.markdown("### NXQ Uncertainty and Sensitivity Summary")
    st.caption(f"Threshold profile: {uncertainty.get('threshold_profile', 'mission')}")

    m = uncertainty.get("measurement_uncertainty", {})
    c = m.get("confidence_ranges", {})
    stability = uncertainty.get("readiness_stability", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Nominal readiness", stability.get("nominal_state", "unknown"))
    c2.metric("Stable under uncertainty", str(stability.get("is_stable", False)))
    c3.metric("Samples", m.get("sample_count", 0))

    row1, row2 = st.columns(2)
    row1.metric(
        "Power margin range (W)",
        f"[{c.get('power_margin_w', {}).get('min', 0.0):.3e}, {c.get('power_margin_w', {}).get('max', 0.0):.3e}]",
    )
    row2.metric(
        "Thermal margin range (W)",
        f"[{c.get('thermal_margin_w', {}).get('min', 0.0):.3e}, {c.get('thermal_margin_w', {}).get('max', 0.0):.3e}]",
    )

    row3, row4 = st.columns(2)
    row3.metric(
        "Stress margin range",
        f"[{c.get('stress_margin', {}).get('min', 0.0):.4f}, {c.get('stress_margin', {}).get('max', 0.0):.4f}]",
    )
    row4.metric(
        "Repeat-rate margin range (Hz)",
        f"[{c.get('repeat_rate_margin_hz', {}).get('min', 0.0):.6f}, {c.get('repeat_rate_margin_hz', {}).get('max', 0.0):.6f}]",
    )

    sensitivity = uncertainty.get("sensitivity_rankings", [])
    if sensitivity:
        st.write("**Top sensitivity drivers**")
        st.dataframe(
            [
                {
                    "parameter": item.get("parameter", ""),
                    "tolerance": f"{100.0 * item.get('tolerance_fraction', 0.0):.2f}%",
                    "influence score": f"{item.get('influence_score', 0.0):.3f}",
                }
                for item in sensitivity[:5]
            ],
            use_container_width=True,
            hide_index=True,
        )

    warning = uncertainty.get("precision_warning", "")
    if warning:
        st.warning(warning)
    else:
        st.success("No precision-sensitivity warning detected.")


def _render_warp_context(context: dict) -> None:
    export_report = _extract_export_report(context)
    if export_report:
        st.session_state["nxq_last_export_report"] = export_report
        st.divider()
        _render_export_report_card(export_report)

    uncertainty = _extract_uncertainty(context)
    if uncertainty:
        st.divider()
        _render_uncertainty_card(uncertainty)

    optimization = _extract_optimization(context)
    if optimization:
        st.divider()
        _render_optimization_card(optimization)

    tuning = _extract_auto_tuning(context)
    if tuning:
        st.divider()
        _render_auto_tuning_card(tuning)

    comparison = _extract_scenario_comparison(context)
    if comparison:
        st.divider()
        _render_scenario_comparison_card(comparison)

    readiness = _extract_mission_readiness(context)
    if readiness:
        st.divider()
        _render_readiness_summary_card(readiness)

    st.divider()
    with st.expander("Technical Context"):
        st.json(context)

st.title("🚀 Mathematical Intelligence System")
st.caption("From arithmetic to orbital mechanics — inspired by Katherine Johnson.")

tab_solve, tab_calc, tab_orbit, tab_rsa, tab_mc, tab_warp = st.tabs(
    ["🧠 NL Solver", "∫ Calculus", "🛰️ Orbit Lab", "🔐 RSA", "🎲 Monte Carlo Lab", "🌌 NXQ Magnetic Warp Drive Lab"]
)

with tab_solve:
    st.subheader("Natural-language solver")
    mode = st.selectbox("Personality mode", ["engineer", "navigator", "cryptographer", "analyst", "tutor"])
    query = st.text_input("Ask a math question", "derivative of sin(x), then integrate x^2")
    if st.button("Solve", key="solve"):
        agent.set_mode(mode)
        st.success(agent.solve(query))
        st.json(agent.plan(query))

with tab_calc:
    st.subheader("Symbolic calculus")
    expr = st.text_input("Expression", "x**3 + 2*x", key="calc_expr")
    col1, col2 = st.columns(2)
    if col1.button("Differentiate"):
        col1.code(agent.calculus.derivative(expr))
    if col2.button("Integrate"):
        col2.code(agent.calculus.integral(expr))

with tab_orbit:
    st.subheader("Verlet orbit propagation")
    altitude_km = st.slider("Orbit altitude (km)", 200, 36000, 400, step=100)
    steps = st.slider("Steps", 100, 5000, 1200, step=100)
    dt = st.slider("Timestep (s)", 1, 60, 10)
    if st.button("Propagate orbit"):
        state = agent.propagator.circular_orbit(altitude_km * 1000, dt=float(dt), steps=steps)
        col_a, col_b = st.columns(2)
        col_a.pyplot(plots.plot_orbit(state, agent.propagator.radius, f"Orbit @ {altitude_km} km"))
        col_b.pyplot(plots.plot_energy_drift(state))
        st.json(state.as_dict())

with tab_rsa:
    st.subheader("Textbook RSA (educational)")
    text = st.text_input("Message", "Hi", key="rsa_text")
    bits = st.select_slider("Prime bits", options=[64, 128, 256, 512], value=256)
    if st.button("Encrypt + decrypt round-trip"):
        keys = agent.rsa.generate_keys(bits=bits)
        cipher = agent.rsa.encrypt_text(text, keys.public)
        recovered = agent.rsa.decrypt_text(cipher, keys.private)
        st.write("**Public key (e, n):**", keys.public)
        st.write("**Cipher:**", cipher)
        st.write("**Recovered:**", recovered)
        st.warning("Textbook RSA — for production use OAEP padding (cryptography / PyCryptodome).")

with tab_mc:
    st.subheader("Monte Carlo Simulation Lab")
    st.caption("Robust stochastic simulation with convergence diagnostics and uncertainty intervals.")

    mc_mode = st.radio(
        "Simulation type",
        [
            "Pi Estimation",
            "Integral Estimation",
            "Integral (Antithetic Variates)",
            "1D Random Walk",
            "2D Random Walk",
            "1D Brownian Motion",
            "Black-Scholes Option Pricing",
        ],
        horizontal=True,
    )

    if mc_mode == "Pi Estimation":
        col1, col2, col3 = st.columns(3)
        samples = col1.number_input("Samples", min_value=1000, max_value=2_000_000, value=200000, step=1000)
        batch_size = col2.number_input("Convergence checkpoint", min_value=100, max_value=200000, value=5000, step=100)
        seed = col3.number_input("Seed", min_value=0, max_value=2_000_000_000, value=42, step=1)

        if st.button("Run Monte Carlo Pi", key="mc_pi_run"):
            result = agent.monte_carlo.estimate_pi_convergence(
                samples=int(samples),
                batch_size=int(batch_size),
                seed=int(seed),
            )
            st.metric("Estimated π", f"{result['pi_estimate']:.8f}")
            st.metric("Absolute Error", f"{abs(result['pi_estimate'] - sp.pi.evalf()):.8f}")
            st.metric("95% CI", f"[{result['ci95'][0]:.8f}, {result['ci95'][1]:.8f}]")

            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.plot(result["checkpoints"], result["estimates"], label="MC estimate", linewidth=2)
            ax.axhline(float(sp.pi), linestyle="--", linewidth=1.5, label="True π")
            ax.set_xlabel("Samples")
            ax.set_ylabel("Estimate")
            ax.set_title("Monte Carlo π Convergence")
            ax.grid(alpha=0.3)
            ax.legend()
            st.pyplot(fig)
            st.json({
                "samples": result["samples"],
                "pi_estimate": result["pi_estimate"],
                "standard_error": result["standard_error"],
                "ci95": result["ci95"],
            })

    elif mc_mode == "Integral Estimation":
        col1, col2 = st.columns(2)
        expression = col1.text_input("f(x)", "x**2", key="mc_expr")
        samples = col2.number_input("Samples", min_value=1000, max_value=2_000_000, value=150000, step=1000, key="mc_int_samples")

        col3, col4, col5, col6 = st.columns(4)
        a = col3.number_input("Lower bound a", value=0.0, step=0.1)
        b = col4.number_input("Upper bound b", value=1.0, step=0.1)
        batch_size = col5.number_input("Convergence checkpoint", min_value=100, max_value=200000, value=5000, step=100, key="mc_int_batch")
        seed = col6.number_input("Seed", min_value=0, max_value=2_000_000_000, value=123, step=1, key="mc_int_seed")

        if st.button("Run Monte Carlo Integral", key="mc_integral_run"):
            result = agent.monte_carlo.integrate_convergence(
                expression=expression,
                a=float(a),
                b=float(b),
                samples=int(samples),
                batch_size=int(batch_size),
                seed=int(seed),
            )

            x = sp.Symbol("x")
            exact_value: float | None = None
            exact_error: str | None = None
            try:
                exact_value = float(sp.N(sp.integrate(sp.sympify(expression), (x, float(a), float(b)))))
            except Exception as exc:  # noqa: BLE001
                exact_error = str(exc)

            st.metric("MC estimate", f"{result['estimate']:.8f}")
            if exact_value is not None:
                st.metric("Exact integral", f"{exact_value:.8f}")
                st.metric("Absolute Error", f"{abs(result['estimate'] - exact_value):.8f}")
            else:
                st.info(f"Could not compute symbolic reference integral: {exact_error}")

            st.metric("95% CI", f"[{result['ci95'][0]:.8f}, {result['ci95'][1]:.8f}]")

            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.plot(result["checkpoints"], result["estimates"], label="MC estimate", linewidth=2)
            if exact_value is not None:
                ax.axhline(exact_value, linestyle="--", linewidth=1.5, label="Reference")
            ax.set_xlabel("Samples")
            ax.set_ylabel("Integral estimate")
            ax.set_title("Monte Carlo Integral Convergence")
            ax.grid(alpha=0.3)
            ax.legend()
            st.pyplot(fig)

            st.json({
                "expression": expression,
                "a": float(a),
                "b": float(b),
                "estimate": result["estimate"],
                "standard_error": result["standard_error"],
                "ci95": result["ci95"],
            })

    elif mc_mode == "1D Random Walk":
        col1, col2, col3, col4 = st.columns(4)
        steps = col1.number_input("Steps per trial", min_value=10, max_value=5000, value=250, step=10)
        trials = col2.number_input("Trials", min_value=100, max_value=100000, value=10000, step=100)
        seed = col3.number_input("Seed", min_value=0, max_value=2_000_000_000, value=99, step=1, key="mc_rw_seed")
        sample_paths = col4.number_input("Sample paths to plot", min_value=1, max_value=200, value=30, step=1)

        if st.button("Run Random Walk", key="mc_walk_run"):
            result = agent.monte_carlo.random_walk_1d_diagnostics(
                steps=int(steps),
                trials=int(trials),
                seed=int(seed),
                sample_paths=int(sample_paths),
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Mean terminal position", f"{result['mean_terminal']:.4f}")
            m2.metric("Terminal variance", f"{result['variance_terminal']:.4f}")
            m3.metric("RMS terminal", f"{result['rms_terminal']:.4f}")

            fig_paths, ax_paths = plt.subplots(figsize=(9, 4.5))
            for path in result["sampled_paths"]:
                ax_paths.plot(path, alpha=0.35, linewidth=1)
            ax_paths.set_xlabel("Step")
            ax_paths.set_ylabel("Position")
            ax_paths.set_title("Sample 1D Random Walk Paths")
            ax_paths.grid(alpha=0.25)
            st.pyplot(fig_paths)

            fig_hist, ax_hist = plt.subplots(figsize=(9, 4.5))
            ax_hist.hist(result["terminals"], bins=40, alpha=0.85)
            ax_hist.set_xlabel("Terminal position")
            ax_hist.set_ylabel("Count")
            ax_hist.set_title("Terminal Position Distribution")
            ax_hist.grid(alpha=0.2)
            st.pyplot(fig_hist)

    elif mc_mode == "Integral (Antithetic Variates)":
        col1, col2, col3 = st.columns(3)
        expression = col1.text_input("f(x)", "exp(x)", key="mc_av_expr")
        a = col2.number_input("Lower bound a", value=0.0, step=0.1, key="mc_av_a")
        b = col3.number_input("Upper bound b", value=1.0, step=0.1, key="mc_av_b")

        col4, col5 = st.columns(2)
        pairs = col4.number_input("Antithetic pairs", min_value=1000, max_value=1_000_000, value=100000, step=1000)
        seed = col5.number_input("Seed", min_value=0, max_value=2_000_000_000, value=2024, step=1, key="mc_av_seed")

        if st.button("Run Antithetic Integral", key="mc_antithetic_run"):
            result = agent.monte_carlo.integrate_antithetic(
                expression=expression,
                a=float(a),
                b=float(b),
                pairs=int(pairs),
                seed=int(seed),
            )
            st.metric("Estimate", f"{result['estimate']:.8f}")
            st.metric("Std. Error (antithetic)", f"{result['standard_error']:.8f}")
            st.metric("Std. Error (baseline)", f"{result['baseline_standard_error']:.8f}")
            st.metric("Variance reduction", f"{100.0 * result['variance_reduction']:.2f}%")
            st.metric("95% CI", f"[{result['ci95'][0]:.8f}, {result['ci95'][1]:.8f}]")
            st.json(result)

    elif mc_mode == "2D Random Walk":
        col1, col2, col3, col4 = st.columns(4)
        steps = col1.number_input("Steps per trial", min_value=10, max_value=5000, value=400, step=10, key="mc_rw2d_steps")
        trials = col2.number_input("Trials", min_value=100, max_value=100000, value=10000, step=100, key="mc_rw2d_trials")
        seed = col3.number_input("Seed", min_value=0, max_value=2_000_000_000, value=101, step=1, key="mc_rw2d_seed")
        sample_paths = col4.number_input("Sample paths to plot", min_value=1, max_value=200, value=25, step=1, key="mc_rw2d_paths")

        if st.button("Run 2D Random Walk", key="mc_rw2d_run"):
            result = agent.monte_carlo.random_walk_2d_diagnostics(
                steps=int(steps),
                trials=int(trials),
                seed=int(seed),
                sample_paths=int(sample_paths),
            )
            st.metric("Mean terminal radius^2", f"{result['mean_terminal_r2']:.4f}")
            st.metric("Var terminal radius^2", f"{result['variance_terminal_r2']:.4f}")

            fig_paths, ax_paths = plt.subplots(figsize=(8, 6))
            for path in result["sampled_paths"]:
                xs = [point[0] for point in path]
                ys = [point[1] for point in path]
                ax_paths.plot(xs, ys, alpha=0.4, linewidth=1)
            ax_paths.set_xlabel("x")
            ax_paths.set_ylabel("y")
            ax_paths.set_title("Sample 2D Random Walk Paths")
            ax_paths.grid(alpha=0.25)
            ax_paths.set_aspect("equal", adjustable="box")
            st.pyplot(fig_paths)

    elif mc_mode == "1D Brownian Motion":
        col1, col2, col3, col4, col5 = st.columns(5)
        horizon = col1.number_input("Horizon T", min_value=0.01, max_value=10.0, value=1.0, step=0.05)
        steps = col2.number_input("Time steps", min_value=10, max_value=5000, value=500, step=10)
        paths = col3.number_input("Paths", min_value=100, max_value=100000, value=10000, step=100)
        seed = col4.number_input("Seed", min_value=0, max_value=2_000_000_000, value=303, step=1)
        sample_paths = col5.number_input("Sample paths", min_value=1, max_value=200, value=30, step=1)

        if st.button("Run Brownian Motion", key="mc_bm_run"):
            result = agent.monte_carlo.brownian_motion_1d(
                horizon=float(horizon),
                steps=int(steps),
                paths=int(paths),
                seed=int(seed),
                sample_paths=int(sample_paths),
            )
            st.metric("Mean W(T)", f"{result['mean_terminal']:.5f}")
            st.metric("Var W(T)", f"{result['variance_terminal']:.5f}")
            st.metric("Theory Var", f"{float(horizon):.5f}")

            fig_paths, ax_paths = plt.subplots(figsize=(9, 4.5))
            tgrid = [i * result["dt"] for i in range(int(steps) + 1)]
            for path in result["sampled_paths"]:
                ax_paths.plot(tgrid, path, alpha=0.35, linewidth=1)
            ax_paths.set_xlabel("t")
            ax_paths.set_ylabel("W(t)")
            ax_paths.set_title("Sample Brownian Paths")
            ax_paths.grid(alpha=0.25)
            st.pyplot(fig_paths)

    else:
        col1, col2, col3, col4 = st.columns(4)
        s0 = col1.number_input("Spot S0", min_value=0.01, value=100.0, step=1.0)
        strike = col2.number_input("Strike K", min_value=0.01, value=100.0, step=1.0)
        maturity = col3.number_input("Maturity T (years)", min_value=0.01, value=1.0, step=0.05)
        sigma = col4.number_input("Volatility σ", min_value=0.0, value=0.2, step=0.01)

        col5, col6, col7, col8 = st.columns(4)
        rate = col5.number_input("Rate r", value=0.05, step=0.005)
        paths = col6.number_input("Paths", min_value=1000, max_value=2_000_000, value=200000, step=1000)
        option_type = col7.selectbox("Option type", ["call", "put"]) 
        antithetic = col8.checkbox("Use antithetic variates", value=True)

        seed = st.number_input("Seed", min_value=0, max_value=2_000_000_000, value=77, step=1, key="mc_opt_seed")

        if st.button("Price Option", key="mc_option_run"):
            result = agent.monte_carlo.black_scholes_option_price_mc(
                s0=float(s0),
                strike=float(strike),
                maturity=float(maturity),
                rate=float(rate),
                sigma=float(sigma),
                paths=int(paths),
                option_type=option_type,
                antithetic=antithetic,
                seed=int(seed),
            )
            st.metric("Monte Carlo price", f"{result['price']:.6f}")
            st.metric("Standard error", f"{result['standard_error']:.6f}")
            st.metric("95% CI", f"[{result['ci95'][0]:.6f}, {result['ci95'][1]:.6f}]")
            st.json(result)


with tab_warp:
    st.subheader("🌌 NXQ Magnetic Warp Drive Lab")
    st.caption(
        "NXQ Warp Drive = magnetic-field architecture; Alcubierre equations are used only for geometry modeling."
    )

    model_mode = st.radio(
        "Model",
        ["NXQ Magnetic Warp", "Academic Alcubierre Theory"],
        horizontal=True,
    )

    if model_mode == "NXQ Magnetic Warp":
        cfg = agent.nxq_magnetic_warp_drive.config
        threshold_profile = st.selectbox(
            "Threshold profile",
            ["mission", "conservative", "aggressive", "testbed"],
            index=0,
            key="nxq_threshold_profile",
            help="Controls readiness validator thresholds by operating mode.",
        )

        use_overrides = st.checkbox("Enable parameter overrides", value=False, key="nxq_enable_overrides")
        overrides: dict[str, float | int] = {}
        if use_overrides:
            with st.expander("NXQ Parameter Overrides", expanded=True):
                c1, c2 = st.columns(2)
                overrides["coil_current"] = c1.number_input(
                    "Coil current (A)",
                    min_value=1_000.0,
                    value=float(cfg.current_a),
                    step=100_000.0,
                    key="nxq_override_current",
                )
                overrides["coil_radius"] = c2.number_input(
                    "Coil radius (m)",
                    min_value=0.1,
                    value=float(cfg.coil_radius_m),
                    step=0.5,
                    key="nxq_override_radius",
                )

                c3, c4 = st.columns(2)
                overrides["turn_count"] = int(
                    c3.number_input(
                        "Turn count (per coil)",
                        min_value=1,
                        value=int(cfg.turns_per_coil),
                        step=100,
                        key="nxq_override_turns",
                    )
                )
                overrides["reactor_power"] = c4.number_input(
                    "Reactor power (W)",
                    min_value=1_000_000.0,
                    value=float(cfg.available_power_w),
                    step=100_000_000.0,
                    key="nxq_override_power",
                )

                c5, c6 = st.columns(2)
                overrides["cooling_capacity"] = c5.number_input(
                    "Cooling capacity (W)",
                    min_value=1_000_000.0,
                    value=float(cfg.cooling_capacity_w),
                    step=100_000_000.0,
                    key="nxq_override_cooling",
                )
                overrides["max_coil_temperature"] = c6.number_input(
                    "Max coil temperature (K)",
                    min_value=1.0,
                    value=float(cfg.max_coil_temperature_k),
                    step=1.0,
                    key="nxq_override_temp",
                )

                c7, c8 = st.columns(2)
                overrides["stress_limit"] = c7.number_input(
                    "Stress limit (Pa)",
                    min_value=1_000_000.0,
                    value=float(cfg.structural_allowable_pa),
                    step=10_000_000.0,
                    key="nxq_override_stress",
                )
                overrides["repeat_rate_target"] = c8.number_input(
                    "Repeat-rate target (Hz)",
                    min_value=0.0,
                    value=float(cfg.target_repeat_rate_hz),
                    step=0.0001,
                    format="%.6f",
                    key="nxq_override_repeat",
                )

        warp_mode = st.radio(
            "Analysis type",
            [
                "System Overview",
                "Bubble Geometry",
                "Magnetic Field",
                "Superconducting Coils",
                "Inductance & Stored Energy",
                "Discharge Dynamics",
                "Coupling & Field Uniformity",
                "Transient Pulse-Cycle Simulator",
                "Mission Readiness Validator",
                "Equation Provenance & Dimensional Validation",
                "Uncertainty & Sensitivity Analysis",
                "Scenario Comparison Engine",
                "Auto-Tuning Recommendation Engine",
                "Optimization Loop",
                "Export Report",
                "Power Budget",
                "Thermal Load",
                "Structural Check",
            ],
            horizontal=True,
            key="nxq_warp_mode",
        )
        default_query = {
            "System Overview": "nxq warp overview",
            "Bubble Geometry": "nxq warp bubble geometry contraction expansion",
            "Magnetic Field": "nxq magnetic field tesla pressure",
            "Superconducting Coils": "nxq ybco superconducting coil turns",
            "Inductance & Stored Energy": "nxq inductance stored energy mutual",
            "Discharge Dynamics": "nxq discharge dump resistor time constant quench",
            "Coupling & Field Uniformity": "nxq multi-coil coupling uniformity gradient",
            "Transient Pulse-Cycle Simulator": "nxq transient pulse cycle charge hold field shaping discharge cooldown repeat",
            "Mission Readiness Validator": "nxq mission readiness validator",
            "Equation Provenance & Dimensional Validation": "nxq equation provenance and dimensional validation",
            "Uncertainty & Sensitivity Analysis": "nxq uncertainty and sensitivity analysis",
            "Scenario Comparison Engine": "nxq scenario comparison engine",
            "Auto-Tuning Recommendation Engine": "nxq auto tuning recommendation engine",
            "Optimization Loop": "nxq optimization loop",
            "Export Report": "nxq export report",
            "Power Budget": "nxq warp power budget energy charge",
            "Thermal Load": "nxq thermal cooling radiator heat",
            "Structural Check": "nxq structural stress magnetic pressure",
        }[warp_mode]
        expert = agent.nxq_magnetic_warp_drive
    else:
        warp_mode = st.radio(
            "Analysis type",
            ["Alcubierre Metric", "Negative Energy", "Exotic Matter", "Casimir", "Theory Overview"],
            horizontal=True,
            key="academic_warp_mode",
        )
        default_query = {
            "Alcubierre Metric": "alcubierre metric",
            "Negative Energy": "negative energy requirement",
            "Exotic Matter": "exotic matter requirement",
            "Casimir": "casimir scaling",
            "Theory Overview": "academic warp theory overview",
        }[warp_mode]
        expert = agent.academic_warp_theory

    query_input = st.text_input(
        "Custom query (optional)",
        placeholder="e.g., 'nxq warp superconducting coil analysis'",
        key="warp_query",
    )

    mission_label_fallback = "mission"
    mission_label_input = ""
    if model_mode == "NXQ Magnetic Warp":
        mission_label_source_query = query_input or default_query
        mission_label_fallback = expert._mission_label_from_query(mission_label_source_query)
        if "nxq_mission_label" not in st.session_state:
            st.session_state["nxq_mission_label"] = mission_label_fallback
        mission_label_input = st.text_input(
            "Mission label",
            key="nxq_mission_label",
            help="Used in export metadata and report filenames. Blank values fall back to a query-derived label.",
        )
        if not str(mission_label_input).strip():
            st.caption(f"Fallback mission label: {mission_label_fallback}")

    current_export_report: dict | None = None
    export_clicked = False
    if model_mode == "NXQ Magnetic Warp":
        action_cols = st.columns(2)
        analyze_clicked = action_cols[0].button("🚀 Analyze", key="warp_run", use_container_width=True)
        export_clicked = action_cols[1].button("Export Report", key="warp_export", use_container_width=True)
    else:
        analyze_clicked = st.button("🚀 Analyze", key="warp_run", use_container_width=True)

    if analyze_clicked or export_clicked:
        try:
            if model_mode == "NXQ Magnetic Warp":
                applied_overrides = overrides if use_overrides else None
                run_query = "nxq export report" if export_clicked else (query_input or default_query)
                effective_mission_label = mission_label_input.strip() or mission_label_fallback
                result = expert.run_with_overrides(
                    query=run_query,
                    overrides=applied_overrides,
                    threshold_profile=threshold_profile,
                    mission_label=effective_mission_label,
                )
            else:
                result = expert.run(query_input or default_query)

            if result.ok:
                if export_clicked:
                    st.success("NXQ export report generated.")
                st.markdown(str(result.answer))
                context = getattr(result, "context", None)
                if context:
                    current_export_report = _extract_export_report(context)
                    _render_warp_context(context)
            else:
                st.error(f"Analysis failed: {result.error or result.answer}")
        except Exception as e:
            st.error(f"Error during analysis: {e}")

    if model_mode == "NXQ Magnetic Warp" and st.session_state.get("nxq_last_export_report") and current_export_report is None:
        st.divider()
        st.markdown("### Last Generated Export")
        _render_export_report_card(st.session_state["nxq_last_export_report"])

    st.divider()
    st.info(
        """
        **NXQ Rule Applied**

        - NXQ Warp Drive is treated as magnetic-field architecture.
        - Alcubierre equations are used only as geometry/metric references.
        - NXQ mode does not assume negative-energy propulsion, exotic-matter fuel, or Casimir drive power.
        - Academic mode is separated for Alcubierre literature studies.
        """
    )
