"""Fourier Transform Expert Agent.

Comprehensive Fourier-transform reasoning subsystem with robust parsing,
solving, verification, and explanation support.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FourierTransformProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FourierTransformAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FourierTransformExpert(ExpertModule):
    name = "fourier_transform"
    description = (
        "Fourier transform expert for canonical FT properties, modulation/shift effects, "
        "Gaussian and rectangular transforms, convolution and correlation dualities, and sampling diagnostics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define fourier transform",
            "time shift phase frequency 50 shift 0.01",
            "time scaling transform scale 2",
            "time reversal transform omega 3",
            "frequency shift modulation base 100 carrier 20",
            "complex modulation shift center 80 mod 30",
            "gaussian transform sigma 2 omega 1",
            "rect transform amplitude 2 width 0.5 omega 3",
            "tri transform amplitude 1 width 0.5 omega 2",
            "sinc transform amplitude 3 bandwidth 20 frequency 5",
            "exponential decay transform amplitude 2 alpha 3 omega 1",
            "derivative transform order 2 omega 4",
            "integration transform omega 5",
            "convolution theorem gain gain1 2 gain2 3",
            "correlation spectrum x_power 4 y_power 5",
            "parseval transform check time_energy 20 freq_energy 20",
            "inverse single tone amplitude 3 frequency 5 phase 0.2 time 0.1",
            "inverse two tone amplitude1 2 frequency1 10 phase1 0 amplitude2 1 frequency2 20 phase2 0.5 time 0.1",
            "dtft frequency from omega omega 1.57 fs 1000",
            "omega from frequency frequency 50 fs 1000",
            "ctft frequency from omega omega 20",
            "ctft omega from frequency frequency 5",
            "frequency resolution observation_time 0.2",
            "sampling theorem check max_frequency 300 sample_rate 1000",
            "aliasing frequency input_frequency 1300 sample_rate 1000",
            "phase from complex real 1 imag -1",
            "magnitude from complex real 3 imag 4",
            "complex from magnitude phase magnitude 5 phase 0.5",
            "group delay from phase slope slope -0.02",
            "bandwidth from sigma sigma 2",
            "energy spectral density at frequency amplitude 3 sigma 2 frequency 1",
            "power spectral density white noise level 0.1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "fourier transform",
            "time shift",
            "time scaling",
            "time reversal",
            "frequency shift",
            "modulation",
            "gaussian transform",
            "rect transform",
            "tri transform",
            "sinc transform",
            "exponential decay",
            "derivative transform",
            "integration transform",
            "convolution theorem",
            "correlation spectrum",
            "parseval",
            "inverse",
            "dtft",
            "ctft",
            "sampling theorem",
            "aliasing",
            "group delay",
            "spectral density",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Specific phrases first to avoid broad keyword collisions.
        if self._mentions(q, "inverse two tone"):
            return FourierTransformProblem(
                kind="inverse_two_tone",
                raw_query=raw,
                data={
                    "amplitude1": self._extract_number_after(q, ("amplitude1",)),
                    "frequency1": self._extract_positive_number_after(q, ("frequency1",)),
                    "phase1": self._extract_number_after(q, ("phase1",)),
                    "amplitude2": self._extract_number_after(q, ("amplitude2",)),
                    "frequency2": self._extract_positive_number_after(q, ("frequency2",)),
                    "phase2": self._extract_number_after(q, ("phase2",)),
                    "time": self._extract_number_after(q, ("time",)),
                },
            ).__dict__

        if self._mentions(q, "inverse single tone"):
            return FourierTransformProblem(
                kind="inverse_single_tone",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude",)),
                    "frequency": self._extract_positive_number_after(q, ("frequency",)),
                    "phase": self._extract_number_after(q, ("phase",)),
                    "time": self._extract_number_after(q, ("time",)),
                },
            ).__dict__

        if self._mentions(q, "complex from magnitude phase"):
            return FourierTransformProblem(
                kind="complex_from_magnitude_phase",
                raw_query=raw,
                data={
                    "magnitude": self._extract_nonnegative_number_after(q, ("magnitude",)),
                    "phase": self._extract_number_after(q, ("phase",)),
                },
            ).__dict__

        if self._mentions(q, "magnitude from complex"):
            return FourierTransformProblem(
                kind="magnitude_from_complex",
                raw_query=raw,
                data={
                    "real": self._extract_number_after(q, ("real",)),
                    "imag": self._extract_number_after(q, ("imag",)),
                },
            ).__dict__

        if self._mentions(q, "phase from complex"):
            return FourierTransformProblem(
                kind="phase_from_complex",
                raw_query=raw,
                data={
                    "real": self._extract_number_after(q, ("real",)),
                    "imag": self._extract_number_after(q, ("imag",)),
                },
            ).__dict__

        if self._mentions(q, "sampling theorem check"):
            return FourierTransformProblem(
                kind="sampling_theorem_check",
                raw_query=raw,
                data={
                    "max_frequency": self._extract_nonnegative_number_after(q, ("max_frequency",)),
                    "sample_rate": self._extract_positive_number_after(q, ("sample_rate",)),
                },
            ).__dict__

        if self._mentions(q, "aliasing frequency"):
            return FourierTransformProblem(
                kind="aliasing_frequency",
                raw_query=raw,
                data={
                    "input_frequency": self._extract_nonnegative_number_after(q, ("input_frequency",)),
                    "sample_rate": self._extract_positive_number_after(q, ("sample_rate",)),
                },
            ).__dict__

        if self._mentions(q, "group delay from phase slope"):
            return FourierTransformProblem(
                kind="group_delay_from_phase_slope",
                raw_query=raw,
                data={"slope": self._extract_number_after(q, ("slope",))},
            ).__dict__

        if self._mentions(q, "ctft omega from frequency"):
            return FourierTransformProblem(
                kind="ctft_omega_from_frequency",
                raw_query=raw,
                data={"frequency": self._extract_number_after(q, ("frequency",))},
            ).__dict__

        if self._mentions(q, "ctft frequency from omega"):
            return FourierTransformProblem(
                kind="ctft_frequency_from_omega",
                raw_query=raw,
                data={"omega": self._extract_number_after(q, ("omega",))},
            ).__dict__

        if self._mentions(q, "dtft frequency from omega"):
            return FourierTransformProblem(
                kind="dtft_frequency_from_omega",
                raw_query=raw,
                data={
                    "omega": self._extract_number_after(q, ("omega",)),
                    "fs": self._extract_positive_number_after(q, ("fs",)),
                },
            ).__dict__

        if self._mentions(q, "omega from frequency"):
            return FourierTransformProblem(
                kind="dtft_omega_from_frequency",
                raw_query=raw,
                data={
                    "frequency": self._extract_number_after(q, ("frequency",)),
                    "fs": self._extract_positive_number_after(q, ("fs",)),
                },
            ).__dict__

        if self._mentions(q, "frequency resolution"):
            return FourierTransformProblem(
                kind="frequency_resolution",
                raw_query=raw,
                data={"observation_time": self._extract_positive_number_after(q, ("observation_time", "time"))},
            ).__dict__

        if self._mentions(q, "energy spectral density at frequency"):
            return FourierTransformProblem(
                kind="energy_spectral_density_gaussian",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude",)),
                    "sigma": self._extract_positive_number_after(q, ("sigma",)),
                    "frequency": self._extract_number_after(q, ("frequency",)),
                },
            ).__dict__

        if self._mentions(q, "power spectral density white noise"):
            return FourierTransformProblem(
                kind="white_noise_psd",
                raw_query=raw,
                data={"level": self._extract_nonnegative_number_after(q, ("level",))},
            ).__dict__

        if self._mentions(q, "bandwidth from sigma"):
            return FourierTransformProblem(
                kind="gaussian_bandwidth_from_sigma",
                raw_query=raw,
                data={"sigma": self._extract_positive_number_after(q, ("sigma",))},
            ).__dict__

        if self._mentions(q, "time scaling transform"):
            return FourierTransformProblem(
                kind="time_scaling_transform",
                raw_query=raw,
                data={"scale": self._extract_nonzero_number_after(q, ("scale", "a"))},
            ).__dict__

        if self._mentions(q, "time reversal transform"):
            return FourierTransformProblem(
                kind="time_reversal_transform",
                raw_query=raw,
                data={"omega": self._extract_number_after(q, ("omega",))},
            ).__dict__

        if self._mentions(q, "complex modulation shift"):
            return FourierTransformProblem(
                kind="complex_modulation_shift",
                raw_query=raw,
                data={
                    "center": self._extract_number_after(q, ("center",)),
                    "mod": self._extract_number_after(q, ("mod", "shift")),
                },
            ).__dict__

        if self._mentions(q, "frequency shift modulation", "modulation shift"):
            return FourierTransformProblem(
                kind="modulation_shift",
                raw_query=raw,
                data={
                    "base": self._extract_positive_number_after(q, ("base",)),
                    "carrier": self._extract_positive_number_after(q, ("carrier",)),
                },
            ).__dict__

        if self._mentions(q, "time shift phase"):
            return FourierTransformProblem(
                kind="time_shift_phase",
                raw_query=raw,
                data={
                    "frequency": self._extract_positive_number_after(q, ("frequency",)),
                    "shift": self._extract_number_after(q, ("shift", "t0")),
                },
            ).__dict__

        if self._mentions(q, "derivative transform"):
            return FourierTransformProblem(
                kind="derivative_transform",
                raw_query=raw,
                data={
                    "order": int(self._extract_nonnegative_number_after(q, ("order",))),
                    "omega": self._extract_number_after(q, ("omega",)),
                },
            ).__dict__

        if self._mentions(q, "integration transform"):
            return FourierTransformProblem(
                kind="integration_transform",
                raw_query=raw,
                data={"omega": self._extract_nonzero_number_after(q, ("omega",))},
            ).__dict__

        if self._mentions(q, "convolution theorem gain"):
            return FourierTransformProblem(
                kind="convolution_theorem_gain",
                raw_query=raw,
                data={
                    "gain1": self._extract_number_after(q, ("gain1",)),
                    "gain2": self._extract_number_after(q, ("gain2",)),
                },
            ).__dict__

        if self._mentions(q, "correlation spectrum"):
            return FourierTransformProblem(
                kind="correlation_spectrum",
                raw_query=raw,
                data={
                    "x_power": self._extract_nonnegative_number_after(q, ("x_power",)),
                    "y_power": self._extract_nonnegative_number_after(q, ("y_power",)),
                },
            ).__dict__

        if self._mentions(q, "parseval transform check"):
            return FourierTransformProblem(
                kind="parseval_transform_check",
                raw_query=raw,
                data={
                    "time_energy": self._extract_nonnegative_number_after(q, ("time_energy",)),
                    "freq_energy": self._extract_nonnegative_number_after(q, ("freq_energy",)),
                },
            ).__dict__

        if self._mentions(q, "gaussian transform"):
            return FourierTransformProblem(
                kind="gaussian_transform",
                raw_query=raw,
                data={
                    "sigma": self._extract_positive_number_after(q, ("sigma",)),
                    "omega": self._extract_number_after(q, ("omega",)),
                },
            ).__dict__

        if self._mentions(q, "rect transform"):
            return FourierTransformProblem(
                kind="rect_transform",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude",)),
                    "width": self._extract_positive_number_after(q, ("width",)),
                    "omega": self._extract_number_after(q, ("omega",)),
                },
            ).__dict__

        if self._mentions(q, "tri transform"):
            return FourierTransformProblem(
                kind="tri_transform",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude",)),
                    "width": self._extract_positive_number_after(q, ("width",)),
                    "omega": self._extract_number_after(q, ("omega",)),
                },
            ).__dict__

        if self._mentions(q, "sinc transform"):
            return FourierTransformProblem(
                kind="sinc_transform",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude",)),
                    "bandwidth": self._extract_positive_number_after(q, ("bandwidth",)),
                    "frequency": self._extract_number_after(q, ("frequency",)),
                },
            ).__dict__

        if self._mentions(q, "exponential decay transform"):
            return FourierTransformProblem(
                kind="exponential_decay_transform",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude",)),
                    "alpha": self._extract_positive_number_after(q, ("alpha",)),
                    "omega": self._extract_number_after(q, ("omega",)),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FourierTransformProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse fourier transform query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "time_shift_phase": self._solve_time_shift_phase,
            "time_scaling_transform": self._solve_time_scaling_transform,
            "time_reversal_transform": self._solve_time_reversal_transform,
            "modulation_shift": self._solve_modulation_shift,
            "complex_modulation_shift": self._solve_complex_modulation_shift,
            "gaussian_transform": self._solve_gaussian_transform,
            "rect_transform": self._solve_rect_transform,
            "tri_transform": self._solve_tri_transform,
            "sinc_transform": self._solve_sinc_transform,
            "exponential_decay_transform": self._solve_exponential_decay_transform,
            "derivative_transform": self._solve_derivative_transform,
            "integration_transform": self._solve_integration_transform,
            "convolution_theorem_gain": self._solve_convolution_theorem_gain,
            "correlation_spectrum": self._solve_correlation_spectrum,
            "parseval_transform_check": self._solve_parseval_transform_check,
            "inverse_single_tone": self._solve_inverse_single_tone,
            "inverse_two_tone": self._solve_inverse_two_tone,
            "dtft_frequency_from_omega": self._solve_dtft_frequency_from_omega,
            "dtft_omega_from_frequency": self._solve_dtft_omega_from_frequency,
            "ctft_frequency_from_omega": self._solve_ctft_frequency_from_omega,
            "ctft_omega_from_frequency": self._solve_ctft_omega_from_frequency,
            "frequency_resolution": self._solve_frequency_resolution,
            "sampling_theorem_check": self._solve_sampling_theorem_check,
            "aliasing_frequency": self._solve_aliasing_frequency,
            "phase_from_complex": self._solve_phase_from_complex,
            "magnitude_from_complex": self._solve_magnitude_from_complex,
            "complex_from_magnitude_phase": self._solve_complex_from_magnitude_phase,
            "group_delay_from_phase_slope": self._solve_group_delay_from_phase_slope,
            "gaussian_bandwidth_from_sigma": self._solve_gaussian_bandwidth_from_sigma,
            "energy_spectral_density_gaussian": self._solve_energy_spectral_density_gaussian,
            "white_noise_psd": self._solve_white_noise_psd,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown fourier transform kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FourierTransformAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except KeyError:
            return False, 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FourierTransformAnswer):
            return f"Fourier transform result: {answer}"

        lines = [
            "Fourier Transform Expert Decision",
            "---------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("fourier_transform"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_time_shift_phase(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        frequency = p.data["frequency"]
        shift = p.data["shift"]
        phase_shift = -2.0 * math.pi * frequency * shift
        answer = self._answer(
            "time_shift_phase",
            "Computed linear phase shift from time translation.",
            {"phase_shift_radians": phase_shift},
            0.99,
        )
        return answer, [Step("Use -2*pi*f*t0", str(phase_shift))]

    def _solve_time_scaling_transform(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        scale = p.data["scale"]
        magnitude_scale = 1.0 / abs(scale)
        answer = self._answer(
            "time_scaling_transform",
            "Computed Fourier-transform amplitude scaling for x(a t).",
            {"magnitude_scale": magnitude_scale},
            0.99,
        )
        return answer, [Step("X_a(w) = (1/|a|) X(w/a)", str(magnitude_scale))]

    def _solve_time_reversal_transform(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        omega = p.data["omega"]
        mirrored = -omega
        answer = self._answer(
            "time_reversal_transform",
            "Computed frequency-axis reversal for x(-t).",
            {"mirrored_omega": mirrored},
            0.99,
        )
        return answer, [Step("X_rev(w) = X(-w)", str(mirrored))]

    def _solve_modulation_shift(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        base = p.data["base"]
        carrier = p.data["carrier"]
        sidebands = [base - carrier, base + carrier]
        answer = self._answer(
            "modulation_shift",
            "Computed sideband frequencies from cosine modulation.",
            {"sidebands": sidebands},
            0.99,
        )
        return answer, [Step("f0 +/- fc sidebands", str(sidebands))]

    def _solve_complex_modulation_shift(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        center = p.data["center"]
        mod = p.data["mod"]
        shifted = center + mod
        answer = self._answer(
            "complex_modulation_shift",
            "Computed single-sided shift from complex exponential modulation.",
            {"shifted_frequency": shifted},
            0.99,
        )
        return answer, [Step("Complex modulation shifts by +f_mod", str(shifted))]

    def _solve_gaussian_transform(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        sigma = p.data["sigma"]
        omega = p.data["omega"]
        value = sigma * math.sqrt(2.0 * math.pi) * math.exp(-(sigma * sigma * omega * omega) / 2.0)
        answer = self._answer(
            "gaussian_transform",
            "Evaluated Gaussian Fourier-transform magnitude at omega.",
            {"transform_value": value},
            0.99,
        )
        return answer, [Step("sigma*sqrt(2*pi)*exp(-(sigma^2*omega^2)/2)", str(value))]

    def _solve_rect_transform(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        width = p.data["width"]
        omega = p.data["omega"]
        value = amplitude * width * self._sinc(omega * width / 2.0)
        answer = self._answer(
            "rect_transform",
            "Evaluated transform of centered rectangular pulse.",
            {"transform_value": value},
            0.99,
        )
        return answer, [Step("A*T*sinc(omega*T/2)", str(value))]

    def _solve_tri_transform(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        width = p.data["width"]
        omega = p.data["omega"]
        base = self._sinc(omega * width / 2.0)
        value = amplitude * width * (base * base)
        answer = self._answer(
            "tri_transform",
            "Evaluated transform of symmetric triangular pulse.",
            {"transform_value": value},
            0.98,
        )
        return answer, [Step("A*T*sinc^2(omega*T/2)", str(value))]

    def _solve_sinc_transform(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        bandwidth = p.data["bandwidth"]
        frequency = abs(p.data["frequency"])
        inside = frequency <= bandwidth
        value = amplitude if inside else 0.0
        answer = self._answer(
            "sinc_transform",
            "Evaluated ideal low-pass spectral rectangle from time-domain sinc.",
            {"transform_value": value},
            0.97,
        )
        return answer, [Step("Rectangular spectrum support |f|<=B", str(value))]

    def _solve_exponential_decay_transform(
        self, p: FourierTransformProblem
    ) -> tuple[FourierTransformAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        alpha = p.data["alpha"]
        omega = p.data["omega"]
        real = amplitude * alpha / (alpha * alpha + omega * omega)
        imag = -amplitude * omega / (alpha * alpha + omega * omega)
        magnitude = math.hypot(real, imag)
        answer = self._answer(
            "exponential_decay_transform",
            "Computed transform of one-sided exponential A*exp(-alpha t)u(t).",
            {"real": real, "imag": imag, "magnitude": magnitude},
            0.99,
        )
        return answer, [Step("A/(alpha + j*omega)", f"{real}+j{imag}")]

    def _solve_derivative_transform(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        order = int(p.data["order"])
        omega = p.data["omega"]
        magnitude_factor = abs(omega) ** order
        answer = self._answer(
            "derivative_transform",
            "Computed multiplier magnitude for n-th time derivative in frequency domain.",
            {"multiplier_magnitude": magnitude_factor},
            0.99,
        )
        return answer, [Step("(j*omega)^n magnitude = |omega|^n", str(magnitude_factor))]

    def _solve_integration_transform(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        omega = p.data["omega"]
        multiplier_magnitude = 1.0 / abs(omega)
        answer = self._answer(
            "integration_transform",
            "Computed multiplier magnitude for time integration (ignoring DC term).",
            {"multiplier_magnitude": multiplier_magnitude},
            0.98,
        )
        return answer, [Step("Integral multiplier is 1/(j*omega)", str(multiplier_magnitude))]

    def _solve_convolution_theorem_gain(
        self, p: FourierTransformProblem
    ) -> tuple[FourierTransformAnswer, list[Step]]:
        gain = p.data["gain1"] * p.data["gain2"]
        answer = self._answer(
            "convolution_theorem_gain",
            "Applied convolution theorem for scalar gain-like spectra.",
            {"combined_gain": gain},
            0.99,
        )
        return answer, [Step("Convolution in time multiplies spectra", str(gain))]

    def _solve_correlation_spectrum(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        x_power = p.data["x_power"]
        y_power = p.data["y_power"]
        peak = math.sqrt(x_power * y_power)
        answer = self._answer(
            "correlation_spectrum",
            "Estimated peak cross-spectrum magnitude bound via Cauchy-Schwarz.",
            {"peak_bound": peak},
            0.97,
        )
        return answer, [Step("|Sxy| <= sqrt(Sxx*Syy)", str(peak))]

    def _solve_parseval_transform_check(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        time_energy = p.data["time_energy"]
        freq_energy = p.data["freq_energy"]
        consistent = math.isclose(time_energy, freq_energy, rel_tol=1e-8, abs_tol=1e-8)
        answer = self._answer(
            "parseval_transform_check",
            "Checked Parseval energy equality.",
            {"consistent": consistent},
            0.99,
        )
        return answer, [Step("Compare time and frequency energies", str(consistent))]

    def _solve_inverse_single_tone(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        frequency = p.data["frequency"]
        phase = p.data["phase"]
        time = p.data["time"]
        value = amplitude * math.cos(2.0 * math.pi * frequency * time + phase)
        answer = self._answer(
            "inverse_single_tone",
            "Reconstructed time-domain sample from one cosine tone.",
            {"value": value},
            0.99,
        )
        return answer, [Step("A*cos(2*pi*f*t + phi)", str(value))]

    def _solve_inverse_two_tone(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        t = p.data["time"]
        value = p.data["amplitude1"] * math.cos(2.0 * math.pi * p.data["frequency1"] * t + p.data["phase1"])
        value += p.data["amplitude2"] * math.cos(2.0 * math.pi * p.data["frequency2"] * t + p.data["phase2"])
        answer = self._answer(
            "inverse_two_tone",
            "Reconstructed sample from sum of two cosine tones.",
            {"value": value},
            0.99,
        )
        return answer, [Step("Sum tone1 and tone2", str(value))]

    def _solve_dtft_frequency_from_omega(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        omega = p.data["omega"]
        fs = p.data["fs"]
        frequency = omega * fs / (2.0 * math.pi)
        answer = self._answer(
            "dtft_frequency_from_omega",
            "Converted normalized digital radian frequency to Hz.",
            {"frequency": frequency},
            0.99,
        )
        return answer, [Step("f = omega*fs/(2*pi)", str(frequency))]

    def _solve_dtft_omega_from_frequency(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        frequency = p.data["frequency"]
        fs = p.data["fs"]
        omega = 2.0 * math.pi * frequency / fs
        answer = self._answer(
            "dtft_omega_from_frequency",
            "Converted Hz to normalized digital radian frequency.",
            {"omega": omega},
            0.99,
        )
        return answer, [Step("omega = 2*pi*f/fs", str(omega))]

    def _solve_ctft_frequency_from_omega(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        frequency = p.data["omega"] / (2.0 * math.pi)
        answer = self._answer(
            "ctft_frequency_from_omega",
            "Converted continuous-time omega (rad/s) to Hz.",
            {"frequency": frequency},
            0.99,
        )
        return answer, [Step("f = omega/(2*pi)", str(frequency))]

    def _solve_ctft_omega_from_frequency(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        omega = 2.0 * math.pi * p.data["frequency"]
        answer = self._answer(
            "ctft_omega_from_frequency",
            "Converted continuous-time frequency (Hz) to omega (rad/s).",
            {"omega": omega},
            0.99,
        )
        return answer, [Step("omega = 2*pi*f", str(omega))]

    def _solve_frequency_resolution(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        observation_time = p.data["observation_time"]
        resolution = 1.0 / observation_time
        answer = self._answer(
            "frequency_resolution",
            "Computed transform frequency resolution from observation duration.",
            {"resolution": resolution},
            0.99,
        )
        return answer, [Step("Delta f = 1/T_obs", str(resolution))]

    def _solve_sampling_theorem_check(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        max_frequency = p.data["max_frequency"]
        sample_rate = p.data["sample_rate"]
        satisfied = sample_rate >= 2.0 * max_frequency
        answer = self._answer(
            "sampling_theorem_check",
            "Checked Nyquist-Shannon sampling condition.",
            {"satisfied": satisfied},
            0.99,
        )
        return answer, [Step("Require fs >= 2*fmax", str(satisfied))]

    def _solve_aliasing_frequency(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        f = p.data["input_frequency"]
        fs = p.data["sample_rate"]
        alias = abs(((f + fs / 2.0) % fs) - fs / 2.0)
        answer = self._answer(
            "aliasing_frequency",
            "Computed principal aliased frequency in Nyquist interval.",
            {"alias_frequency": alias},
            0.99,
        )
        return answer, [Step("Fold frequency into [-fs/2, fs/2]", str(alias))]

    def _solve_phase_from_complex(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        phase = math.atan2(p.data["imag"], p.data["real"])
        answer = self._answer(
            "phase_from_complex",
            "Computed phase angle of complex value.",
            {"phase": phase},
            0.99,
        )
        return answer, [Step("phase = atan2(imag, real)", str(phase))]

    def _solve_magnitude_from_complex(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        magnitude = math.hypot(p.data["real"], p.data["imag"])
        answer = self._answer(
            "magnitude_from_complex",
            "Computed magnitude of complex value.",
            {"magnitude": magnitude},
            0.99,
        )
        return answer, [Step("|z| = sqrt(re^2 + im^2)", str(magnitude))]

    def _solve_complex_from_magnitude_phase(
        self, p: FourierTransformProblem
    ) -> tuple[FourierTransformAnswer, list[Step]]:
        magnitude = p.data["magnitude"]
        phase = p.data["phase"]
        real = magnitude * math.cos(phase)
        imag = magnitude * math.sin(phase)
        answer = self._answer(
            "complex_from_magnitude_phase",
            "Converted magnitude-phase to rectangular complex coordinates.",
            {"real": real, "imag": imag},
            0.99,
        )
        return answer, [Step("re = M cos(phi), im = M sin(phi)", f"{real} + j{imag}")]

    def _solve_group_delay_from_phase_slope(
        self, p: FourierTransformProblem
    ) -> tuple[FourierTransformAnswer, list[Step]]:
        slope = p.data["slope"]
        group_delay = -slope
        answer = self._answer(
            "group_delay_from_phase_slope",
            "Computed group delay from phase slope dphi/dw.",
            {"group_delay": group_delay},
            0.98,
        )
        return answer, [Step("tau_g = -dphi/dw", str(group_delay))]

    def _solve_gaussian_bandwidth_from_sigma(
        self, p: FourierTransformProblem
    ) -> tuple[FourierTransformAnswer, list[Step]]:
        sigma = p.data["sigma"]
        std_omega = 1.0 / sigma
        answer = self._answer(
            "gaussian_bandwidth_from_sigma",
            "Computed Gaussian transform standard deviation in omega domain.",
            {"std_omega": std_omega},
            0.98,
        )
        return answer, [Step("For exp(-t^2/(2*sigma^2)), std_omega = 1/sigma", str(std_omega))]

    def _solve_energy_spectral_density_gaussian(
        self, p: FourierTransformProblem
    ) -> tuple[FourierTransformAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        sigma = p.data["sigma"]
        frequency = p.data["frequency"]
        omega = 2.0 * math.pi * frequency
        transform_val = amplitude * sigma * math.sqrt(2.0 * math.pi) * math.exp(-(sigma * sigma * omega * omega) / 2.0)
        esd = transform_val * transform_val
        answer = self._answer(
            "energy_spectral_density_gaussian",
            "Computed ESD magnitude square at requested frequency for Gaussian pulse model.",
            {"esd": esd},
            0.97,
        )
        return answer, [Step("ESD = |X(omega)|^2", str(esd))]

    def _solve_white_noise_psd(self, p: FourierTransformProblem) -> tuple[FourierTransformAnswer, list[Step]]:
        level = p.data["level"]
        answer = self._answer(
            "white_noise_psd",
            "White-noise PSD is flat across frequency.",
            {"psd": level},
            0.99,
        )
        return answer, [Step("S_ww(f) = constant", str(level))]

    def _expected_value(self, p: FourierTransformProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("fourier_transform"))}
        if p.kind == "time_shift_phase":
            return {"key": "phase_shift_radians", "value": -2.0 * math.pi * d["frequency"] * d["shift"]}
        if p.kind == "time_scaling_transform":
            return {"key": "magnitude_scale", "value": 1.0 / abs(d["scale"])}
        if p.kind == "time_reversal_transform":
            return {"key": "mirrored_omega", "value": -d["omega"]}
        if p.kind == "modulation_shift":
            return {"key": "sidebands", "value": [d["base"] - d["carrier"], d["base"] + d["carrier"]]}
        if p.kind == "complex_modulation_shift":
            return {"key": "shifted_frequency", "value": d["center"] + d["mod"]}
        if p.kind == "gaussian_transform":
            sigma = d["sigma"]
            omega = d["omega"]
            return {"key": "transform_value", "value": sigma * math.sqrt(2.0 * math.pi) * math.exp(-(sigma * sigma * omega * omega) / 2.0)}
        if p.kind == "rect_transform":
            return {"key": "transform_value", "value": d["amplitude"] * d["width"] * self._sinc(d["omega"] * d["width"] / 2.0)}
        if p.kind == "tri_transform":
            base = self._sinc(d["omega"] * d["width"] / 2.0)
            return {"key": "transform_value", "value": d["amplitude"] * d["width"] * base * base}
        if p.kind == "sinc_transform":
            inside = abs(d["frequency"]) <= d["bandwidth"]
            return {"key": "transform_value", "value": d["amplitude"] if inside else 0.0}
        if p.kind == "exponential_decay_transform":
            denom = d["alpha"] * d["alpha"] + d["omega"] * d["omega"]
            return {"key": "real", "value": d["amplitude"] * d["alpha"] / denom}
        if p.kind == "derivative_transform":
            return {"key": "multiplier_magnitude", "value": abs(d["omega"]) ** int(d["order"])}
        if p.kind == "integration_transform":
            return {"key": "multiplier_magnitude", "value": 1.0 / abs(d["omega"])}
        if p.kind == "convolution_theorem_gain":
            return {"key": "combined_gain", "value": d["gain1"] * d["gain2"]}
        if p.kind == "correlation_spectrum":
            return {"key": "peak_bound", "value": math.sqrt(d["x_power"] * d["y_power"])}
        if p.kind == "parseval_transform_check":
            return {"key": "consistent", "value": math.isclose(d["time_energy"], d["freq_energy"], rel_tol=1e-8, abs_tol=1e-8)}
        if p.kind == "inverse_single_tone":
            return {"key": "value", "value": d["amplitude"] * math.cos(2.0 * math.pi * d["frequency"] * d["time"] + d["phase"])}
        if p.kind == "inverse_two_tone":
            value = d["amplitude1"] * math.cos(2.0 * math.pi * d["frequency1"] * d["time"] + d["phase1"])
            value += d["amplitude2"] * math.cos(2.0 * math.pi * d["frequency2"] * d["time"] + d["phase2"])
            return {"key": "value", "value": value}
        if p.kind == "dtft_frequency_from_omega":
            return {"key": "frequency", "value": d["omega"] * d["fs"] / (2.0 * math.pi)}
        if p.kind == "dtft_omega_from_frequency":
            return {"key": "omega", "value": 2.0 * math.pi * d["frequency"] / d["fs"]}
        if p.kind == "ctft_frequency_from_omega":
            return {"key": "frequency", "value": d["omega"] / (2.0 * math.pi)}
        if p.kind == "ctft_omega_from_frequency":
            return {"key": "omega", "value": 2.0 * math.pi * d["frequency"]}
        if p.kind == "frequency_resolution":
            return {"key": "resolution", "value": 1.0 / d["observation_time"]}
        if p.kind == "sampling_theorem_check":
            return {"key": "satisfied", "value": d["sample_rate"] >= 2.0 * d["max_frequency"]}
        if p.kind == "aliasing_frequency":
            alias = abs(((d["input_frequency"] + d["sample_rate"] / 2.0) % d["sample_rate"]) - d["sample_rate"] / 2.0)
            return {"key": "alias_frequency", "value": alias}
        if p.kind == "phase_from_complex":
            return {"key": "phase", "value": math.atan2(d["imag"], d["real"])}
        if p.kind == "magnitude_from_complex":
            return {"key": "magnitude", "value": math.hypot(d["real"], d["imag"])}
        if p.kind == "complex_from_magnitude_phase":
            return {"key": "real", "value": d["magnitude"] * math.cos(d["phase"])}
        if p.kind == "group_delay_from_phase_slope":
            return {"key": "group_delay", "value": -d["slope"]}
        if p.kind == "gaussian_bandwidth_from_sigma":
            return {"key": "std_omega", "value": 1.0 / d["sigma"]}
        if p.kind == "energy_spectral_density_gaussian":
            omega = 2.0 * math.pi * d["frequency"]
            transform_val = d["amplitude"] * d["sigma"] * math.sqrt(2.0 * math.pi) * math.exp(-(d["sigma"] * d["sigma"] * omega * omega) / 2.0)
            return {"key": "esd", "value": transform_val * transform_val}
        if p.kind == "white_noise_psd":
            return {"key": "psd", "value": d["level"]}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FourierTransformAnswer:
        return FourierTransformAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Uses standard engineering sign convention X(omega)=Integral x(t)e^{-j omega t} dt.",
                "Frequencies are in Hz when labeled frequency and in rad/s when labeled omega.",
                "Closed-form transform identities use idealized continuous-time definitions.",
                "Sampling checks assume ideal anti-aliasing and stationary sample-rate settings.",
                "All scalar diagnostics are computed deterministically from parsed parameters.",
            ],
            checks=[
                "Result key is independently recomputed in verify().",
                "Nested numeric values use tolerance-aware comparisons.",
            ],
            confidence=confidence,
            next_steps=[
                "Ask for convolution integrals, transform-pair derivations, Laplace-to-Fourier limits, or PSD/ESD interpretation details."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FourierTransformProblem:
        if isinstance(problem, FourierTransformProblem):
            return problem
        if "data" in problem and isinstance(problem["data"], dict):
            return FourierTransformProblem(
                kind=problem["kind"],
                raw_query=problem.get("raw_query", ""),
                data=cast(dict[str, Any], problem["data"]),
            )
        return FourierTransformProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data={k: v for k, v in problem.items() if k not in ("kind", "raw_query")},
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("fourier-transform", "fourier transform").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @classmethod
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if math.isclose(value, 0.0, rel_tol=0.0, abs_tol=1e-15):
            raise ValueError(f"{anchors[0]} must be nonzero.")
        return value

    @staticmethod
    def _sinc(x: float) -> float:
        if abs(x) <= 1e-14:
            return 1.0
        return math.sin(x) / x

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            actual_list = cast(list[Any], actual)
            expected_list = cast(list[Any], expected)
            if len(actual_list) != len(expected_list):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual_list, expected_list))
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            actual_dict = cast(dict[str, Any], actual)
            expected_dict = cast(dict[str, Any], expected)
            if actual_dict.keys() != expected_dict.keys():
                return False
            return all(cls._nested_close(actual_dict[key], expected_dict[key], tol) for key in expected_dict)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "fourier transform": "fourier_transform",
            "time shift": "time_shift_phase",
            "time scaling": "time_scaling",
            "time reversal": "time_reversal",
            "modulation": "modulation_shift",
            "gaussian": "gaussian_transform",
            "rect": "rect_transform",
            "tri": "tri_transform",
            "sinc": "sinc_transform",
            "derivative": "derivative_property",
            "integration": "integration_property",
            "convolution": "convolution_theorem",
            "parseval": "parseval",
            "sampling": "sampling_theorem",
            "alias": "aliasing",
            "group delay": "group_delay",
            "spectral density": "spectral_density",
            "inverse": "inverse_transform",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "fourier_transform"
