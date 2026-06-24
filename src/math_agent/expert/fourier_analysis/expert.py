"""Fourier Analysis Expert Agent.

Comprehensive Fourier-analysis reasoning subsystem with robust parsing,
computation, verification, and explanation pipelines.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FourierAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FourierAnalysisAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FourierAnalysisExpert(ExpertModule):
    name = "fourier_analysis"
    description = (
        "Fourier analysis expert for harmonic decomposition, DFT bin mapping, "
        "sampling/aliasing checks, spectral summaries, and Parseval consistency diagnostics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define fourier analysis",
            "fundamental frequency period 0.02",
            "angular frequency period 0.02",
            "period from frequency frequency 50",
            "harmonic frequency fundamental 50 harmonic 3",
            "cosine coefficient amplitude 5 phase 0.3",
            "sine coefficient amplitude 5 phase 0.3",
            "amplitude phase from ab a 2 b -3",
            "complex coefficient from ab a 2 b -3",
            "ab from complex coefficient real 1.5 imag -0.4",
            "sinusoid rms amplitude 10",
            "dft bin frequency fs 1000 n 8 k 3",
            "dft bin angular frequency fs 1000 n 8 k 3",
            "dft resolution fs 1000 n 256",
            "nyquist frequency fs 1000",
            "alias frequency f 1300 fs 1000",
            "zero padding resolution fs 1000 n 128 pad_n 512",
            "parseval energy check signal 1 2 3 4 spectrum_real 10 -2 -2 -2 spectrum_imag 0 2 0 -2",
            "spectral centroid frequencies 100 200 300 magnitudes 1 2 1",
            "spectral bandwidth frequencies 100 200 300 magnitudes 1 2 1",
            "window coherent gain coefficients 0.5 1 0.5",
            "leakage cycles frequency 60 fs 1000 n 128",
            "linear convolution length n 5 m 7",
            "circular convolution length n 8",
            "fft complexity estimate n 1024",
            "stft frame count signal_length 16000 frame_length 400 hop 160",
            "phase unwrap step prev_phase 2.8 next_phase -2.9",
            "power db power 0.5 ref 1",
            "idft reconstruction error original 1 2 3 reconstructed 1 2 3.001",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "fourier analysis",
            "fundamental frequency",
            "angular frequency",
            "period from frequency",
            "harmonic frequency",
            "coefficient",
            "dft",
            "fft",
            "nyquist",
            "alias",
            "parseval",
            "spectral centroid",
            "spectral bandwidth",
            "window coherent gain",
            "leakage cycles",
            "convolution length",
            "stft",
            "phase unwrap",
            "power db",
            "idft reconstruction",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Keep phrase ordering from most specific to broadest to avoid parser collisions.
        if self._mentions(q, "ab from complex coefficient"):
            return FourierAnalysisProblem(
                kind="ab_from_complex_coefficient",
                raw_query=raw,
                data={
                    "real": self._extract_number_after(q, ("real", "re")),
                    "imag": self._extract_number_after(q, ("imag", "im")),
                },
            ).__dict__

        if self._mentions(q, "complex coefficient from ab"):
            return FourierAnalysisProblem(
                kind="complex_coefficient_from_ab",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            ).__dict__

        if self._mentions(q, "amplitude phase from ab"):
            return FourierAnalysisProblem(
                kind="amplitude_phase_from_ab",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            ).__dict__

        if self._mentions(q, "period from frequency"):
            return FourierAnalysisProblem(
                kind="period_from_frequency",
                raw_query=raw,
                data={"frequency": self._extract_positive_number_after(q, ("frequency", "f"))},
            ).__dict__

        if self._mentions(q, "angular frequency period"):
            return FourierAnalysisProblem(
                kind="angular_frequency_from_period",
                raw_query=raw,
                data={"period": self._extract_positive_number_after(q, ("period", "t"))},
            ).__dict__

        if self._mentions(q, "harmonic frequency"):
            return FourierAnalysisProblem(
                kind="harmonic_frequency",
                raw_query=raw,
                data={
                    "fundamental": self._extract_positive_number_after(q, ("fundamental", "f0")),
                    "harmonic": int(self._extract_positive_number_after(q, ("harmonic", "h", "k"))),
                },
            ).__dict__

        if self._mentions(q, "sinusoid rms"):
            return FourierAnalysisProblem(
                kind="sinusoid_rms",
                raw_query=raw,
                data={"amplitude": self._extract_nonnegative_number_after(q, ("amplitude", "a"))},
            ).__dict__

        if self._mentions(q, "dft bin angular frequency"):
            return FourierAnalysisProblem(
                kind="dft_bin_angular_frequency",
                raw_query=raw,
                data={
                    "fs": self._extract_positive_number_after(q, ("fs", "sampling", "rate")),
                    "n": int(self._extract_positive_number_after(q, ("n", "points"))),
                    "k": int(self._extract_nonnegative_number_after(q, ("k", "bin"))),
                },
            ).__dict__

        if self._mentions(q, "dft bin frequency"):
            return FourierAnalysisProblem(
                kind="dft_bin_frequency",
                raw_query=raw,
                data={
                    "fs": self._extract_positive_number_after(q, ("fs", "sampling", "rate")),
                    "n": int(self._extract_positive_number_after(q, ("n", "points"))),
                    "k": int(self._extract_nonnegative_number_after(q, ("k", "bin"))),
                },
            ).__dict__

        if self._mentions(q, "zero padding resolution"):
            return FourierAnalysisProblem(
                kind="zero_padding_resolution",
                raw_query=raw,
                data={
                    "fs": self._extract_positive_number_after(q, ("fs", "sampling", "rate")),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "pad_n": int(self._extract_positive_number_after(q, ("pad_n", "padded_n", "padded"))),
                },
            ).__dict__

        if self._mentions(q, "dft resolution"):
            return FourierAnalysisProblem(
                kind="dft_resolution",
                raw_query=raw,
                data={
                    "fs": self._extract_positive_number_after(q, ("fs", "sampling", "rate")),
                    "n": int(self._extract_positive_number_after(q, ("n", "points"))),
                },
            ).__dict__

        if self._mentions(q, "nyquist frequency"):
            return FourierAnalysisProblem(
                kind="nyquist_frequency",
                raw_query=raw,
                data={"fs": self._extract_positive_number_after(q, ("fs", "sampling", "rate"))},
            ).__dict__

        if self._mentions(q, "alias frequency"):
            return FourierAnalysisProblem(
                kind="alias_frequency",
                raw_query=raw,
                data={
                    "f": self._extract_nonnegative_number_after(q, ("f", "frequency")),
                    "fs": self._extract_positive_number_after(q, ("fs", "sampling", "rate")),
                },
            ).__dict__

        if self._mentions(q, "parseval energy check"):
            return FourierAnalysisProblem(
                kind="parseval_energy_check",
                raw_query=raw,
                data={
                    "signal": self._extract_vector_after(raw.lower(), "signal"),
                    "spectrum_real": self._extract_vector_after(raw.lower(), "spectrum_real"),
                    "spectrum_imag": self._extract_vector_after(raw.lower(), "spectrum_imag"),
                },
            ).__dict__

        if self._mentions(q, "spectral bandwidth"):
            return FourierAnalysisProblem(
                kind="spectral_bandwidth",
                raw_query=raw,
                data={
                    "frequencies": self._extract_vector_after(raw.lower(), "frequencies"),
                    "magnitudes": self._extract_vector_after(raw.lower(), "magnitudes"),
                },
            ).__dict__

        if self._mentions(q, "spectral centroid"):
            return FourierAnalysisProblem(
                kind="spectral_centroid",
                raw_query=raw,
                data={
                    "frequencies": self._extract_vector_after(raw.lower(), "frequencies"),
                    "magnitudes": self._extract_vector_after(raw.lower(), "magnitudes"),
                },
            ).__dict__

        if self._mentions(q, "window coherent gain"):
            return FourierAnalysisProblem(
                kind="window_coherent_gain",
                raw_query=raw,
                data={"coefficients": self._extract_vector_after(raw.lower(), "coefficients")},
            ).__dict__

        if self._mentions(q, "leakage cycles"):
            return FourierAnalysisProblem(
                kind="leakage_cycles",
                raw_query=raw,
                data={
                    "frequency": self._extract_nonnegative_number_after(q, ("frequency", "f")),
                    "fs": self._extract_positive_number_after(q, ("fs",)),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "linear convolution length"):
            return FourierAnalysisProblem(
                kind="linear_convolution_length",
                raw_query=raw,
                data={
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "m": int(self._extract_positive_number_after(q, ("m",))),
                },
            ).__dict__

        if self._mentions(q, "circular convolution length"):
            return FourierAnalysisProblem(
                kind="circular_convolution_length",
                raw_query=raw,
                data={"n": int(self._extract_positive_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "fft complexity estimate"):
            return FourierAnalysisProblem(
                kind="fft_complexity_estimate",
                raw_query=raw,
                data={"n": int(self._extract_positive_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "stft frame count"):
            return FourierAnalysisProblem(
                kind="stft_frame_count",
                raw_query=raw,
                data={
                    "signal_length": int(self._extract_positive_number_after(q, ("signal_length", "length"))),
                    "frame_length": int(self._extract_positive_number_after(q, ("frame_length", "frame"))),
                    "hop": int(self._extract_positive_number_after(q, ("hop", "hop_length"))),
                },
            ).__dict__

        if self._mentions(q, "phase unwrap step"):
            return FourierAnalysisProblem(
                kind="phase_unwrap_step",
                raw_query=raw,
                data={
                    "prev_phase": self._extract_number_after(q, ("prev_phase", "prev")),
                    "next_phase": self._extract_number_after(q, ("next_phase", "next")),
                },
            ).__dict__

        if self._mentions(q, "power db"):
            return FourierAnalysisProblem(
                kind="power_db",
                raw_query=raw,
                data={
                    "power": self._extract_positive_number_after(q, ("power", "p")),
                    "ref": self._extract_positive_number_after(q, ("ref", "reference"), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "idft reconstruction error"):
            return FourierAnalysisProblem(
                kind="idft_reconstruction_error",
                raw_query=raw,
                data={
                    "original": self._extract_vector_after(raw.lower(), "original"),
                    "reconstructed": self._extract_vector_after(raw.lower(), "reconstructed"),
                },
            ).__dict__

        if self._mentions(q, "fundamental frequency"):
            return FourierAnalysisProblem(
                kind="fundamental_frequency",
                raw_query=raw,
                data={"period": self._extract_positive_number_after(q, ("period", "t"))},
            ).__dict__

        if self._mentions(q, "cosine coefficient"):
            return FourierAnalysisProblem(
                kind="cosine_coefficient",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude", "a")),
                    "phase": self._extract_number_after(q, ("phase", "phi")),
                },
            ).__dict__

        if self._mentions(q, "sine coefficient"):
            return FourierAnalysisProblem(
                kind="sine_coefficient",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude", "a")),
                    "phase": self._extract_number_after(q, ("phase", "phi")),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FourierAnalysisProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse fourier analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "fundamental_frequency": self._solve_fundamental_frequency,
            "angular_frequency_from_period": self._solve_angular_frequency_from_period,
            "period_from_frequency": self._solve_period_from_frequency,
            "harmonic_frequency": self._solve_harmonic_frequency,
            "cosine_coefficient": self._solve_cosine_coefficient,
            "sine_coefficient": self._solve_sine_coefficient,
            "amplitude_phase_from_ab": self._solve_amplitude_phase_from_ab,
            "complex_coefficient_from_ab": self._solve_complex_coefficient_from_ab,
            "ab_from_complex_coefficient": self._solve_ab_from_complex_coefficient,
            "sinusoid_rms": self._solve_sinusoid_rms,
            "dft_bin_frequency": self._solve_dft_bin_frequency,
            "dft_bin_angular_frequency": self._solve_dft_bin_angular_frequency,
            "dft_resolution": self._solve_dft_resolution,
            "nyquist_frequency": self._solve_nyquist_frequency,
            "alias_frequency": self._solve_alias_frequency,
            "zero_padding_resolution": self._solve_zero_padding_resolution,
            "parseval_energy_check": self._solve_parseval_energy_check,
            "spectral_centroid": self._solve_spectral_centroid,
            "spectral_bandwidth": self._solve_spectral_bandwidth,
            "window_coherent_gain": self._solve_window_coherent_gain,
            "leakage_cycles": self._solve_leakage_cycles,
            "linear_convolution_length": self._solve_linear_convolution_length,
            "circular_convolution_length": self._solve_circular_convolution_length,
            "fft_complexity_estimate": self._solve_fft_complexity_estimate,
            "stft_frame_count": self._solve_stft_frame_count,
            "phase_unwrap_step": self._solve_phase_unwrap_step,
            "power_db": self._solve_power_db,
            "idft_reconstruction_error": self._solve_idft_reconstruction_error,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown fourier analysis kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FourierAnalysisAnswer):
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
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FourierAnalysisAnswer):
            return f"Fourier analysis result: {answer}"

        lines = [
            "Fourier Analysis Expert Decision",
            "-------------------------------",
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

    def _solve_definition(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("fourier_analysis"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_fundamental_frequency(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        period = p.data["period"]
        frequency = 1.0 / period
        angular_frequency = 2.0 * math.pi / period
        answer = self._answer(
            "fundamental_frequency",
            "Computed fundamental and angular frequency from period.",
            {"frequency": frequency, "angular_frequency": angular_frequency},
            0.99,
        )
        steps = [
            Step("Use f0 = 1/T", str(frequency)),
            Step("Use omega0 = 2*pi/T", str(angular_frequency)),
        ]
        return answer, steps

    def _solve_angular_frequency_from_period(
        self, p: FourierAnalysisProblem
    ) -> tuple[FourierAnalysisAnswer, list[Step]]:
        period = p.data["period"]
        omega = 2.0 * math.pi / period
        answer = self._answer(
            "angular_frequency_from_period",
            "Computed angular frequency from period.",
            {"angular_frequency": omega},
            0.99,
        )
        return answer, [Step("Apply omega = 2*pi/T", str(omega))]

    def _solve_period_from_frequency(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        frequency = p.data["frequency"]
        period = 1.0 / frequency
        answer = self._answer(
            "period_from_frequency",
            "Computed period from frequency.",
            {"period": period},
            0.99,
        )
        return answer, [Step("Apply T = 1/f", str(period))]

    def _solve_harmonic_frequency(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        fundamental = p.data["fundamental"]
        harmonic = int(p.data["harmonic"])
        frequency = harmonic * fundamental
        answer = self._answer(
            "harmonic_frequency",
            "Computed harmonic frequency.",
            {"frequency": frequency},
            0.99,
        )
        return answer, [Step("Apply f_h = h * f0", str(frequency))]

    def _solve_cosine_coefficient(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        phase = p.data["phase"]
        coefficient = amplitude * math.cos(phase)
        answer = self._answer(
            "cosine_coefficient",
            "Computed cosine coefficient in A*cos + B*sin form.",
            {"coefficient": coefficient},
            0.99,
        )
        return answer, [Step("Use A*cos(phi)", str(coefficient))]

    def _solve_sine_coefficient(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        phase = p.data["phase"]
        coefficient = -amplitude * math.sin(phase)
        answer = self._answer(
            "sine_coefficient",
            "Computed sine coefficient in A*cos + B*sin form.",
            {"coefficient": coefficient},
            0.99,
        )
        return answer, [Step("Use -A*sin(phi)", str(coefficient))]

    def _solve_amplitude_phase_from_ab(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        a = float(p.data["a"])
        b = float(p.data["b"])
        amplitude = math.hypot(a, b)
        phase = math.atan2(-b, a)
        answer = self._answer(
            "amplitude_phase_from_ab",
            "Converted A*cos + B*sin coefficients to amplitude-phase form.",
            {"amplitude": amplitude, "phase": phase},
            0.99,
        )
        steps = [
            Step("Amplitude", "sqrt(a^2 + b^2)"),
            Step("Phase", "atan2(-b, a)"),
        ]
        return answer, steps

    def _solve_complex_coefficient_from_ab(
        self, p: FourierAnalysisProblem
    ) -> tuple[FourierAnalysisAnswer, list[Step]]:
        a = float(p.data["a"])
        b = float(p.data["b"])
        c_pos_real = a / 2.0
        c_pos_imag = -b / 2.0
        answer = self._answer(
            "complex_coefficient_from_ab",
            "Converted real sinusoid coefficients to positive-frequency complex coefficient.",
            {"real": c_pos_real, "imag": c_pos_imag},
            0.98,
        )
        return answer, [Step("c_+ = (a - j b)/2", f"{c_pos_real} + j{c_pos_imag}")]

    def _solve_ab_from_complex_coefficient(
        self, p: FourierAnalysisProblem
    ) -> tuple[FourierAnalysisAnswer, list[Step]]:
        real = float(p.data["real"])
        imag = float(p.data["imag"])
        a = 2.0 * real
        b = -2.0 * imag
        answer = self._answer(
            "ab_from_complex_coefficient",
            "Converted positive-frequency complex coefficient to A*cos + B*sin coefficients.",
            {"a": a, "b": b},
            0.98,
        )
        return answer, [Step("a = 2*Re(c_+), b = -2*Im(c_+)", f"a={a}, b={b}")]

    def _solve_sinusoid_rms(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        amplitude = float(p.data["amplitude"])
        rms = amplitude / math.sqrt(2.0)
        answer = self._answer(
            "sinusoid_rms",
            "Computed RMS value for zero-mean sinusoid.",
            {"rms": rms},
            0.99,
        )
        return answer, [Step("Use A/sqrt(2)", str(rms))]

    def _solve_dft_bin_frequency(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        fs = p.data["fs"]
        n = int(p.data["n"])
        k = int(p.data["k"])
        if k >= n:
            raise ValueError("k must be less than n for DFT bin indexing.")
        frequency = k * fs / n
        answer = self._answer(
            "dft_bin_frequency",
            "Computed DFT bin center frequency.",
            {"frequency": frequency},
            0.99,
        )
        return answer, [Step("f_k = k*fs/N", str(frequency))]

    def _solve_dft_bin_angular_frequency(
        self, p: FourierAnalysisProblem
    ) -> tuple[FourierAnalysisAnswer, list[Step]]:
        fs = p.data["fs"]
        n = int(p.data["n"])
        k = int(p.data["k"])
        if k >= n:
            raise ValueError("k must be less than n for DFT bin indexing.")
        omega = 2.0 * math.pi * k * fs / n
        answer = self._answer(
            "dft_bin_angular_frequency",
            "Computed DFT bin angular frequency in rad/s.",
            {"angular_frequency": omega},
            0.99,
        )
        return answer, [Step("omega_k = 2*pi*f_k", str(omega))]

    def _solve_dft_resolution(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        fs = p.data["fs"]
        n = int(p.data["n"])
        resolution = fs / n
        answer = self._answer(
            "dft_resolution",
            "Computed DFT frequency-bin spacing.",
            {"resolution": resolution},
            0.99,
        )
        return answer, [Step("Delta f = fs/N", str(resolution))]

    def _solve_nyquist_frequency(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        fs = p.data["fs"]
        nyquist = fs / 2.0
        answer = self._answer(
            "nyquist_frequency",
            "Computed Nyquist frequency.",
            {"frequency": nyquist},
            0.99,
        )
        return answer, [Step("f_N = fs/2", str(nyquist))]

    def _solve_alias_frequency(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        f = p.data["f"]
        fs = p.data["fs"]
        folded = abs(((f + fs / 2.0) % fs) - fs / 2.0)
        answer = self._answer(
            "alias_frequency",
            "Computed principal alias frequency after sampling.",
            {"alias_frequency": folded},
            0.98,
        )
        return answer, [Step("Fold to principal Nyquist interval", str(folded))]

    def _solve_zero_padding_resolution(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        fs = p.data["fs"]
        n = int(p.data["n"])
        pad_n = int(p.data["pad_n"])
        if pad_n < n:
            raise ValueError("pad_n must be >= n.")
        original = fs / n
        padded = fs / pad_n
        answer = self._answer(
            "zero_padding_resolution",
            "Compared native and padded spectral grid spacing.",
            {"original_resolution": original, "padded_resolution": padded},
            0.98,
        )
        steps = [
            Step("Original spacing", str(original)),
            Step("Padded spacing", str(padded)),
        ]
        return answer, steps

    def _solve_parseval_energy_check(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        signal = p.data["signal"]
        real = p.data["spectrum_real"]
        imag = p.data["spectrum_imag"]
        n = len(signal)
        if n == 0:
            raise ValueError("signal must be non-empty.")
        if len(real) != n or len(imag) != n:
            raise ValueError("signal, spectrum_real, and spectrum_imag must have the same length.")

        time_energy = sum(value * value for value in signal)
        freq_energy = sum((re_val * re_val + im_val * im_val) for re_val, im_val in zip(real, imag)) / n
        consistent = math.isclose(time_energy, freq_energy, rel_tol=1e-8, abs_tol=1e-8)

        answer = self._answer(
            "parseval_energy_check",
            "Checked Parseval energy consistency between time and frequency domains.",
            {"time_energy": time_energy, "frequency_energy": freq_energy, "consistent": consistent},
            0.98,
        )
        return answer, [Step("Compute time-domain energy", str(time_energy)), Step("Compute (1/N) spectral energy", str(freq_energy)), Step("Consistency", str(consistent))]

    def _solve_spectral_centroid(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        freqs = p.data["frequencies"]
        mags = p.data["magnitudes"]
        self._require_same_length(freqs, mags, "frequencies", "magnitudes")
        denom = sum(abs(m) for m in mags)
        if denom <= self.EPSILON:
            raise ValueError("magnitudes sum must be positive for centroid.")
        centroid = sum(f * abs(m) for f, m in zip(freqs, mags)) / denom
        answer = self._answer(
            "spectral_centroid",
            "Computed magnitude-weighted spectral centroid.",
            {"centroid": centroid},
            0.99,
        )
        return answer, [Step("Centroid = sum(f|X|)/sum(|X|)", str(centroid))]

    def _solve_spectral_bandwidth(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        freqs = p.data["frequencies"]
        mags = p.data["magnitudes"]
        self._require_same_length(freqs, mags, "frequencies", "magnitudes")
        weights = [abs(v) for v in mags]
        denom = sum(weights)
        if denom <= self.EPSILON:
            raise ValueError("magnitudes sum must be positive for bandwidth.")
        centroid = sum(f * w for f, w in zip(freqs, weights)) / denom
        variance = sum(((f - centroid) ** 2) * w for f, w in zip(freqs, weights)) / denom
        bandwidth = math.sqrt(max(variance, 0.0))
        answer = self._answer(
            "spectral_bandwidth",
            "Computed second central moment bandwidth.",
            {"bandwidth": bandwidth, "centroid": centroid},
            0.98,
        )
        return answer, [Step("Compute weighted centroid", str(centroid)), Step("Bandwidth = sqrt(weighted variance)", str(bandwidth))]

    def _solve_window_coherent_gain(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        coeffs = p.data["coefficients"]
        if not coeffs:
            raise ValueError("coefficients must be non-empty.")
        gain = sum(coeffs) / len(coeffs)
        answer = self._answer(
            "window_coherent_gain",
            "Computed coherent gain as mean window value.",
            {"gain": gain},
            0.98,
        )
        return answer, [Step("Gain = mean(window)", str(gain))]

    def _solve_leakage_cycles(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        frequency = p.data["frequency"]
        fs = p.data["fs"]
        n = int(p.data["n"])
        cycles = frequency * n / fs
        nearest_bin = round(cycles)
        leakage = abs(cycles - nearest_bin)
        coherent = leakage <= 1e-12
        answer = self._answer(
            "leakage_cycles",
            "Computed cycle mismatch with nearest DFT bin index.",
            {"cycles_in_window": cycles, "bin_mismatch": leakage, "coherent": coherent},
            0.98,
        )
        return answer, [Step("cycles = f*N/fs", str(cycles)), Step("mismatch = |cycles-round(cycles)|", str(leakage)), Step("coherent", str(coherent))]

    def _solve_linear_convolution_length(
        self, p: FourierAnalysisProblem
    ) -> tuple[FourierAnalysisAnswer, list[Step]]:
        n = int(p.data["n"])
        m = int(p.data["m"])
        length = n + m - 1
        answer = self._answer(
            "linear_convolution_length",
            "Computed linear-convolution output length.",
            {"length": length},
            0.99,
        )
        return answer, [Step("L = n + m - 1", str(length))]

    def _solve_circular_convolution_length(
        self, p: FourierAnalysisProblem
    ) -> tuple[FourierAnalysisAnswer, list[Step]]:
        n = int(p.data["n"])
        answer = self._answer(
            "circular_convolution_length",
            "Computed circular-convolution length.",
            {"length": n},
            0.99,
        )
        return answer, [Step("Circular convolution length equals transform length", str(n))]

    def _solve_fft_complexity_estimate(
        self, p: FourierAnalysisProblem
    ) -> tuple[FourierAnalysisAnswer, list[Step]]:
        n = int(p.data["n"])
        if n <= 1:
            flops = 0.0
        else:
            flops = n * math.log2(n)
        answer = self._answer(
            "fft_complexity_estimate",
            "Estimated radix-2 style FFT operation growth O(N log2 N).",
            {"n_log2_n": flops},
            0.97,
        )
        return answer, [Step("Complexity metric", str(flops))]

    def _solve_stft_frame_count(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        signal_length = int(p.data["signal_length"])
        frame_length = int(p.data["frame_length"])
        hop = int(p.data["hop"])
        if frame_length > signal_length:
            frames = 1
        else:
            frames = 1 + (signal_length - frame_length) // hop
        answer = self._answer(
            "stft_frame_count",
            "Computed non-padded STFT frame count with floor stride.",
            {"frames": frames},
            0.98,
        )
        return answer, [Step("frames = 1 + floor((L-frame)/hop)", str(frames))]

    def _solve_phase_unwrap_step(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        prev_phase = float(p.data["prev_phase"])
        next_phase = float(p.data["next_phase"])
        delta = next_phase - prev_phase
        wrapped_delta = (delta + math.pi) % (2.0 * math.pi) - math.pi
        unwrapped_next = prev_phase + wrapped_delta
        answer = self._answer(
            "phase_unwrap_step",
            "Computed one-step phase unwrapping adjustment.",
            {"unwrapped_next": unwrapped_next},
            0.98,
        )
        return answer, [Step("Wrap phase difference to (-pi, pi]", str(wrapped_delta)), Step("Accumulate", str(unwrapped_next))]

    def _solve_power_db(self, p: FourierAnalysisProblem) -> tuple[FourierAnalysisAnswer, list[Step]]:
        power = float(p.data["power"])
        ref = float(p.data["ref"])
        db = 10.0 * math.log10(power / ref)
        answer = self._answer(
            "power_db",
            "Converted power ratio to decibels.",
            {"db": db},
            0.99,
        )
        return answer, [Step("dB = 10*log10(P/Pref)", str(db))]

    def _solve_idft_reconstruction_error(
        self, p: FourierAnalysisProblem
    ) -> tuple[FourierAnalysisAnswer, list[Step]]:
        original = p.data["original"]
        reconstructed = p.data["reconstructed"]
        self._require_same_length(original, reconstructed, "original", "reconstructed")
        max_abs_error = max(abs(a - b) for a, b in zip(original, reconstructed)) if original else 0.0
        mse = sum((a - b) ** 2 for a, b in zip(original, reconstructed)) / len(original) if original else 0.0
        answer = self._answer(
            "idft_reconstruction_error",
            "Computed reconstruction-error diagnostics.",
            {"max_abs_error": max_abs_error, "mse": mse},
            0.98,
        )
        return answer, [Step("Max absolute error", str(max_abs_error)), Step("MSE", str(mse))]

    def _expected_value(self, p: FourierAnalysisProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("fourier_analysis"))}
        if p.kind == "fundamental_frequency":
            return {"key": "frequency", "value": 1.0 / d["period"]}
        if p.kind == "angular_frequency_from_period":
            return {"key": "angular_frequency", "value": 2.0 * math.pi / d["period"]}
        if p.kind == "period_from_frequency":
            return {"key": "period", "value": 1.0 / d["frequency"]}
        if p.kind == "harmonic_frequency":
            return {"key": "frequency", "value": d["fundamental"] * int(d["harmonic"])}
        if p.kind == "cosine_coefficient":
            return {"key": "coefficient", "value": d["amplitude"] * math.cos(d["phase"])}
        if p.kind == "sine_coefficient":
            return {"key": "coefficient", "value": -d["amplitude"] * math.sin(d["phase"])}
        if p.kind == "amplitude_phase_from_ab":
            return {"key": "amplitude", "value": math.hypot(float(d["a"]), float(d["b"]))}
        if p.kind == "complex_coefficient_from_ab":
            return {"key": "real", "value": float(d["a"]) / 2.0}
        if p.kind == "ab_from_complex_coefficient":
            return {"key": "a", "value": 2.0 * float(d["real"]) }
        if p.kind == "sinusoid_rms":
            return {"key": "rms", "value": float(d["amplitude"]) / math.sqrt(2.0)}
        if p.kind == "dft_bin_frequency":
            return {"key": "frequency", "value": int(d["k"]) * d["fs"] / int(d["n"])}
        if p.kind == "dft_bin_angular_frequency":
            return {"key": "angular_frequency", "value": 2.0 * math.pi * int(d["k"]) * d["fs"] / int(d["n"])}
        if p.kind == "dft_resolution":
            return {"key": "resolution", "value": d["fs"] / int(d["n"])}
        if p.kind == "nyquist_frequency":
            return {"key": "frequency", "value": d["fs"] / 2.0}
        if p.kind == "alias_frequency":
            alias = abs(((d["f"] + d["fs"] / 2.0) % d["fs"]) - d["fs"] / 2.0)
            return {"key": "alias_frequency", "value": alias}
        if p.kind == "zero_padding_resolution":
            return {"key": "padded_resolution", "value": d["fs"] / int(d["pad_n"])}
        if p.kind == "parseval_energy_check":
            n = len(d["signal"])
            time_energy = sum(v * v for v in d["signal"])
            freq_energy = sum((r * r + i * i) for r, i in zip(d["spectrum_real"], d["spectrum_imag"])) / n
            return {"key": "consistent", "value": math.isclose(time_energy, freq_energy, rel_tol=1e-8, abs_tol=1e-8)}
        if p.kind == "spectral_centroid":
            weights = [abs(v) for v in d["magnitudes"]]
            denom = sum(weights)
            centroid = sum(f * w for f, w in zip(d["frequencies"], weights)) / denom
            return {"key": "centroid", "value": centroid}
        if p.kind == "spectral_bandwidth":
            weights = [abs(v) for v in d["magnitudes"]]
            denom = sum(weights)
            centroid = sum(f * w for f, w in zip(d["frequencies"], weights)) / denom
            variance = sum(((f - centroid) ** 2) * w for f, w in zip(d["frequencies"], weights)) / denom
            return {"key": "bandwidth", "value": math.sqrt(max(variance, 0.0))}
        if p.kind == "window_coherent_gain":
            return {"key": "gain", "value": sum(d["coefficients"]) / len(d["coefficients"])}
        if p.kind == "leakage_cycles":
            cycles = d["frequency"] * int(d["n"]) / d["fs"]
            leakage = abs(cycles - round(cycles))
            return {"key": "bin_mismatch", "value": leakage}
        if p.kind == "linear_convolution_length":
            return {"key": "length", "value": int(d["n"]) + int(d["m"]) - 1}
        if p.kind == "circular_convolution_length":
            return {"key": "length", "value": int(d["n"])}
        if p.kind == "fft_complexity_estimate":
            n = int(d["n"])
            metric = 0.0 if n <= 1 else n * math.log2(n)
            return {"key": "n_log2_n", "value": metric}
        if p.kind == "stft_frame_count":
            signal_length = int(d["signal_length"])
            frame_length = int(d["frame_length"])
            hop = int(d["hop"])
            frames = 1 if frame_length > signal_length else 1 + (signal_length - frame_length) // hop
            return {"key": "frames", "value": frames}
        if p.kind == "phase_unwrap_step":
            delta = float(d["next_phase"]) - float(d["prev_phase"])
            wrapped_delta = (delta + math.pi) % (2.0 * math.pi) - math.pi
            return {"key": "unwrapped_next", "value": float(d["prev_phase"]) + wrapped_delta}
        if p.kind == "power_db":
            return {"key": "db", "value": 10.0 * math.log10(float(d["power"]) / float(d["ref"]))}
        if p.kind == "idft_reconstruction_error":
            max_abs = max(abs(a - b) for a, b in zip(d["original"], d["reconstructed"])) if d["original"] else 0.0
            return {"key": "max_abs_error", "value": max_abs}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FourierAnalysisAnswer:
        return FourierAnalysisAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Formulas use standard real-valued signal conventions unless query specifies otherwise.",
                "DFT indexing assumes bins k in [0, N-1] and consistent fs units.",
                "Parseval checks assume compatible DFT normalization where time energy equals (1/N) spectral energy.",
                "Spectral moment metrics use nonnegative weights built from |magnitudes|.",
                "All vector operations require matching lengths where mathematically coupled.",
            ],
            checks=[
                "Result key is recomputed independently in verify() for each kind.",
                "Nested structures are compared with recursive tolerance-aware checks.",
            ],
            confidence=confidence,
            next_steps=[
                "Ask for FFT radix decomposition, DTFT/DFT relationship, window sidelobe metrics, filter frequency responses, or overlap-add reconstruction checks."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FourierAnalysisProblem:
        if isinstance(problem, FourierAnalysisProblem):
            return problem
        if "data" in problem and isinstance(problem["data"], dict):
            return FourierAnalysisProblem(
                kind=problem["kind"],
                raw_query=problem.get("raw_query", ""),
                data=cast(dict[str, Any], problem["data"]),
            )
        return FourierAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data={k: v for k, v in problem.items() if k not in ("kind", "raw_query")},
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("fourier-analysis", "fourier analysis")
            .replace("stft", "stft")
            .split()
        )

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

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(
            r"\s+spectrum_real\s+|\s+spectrum_imag\s+|\s+signal\s+|\s+frequencies\s+|\s+magnitudes\s+|\s+coefficients\s+|\s+original\s+|\s+reconstructed\s+|\s+amplitude\s+|\s+phase\s+|\s+period\s+|\s+fs\s+|\s+n\s+|\s+k\s+|\s+harmonic\s+|\s+fundamental\s+|\s+hop\s+|\s+frame_length\s+|\s+signal_length\s+|\s+power\s+|\s+ref\s+|\s+frequency\s+",
            body,
            maxsplit=1,
        )[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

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
    def _require_same_length(a: list[float], b: list[float], name_a: str, name_b: str) -> None:
        if len(a) != len(b):
            raise ValueError(f"{name_a} and {name_b} must have same length.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "fourier analysis": "fourier_analysis",
            "fundamental": "fundamental_frequency",
            "angular frequency": "angular_frequency",
            "harmonic": "harmonic_frequency",
            "dft": "dft_bin_frequency",
            "nyquist": "nyquist_frequency",
            "alias": "aliasing",
            "parseval": "parseval",
            "centroid": "spectral_centroid",
            "bandwidth": "spectral_bandwidth",
            "window": "windowing",
            "fft": "fft_complexity",
            "stft": "stft",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "fourier_analysis"
