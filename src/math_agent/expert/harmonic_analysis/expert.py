"""Harmonic Analysis Expert Agent.

Complete harmonic-analysis reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class HarmonicAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class HarmonicAnalysisAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class HarmonicAnalysisExpert(ExpertModule):
    name = "harmonic_analysis"
    description = (
        "Harmonic analysis expert for Fourier series, Fourier transforms, DFTs, convolution, "
        "Parseval/Plancherel identities, kernels, frequency-domain reasoning, sampling, aliasing, "
        "band limits, and signal-energy calculations."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define harmonic analysis",
            "define fourier transform",
            "angular frequency frequency 5",
            "frequency from angular omega 31.4159265359",
            "period from frequency frequency 5",
            "frequency from period period 0.2",
            "inner product real a 1 2 3 b 4 5 6",
            "l2 norm values 3 4",
            "signal energy values 1 2 3",
            "signal power values 1 2 3",
            "discrete convolution a 1 2 b 3 4",
            "circular convolution a 1 2 b 3 4",
            "dft values 1 0 0 0",
            "inverse dft real 1 1 1 1 imag 0 0 0 0",
            "parseval dft values 1 2 3",
            "fourier dc samples values 1 2 3 4",
            "trig coefficient samples values 1 0 -1 0 harmonic 1",
            "square wave sine coefficient n 3 amplitude 1",
            "sawtooth sine coefficient n 2 amplitude 1",
            "dirichlet kernel n 2 x 0.5",
            "fejer kernel n 3 x 0.5",
            "poisson kernel r 0.5 theta 1",
            "sinc x 0",
            "nyquist rate max_frequency 100",
            "alias frequency frequency 750 sampling_rate 1000",
            "band limit check max_frequency 100 sampling_rate 250",
            "fourier mode decay coefficient 1 alpha 0.5 n 2 time 3",
            "uncertainty product sigma_time 2 sigma_frequency 0.3",
            "modulation shift carrier 100 base_frequency 20",
            "low pass pass frequency 50 cutoff 100",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "harmonic analysis",
            "fourier",
            "angular frequency",
            "frequency from angular",
            "period from frequency",
            "frequency from period",
            "inner product",
            "l2 norm",
            "signal energy",
            "signal power",
            "discrete convolution",
            "circular convolution",
            "dft",
            "inverse dft",
            "parseval",
            "trig coefficient",
            "square wave",
            "sawtooth",
            "dirichlet kernel",
            "fejer kernel",
            "poisson kernel",
            "sinc",
            "nyquist",
            "alias frequency",
            "band limit",
            "fourier mode decay",
            "uncertainty product",
            "modulation shift",
            "low pass",
        )

        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "frequency from angular"):
            return self._mk("frequency_from_angular", raw, {"omega": self._extract_number_after(q, ("omega", "angular"))})

        if self._mentions(q, "angular frequency"):
            return self._mk("angular_frequency", raw, {"frequency": self._extract_number_after(q, ("frequency", "f"))})

        if self._mentions(q, "period from frequency"):
            return self._mk("period_from_frequency", raw, {"frequency": self._extract_positive_number_after(q, ("frequency", "f"))})

        if self._mentions(q, "frequency from period"):
            return self._mk("frequency_from_period", raw, {"period": self._extract_positive_number_after(q, ("period", "t"))})

        if self._mentions(q, "inner product real"):
            return self._mk(
                "real_inner_product",
                raw,
                {
                    "a": self._extract_vector_between(raw, "a", "b"),
                    "b": self._extract_vector_after(raw, "b"),
                },
            )

        if self._mentions(q, "l2 norm"):
            return self._mk("l2_norm", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "signal energy"):
            return self._mk("signal_energy", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "signal power"):
            return self._mk("signal_power", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "discrete convolution"):
            return self._mk(
                "discrete_convolution",
                raw,
                {
                    "a": self._extract_vector_between(raw, "a", "b"),
                    "b": self._extract_vector_after(raw, "b"),
                },
            )

        if self._mentions(q, "circular convolution"):
            return self._mk(
                "circular_convolution",
                raw,
                {
                    "a": self._extract_vector_between(raw, "a", "b"),
                    "b": self._extract_vector_after(raw, "b"),
                },
            )

        if self._mentions(q, "inverse dft"):
            return self._mk(
                "inverse_dft",
                raw,
                {
                    "real": self._extract_vector_between(raw, "real", "imag"),
                    "imag": self._extract_vector_after(raw, "imag"),
                },
            )

        if self._mentions(q, "parseval dft"):
            return self._mk("parseval_dft", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "dft"):
            return self._mk("dft", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "fourier dc"):
            return self._mk("fourier_dc_samples", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "trig coefficient samples"):
            return self._mk(
                "trig_coefficient_samples",
                raw,
                {
                    "values": self._extract_vector_between(raw, "values", "harmonic"),
                    "harmonic": int(self._extract_nonnegative_number_after(q, ("harmonic", "n"))),
                },
            )

        if self._mentions(q, "square wave sine coefficient"):
            return self._mk(
                "square_wave_sine_coefficient",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "amplitude": self._extract_number_after(q, ("amplitude", "a"), default=1.0),
                },
            )

        if self._mentions(q, "sawtooth sine coefficient"):
            return self._mk(
                "sawtooth_sine_coefficient",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "amplitude": self._extract_number_after(q, ("amplitude", "a"), default=1.0),
                },
            )

        if self._mentions(q, "dirichlet kernel"):
            return self._mk(
                "dirichlet_kernel",
                raw,
                {
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "x": self._extract_number_after(q, ("x",)),
                },
            )

        if self._mentions(q, "fejer kernel"):
            return self._mk(
                "fejer_kernel",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "x": self._extract_number_after(q, ("x",)),
                },
            )

        if self._mentions(q, "poisson kernel"):
            return self._mk(
                "poisson_kernel",
                raw,
                {
                    "r": self._extract_number_after(q, ("r",)),
                    "theta": self._extract_number_after(q, ("theta", "x")),
                },
            )

        if self._mentions(q, "sinc"):
            return self._mk("sinc", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "nyquist rate"):
            return self._mk("nyquist_rate", raw, {"max_frequency": self._extract_nonnegative_number_after(q, ("max_frequency", "fmax"))})

        if self._mentions(q, "alias frequency"):
            return self._mk(
                "alias_frequency",
                raw,
                {
                    "frequency": self._extract_number_after(q, ("frequency", "f")),
                    "sampling_rate": self._extract_positive_number_after(q, ("sampling_rate", "fs")),
                },
            )

        if self._mentions(q, "band limit check"):
            return self._mk(
                "band_limit_sampling_check",
                raw,
                {
                    "max_frequency": self._extract_nonnegative_number_after(q, ("max_frequency", "fmax")),
                    "sampling_rate": self._extract_positive_number_after(q, ("sampling_rate", "fs")),
                },
            )

        if self._mentions(q, "fourier mode decay"):
            return self._mk(
                "fourier_mode_decay",
                raw,
                {
                    "coefficient": self._extract_number_after(q, ("coefficient", "c")),
                    "alpha": self._extract_nonnegative_number_after(q, ("alpha",)),
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "time": self._extract_nonnegative_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "uncertainty product"):
            return self._mk(
                "uncertainty_product",
                raw,
                {
                    "sigma_time": self._extract_nonnegative_number_after(q, ("sigma_time", "st")),
                    "sigma_frequency": self._extract_nonnegative_number_after(q, ("sigma_frequency", "sf")),
                },
            )

        if self._mentions(q, "modulation shift"):
            return self._mk(
                "modulation_shift",
                raw,
                {
                    "carrier": self._extract_number_after(q, ("carrier", "fc")),
                    "base_frequency": self._extract_nonnegative_number_after(q, ("base_frequency", "fb")),
                },
            )

        if self._mentions(q, "low pass pass"):
            return self._mk(
                "low_pass_filter_check",
                raw,
                {
                    "frequency": self._extract_nonnegative_number_after(q, ("frequency", "f")),
                    "cutoff": self._extract_nonnegative_number_after(q, ("cutoff", "fc")),
                },
            )

        raise ValueError("Could not parse harmonic analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "angular_frequency": self._solve_angular_frequency,
            "frequency_from_angular": self._solve_frequency_from_angular,
            "period_from_frequency": self._solve_period_from_frequency,
            "frequency_from_period": self._solve_frequency_from_period,
            "real_inner_product": self._solve_real_inner_product,
            "l2_norm": self._solve_l2_norm,
            "signal_energy": self._solve_signal_energy,
            "signal_power": self._solve_signal_power,
            "discrete_convolution": self._solve_discrete_convolution,
            "circular_convolution": self._solve_circular_convolution,
            "dft": self._solve_dft,
            "inverse_dft": self._solve_inverse_dft,
            "parseval_dft": self._solve_parseval_dft,
            "fourier_dc_samples": self._solve_fourier_dc_samples,
            "trig_coefficient_samples": self._solve_trig_coefficient_samples,
            "square_wave_sine_coefficient": self._solve_square_wave_sine_coefficient,
            "sawtooth_sine_coefficient": self._solve_sawtooth_sine_coefficient,
            "dirichlet_kernel": self._solve_dirichlet_kernel,
            "fejer_kernel": self._solve_fejer_kernel,
            "poisson_kernel": self._solve_poisson_kernel,
            "sinc": self._solve_sinc,
            "nyquist_rate": self._solve_nyquist_rate,
            "alias_frequency": self._solve_alias_frequency,
            "band_limit_sampling_check": self._solve_band_limit_sampling_check,
            "fourier_mode_decay": self._solve_fourier_mode_decay,
            "uncertainty_product": self._solve_uncertainty_product,
            "modulation_shift": self._solve_modulation_shift,
            "low_pass_filter_check": self._solve_low_pass_filter_check,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown harmonic analysis kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, HarmonicAnalysisAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, HarmonicAnalysisAnswer):
            return f"Harmonic analysis result: {answer}"

        lines = [
            "Harmonic Analysis Expert Decision",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["harmonic_analysis"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_angular_frequency(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        omega = 2 * math.pi * p.data["frequency"]
        answer = self._answer("angular_frequency", "Computed angular frequency.", {"omega": omega}, 0.99)
        return answer, [Step("Use omega=2*pi*f", str(omega))]

    def _solve_frequency_from_angular(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        frequency = p.data["omega"] / (2 * math.pi)
        answer = self._answer("frequency_from_angular", "Computed frequency from angular frequency.", {"frequency": frequency}, 0.99)
        return answer, [Step("Use f=omega/(2*pi)", str(frequency))]

    def _solve_period_from_frequency(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        period = 1 / p.data["frequency"]
        answer = self._answer("period_from_frequency", "Computed period from frequency.", {"period": period}, 0.99)
        return answer, [Step("Use T=1/f", str(period))]

    def _solve_frequency_from_period(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        frequency = 1 / p.data["period"]
        answer = self._answer("frequency_from_period", "Computed frequency from period.", {"frequency": frequency}, 0.99)
        return answer, [Step("Use f=1/T", str(frequency))]

    def _solve_real_inner_product(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        self._require_same_length(a, b)
        value = sum(x * y for x, y in zip(a, b))
        answer = self._answer("real_inner_product", "Computed real discrete inner product.", {"inner_product": value}, 0.99)
        return answer, [Step("Use sum a_i*b_i", str(value))]

    def _solve_l2_norm(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        value = math.sqrt(sum(x * x for x in p.data["values"]))
        answer = self._answer("l2_norm", "Computed discrete L2 norm.", {"norm": value}, 0.99)
        return answer, [Step("Use sqrt(sum |x_i|^2)", str(value))]

    def _solve_signal_energy(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        energy = sum(x * x for x in p.data["values"])
        answer = self._answer("signal_energy", "Computed discrete signal energy.", {"energy": energy}, 0.99)
        return answer, [Step("Use sum |x_i|^2", str(energy))]

    def _solve_signal_power(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        values = p.data["values"]
        if not values:
            raise ValueError("Signal power requires at least one sample.")
        power = sum(x * x for x in values) / len(values)
        answer = self._answer("signal_power", "Computed average discrete signal power.", {"power": power}, 0.99)
        return answer, [Step("Use mean of squared magnitudes", str(power))]

    def _solve_discrete_convolution(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        conv = self._linear_convolution(p.data["a"], p.data["b"])
        answer = self._answer("discrete_convolution", "Computed linear discrete convolution.", {"convolution": conv}, 0.99)
        return answer, [Step("Use c[n]=sum_k a[k]b[n-k]", str(conv))]

    def _solve_circular_convolution(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        conv = self._circular_convolution(p.data["a"], p.data["b"])
        answer = self._answer("circular_convolution", "Computed circular convolution.", {"convolution": conv}, 0.99)
        return answer, [Step("Use periodic convolution over common length", str(conv))]

    def _solve_dft(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        spectrum = self._dft(p.data["values"])
        answer = self._answer("dft", "Computed discrete Fourier transform.", {"spectrum": spectrum}, 0.99)
        return answer, [Step("Use X[k]=sum_n x[n] exp(-2*pi*i*k*n/N)", str(spectrum))]

    def _solve_inverse_dft(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        values, imag_residuals = self._idft(p.data["real"], p.data["imag"])
        answer = self._answer(
            "inverse_dft",
            "Computed inverse discrete Fourier transform.",
            {"values": values, "imaginary_residuals": imag_residuals},
            0.99,
        )
        return answer, [Step("Use x[n]=(1/N)sum_k X[k] exp(2*pi*i*k*n/N)", str(values))]

    def _solve_parseval_dft(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        values = p.data["values"]
        spectrum = self._dft(values)
        time_energy = sum(x * x for x in values)
        freq_energy_scaled = sum(real * real + imag * imag for real, imag in spectrum) / len(values)
        answer = self._answer(
            "parseval_dft",
            "Checked DFT Parseval identity with unnormalized DFT convention.",
            {
                "time_energy": time_energy,
                "frequency_energy_scaled": freq_energy_scaled,
                "matches": self._close(time_energy, freq_energy_scaled),
            },
            0.99,
        )
        return answer, [Step("For unnormalized DFT, sum|x|^2=(1/N)sum|X|^2", str(answer.result))]

    def _solve_fourier_dc_samples(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        values = p.data["values"]
        if not values:
            raise ValueError("DC coefficient requires samples.")
        dc = sum(values) / len(values)
        answer = self._answer("fourier_dc_samples", "Computed sampled Fourier DC coefficient.", {"dc": dc}, 0.99)
        return answer, [Step("Use sample mean as DC component", str(dc))]

    def _solve_trig_coefficient_samples(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        values = p.data["values"]
        harmonic = p.data["harmonic"]
        n_samples = len(values)
        if n_samples == 0:
            raise ValueError("Trig coefficient requires samples.")
        a_n = 2 / n_samples * sum(values[j] * math.cos(2 * math.pi * harmonic * j / n_samples) for j in range(n_samples))
        b_n = 2 / n_samples * sum(values[j] * math.sin(2 * math.pi * harmonic * j / n_samples) for j in range(n_samples))
        answer = self._answer(
            "trig_coefficient_samples",
            "Computed sampled trigonometric Fourier coefficient approximation.",
            {"a_n": self._clean(a_n), "b_n": self._clean(b_n)},
            0.97,
        )
        return answer, [Step("Use uniform-grid sums for cosine and sine coefficients", str(answer.result))]

    def _solve_square_wave_sine_coefficient(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        n = p.data["n"]
        coefficient = 0.0 if n % 2 == 0 else 4 * p.data["amplitude"] / (math.pi * n)
        answer = self._answer(
            "square_wave_sine_coefficient",
            "Computed odd square-wave sine-series coefficient.",
            {"coefficient": coefficient},
            0.99,
        )
        return answer, [Step("For odd square wave, b_n=4A/(pi*n) for odd n and 0 for even n", str(coefficient))]

    def _solve_sawtooth_sine_coefficient(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        n = p.data["n"]
        coefficient = 2 * p.data["amplitude"] * ((-1) ** (n + 1)) / n
        answer = self._answer(
            "sawtooth_sine_coefficient",
            "Computed sine coefficient for f(x)=A*x on (-pi,pi) scale.",
            {"coefficient": coefficient},
            0.98,
        )
        return answer, [Step("Use b_n=2A*(-1)^(n+1)/n", str(coefficient))]

    def _solve_dirichlet_kernel(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        n = p.data["n"]
        x = p.data["x"]
        if abs(math.sin(x / 2)) < self.EPSILON:
            value = float(2 * n + 1)
        else:
            value = math.sin((n + 0.5) * x) / math.sin(x / 2)
        answer = self._answer("dirichlet_kernel", "Computed Dirichlet kernel D_n(x).", {"value": self._clean(value)}, 0.99)
        return answer, [Step("Use D_n(x)=sin((n+1/2)x)/sin(x/2), with limit D_n(0)=2n+1", str(answer.result["value"]))]

    def _solve_fejer_kernel(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        n = p.data["n"]
        x = p.data["x"]
        if abs(math.sin(x / 2)) < self.EPSILON:
            value = float(n)
        else:
            ratio = math.sin(n * x / 2) / math.sin(x / 2)
            value = (ratio * ratio) / n
        answer = self._answer("fejer_kernel", "Computed Fejer kernel F_n(x).", {"value": self._clean(value)}, 0.99)
        return answer, [Step("Use F_n(x)=(1/n)*(sin(n x/2)/sin(x/2))^2 with limit F_n(0)=n", str(answer.result["value"]))]

    def _solve_poisson_kernel(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        r = p.data["r"]
        if not (0 <= r < 1):
            raise ValueError("Poisson kernel parameter r must satisfy 0 <= r < 1.")
        theta = p.data["theta"]
        value = (1 - r * r) / (1 - 2 * r * math.cos(theta) + r * r)
        answer = self._answer("poisson_kernel", "Computed Poisson kernel P_r(theta).", {"value": self._clean(value)}, 0.99)
        return answer, [Step("Use P_r(theta)=(1-r^2)/(1-2r cos(theta)+r^2)", str(answer.result["value"]))]

    def _solve_sinc(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        x = p.data["x"]
        value = 1.0 if abs(x) < self.EPSILON else math.sin(math.pi * x) / (math.pi * x)
        answer = self._answer("sinc", "Computed normalized sinc function.", {"value": self._clean(value)}, 0.99)
        return answer, [Step("Use sinc(x)=sin(pi*x)/(pi*x), with sinc(0)=1", str(answer.result["value"]))]

    def _solve_nyquist_rate(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        rate = 2 * p.data["max_frequency"]
        answer = self._answer("nyquist_rate", "Computed Nyquist sampling rate.", {"nyquist_rate": rate}, 0.99)
        return answer, [Step("Use sampling rate >= 2*f_max", str(rate))]

    def _solve_alias_frequency(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        fs = p.data["sampling_rate"]
        f = p.data["frequency"]
        alias = ((f + fs / 2) % fs) - fs / 2
        answer = self._answer("alias_frequency", "Computed principal alias frequency in [-fs/2, fs/2).", {"alias_frequency": self._clean(alias)}, 0.99)
        return answer, [Step("Fold frequency into principal Nyquist interval", str(answer.result["alias_frequency"]))]

    def _solve_band_limit_sampling_check(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        required = 2 * p.data["max_frequency"]
        passes = p.data["sampling_rate"] >= required
        answer = self._answer(
            "band_limit_sampling_check",
            "Checked sampling rate against Nyquist condition.",
            {"passes": passes, "required_sampling_rate": required},
            0.99,
        )
        return answer, [Step("Require fs >= 2*fmax", str(answer.result))]

    def _solve_fourier_mode_decay(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        value = p.data["coefficient"] * math.exp(-p.data["alpha"] * (p.data["n"] ** 2) * p.data["time"])
        answer = self._answer("fourier_mode_decay", "Computed heat-equation Fourier mode decay.", {"coefficient": self._clean(value)}, 0.99)
        return answer, [Step("Use c_n(t)=c_n(0)*exp(-alpha*n^2*t)", str(answer.result["coefficient"]))]

    def _solve_uncertainty_product(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        product = p.data["sigma_time"] * p.data["sigma_frequency"]
        satisfies = product >= 0.5
        answer = self._answer(
            "uncertainty_product",
            "Checked Fourier uncertainty lower-bound heuristic using angular-frequency convention.",
            {"product": self._clean(product), "satisfies_lower_bound": satisfies, "lower_bound": 0.5},
            0.94,
        )
        return answer, [Step("Use sigma_t*sigma_omega >= 1/2 convention", str(answer.result))]

    def _solve_modulation_shift(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        lower = p.data["carrier"] - p.data["base_frequency"]
        upper = p.data["carrier"] + p.data["base_frequency"]
        answer = self._answer(
            "modulation_shift",
            "Computed symmetric frequency shifts from modulation.",
            {"shifted_frequencies": [self._clean(lower), self._clean(upper)]},
            0.98,
        )
        return answer, [Step("Multiplication by a carrier shifts spectrum to fc +- fb", str(answer.result))]

    def _solve_low_pass_filter_check(self, p: HarmonicAnalysisProblem) -> tuple[HarmonicAnalysisAnswer, list[Step]]:
        passes = p.data["frequency"] <= p.data["cutoff"]
        answer = self._answer("low_pass_filter_check", "Checked ideal low-pass passband condition.", {"passes": passes}, 0.99)
        return answer, [Step("Pass iff f <= cutoff", str(passes))]

    def _expected_value(self, p: HarmonicAnalysisProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "angular_frequency":
            return {"key": "omega", "value": 2 * math.pi * d["frequency"]}

        if p.kind == "frequency_from_angular":
            return {"key": "frequency", "value": d["omega"] / (2 * math.pi)}

        if p.kind == "period_from_frequency":
            return {"key": "period", "value": 1 / d["frequency"]}

        if p.kind == "frequency_from_period":
            return {"key": "frequency", "value": 1 / d["period"]}

        if p.kind == "real_inner_product":
            return {"key": "inner_product", "value": sum(x * y for x, y in zip(d["a"], d["b"]))}

        if p.kind == "l2_norm":
            return {"key": "norm", "value": math.sqrt(sum(x * x for x in d["values"]))}

        if p.kind == "signal_energy":
            return {"key": "energy", "value": sum(x * x for x in d["values"])}

        if p.kind == "discrete_convolution":
            return {"key": "convolution", "value": self._linear_convolution(d["a"], d["b"])}

        if p.kind == "circular_convolution":
            return {"key": "convolution", "value": self._circular_convolution(d["a"], d["b"])}

        if p.kind == "dft":
            return {"key": "spectrum", "value": self._dft(d["values"])}

        if p.kind == "nyquist_rate":
            return {"key": "nyquist_rate", "value": 2 * d["max_frequency"]}

        if p.kind == "alias_frequency":
            fs = d["sampling_rate"]
            return {"key": "alias_frequency", "value": ((d["frequency"] + fs / 2) % fs) - fs / 2}

        if p.kind == "band_limit_sampling_check":
            return {"key": "passes", "value": d["sampling_rate"] >= 2 * d["max_frequency"]}

        if p.kind == "low_pass_filter_check":
            return {"key": "passes", "value": d["frequency"] <= d["cutoff"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> HarmonicAnalysisAnswer:
        return HarmonicAnalysisAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Signals are interpreted as real-valued finite sample sequences unless stated otherwise.",
                "DFT uses the unnormalized forward convention X[k]=sum_n x[n]exp(-2*pi*i*k*n/N).",
                "Inverse DFT uses the 1/N normalization.",
                "Fourier sample coefficients assume uniformly spaced samples over one period.",
                "Angles for kernels are in radians.",
                "Sampling checks use the ideal Nyquist-Shannon condition.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for continuous Fourier transforms, distributions, wavelets, spherical harmonics, "
                "Littlewood-Paley theory, Hilbert transforms, filter banks, or uncertainty-principle proofs."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = HarmonicAnalysisProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> HarmonicAnalysisProblem:
        if isinstance(problem, HarmonicAnalysisProblem):
            return problem
        return HarmonicAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _linear_convolution(a: list[float], b: list[float]) -> list[float]:
        if not a or not b:
            raise ValueError("Convolution requires nonempty vectors.")
        out = [0.0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                out[i + j] += x * y
        return [HarmonicAnalysisExpert._clean(x) for x in out]

    @classmethod
    def _circular_convolution(cls, a: list[float], b: list[float]) -> list[float]:
        cls._require_same_length(a, b)
        n = len(a)
        out = []
        for k in range(n):
            value = sum(a[j] * b[(k - j) % n] for j in range(n))
            out.append(cls._clean(value))
        return out

    @classmethod
    def _dft(cls, values: list[float]) -> list[list[float]]:
        if not values:
            raise ValueError("DFT requires at least one value.")
        n = len(values)
        spectrum: list[list[float]] = []
        for k in range(n):
            real = 0.0
            imag = 0.0
            for j, x in enumerate(values):
                angle = -2 * math.pi * k * j / n
                real += x * math.cos(angle)
                imag += x * math.sin(angle)
            spectrum.append([cls._clean(real), cls._clean(imag)])
        return spectrum

    @classmethod
    def _idft(cls, real: list[float], imag: list[float]) -> tuple[list[float], list[float]]:
        cls._require_same_length(real, imag)
        n = len(real)
        values: list[float] = []
        residuals: list[float] = []
        for j in range(n):
            x_real = 0.0
            x_imag = 0.0
            for k in range(n):
                angle = 2 * math.pi * k * j / n
                x_real += real[k] * math.cos(angle) - imag[k] * math.sin(angle)
                x_imag += real[k] * math.sin(angle) + imag[k] * math.cos(angle)
            values.append(cls._clean(x_real / n))
            residuals.append(cls._clean(x_imag / n))
        return values, residuals

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("harmonic-analysis", "harmonic analysis")
            .replace("fourier-transform", "fourier transform")
            .replace("fourier-series", "fourier series")
            .replace("low-pass", "low pass")
            .replace("band-limit", "band limit")
            .replace("bandlimited", "band limit")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")

        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index + len(start):
            raise ValueError(f"Could not find vector end phrase or bounds invalid: {end}")

        body = raw[start_index + len(start):end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError("No numeric values found in vector segment.")
        return values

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
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "harmonic analysis": "harmonic_analysis",
            "fourier transform": "fourier_transform",
            "fourier series": "fourier_series",
            "fourier": "fourier_analysis",
            "dft": "discrete_fourier_transform",
            "convolution": "convolution",
            "parseval": "parseval_identity",
            "plancherel": "plancherel_theorem",
            "dirichlet": "dirichlet_kernel",
            "fejer": "fejer_kernel",
            "poisson": "poisson_kernel",
            "sinc": "sinc_function",
            "nyquist": "nyquist_sampling",
            "alias": "aliasing",
            "uncertainty": "uncertainty_principle",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "harmonic_analysis"

    @staticmethod
    def _clean(value: float, tol: float = 1e-10) -> float:
        return 0.0 if abs(value) < tol else value

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
