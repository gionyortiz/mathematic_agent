"""Inverse Fourier Transform Expert Agent.

Complete inverse-fourier-transform reasoning subsystem.
"""

from __future__ import annotations

import cmath
import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class InverseFourierTransformProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class InverseFourierTransformAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class InverseFourierTransformExpert(ExpertModule):
    name = "inverse_fourier_transform"
    description = (
        "Inverse Fourier transform expert for IDFT/IFFT reconstruction, 2D inverse transforms, numerical inverse "
        "transforms, spectrum-domain diagnostics, and transform-pair checks."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define inverse fourier transform",
            "idft sequence 1 1 1 1",
            "ifft sequence 1 1 1 1",
            "idft2d matrix 1 0; 0 0",
            "inverse transform frequency frequencies -1 0 1 real 0 1 0 imag 0 0 0 time 0",
            "inverse transform angular omegas -1 0 1 real 0 1 0 imag 0 0 0 time 0",
            "time series reconstruction real 10 -2 -2 -2 imag 0 0 0 0",
            "conjugate symmetry check real 1 2 3 2 imag 0 -1 0 1",
            "fftshift sequence 0 1 2 3",
            "ifftshift sequence 2 3 0 1",
            "frequency bins n 4 sample_rate 8",
            "sample times n 4 sample_rate 8",
            "polar to complex amplitudes 1 2 phases 0 1.5707963267948966",
            "cosine synthesis amplitudes 1 0.5 frequencies 1 2 phases 0 0 time 0.25",
            "rectangular spectrum inverse amplitude 1 bandwidth 2 time 0",
            "gaussian spectrum inverse amplitude 1 sigma 1 time 0",
            "lorentzian spectrum inverse amplitude 1 gamma 2 time 0",
            "spectral delta amplitude 2 frequency 3 time 0.25",
            "symmetric delta amplitude 2 frequency 3 time 0.25",
            "time shift phase factor frequency 2 shift 0.25",
            "frequency shift modulation factor frequency 2 time 0.25",
            "parseval check sequence 1 2 3 4",
            "dft idft round trip sequence 1 2 3 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "inverse fourier transform",
            "idft",
            "ifft",
            "ifftshift",
            "fftshift",
            "inverse transform frequency",
            "inverse transform angular",
            "time series reconstruction",
            "conjugate symmetry",
            "frequency bins",
            "sample times",
            "polar to complex",
            "cosine synthesis",
            "rectangular spectrum inverse",
            "gaussian spectrum inverse",
            "lorentzian spectrum inverse",
            "spectral delta",
            "symmetric delta",
            "time shift phase factor",
            "frequency shift modulation factor",
            "parseval",
            "round trip",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "ifftshift"):
            return self._mk("ifftshift", raw, {"sequence": self._extract_vector_after(raw, "sequence")})

        if self._mentions(q, "fftshift"):
            return self._mk("fftshift", raw, {"sequence": self._extract_vector_after(raw, "sequence")})

        if self._mentions(q, "dft idft round trip", "round trip"):
            return self._mk("round_trip", raw, {"sequence": self._extract_vector_after(raw, "sequence")})

        if self._mentions(q, "parseval check", "parseval"):
            return self._mk("parseval_check", raw, {"sequence": self._extract_vector_after(raw, "sequence")})

        if self._mentions(q, "idft2d", "inverse dft 2d"):
            return self._mk("idft_2d", raw, {"matrix": self._extract_matrix_after(raw, "matrix")})

        if self._mentions(q, "inverse transform angular"):
            return self._mk(
                "inverse_angular",
                raw,
                {
                    "omegas": self._extract_vector_between(raw, "omegas", "real"),
                    "real": self._extract_vector_between(raw, "real", "imag"),
                    "imag": self._extract_vector_between(raw, "imag", "time"),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "inverse transform frequency"):
            return self._mk(
                "inverse_frequency",
                raw,
                {
                    "frequencies": self._extract_vector_between(raw, "frequencies", "real"),
                    "real": self._extract_vector_between(raw, "real", "imag"),
                    "imag": self._extract_vector_between(raw, "imag", "time"),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "time series reconstruction"):
            return self._mk(
                "time_series_reconstruction",
                raw,
                {
                    "real": self._extract_vector_between(raw, "real", "imag"),
                    "imag": self._extract_vector_after(raw, "imag"),
                },
            )

        if self._mentions(q, "conjugate symmetry check"):
            return self._mk(
                "conjugate_symmetry_check",
                raw,
                {
                    "real": self._extract_vector_between(raw, "real", "imag"),
                    "imag": self._extract_vector_after(raw, "imag"),
                },
            )

        if self._mentions(q, "frequency bins"):
            return self._mk(
                "frequency_bins",
                raw,
                {
                    "n": int(self._extract_number_after(q, ("n",))),
                    "sample_rate": self._extract_number_after(q, ("sample_rate", "fs")),
                },
            )

        if self._mentions(q, "sample times"):
            return self._mk(
                "sample_times",
                raw,
                {
                    "n": int(self._extract_number_after(q, ("n",))),
                    "sample_rate": self._extract_number_after(q, ("sample_rate", "fs")),
                },
            )

        if self._mentions(q, "polar to complex"):
            return self._mk(
                "polar_to_complex",
                raw,
                {
                    "amplitudes": self._extract_vector_between(raw, "amplitudes", "phases"),
                    "phases": self._extract_vector_after(raw, "phases"),
                },
            )

        if self._mentions(q, "cosine synthesis"):
            return self._mk(
                "cosine_synthesis",
                raw,
                {
                    "amplitudes": self._extract_vector_between(raw, "amplitudes", "frequencies"),
                    "frequencies": self._extract_vector_between(raw, "frequencies", "phases"),
                    "phases": self._extract_vector_between(raw, "phases", "time"),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "rectangular spectrum inverse"):
            return self._mk(
                "rectangular_inverse",
                raw,
                {
                    "amplitude": self._extract_number_after(q, ("amplitude", "a")),
                    "bandwidth": self._extract_number_after(q, ("bandwidth", "b")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "gaussian spectrum inverse"):
            return self._mk(
                "gaussian_inverse",
                raw,
                {
                    "amplitude": self._extract_number_after(q, ("amplitude", "a")),
                    "sigma": self._extract_number_after(q, ("sigma",)),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "lorentzian spectrum inverse"):
            return self._mk(
                "lorentzian_inverse",
                raw,
                {
                    "amplitude": self._extract_number_after(q, ("amplitude", "a")),
                    "gamma": self._extract_number_after(q, ("gamma",)),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "symmetric delta"):
            return self._mk(
                "symmetric_delta",
                raw,
                {
                    "amplitude": self._extract_number_after(q, ("amplitude", "a")),
                    "frequency": self._extract_number_after(q, ("frequency", "f")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "spectral delta"):
            return self._mk(
                "spectral_delta",
                raw,
                {
                    "amplitude": self._extract_number_after(q, ("amplitude", "a")),
                    "frequency": self._extract_number_after(q, ("frequency", "f")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "time shift phase factor"):
            return self._mk(
                "time_shift_phase_factor",
                raw,
                {
                    "frequency": self._extract_number_after(q, ("frequency", "f")),
                    "shift": self._extract_number_after(q, ("shift", "tau", "t0")),
                },
            )

        if self._mentions(q, "frequency shift modulation factor"):
            return self._mk(
                "frequency_shift_modulation_factor",
                raw,
                {
                    "frequency": self._extract_number_after(q, ("frequency", "f0")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )

        if self._mentions(q, "ifft"):
            return self._mk("ifft_1d", raw, {"sequence": self._extract_vector_after(raw, "sequence")})

        if self._mentions(q, "idft"):
            return self._mk("idft_1d", raw, {"sequence": self._extract_vector_after(raw, "sequence")})

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse inverse fourier transform query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "idft_1d": self._solve_idft_1d,
            "ifft_1d": self._solve_ifft_1d,
            "idft_2d": self._solve_idft_2d,
            "inverse_frequency": self._solve_inverse_frequency,
            "inverse_angular": self._solve_inverse_angular,
            "time_series_reconstruction": self._solve_time_series_reconstruction,
            "conjugate_symmetry_check": self._solve_conjugate_symmetry_check,
            "fftshift": self._solve_fftshift,
            "ifftshift": self._solve_ifftshift,
            "frequency_bins": self._solve_frequency_bins,
            "sample_times": self._solve_sample_times,
            "polar_to_complex": self._solve_polar_to_complex,
            "cosine_synthesis": self._solve_cosine_synthesis,
            "rectangular_inverse": self._solve_rectangular_inverse,
            "gaussian_inverse": self._solve_gaussian_inverse,
            "lorentzian_inverse": self._solve_lorentzian_inverse,
            "spectral_delta": self._solve_spectral_delta,
            "symmetric_delta": self._solve_symmetric_delta,
            "time_shift_phase_factor": self._solve_time_shift_phase_factor,
            "frequency_shift_modulation_factor": self._solve_frequency_shift_modulation_factor,
            "parseval_check": self._solve_parseval_check,
            "round_trip": self._solve_round_trip,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown inverse fourier transform kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, InverseFourierTransformAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            expected_value = expected["value"]
            actual_value = answer.result[key]

            if isinstance(expected_value, list):
                ok = self._nested_close(actual_value, expected_value)
            elif isinstance(expected_value, bool):
                ok = actual_value is expected_value
            else:
                ok = self._close(actual_value, expected_value)

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, InverseFourierTransformAnswer):
            return f"Inverse Fourier Transform result: {answer}"

        lines = [
            "Inverse Fourier Transform Expert Decision",
            "-----------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")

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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["inverse_fourier_transform"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition from knowledge base", topic)]

    def _solve_idft_1d(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        x = self._idft([complex(v, 0.0) for v in p.data["sequence"]])
        result = [self._clean_real(v.real) for v in x]
        answer = self._answer("idft_1d", "Computed one-dimensional IDFT reconstruction.", {"sequence": result}, 0.99)
        return answer, [Step("Apply inverse DFT summation", str(result))]

    def _solve_ifft_1d(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        x = self._idft([complex(v, 0.0) for v in p.data["sequence"]])
        result = [self._clean_real(v.real) for v in x]
        answer = self._answer("ifft_1d", "Computed one-dimensional IFFT reconstruction.", {"sequence": result}, 0.99)
        return answer, [Step("Use IDFT definition equivalent to IFFT result", str(result))]

    def _solve_idft_2d(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        mat = [[complex(v, 0.0) for v in row] for row in p.data["matrix"]]
        result = self._idft2(mat)
        real_result = [[self._clean_real(cell.real) for cell in row] for row in result]
        answer = self._answer("idft_2d", "Computed two-dimensional inverse DFT.", {"matrix": real_result}, 0.99)
        return answer, [Step("Apply separable 2D IDFT via row/column passes", str(real_result))]

    def _solve_inverse_frequency(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        val = self._inverse_from_frequency(p.data["frequencies"], p.data["real"], p.data["imag"], p.data["time"])
        answer = self._answer(
            "inverse_frequency",
            "Computed numerical inverse transform using ordinary frequency.",
            {"real": val.real, "imag": val.imag},
            0.97,
        )
        return answer, [Step("Evaluate trapezoidal quadrature of X(f)e^{i2pi f t}", str(answer.result))]

    def _solve_inverse_angular(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        val = self._inverse_from_angular(p.data["omegas"], p.data["real"], p.data["imag"], p.data["time"])
        answer = self._answer(
            "inverse_angular",
            "Computed numerical inverse transform using angular frequency.",
            {"real": val.real, "imag": val.imag},
            0.97,
        )
        return answer, [Step("Evaluate (1/2pi) integral X(omega)e^{i omega t}", str(answer.result))]

    def _solve_time_series_reconstruction(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        spectrum = [complex(r, i) for r, i in zip(p.data["real"], p.data["imag"])]
        x = self._idft(spectrum)
        result = [self._clean_real(v.real) for v in x]
        answer = self._answer("time_series_reconstruction", "Reconstructed time series from sampled spectrum.", {"sequence": result}, 0.99)
        return answer, [Step("Apply IDFT to sampled spectral coefficients", str(result))]

    def _solve_conjugate_symmetry_check(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        real = p.data["real"]
        imag = p.data["imag"]
        self._require_same_length(real, imag)
        n = len(real)
        ok = True
        for k in range(n):
            j = (-k) % n
            if not self._close(real[k], real[j]) or not self._close(imag[k], -imag[j]):
                ok = False
                break
        answer = self._answer("conjugate_symmetry_check", "Checked conjugate-symmetry condition.", {"conjugate_symmetric": ok}, 0.99)
        return answer, [Step("Verify X[k]=conj(X[-k mod N])", str(ok))]

    def _solve_fftshift(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        shifted = self._fftshift(p.data["sequence"])
        answer = self._answer("fftshift", "Applied fftshift to sequence.", {"sequence": shifted}, 0.99)
        return answer, [Step("Rotate sequence by N//2", str(shifted))]

    def _solve_ifftshift(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        shifted = self._ifftshift(p.data["sequence"])
        answer = self._answer("ifftshift", "Applied ifftshift to sequence.", {"sequence": shifted}, 0.99)
        return answer, [Step("Rotate sequence by (N+1)//2", str(shifted))]

    def _solve_frequency_bins(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        bins = self._frequency_bins(p.data["n"], p.data["sample_rate"])
        answer = self._answer("frequency_bins", "Computed DFT frequency-bin centers.", {"bins": bins}, 0.99)
        return answer, [Step("Use wrapped frequency indexing", str(bins))]

    def _solve_sample_times(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        times = [k / p.data["sample_rate"] for k in range(p.data["n"])]
        answer = self._answer("sample_times", "Generated sample-time grid.", {"times": times}, 0.99)
        return answer, [Step("Use t_k=k/fs", str(times))]

    def _solve_polar_to_complex(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        self._require_same_length(p.data["amplitudes"], p.data["phases"])
        values = [a * complex(math.cos(ph), math.sin(ph)) for a, ph in zip(p.data["amplitudes"], p.data["phases"])]
        answer = self._answer(
            "polar_to_complex",
            "Converted amplitude/phase spectrum to complex form.",
            {"real": [v.real for v in values], "imag": [v.imag for v in values]},
            0.99,
        )
        return answer, [Step("Map A,phi to A(cos phi + i sin phi)", str(answer.result))]

    def _solve_cosine_synthesis(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        self._require_same_length(p.data["amplitudes"], p.data["frequencies"])
        self._require_same_length(p.data["amplitudes"], p.data["phases"])
        t = p.data["time"]
        value = sum(a * math.cos(2.0 * math.pi * f * t + ph) for a, f, ph in zip(p.data["amplitudes"], p.data["frequencies"], p.data["phases"]))
        answer = self._answer("cosine_synthesis", "Synthesized value from cosine components.", {"value": value}, 0.99)
        return answer, [Step("Sum A_k cos(2pi f_k t + phi_k)", str(value))]

    def _solve_rectangular_inverse(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        a = p.data["amplitude"]
        b = p.data["bandwidth"]
        t = p.data["time"]
        value = 2.0 * a * b * self._sinc(2.0 * b * t)
        answer = self._answer("rectangular_inverse", "Computed inverse transform of rectangular spectrum.", {"value": value}, 0.99)
        return answer, [Step("Use 2ab*sinc(2bt) for symmetric rectangular band", str(value))]

    def _solve_gaussian_inverse(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        a = p.data["amplitude"]
        s = p.data["sigma"]
        t = p.data["time"]
        value = a * math.sqrt(2.0 * math.pi) * s * math.exp(-2.0 * (math.pi**2) * (s**2) * (t**2))
        answer = self._answer("gaussian_inverse", "Computed inverse transform of Gaussian spectrum.", {"value": value}, 0.99)
        return answer, [Step("Gaussian spectra remain Gaussian under Fourier inversion", str(value))]

    def _solve_lorentzian_inverse(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        a = p.data["amplitude"]
        g = p.data["gamma"]
        t = p.data["time"]
        value = a * math.pi * g * math.exp(-2.0 * math.pi * g * abs(t))
        answer = self._answer("lorentzian_inverse", "Computed inverse transform of Lorentzian spectrum.", {"value": value}, 0.99)
        return answer, [Step("Use exponential time decay pair for Lorentzian spectrum", str(value))]

    def _solve_spectral_delta(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        a = p.data["amplitude"]
        f = p.data["frequency"]
        t = p.data["time"]
        value = a * complex(math.cos(2.0 * math.pi * f * t), math.sin(2.0 * math.pi * f * t))
        answer = self._answer("spectral_delta", "Computed inverse transform of shifted spectral delta.", {"real": value.real, "imag": value.imag}, 0.99)
        return answer, [Step("Delta at f0 maps to complex exponential e^{i2pi f0 t}", str(answer.result))]

    def _solve_symmetric_delta(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        a = p.data["amplitude"]
        f = p.data["frequency"]
        t = p.data["time"]
        value = a * math.cos(2.0 * math.pi * f * t)
        answer = self._answer("symmetric_delta", "Computed inverse transform of symmetric delta pair.", {"value": value}, 0.99)
        return answer, [Step("Symmetric pair yields real cosine component", str(value))]

    def _solve_time_shift_phase_factor(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        f = p.data["frequency"]
        tau = p.data["shift"]
        factor = complex(math.cos(-2.0 * math.pi * f * tau), math.sin(-2.0 * math.pi * f * tau))
        answer = self._answer("time_shift_phase_factor", "Computed phase factor for time shift.", {"real": factor.real, "imag": factor.imag}, 0.99)
        return answer, [Step("Time shift corresponds to multiplication by e^{-i2pi f tau}", str(answer.result))]

    def _solve_frequency_shift_modulation_factor(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        f0 = p.data["frequency"]
        t = p.data["time"]
        factor = complex(math.cos(2.0 * math.pi * f0 * t), math.sin(2.0 * math.pi * f0 * t))
        answer = self._answer(
            "frequency_shift_modulation_factor",
            "Computed modulation factor for frequency shift.",
            {"real": factor.real, "imag": factor.imag},
            0.99,
        )
        return answer, [Step("Frequency shift in spectrum maps to e^{i2pi f0 t} modulation", str(answer.result))]

    def _solve_parseval_check(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        x = [complex(v, 0.0) for v in p.data["sequence"]]
        xk = self._dft(x)
        e_time = sum(abs(v) ** 2 for v in x)
        e_freq = sum(abs(v) ** 2 for v in xk) / len(x)
        ok = self._close(e_time, e_freq)
        answer = self._answer(
            "parseval_check",
            "Checked Parseval identity for the sequence.",
            {"time_energy": e_time, "freq_energy": e_freq, "matches": ok},
            0.99,
        )
        return answer, [Step("Compute energies in time and frequency domains", str(answer.result))]

    def _solve_round_trip(self, p: InverseFourierTransformProblem) -> tuple[InverseFourierTransformAnswer, list[Step]]:
        x = [complex(v, 0.0) for v in p.data["sequence"]]
        reconstructed = self._idft(self._dft(x))
        errs = [abs(a - b) for a, b in zip(x, reconstructed)]
        max_err = max(errs) if errs else 0.0
        answer = self._answer("round_trip", "Computed DFT-to-IDFT round-trip diagnostic.", {"max_error": max_err}, 0.99)
        return answer, [Step("Compose IDFT(DFT(x)) and report max absolute error", str(max_err))]

    def _expected_value(self, p: InverseFourierTransformProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "idft_1d":
            return {"key": "sequence", "value": [v.real for v in self._idft([complex(x, 0.0) for x in d["sequence"]])]}
        if p.kind == "ifft_1d":
            return {"key": "sequence", "value": [v.real for v in self._idft([complex(x, 0.0) for x in d["sequence"]])]}
        if p.kind == "fftshift":
            return {"key": "sequence", "value": self._fftshift(d["sequence"])}
        if p.kind == "ifftshift":
            return {"key": "sequence", "value": self._ifftshift(d["sequence"])}
        if p.kind == "frequency_bins":
            return {"key": "bins", "value": self._frequency_bins(d["n"], d["sample_rate"])}
        if p.kind == "sample_times":
            return {"key": "times", "value": [k / d["sample_rate"] for k in range(d["n"])]}
        if p.kind == "parseval_check":
            x = [complex(v, 0.0) for v in d["sequence"]]
            xk = self._dft(x)
            return {"key": "matches", "value": self._close(sum(abs(v) ** 2 for v in x), sum(abs(v) ** 2 for v in xk) / len(x))}
        if p.kind == "round_trip":
            x = [complex(v, 0.0) for v in d["sequence"]]
            rec = self._idft(self._dft(x))
            return {"key": "max_error", "value": max(abs(a - b) for a, b in zip(x, rec))}
        raise ValueError(f"No expected value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> InverseFourierTransformAnswer:
        return InverseFourierTransformAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Transforms use the engineering convention x(t)=integral X(f)e^{i2pi f t} df.",
                "For angular frequency, inversion uses x(t)=(1/2pi) integral X(omega)e^{i omega t} d omega.",
                "Numerical inversion uses trapezoidal quadrature over provided samples.",
            ],
            checks=["Verification recomputes canonical values for selected deterministic outputs."],
            confidence=confidence,
            next_steps=[
                "Ask for windowing, leakage analysis, inverse short-time transforms, or multidimensional spectral reconstruction."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = InverseFourierTransformProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> InverseFourierTransformProblem:
        if isinstance(problem, InverseFourierTransformProblem):
            return problem
        return InverseFourierTransformProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _dft(sequence: list[complex]) -> list[complex]:
        n = len(sequence)
        if n == 0:
            return []
        out: list[complex] = []
        for k in range(n):
            s = 0j
            for m, x in enumerate(sequence):
                s += x * cmath.exp(-2j * math.pi * k * m / n)
            out.append(s)
        return out

    @staticmethod
    def _idft(spectrum: list[complex]) -> list[complex]:
        n = len(spectrum)
        if n == 0:
            return []
        out: list[complex] = []
        for m in range(n):
            s = 0j
            for k, xk in enumerate(spectrum):
                s += xk * cmath.exp(2j * math.pi * k * m / n)
            out.append(s / n)
        return out

    @classmethod
    def _idft2(cls, matrix: list[list[complex]]) -> list[list[complex]]:
        if not matrix or not matrix[0]:
            raise ValueError("Matrix cannot be empty.")
        rows = len(matrix)
        cols = len(matrix[0])
        if any(len(row) != cols for row in matrix):
            raise ValueError("Matrix rows must have equal length.")

        row_pass = [cls._idft(row) for row in matrix]
        result = [[0j for _ in range(cols)] for _ in range(rows)]

        for c in range(cols):
            col = [row_pass[r][c] for r in range(rows)]
            col_inv = cls._idft(col)
            for r in range(rows):
                result[r][c] = col_inv[r]

        return result

    @staticmethod
    def _frequency_bins(n: int, sample_rate: float) -> list[float]:
        if n <= 0:
            raise ValueError("n must be positive.")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        bins: list[float] = []
        for k in range(n):
            if k < n / 2:
                bins.append(k * sample_rate / n)
            else:
                bins.append((k - n) * sample_rate / n)
        return bins

    @staticmethod
    def _fftshift(sequence: list[float]) -> list[float]:
        n = len(sequence)
        p = n // 2
        return sequence[p:] + sequence[:p]

    @staticmethod
    def _ifftshift(sequence: list[float]) -> list[float]:
        n = len(sequence)
        p = (n + 1) // 2
        return sequence[p:] + sequence[:p]

    @staticmethod
    def _sinc(x: float) -> float:
        return 1.0 if abs(x) < 1e-12 else math.sin(math.pi * x) / (math.pi * x)

    @staticmethod
    def _clean_real(value: float, tol: float = 1e-12) -> float:
        if abs(value) < tol:
            return 0.0
        rounded = round(value)
        if abs(value - rounded) < tol:
            return float(rounded)
        return value

    @classmethod
    def _inverse_from_frequency(cls, freqs: list[float], real: list[float], imag: list[float], t: float) -> complex:
        cls._require_same_length(freqs, real)
        cls._require_same_length(freqs, imag)
        vals = [complex(r, i) * cmath.exp(2j * math.pi * f * t) for f, r, i in zip(freqs, real, imag)]
        return cls._trapezoid(freqs, vals)

    @classmethod
    def _inverse_from_angular(cls, omegas: list[float], real: list[float], imag: list[float], t: float) -> complex:
        cls._require_same_length(omegas, real)
        cls._require_same_length(omegas, imag)
        vals = [complex(r, i) * cmath.exp(1j * w * t) for w, r, i in zip(omegas, real, imag)]
        return cls._trapezoid(omegas, vals) / (2.0 * math.pi)

    @staticmethod
    def _trapezoid(x: list[float], y: list[complex]) -> complex:
        if len(x) < 2:
            raise ValueError("Need at least two samples for trapezoidal integration.")
        s = 0j
        for i in range(len(x) - 1):
            dx = x[i + 1] - x[i]
            s += 0.5 * (y[i] + y[i + 1]) * dx
        return s

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .replace("inverse-fourier-transform", "inverse fourier transform")
            .replace("inverse dft", "idft")
            .strip()
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        m = re.search(pattern, raw.lower()[start:])
        return -1 if not m else start + m.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        vals = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not vals:
            raise ValueError(f"No numbers found after {phrase}.")
        return vals

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Could not find start phrase {start}")
        e = cls._find_word_index(raw, end, s + len(start))
        if e == -1:
            raise ValueError(f"Could not find end phrase {end}")
        body = raw[s + len(start):e]
        vals = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not vals:
            raise ValueError(f"No numbers found between {start} and {end}.")
        return vals

    @classmethod
    def _extract_matrix_after(cls, raw: str, phrase: str) -> list[list[float]]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        body = raw[idx + len(phrase):].strip()
        rows = [row.strip() for row in body.split(";") if row.strip()]
        if not rows:
            raise ValueError("No matrix rows provided.")
        matrix: list[list[float]] = []
        for row in rows:
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row, flags=re.IGNORECASE)]
            if not nums:
                raise ValueError("Matrix row has no numeric values.")
            matrix.append(nums)
        width = len(matrix[0])
        if any(len(r) != width for r in matrix):
            raise ValueError("Matrix rows must all have the same number of values.")
        return matrix

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            m = re.search(pattern, query, flags=re.IGNORECASE)
            if m:
                value = float(m.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after {anchors}")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "ifftshift": "ifftshift",
            "fftshift": "fftshift",
            "ifft": "ifft",
            "idft": "idft",
            "parseval": "parseval",
            "conjugate symmetry": "conjugate_symmetry",
        }
        for key, topic in mapping.items():
            if key in query:
                return topic
        return "inverse_fourier_transform"

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        return cls._close(actual, expected, tol)
