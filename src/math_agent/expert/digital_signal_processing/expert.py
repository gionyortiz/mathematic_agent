"""Digital Signal Processing Expert Agent.

Complete digital-signal-processing reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DigitalSignalProcessingProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DigitalSignalProcessingAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DigitalSignalProcessingExpert(ExpertModule):
    name = "digital_signal_processing"
    description = (
        "Digital signal processing expert for sampled signals, sampling, Nyquist, aliasing, "
        "energy, power, RMS, convolution, correlation, FIR/IIR filters, moving average, "
        "DFT/IDFT, spectra, windows, frequency bins, decibels, and SNR."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define digital signal processing",
            "sampling period fs 48000",
            "sampling frequency period 0.001",
            "nyquist frequency fs 48000",
            "alias check signal 30000 fs 48000",
            "alias frequency signal 30000 fs 48000",
            "energy signal 1 2 3",
            "power signal 1 2 3",
            "mean signal 1 2 3 4",
            "rms signal 1 2 3",
            "normalize peak signal -2 1 4",
            "moving average signal 1 2 3 4 5 window 3",
            "convolution x 1 2 3 h 1 1",
            "correlation x 1 2 3 y 1 1",
            "dft signal 1 0 0 0",
            "idft real 1 1 1 1 imag 0 0 0 0",
            "frequency bin k 3 n 8 fs 8000",
            "magnitude spectrum real 1 0 imag 0 1",
            "phase spectrum real 1 0 imag 0 1",
            "hann window n 8",
            "hamming window n 8",
            "fir filter x 1 2 3 4 h 0.5 0.5",
            "iir first order signal 1 2 3 alpha 0.5",
            "db amplitude ratio 2",
            "db power ratio 10",
            "snr signal_power 100 noise_power 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "digital signal processing",
            "dsp",
            "sampling period",
            "sampling frequency",
            "nyquist",
            "alias check",
            "alias frequency",
            "energy signal",
            "power signal",
            "mean signal",
            "rms signal",
            "normalize peak",
            "moving average",
            "convolution",
            "correlation",
            "dft",
            "idft",
            "frequency bin",
            "magnitude spectrum",
            "phase spectrum",
            "hann window",
            "hamming window",
            "fir filter",
            "iir first order",
            "db amplitude",
            "db power",
            "snr",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DigitalSignalProcessingProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "sampling period"):
            return DigitalSignalProcessingProblem(
                kind="sampling_period",
                raw_query=raw,
                data={"fs": self._extract_positive_number_after(q, ("fs", "frequency"))},
            ).__dict__

        if self._mentions(q, "sampling frequency"):
            return DigitalSignalProcessingProblem(
                kind="sampling_frequency",
                raw_query=raw,
                data={"period": self._extract_positive_number_after(q, ("period", "ts"))},
            ).__dict__

        if self._mentions(q, "nyquist frequency"):
            return DigitalSignalProcessingProblem(
                kind="nyquist_frequency",
                raw_query=raw,
                data={"fs": self._extract_positive_number_after(q, ("fs",))},
            ).__dict__

        if self._mentions(q, "alias check"):
            return DigitalSignalProcessingProblem(
                kind="alias_check",
                raw_query=raw,
                data={
                    "signal": self._extract_nonnegative_number_after(q, ("signal", "frequency")),
                    "fs": self._extract_positive_number_after(q, ("fs",)),
                },
            ).__dict__

        if self._mentions(q, "alias frequency"):
            return DigitalSignalProcessingProblem(
                kind="alias_frequency",
                raw_query=raw,
                data={
                    "signal": self._extract_nonnegative_number_after(q, ("signal", "frequency")),
                    "fs": self._extract_positive_number_after(q, ("fs",)),
                },
            ).__dict__

        if self._mentions(q, "energy signal"):
            return DigitalSignalProcessingProblem(
                kind="signal_energy",
                raw_query=raw,
                data={"signal": self._extract_vector_after(q, "signal")},
            ).__dict__

        if self._mentions(q, "power signal"):
            return DigitalSignalProcessingProblem(
                kind="signal_power",
                raw_query=raw,
                data={"signal": self._extract_vector_after(q, "signal")},
            ).__dict__

        if self._mentions(q, "mean signal"):
            return DigitalSignalProcessingProblem(
                kind="signal_mean",
                raw_query=raw,
                data={"signal": self._extract_vector_after(q, "signal")},
            ).__dict__

        if self._mentions(q, "rms signal"):
            return DigitalSignalProcessingProblem(
                kind="signal_rms",
                raw_query=raw,
                data={"signal": self._extract_vector_after(q, "signal")},
            ).__dict__

        if self._mentions(q, "normalize peak"):
            return DigitalSignalProcessingProblem(
                kind="normalize_peak",
                raw_query=raw,
                data={"signal": self._extract_vector_after(q, "signal")},
            ).__dict__

        if self._mentions(q, "moving average"):
            return DigitalSignalProcessingProblem(
                kind="moving_average",
                raw_query=raw,
                data={
                    "signal": self._extract_vector_after(q, "signal"),
                    "window": int(self._extract_positive_number_after(q, ("window", "n"))),
                },
            ).__dict__

        if self._mentions(q, "convolution"):
            return DigitalSignalProcessingProblem(
                kind="convolution",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(q, "x"),
                    "h": self._extract_vector_after(q, "h"),
                },
            ).__dict__

        if self._mentions(q, "correlation"):
            return DigitalSignalProcessingProblem(
                kind="correlation",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(q, "x"),
                    "y": self._extract_vector_after(q, "y"),
                },
            ).__dict__

        if self._mentions(q, "idft"):
            return DigitalSignalProcessingProblem(
                kind="idft",
                raw_query=raw,
                data={
                    "real": self._extract_vector_after(q, "real"),
                    "imag": self._extract_vector_after(q, "imag"),
                },
            ).__dict__

        if self._mentions(q, "dft"):
            return DigitalSignalProcessingProblem(
                kind="dft",
                raw_query=raw,
                data={"signal": self._extract_vector_after(q, "signal")},
            ).__dict__

        if self._mentions(q, "frequency bin"):
            return DigitalSignalProcessingProblem(
                kind="frequency_bin",
                raw_query=raw,
                data={
                    "k": int(self._extract_nonnegative_number_after(q, ("k",))),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "fs": self._extract_positive_number_after(q, ("fs",)),
                },
            ).__dict__

        if self._mentions(q, "magnitude spectrum"):
            return DigitalSignalProcessingProblem(
                kind="magnitude_spectrum",
                raw_query=raw,
                data={
                    "real": self._extract_vector_after(q, "real"),
                    "imag": self._extract_vector_after(q, "imag"),
                },
            ).__dict__

        if self._mentions(q, "phase spectrum"):
            return DigitalSignalProcessingProblem(
                kind="phase_spectrum",
                raw_query=raw,
                data={
                    "real": self._extract_vector_after(q, "real"),
                    "imag": self._extract_vector_after(q, "imag"),
                },
            ).__dict__

        if self._mentions(q, "hann window"):
            return DigitalSignalProcessingProblem(
                kind="hann_window",
                raw_query=raw,
                data={"n": int(self._extract_positive_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "hamming window"):
            return DigitalSignalProcessingProblem(
                kind="hamming_window",
                raw_query=raw,
                data={"n": int(self._extract_positive_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "fir filter"):
            return DigitalSignalProcessingProblem(
                kind="fir_filter",
                raw_query=raw,
                data={
                    "x": self._extract_vector_after(q, "x"),
                    "h": self._extract_vector_after(q, "h"),
                },
            ).__dict__

        if self._mentions(q, "iir first order"):
            return DigitalSignalProcessingProblem(
                kind="iir_first_order",
                raw_query=raw,
                data={
                    "signal": self._extract_vector_after(q, "signal"),
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                },
            ).__dict__

        if self._mentions(q, "db amplitude"):
            return DigitalSignalProcessingProblem(
                kind="db_amplitude_ratio",
                raw_query=raw,
                data={"ratio": self._extract_positive_number_after(q, ("ratio",))},
            ).__dict__

        if self._mentions(q, "db power"):
            return DigitalSignalProcessingProblem(
                kind="db_power_ratio",
                raw_query=raw,
                data={"ratio": self._extract_positive_number_after(q, ("ratio",))},
            ).__dict__

        if self._mentions(q, "snr"):
            return DigitalSignalProcessingProblem(
                kind="snr_db",
                raw_query=raw,
                data={
                    "signal_power": self._extract_positive_number_after(q, ("signal_power", "signal")),
                    "noise_power": self._extract_positive_number_after(q, ("noise_power", "noise")),
                },
            ).__dict__

        raise ValueError("Could not parse digital signal processing query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "sampling_period": self._solve_sampling_period,
            "sampling_frequency": self._solve_sampling_frequency,
            "nyquist_frequency": self._solve_nyquist_frequency,
            "alias_check": self._solve_alias_check,
            "alias_frequency": self._solve_alias_frequency,
            "signal_energy": self._solve_signal_energy,
            "signal_power": self._solve_signal_power,
            "signal_mean": self._solve_signal_mean,
            "signal_rms": self._solve_signal_rms,
            "normalize_peak": self._solve_normalize_peak,
            "moving_average": self._solve_moving_average,
            "convolution": self._solve_convolution,
            "correlation": self._solve_correlation,
            "dft": self._solve_dft,
            "idft": self._solve_idft,
            "frequency_bin": self._solve_frequency_bin,
            "magnitude_spectrum": self._solve_magnitude_spectrum,
            "phase_spectrum": self._solve_phase_spectrum,
            "hann_window": self._solve_hann_window,
            "hamming_window": self._solve_hamming_window,
            "fir_filter": self._solve_fir_filter,
            "iir_first_order": self._solve_iir_first_order,
            "db_amplitude_ratio": self._solve_db_amplitude_ratio,
            "db_power_ratio": self._solve_db_power_ratio,
            "snr_db": self._solve_snr_db,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown digital signal processing kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DigitalSignalProcessingAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DigitalSignalProcessingAnswer):
            return f"Digital signal processing result: {answer}"
        lines = [
            "Digital Signal Processing Expert Decision",
            "-----------------------------------------",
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

    def _solve_definition(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("digital_signal_processing"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_sampling_period(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        period = 1 / p.data["fs"]
        answer = self._answer("sampling_period", "Computed sampling period.", {"period": period}, 0.99)
        return answer, [Step("Use Ts=1/fs", str(period))]

    def _solve_sampling_frequency(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        fs = 1 / p.data["period"]
        answer = self._answer("sampling_frequency", "Computed sampling frequency.", {"fs": fs}, 0.99)
        return answer, [Step("Use fs=1/Ts", str(fs))]

    def _solve_nyquist_frequency(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        nyquist = p.data["fs"] / 2
        answer = self._answer("nyquist_frequency", "Computed Nyquist frequency.", {"nyquist": nyquist}, 0.99)
        return answer, [Step("Use fs/2", str(nyquist))]

    def _solve_alias_check(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        aliases = p.data["signal"] > p.data["fs"] / 2
        answer = self._answer("alias_check", "Checked whether signal frequency exceeds Nyquist limit.", {"aliases": aliases}, 0.99)
        return answer, [Step("Aliasing risk when f_signal > fs/2", str(aliases))]

    def _solve_alias_frequency(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        alias = self._alias_frequency(p.data["signal"], p.data["fs"])
        answer = self._answer("alias_frequency", "Computed folded alias frequency in baseband.", {"alias_frequency": alias}, 0.98)
        return answer, [Step("Fold frequency into [0, fs/2]", str(alias))]

    def _solve_signal_energy(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        energy = sum(x * x for x in p.data["signal"])
        answer = self._answer("signal_energy", "Computed discrete signal energy.", {"energy": energy}, 0.99)
        return answer, [Step("Use sum |x[n]|^2", str(energy))]

    def _solve_signal_power(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        signal = self._validate_vector(p.data["signal"])
        power = sum(x * x for x in signal) / len(signal)
        answer = self._answer("signal_power", "Computed average discrete signal power.", {"power": power}, 0.99)
        return answer, [Step("Use average of squared samples", str(power))]

    def _solve_signal_mean(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        signal = self._validate_vector(p.data["signal"])
        mean = sum(signal) / len(signal)
        answer = self._answer("signal_mean", "Computed signal mean / DC component estimate.", {"mean": mean}, 0.99)
        return answer, [Step("Use average sample value", str(mean))]

    def _solve_signal_rms(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        signal = self._validate_vector(p.data["signal"])
        rms = math.sqrt(sum(x * x for x in signal) / len(signal))
        answer = self._answer("signal_rms", "Computed root-mean-square value.", {"rms": rms}, 0.99)
        return answer, [Step("Use sqrt(mean(x^2))", str(rms))]

    def _solve_normalize_peak(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        signal = self._validate_vector(p.data["signal"])
        peak = max(abs(x) for x in signal)
        if peak <= self.EPSILON:
            raise ValueError("Cannot peak-normalize an all-zero signal.")
        normalized = [x / peak for x in signal]
        answer = self._answer("normalize_peak", "Normalized signal by peak absolute value.", {"normalized": normalized}, 0.99)
        return answer, [Step("Divide all samples by peak abs value", str(peak))]

    def _solve_moving_average(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        signal = self._validate_vector(p.data["signal"])
        window = p.data["window"]
        if window <= 0:
            raise ValueError("Window size must be positive.")
        if window > len(signal):
            raise ValueError("Window cannot exceed signal length.")
        result = [sum(signal[i : i + window]) / window for i in range(len(signal) - window + 1)]
        answer = self._answer("moving_average", "Computed valid moving-average filter output.", {"filtered": result}, 0.99)
        return answer, [Step("Average each sliding window", str(result))]

    def _solve_convolution(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        result = self._convolve(p.data["x"], p.data["h"])
        answer = self._answer("convolution", "Computed linear convolution.", {"convolution": result}, 0.99)
        return answer, [Step("Use y[n]=sum_k x[k]h[n-k]", str(result))]

    def _solve_correlation(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        result = self._correlate(p.data["x"], p.data["y"])
        answer = self._answer("correlation", "Computed full cross-correlation.", {"correlation": result}, 0.98)
        return answer, [Step("Compute correlation as convolution with reversed second signal", str(result))]

    def _solve_dft(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        spectrum = self._dft(p.data["signal"])
        answer = self._answer(
            "dft",
            "Computed discrete Fourier transform.",
            {"real": [z.real for z in spectrum], "imag": [z.imag for z in spectrum]},
            0.98,
        )
        return answer, [Step("Apply DFT sum X[k]=sum x[n]e^(-j2*pi*kn/N)", str(answer.result))]

    def _solve_idft(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        real = p.data["real"]
        imag = p.data["imag"]
        if len(real) != len(imag):
            raise ValueError("Real and imaginary vectors must have the same length.")
        spectrum = [complex(r, i) for r, i in zip(real, imag)]
        signal = self._idft(spectrum)
        answer = self._answer("idft", "Computed inverse discrete Fourier transform.", {"signal": signal}, 0.98)
        return answer, [Step("Apply inverse DFT", str(signal))]

    def _solve_frequency_bin(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        frequency = p.data["k"] * p.data["fs"] / p.data["n"]
        answer = self._answer("frequency_bin", "Mapped DFT bin index to frequency.", {"frequency": frequency}, 0.99)
        return answer, [Step("Use f_k=k*fs/N", str(frequency))]

    def _solve_magnitude_spectrum(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        real = p.data["real"]
        imag = p.data["imag"]
        if len(real) != len(imag):
            raise ValueError("Real and imaginary vectors must have same length.")
        magnitude = [math.hypot(r, i) for r, i in zip(real, imag)]
        answer = self._answer("magnitude_spectrum", "Computed magnitude spectrum.", {"magnitude": magnitude}, 0.99)
        return answer, [Step("Use sqrt(real^2+imag^2)", str(magnitude))]

    def _solve_phase_spectrum(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        real = p.data["real"]
        imag = p.data["imag"]
        if len(real) != len(imag):
            raise ValueError("Real and imaginary vectors must have same length.")
        phase = [math.atan2(i, r) for r, i in zip(real, imag)]
        answer = self._answer("phase_spectrum", "Computed phase spectrum in radians.", {"phase": phase}, 0.99)
        return answer, [Step("Use atan2(imag, real)", str(phase))]

    def _solve_hann_window(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        n = p.data["n"]
        window = self._hann(n)
        answer = self._answer("hann_window", "Computed Hann window.", {"window": window}, 0.99)
        return answer, [Step("Use 0.5-0.5cos(2*pi*n/(N-1))", str(window))]

    def _solve_hamming_window(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        n = p.data["n"]
        window = self._hamming(n)
        answer = self._answer("hamming_window", "Computed Hamming window.", {"window": window}, 0.99)
        return answer, [Step("Use 0.54-0.46cos(2*pi*n/(N-1))", str(window))]

    def _solve_fir_filter(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        result = self._convolve(p.data["x"], p.data["h"])
        answer = self._answer("fir_filter", "Applied FIR filter using convolution.", {"filtered": result}, 0.99)
        return answer, [Step("FIR output is convolution of input with impulse response", str(result))]

    def _solve_iir_first_order(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        signal = self._validate_vector(p.data["signal"])
        alpha = p.data["alpha"]
        result = []
        previous = signal[0]
        for sample in signal:
            previous = alpha * sample + (1 - alpha) * previous
            result.append(previous)
        answer = self._answer("iir_first_order", "Applied first-order IIR smoothing filter.", {"filtered": result}, 0.98)
        return answer, [Step("Use y[n]=alpha*x[n]+(1-alpha)*y[n-1]", str(result))]

    def _solve_db_amplitude_ratio(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        db = 20 * math.log10(p.data["ratio"])
        answer = self._answer("db_amplitude_ratio", "Converted amplitude ratio to dB.", {"db": db}, 0.99)
        return answer, [Step("Use 20log10(amplitude ratio)", str(db))]

    def _solve_db_power_ratio(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        db = 10 * math.log10(p.data["ratio"])
        answer = self._answer("db_power_ratio", "Converted power ratio to dB.", {"db": db}, 0.99)
        return answer, [Step("Use 10log10(power ratio)", str(db))]

    def _solve_snr_db(self, p: DigitalSignalProcessingProblem) -> tuple[DigitalSignalProcessingAnswer, list[Step]]:
        snr = p.data["signal_power"] / p.data["noise_power"]
        db = 10 * math.log10(snr)
        answer = self._answer("snr_db", "Computed signal-to-noise ratio in dB.", {"snr": snr, "snr_db": db}, 0.99)
        return answer, [Step("Use 10log10(signal_power/noise_power)", str(db))]

    def _expected_value(self, p: DigitalSignalProcessingProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "sampling_period":
            return {"key": "period", "value": 1 / d["fs"]}
        if p.kind == "sampling_frequency":
            return {"key": "fs", "value": 1 / d["period"]}
        if p.kind == "nyquist_frequency":
            return {"key": "nyquist", "value": d["fs"] / 2}
        if p.kind == "alias_check":
            return {"key": "aliases", "value": d["signal"] > d["fs"] / 2}
        if p.kind == "alias_frequency":
            return {"key": "alias_frequency", "value": self._alias_frequency(d["signal"], d["fs"])}
        if p.kind == "signal_energy":
            return {"key": "energy", "value": sum(x * x for x in d["signal"])}
        if p.kind == "signal_power":
            return {"key": "power", "value": sum(x * x for x in d["signal"]) / len(d["signal"])}
        if p.kind == "signal_mean":
            return {"key": "mean", "value": sum(d["signal"]) / len(d["signal"])}
        if p.kind == "signal_rms":
            return {"key": "rms", "value": math.sqrt(sum(x * x for x in d["signal"]) / len(d["signal"]))}
        if p.kind == "convolution":
            return {"key": "convolution", "value": self._convolve(d["x"], d["h"])}
        if p.kind == "fir_filter":
            return {"key": "filtered", "value": self._convolve(d["x"], d["h"])}
        if p.kind == "frequency_bin":
            return {"key": "frequency", "value": d["k"] * d["fs"] / d["n"]}
        if p.kind == "db_amplitude_ratio":
            return {"key": "db", "value": 20 * math.log10(d["ratio"])}
        if p.kind == "db_power_ratio":
            return {"key": "db", "value": 10 * math.log10(d["ratio"])}
        if p.kind == "snr_db":
            return {"key": "snr_db", "value": 10 * math.log10(d["signal_power"] / d["noise_power"])}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DigitalSignalProcessingAnswer:
        return DigitalSignalProcessingAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Signals are real-valued finite discrete-time sequences unless complex parts are provided.",
                "DFT uses the convention X[k]=sum x[n] exp(-j2*pi*kn/N).",
                "IDFT uses x[n]=(1/N)sum X[k] exp(j2*pi*kn/N).",
                "Convolution is linear full convolution unless stated otherwise.",
                "Frequencies are in Hz when sampling frequency fs is provided.",
                "Window formulas use symmetric N-point definitions.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for FFT integration, filter design, z-transform analysis, spectrograms, FIR/IIR stability, biquad filters, or real-time DSP pipeline implementation."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DigitalSignalProcessingProblem:
        if isinstance(problem, DigitalSignalProcessingProblem):
            return problem
        return DigitalSignalProcessingProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _validate_vector(values: list[float]) -> list[float]:
        if not values:
            raise ValueError("Signal/vector cannot be empty.")
        return [float(v) for v in values]

    @staticmethod
    def _convolve(x: list[float], h: list[float]) -> list[float]:
        if not x or not h:
            raise ValueError("Convolution requires nonempty vectors.")
        y = [0.0] * (len(x) + len(h) - 1)
        for i, xv in enumerate(x):
            for j, hv in enumerate(h):
                y[i + j] += xv * hv
        return y

    @classmethod
    def _correlate(cls, x: list[float], y: list[float]) -> list[float]:
        if not x or not y:
            raise ValueError("Correlation requires nonempty vectors.")
        return cls._convolve(x, list(reversed(y)))

    @staticmethod
    def _dft(signal: list[float]) -> list[complex]:
        if not signal:
            raise ValueError("DFT requires nonempty signal.")
        n = len(signal)
        result: list[complex] = []
        for k in range(n):
            total = 0j
            for index, sample in enumerate(signal):
                angle = -2 * math.pi * k * index / n
                total += sample * complex(math.cos(angle), math.sin(angle))
            result.append(total)
        return result

    @staticmethod
    def _idft(spectrum: list[complex]) -> list[float]:
        if not spectrum:
            raise ValueError("IDFT requires nonempty spectrum.")
        n = len(spectrum)
        result = []
        for sample_index in range(n):
            total = 0j
            for k, value in enumerate(spectrum):
                angle = 2 * math.pi * k * sample_index / n
                total += value * complex(math.cos(angle), math.sin(angle))
            sample = total / n
            result.append(0.0 if abs(sample.real) <= 1e-12 else float(sample.real))
        return result

    @staticmethod
    def _alias_frequency(signal_frequency: float, fs: float) -> float:
        folded = signal_frequency % fs
        if folded > fs / 2:
            folded = fs - folded
        return folded

    @staticmethod
    def _hann(n: int) -> list[float]:
        if n <= 0:
            raise ValueError("Window length must be positive.")
        if n == 1:
            return [1.0]
        return [0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1)) for i in range(n)]

    @staticmethod
    def _hamming(n: int) -> list[float]:
        if n <= 0:
            raise ValueError("Window length must be positive.")
        if n == 1:
            return [1.0]
        return [0.54 - 0.46 * math.cos(2 * math.pi * i / (n - 1)) for i in range(n)]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("digital-signal-processing", "digital signal processing")
            .replace("sampling-frequency", "sampling frequency")
            .replace("sampling-period", "sampling period")
            .replace("signal-to-noise", "signal to noise")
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
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if not 0 <= value <= 1:
            raise ValueError(f"Expected probability in [0,1] after {anchors}, got {value}.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = query[idx + len(phrase) :].strip()
        stop_tokens = (
            " x ",
            " h ",
            " y ",
            " real ",
            " imag ",
            " window ",
            " alpha ",
            " fs ",
            " n ",
            " k ",
            " ratio ",
            " signal_power ",
            " noise_power ",
            " period ",
        )
        end = len(body)
        wrapped = f" {body} "
        for token in stop_tokens:
            pos = wrapped.find(token)
            if pos != -1:
                end = min(end, max(0, pos - 1))
        snippet = body[:end].strip()
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", snippet)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "digital signal processing": "digital_signal_processing",
            "dsp": "digital_signal_processing",
            "sampling": "sampling",
            "nyquist": "nyquist_frequency",
            "alias": "aliasing",
            "energy": "signal_energy",
            "power": "signal_power",
            "rms": "root_mean_square",
            "convolution": "convolution",
            "correlation": "correlation",
            "dft": "discrete_fourier_transform",
            "idft": "inverse_discrete_fourier_transform",
            "frequency bin": "frequency_bins",
            "spectrum": "spectrum",
            "window": "window_function",
            "fir": "fir_filter",
            "iir": "iir_filter",
            "db": "decibels",
            "snr": "signal_to_noise_ratio",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "digital_signal_processing"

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
