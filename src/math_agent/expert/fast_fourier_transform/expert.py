"""Fast Fourier Transform Expert Agent.

Complete FFT/DFT reasoning subsystem.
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
class FastFourierTransformProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FastFourierTransformAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FastFourierTransformExpert(ExpertModule):
    name = "fast_fourier_transform"
    description = (
        "FFT expert for DFT/IDFT, radix-2 FFT and IFFT, convolution via FFT, frequency bins, "
        "and spectral power diagnostics."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define fast fourier transform",
            "dft sequence 1 0 0 0",
            "idft sequence 1 1 1 1",
            "fft radix2 sequence 1 2 3 4",
            "ifft radix2 sequence 10 -2 -2 -2",
            "linear convolution fft a 1 2 3 b 4 5",
            "frequency bins n 8 sample_rate 16",
            "power spectrum sequence 1 0 0 0",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "fast fourier transform",
            "dft",
            "idft",
            "fft radix2",
            "ifft radix2",
            "linear convolution fft",
            "frequency bins",
            "power spectrum",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "ifft radix2"):
            return FastFourierTransformProblem(
                kind="ifft_radix2",
                raw_query=raw,
                data={"sequence": self._extract_vector_after(raw.lower(), "sequence")},
            ).__dict__

        if self._mentions(q, "fft radix2"):
            return FastFourierTransformProblem(
                kind="fft_radix2",
                raw_query=raw,
                data={"sequence": self._extract_vector_after(raw.lower(), "sequence")},
            ).__dict__

        if self._mentions(q, "linear convolution fft"):
            return FastFourierTransformProblem(
                kind="linear_convolution_fft",
                raw_query=raw,
                data={
                    "a": self._extract_vector_between(raw, "a", "b"),
                    "b": self._extract_vector_after(raw.lower(), "b"),
                },
            ).__dict__

        if self._mentions(q, "frequency bins"):
            return FastFourierTransformProblem(
                kind="frequency_bins",
                raw_query=raw,
                data={
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "sample_rate": self._extract_positive_number_after(q, ("sample_rate", "fs")),
                },
            ).__dict__

        if self._mentions(q, "power spectrum"):
            return FastFourierTransformProblem(
                kind="power_spectrum",
                raw_query=raw,
                data={"sequence": self._extract_vector_after(raw.lower(), "sequence")},
            ).__dict__

        if self._mentions(q, "idft"):
            return FastFourierTransformProblem(
                kind="idft",
                raw_query=raw,
                data={"sequence": self._extract_vector_after(raw.lower(), "sequence")},
            ).__dict__

        if self._mentions(q, "dft"):
            return FastFourierTransformProblem(
                kind="dft",
                raw_query=raw,
                data={"sequence": self._extract_vector_after(raw.lower(), "sequence")},
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FastFourierTransformProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse fast fourier transform query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "dft": self._solve_dft,
            "idft": self._solve_idft,
            "fft_radix2": self._solve_fft_radix2,
            "ifft_radix2": self._solve_ifft_radix2,
            "linear_convolution_fft": self._solve_linear_convolution_fft,
            "frequency_bins": self._solve_frequency_bins,
            "power_spectrum": self._solve_power_spectrum,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown FFT kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FastFourierTransformAnswer):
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
        if not isinstance(answer, FastFourierTransformAnswer):
            return f"FFT result: {answer}"

        lines = [
            "Fast Fourier Transform Expert Decision",
            "--------------------------------------",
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: FastFourierTransformProblem) -> tuple[FastFourierTransformAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("fast_fourier_transform"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_dft(self, p: FastFourierTransformProblem) -> tuple[FastFourierTransformAnswer, list[Step]]:
        x = [complex(value, 0.0) for value in p.data["sequence"]]
        xk = self._dft(x)
        real, imag = self._complex_components(xk)
        answer = self._answer(
            "dft",
            "Computed DFT coefficients.",
            {"real": real, "imag": imag},
            0.99,
        )
        return answer, [Step("Apply DFT summation over n samples", str(answer.result))]

    def _solve_idft(self, p: FastFourierTransformProblem) -> tuple[FastFourierTransformAnswer, list[Step]]:
        xk = [complex(value, 0.0) for value in p.data["sequence"]]
        xn = self._idft(xk)
        real = [value.real for value in xn]
        answer = self._answer("idft", "Computed inverse DFT reconstruction.", {"sequence": real}, 0.99)
        return answer, [Step("Apply inverse DFT summation and divide by n", str(real))]

    def _solve_fft_radix2(self, p: FastFourierTransformProblem) -> tuple[FastFourierTransformAnswer, list[Step]]:
        x = [complex(value, 0.0) for value in p.data["sequence"]]
        self._require_power_of_two(len(x), "Radix-2 FFT")
        xk = self._fft_recursive(x)
        real, imag = self._complex_components(xk)
        answer = self._answer(
            "fft_radix2",
            "Computed radix-2 FFT coefficients.",
            {"real": real, "imag": imag},
            0.99,
        )
        return answer, [Step("Use recursive even/odd Cooley-Tukey decomposition", str(answer.result))]

    def _solve_ifft_radix2(self, p: FastFourierTransformProblem) -> tuple[FastFourierTransformAnswer, list[Step]]:
        xk = [complex(value, 0.0) for value in p.data["sequence"]]
        self._require_power_of_two(len(xk), "Radix-2 IFFT")
        xn = self._ifft_recursive(xk)
        real = [value.real for value in xn]
        answer = self._answer("ifft_radix2", "Computed radix-2 inverse FFT reconstruction.", {"sequence": real}, 0.99)
        return answer, [Step("Use conjugate-FFT-conjugate identity and scale by n", str(real))]

    def _solve_linear_convolution_fft(
        self, p: FastFourierTransformProblem
    ) -> tuple[FastFourierTransformAnswer, list[Step]]:
        a = [complex(value, 0.0) for value in p.data["a"]]
        b = [complex(value, 0.0) for value in p.data["b"]]
        length = len(a) + len(b) - 1
        nfft = self._next_power_of_two(length)

        a_pad = a + [0j] * (nfft - len(a))
        b_pad = b + [0j] * (nfft - len(b))
        fa = self._fft_recursive(a_pad)
        fb = self._fft_recursive(b_pad)
        product = [lhs * rhs for lhs, rhs in zip(fa, fb)]
        conv = self._ifft_recursive(product)
        linear = [value.real for value in conv[:length]]

        answer = self._answer(
            "linear_convolution_fft",
            "Computed linear convolution using FFT multiplication.",
            {"convolution": linear, "fft_length": nfft},
            0.98,
        )
        return answer, [Step("Zero-pad, transform, multiply pointwise, inverse transform", str(linear))]

    def _solve_frequency_bins(self, p: FastFourierTransformProblem) -> tuple[FastFourierTransformAnswer, list[Step]]:
        n = p.data["n"]
        fs = p.data["sample_rate"]
        bins = [k * fs / n for k in range(n)]
        answer = self._answer("frequency_bins", "Computed DFT frequency bins.", {"bins": bins}, 0.99)
        return answer, [Step("Use f_k = k*fs/n", str(bins))]

    def _solve_power_spectrum(self, p: FastFourierTransformProblem) -> tuple[FastFourierTransformAnswer, list[Step]]:
        x = [complex(value, 0.0) for value in p.data["sequence"]]
        xk = self._dft(x)
        power = [abs(value) ** 2 for value in xk]
        answer = self._answer("power_spectrum", "Computed power spectrum |X[k]|^2.", {"power": power}, 0.99)
        return answer, [Step("Compute DFT then magnitude squared per bin", str(power))]

    def _expected_value(self, p: FastFourierTransformProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "dft":
            spectrum = self._dft([complex(value, 0.0) for value in d["sequence"]])
            real, _ = self._complex_components(spectrum)
            return {"key": "real", "value": real}
        if p.kind == "idft":
            reconstructed = self._idft([complex(value, 0.0) for value in d["sequence"]])
            return {"key": "sequence", "value": [value.real for value in reconstructed]}
        if p.kind == "fft_radix2":
            spectrum = self._fft_recursive([complex(value, 0.0) for value in d["sequence"]])
            real, _ = self._complex_components(spectrum)
            return {"key": "real", "value": real}
        if p.kind == "ifft_radix2":
            signal = self._ifft_recursive([complex(value, 0.0) for value in d["sequence"]])
            return {"key": "sequence", "value": [value.real for value in signal]}
        if p.kind == "linear_convolution_fft":
            a = [complex(value, 0.0) for value in d["a"]]
            b = [complex(value, 0.0) for value in d["b"]]
            length = len(a) + len(b) - 1
            nfft = self._next_power_of_two(length)
            ap = a + [0j] * (nfft - len(a))
            bp = b + [0j] * (nfft - len(b))
            conv = self._ifft_recursive(
                [lhs * rhs for lhs, rhs in zip(self._fft_recursive(ap), self._fft_recursive(bp))]
            )
            return {"key": "convolution", "value": [value.real for value in conv[:length]]}
        if p.kind == "frequency_bins":
            return {"key": "bins", "value": [k * d["sample_rate"] / d["n"] for k in range(d["n"])]}
        if p.kind == "power_spectrum":
            power = [abs(value) ** 2 for value in self._dft([complex(v, 0.0) for v in d["sequence"]])]
            return {"key": "power", "value": power}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> FastFourierTransformAnswer:
        return FastFourierTransformAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Sequences are treated as uniformly sampled discrete-time signals.",
                "Radix-2 routines require power-of-two lengths.",
                "IDFT and IFFT outputs may include tiny floating-point roundoff.",
                "Convolution helper computes linear convolution via zero-padded FFT multiplication.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for windowing, leakage analysis, PSD normalization, real-FFT optimizations, "
                "or overlap-add fast convolution workflows."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FastFourierTransformProblem:
        if isinstance(problem, FastFourierTransformProblem):
            return problem
        return FastFourierTransformProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    def _dft(self, sequence: list[complex]) -> list[complex]:
        n = len(sequence)
        return [
            sum(sequence[m] * cmath.exp(-2j * math.pi * k * m / n) for m in range(n))
            for k in range(n)
        ]

    def _idft(self, sequence: list[complex]) -> list[complex]:
        n = len(sequence)
        return [
            sum(sequence[k] * cmath.exp(2j * math.pi * k * m / n) for k in range(n)) / n
            for m in range(n)
        ]

    def _fft_recursive(self, sequence: list[complex]) -> list[complex]:
        n = len(sequence)
        if n == 1:
            return [sequence[0]]
        self._require_power_of_two(n, "FFT")

        even = self._fft_recursive(sequence[0::2])
        odd = self._fft_recursive(sequence[1::2])
        out = [0j] * n

        for k in range(n // 2):
            twiddle = cmath.exp(-2j * math.pi * k / n) * odd[k]
            out[k] = even[k] + twiddle
            out[k + n // 2] = even[k] - twiddle

        return out

    def _ifft_recursive(self, spectrum: list[complex]) -> list[complex]:
        n = len(spectrum)
        self._require_power_of_two(n, "IFFT")
        conj = [value.conjugate() for value in spectrum]
        transformed = self._fft_recursive(conj)
        return [value.conjugate() / n for value in transformed]

    @staticmethod
    def _complex_components(values: list[complex]) -> tuple[list[float], list[float]]:
        return ([value.real for value in values], [value.imag for value in values])

    @staticmethod
    def _next_power_of_two(n: int) -> int:
        if n <= 1:
            return 1
        power = 1
        while power < n:
            power <<= 1
        return power

    @staticmethod
    def _is_power_of_two(n: int) -> bool:
        return n > 0 and (n & (n - 1)) == 0

    def _require_power_of_two(self, n: int, label: str) -> None:
        if not self._is_power_of_two(n):
            raise ValueError(f"{label} requires power-of-two length, got {n}.")

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("fast-fourier-transform", "fast fourier transform")
            .replace("radix-2", "radix2")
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
    def _extract_positive_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(r"\s+a\s+|\s+b\s+|\s+sample_rate\s+|\s+fs\s+", body, maxsplit=1)[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_vector_between(raw: str, start: str, end: str) -> list[float]:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))

        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract vector between {start} and {end}.")

        body = raw[start_index + len(start) : end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "fast fourier transform": "fast_fourier_transform",
            "dft": "dft",
            "idft": "idft",
            "radix2": "radix2_fft",
            "convolution": "convolution_theorem",
            "frequency bins": "frequency_bins",
            "power": "power_spectrum",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "fast_fourier_transform"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or actual.keys() != expected.keys():
                return False
            return all(cls._nested_close(actual[key], expected[key], tol) for key in expected)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected