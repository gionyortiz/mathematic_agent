"""Acoustics Mathematics Expert Agent.

This module is a complete expert subsystem for acoustics mathematics.

It owns its own:
- parser
- acoustic knowledge
- formula selection
- solving logic
- verification logic
- confidence scoring
- structured answer packets
- step-by-step explanations

Supported acoustics domains:
- wave speed: v = f * lambda
- period: T = 1 / f
- angular frequency: omega = 2*pi*f
- decibel intensity level: beta = 10 log10(I / I0)
- sound pressure level: Lp = 20 log10(p / p0)
- intensity ratio from decibels
- pressure ratio from decibels
- inverse-square spreading
- beats
- harmonics
- open-pipe resonance
- closed-pipe resonance
- Doppler effect
- acoustic impedance
- reflection coefficient
- transmission coefficient
- reverberation basics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AcousticsProblem:
    """Normalized acoustics problem packet."""

    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AcousticsAnswer:
    """Structured acoustics answer packet."""

    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AcousticsMathematicsExpert(ExpertModule):
    """Complete acoustics mathematics expert."""

    name = "acoustics_mathematics"
    description = (
        "Expert acoustics mathematics agent for sound waves, frequency, wavelength, "
        "period, angular frequency, decibels, sound pressure level, beats, harmonics, "
        "resonance, Doppler effect, impedance, and acoustic reflection."
    )

    SPEED_OF_SOUND_AIR_20C = 343.0
    REFERENCE_INTENSITY = 1e-12
    REFERENCE_PRESSURE = 20e-6

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "speed of sound when frequency is 170 Hz and wavelength is 2 m",
            "wavelength when speed is 343 m/s and frequency is 440 Hz",
            "frequency when speed is 343 m/s and wavelength is 0.78 m",
            "period when frequency is 440 Hz",
            "angular frequency when frequency is 60 Hz",
            "decibel level when intensity ratio is 1000",
            "intensity ratio for 30 dB",
            "sound pressure level when pressure is 0.2 Pa",
            "pressure ratio for 40 dB",
            "beat frequency for 440 Hz and 445 Hz",
            "third harmonic of 110 Hz",
            "open pipe fundamental frequency length 0.5 m",
            "closed pipe fundamental frequency length 0.5 m",
            "Doppler observed frequency source 440 Hz source speed 30 m/s",
            "intensity at 10 m if intensity at 2 m is 1e-6",
            "acoustic impedance density 1.2 speed 343",
            "reflection coefficient impedance 400 and 500",
            "transmission coefficient impedance 400 and 500",
            "reverberation time volume 200 absorption 40",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        strong_terms = (
            "acoustics",
            "sound",
            "decibel",
            "db",
            "frequency",
            "wavelength",
            "period",
            "intensity",
            "sound pressure",
            "spl",
            "doppler",
            "beat",
            "harmonic",
            "resonance",
            "standing wave",
            "open pipe",
            "closed pipe",
            "acoustic impedance",
            "reflection coefficient",
            "transmission coefficient",
            "reverberation",
            "sabine",
        )

        unit_terms = (
            "hz",
            "khz",
            "m/s",
            "pa",
            "w/m2",
            "w/m^2",
        )

        if any(term in q for term in strong_terms):
            return 0.95

        if any(term in q for term in unit_terms):
            return 0.70

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "doppler"):
            return self._parse_doppler(raw, q).__dict__

        if self._mentions(q, "open pipe", "open tube"):
            return self._parse_pipe(raw, q, pipe_type="open_pipe").__dict__

        if self._mentions(q, "closed pipe", "closed tube"):
            return self._parse_pipe(raw, q, pipe_type="closed_pipe").__dict__

        if self._mentions(q, "beat", "beats", "beat frequency"):
            f1, f2 = self._extract_two_numbers(q)
            return AcousticsProblem(
                kind="beat_frequency",
                raw_query=raw,
                data={"f1": f1, "f2": f2},
            ).__dict__

        if self._mentions(q, "harmonic"):
            harmonic = self._extract_ordinal_or_number(q, default=2)
            frequency = self._extract_number_after(q, ("fundamental", "frequency", "base", "is", "="))
            return AcousticsProblem(
                kind="harmonic_frequency",
                raw_query=raw,
                data={"harmonic": harmonic, "fundamental_frequency": frequency},
            ).__dict__

        if self._mentions(q, "sound pressure level", "spl"):
            pressure = self._extract_number_after(q, ("pressure", "p", "is", "="))
            return AcousticsProblem(
                kind="sound_pressure_level",
                raw_query=raw,
                data={"pressure": pressure},
            ).__dict__

        if self._mentions(q, "pressure ratio") and self._mentions(q, "db", "decibel"):
            db = self._extract_number_near_db(q)
            return AcousticsProblem(
                kind="pressure_ratio",
                raw_query=raw,
                data={"db": db},
            ).__dict__

        if self._mentions(q, "decibel level") or (
            self._mentions(q, "decibel", "db")
            and self._mentions(q, "intensity ratio")
            and not re.search(r"\bfor\b.*\bdb\b", q)
        ):
            ratio = self._extract_number_after(q, ("ratio", "of", "is", "="))
            return AcousticsProblem(
                kind="decibel_level",
                raw_query=raw,
                data={"ratio": ratio},
            ).__dict__

        if self._mentions(q, "intensity ratio") and self._mentions(q, "db", "decibel"):
            db = self._extract_number_near_db(q)
            return AcousticsProblem(
                kind="intensity_ratio",
                raw_query=raw,
                data={"db": db},
            ).__dict__

        if self._mentions(q, "inverse square", "inverse-square") or (
            self._mentions(q, "intensity")
            and self._mentions(q, "distance", "meter", "m")
            and self._count_numbers(q) >= 3
        ):
            numbers = self._extract_numbers(q)
            return AcousticsProblem(
                kind="inverse_square_intensity",
                raw_query=raw,
                data={"intensity_1": numbers[0], "distance_1": numbers[1], "distance_2": numbers[2]},
            ).__dict__

        if self._mentions(q, "transmission coefficient", "transmission"):
            z1, z2 = self._extract_two_numbers(q)
            return AcousticsProblem(
                kind="transmission_coefficient",
                raw_query=raw,
                data={"z1": z1, "z2": z2},
            ).__dict__

        if self._mentions(q, "reverberation", "sabine", "reverb"):
            volume = self._extract_number_after(q, ("volume", "room volume", "v", "is", "="))
            absorption = self._extract_number_after(q, ("absorption", "absorption area", "a", "is", "="))
            return AcousticsProblem(
                kind="reverberation_time",
                raw_query=raw,
                data={"volume": volume, "absorption": absorption},
            ).__dict__

        if self._mentions(q, "reflection coefficient", "reflection"):
            z1, z2 = self._extract_two_numbers(q)
            return AcousticsProblem(
                kind="reflection_coefficient",
                raw_query=raw,
                data={"z1": z1, "z2": z2},
            ).__dict__

        if self._mentions(q, "acoustic impedance", "impedance"):
            density = self._extract_number_after(q, ("density", "rho", "is", "="))
            speed = self._extract_number_after(q, ("speed", "velocity", "v", "is", "="))
            return AcousticsProblem(
                kind="acoustic_impedance",
                raw_query=raw,
                data={"density": density, "speed": speed},
            ).__dict__

        if self._mentions(q, "angular frequency", "omega"):
            frequency = self._extract_number_after(q, ("frequency", "freq", "f", "is", "="))
            return AcousticsProblem(
                kind="angular_frequency",
                raw_query=raw,
                data={"frequency": frequency},
            ).__dict__

        if self._mentions(q, "period", "time period"):
            frequency = self._extract_number_after(q, ("frequency", "freq", "f", "is", "="))
            return AcousticsProblem(
                kind="period_from_frequency",
                raw_query=raw,
                data={"frequency": frequency},
            ).__dict__

        if self._mentions(q, "speed of sound") or q.startswith("speed"):
            frequency = self._extract_number_after(q, ("frequency", "freq", "f", "is", "="))
            wavelength = self._extract_number_after(q, ("wavelength", "lambda", "λ", "is", "="))
            return AcousticsProblem(
                kind="speed_from_frequency_wavelength",
                raw_query=raw,
                data={"frequency": frequency, "wavelength": wavelength},
            ).__dict__

        if self._mentions(q, "wavelength") and self._mentions(q, "frequency"):
            speed = self._extract_number_after(q, ("speed", "velocity", "v", "is", "="))
            frequency = self._extract_number_after(q, ("frequency", "freq", "f", "is", "="))
            return AcousticsProblem(
                kind="wavelength_from_speed_frequency",
                raw_query=raw,
                data={"speed": speed, "frequency": frequency},
            ).__dict__

        if self._mentions(q, "frequency") and self._mentions(q, "wavelength"):
            speed = self._extract_number_after(q, ("speed", "velocity", "v", "is", "="))
            wavelength = self._extract_number_after(q, ("wavelength", "lambda", "λ", "is", "="))
            return AcousticsProblem(
                kind="frequency_from_speed_wavelength",
                raw_query=raw,
                data={"speed": speed, "wavelength": wavelength},
            ).__dict__

        raise ValueError("Could not parse acoustics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "speed_from_frequency_wavelength": self._solve_speed,
            "frequency_from_speed_wavelength": self._solve_frequency,
            "wavelength_from_speed_frequency": self._solve_wavelength,
            "period_from_frequency": self._solve_period,
            "angular_frequency": self._solve_angular_frequency,
            "decibel_level": self._solve_decibel_level,
            "intensity_ratio": self._solve_intensity_ratio,
            "sound_pressure_level": self._solve_sound_pressure_level,
            "pressure_ratio": self._solve_pressure_ratio,
            "beat_frequency": self._solve_beat_frequency,
            "harmonic_frequency": self._solve_harmonic_frequency,
            "open_pipe": self._solve_open_pipe,
            "closed_pipe": self._solve_closed_pipe,
            "doppler_effect": self._solve_doppler,
            "inverse_square_intensity": self._solve_inverse_square_intensity,
            "acoustic_impedance": self._solve_acoustic_impedance,
            "reflection_coefficient": self._solve_reflection_coefficient,
            "transmission_coefficient": self._solve_transmission_coefficient,
            "reverberation_time": self._solve_reverberation_time,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown acoustics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AcousticsAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "speed_from_frequency_wavelength":
                expected = p.data["frequency"] * p.data["wavelength"]
                ok = self._close(result["speed"], expected)

            elif p.kind == "frequency_from_speed_wavelength":
                expected = p.data["speed"] / p.data["wavelength"]
                ok = self._close(result["frequency"], expected)

            elif p.kind == "wavelength_from_speed_frequency":
                expected = p.data["speed"] / p.data["frequency"]
                ok = self._close(result["wavelength"], expected)

            elif p.kind == "period_from_frequency":
                expected = 1 / p.data["frequency"]
                ok = self._close(result["period"], expected)

            elif p.kind == "angular_frequency":
                expected = 2 * math.pi * p.data["frequency"]
                ok = self._close(result["angular_frequency"], expected)

            elif p.kind == "decibel_level":
                expected = 10 * math.log10(p.data["ratio"])
                ok = self._close(result["decibels"], expected)

            elif p.kind == "intensity_ratio":
                expected = 10 ** (p.data["db"] / 10)
                ok = self._close(result["ratio"], expected)

            elif p.kind == "sound_pressure_level":
                expected = 20 * math.log10(p.data["pressure"] / self.REFERENCE_PRESSURE)
                ok = self._close(result["sound_pressure_level"], expected)

            elif p.kind == "pressure_ratio":
                expected = 10 ** (p.data["db"] / 20)
                ok = self._close(result["ratio"], expected)

            elif p.kind == "beat_frequency":
                expected = abs(p.data["f2"] - p.data["f1"])
                ok = self._close(result["beat_frequency"], expected)

            elif p.kind == "harmonic_frequency":
                expected = p.data["harmonic"] * p.data["fundamental_frequency"]
                ok = self._close(result["frequency"], expected)

            elif p.kind == "open_pipe":
                expected = p.data["harmonic"] * p.data["speed"] / (2 * p.data["length"])
                ok = self._close(result["frequency"], expected)

            elif p.kind == "closed_pipe":
                expected = p.data["harmonic"] * p.data["speed"] / (4 * p.data["length"])
                ok = self._close(result["frequency"], expected)

            elif p.kind == "doppler_effect":
                expected = self._doppler_observed_frequency(**p.data)
                ok = self._close(result["observed_frequency"], expected)

            elif p.kind == "inverse_square_intensity":
                expected = p.data["intensity_1"] * (p.data["distance_1"] / p.data["distance_2"]) ** 2
                ok = self._close(result["intensity_2"], expected)

            elif p.kind == "acoustic_impedance":
                expected = p.data["density"] * p.data["speed"]
                ok = self._close(result["impedance"], expected)

            elif p.kind == "reflection_coefficient":
                z1 = p.data["z1"]
                z2 = p.data["z2"]
                expected = ((z2 - z1) / (z2 + z1)) ** 2
                ok = self._close(result["intensity_reflection_coefficient"], expected)

            elif p.kind == "transmission_coefficient":
                z1 = p.data["z1"]
                z2 = p.data["z2"]
                expected = (4 * z1 * z2) / ((z1 + z2) ** 2)
                ok = self._close(result["intensity_transmission_coefficient"], expected)

            elif p.kind == "reverberation_time":
                expected = 0.161 * p.data["volume"] / p.data["absorption"]
                ok = self._close(result["reverberation_time"], expected)

            else:
                return False, 0.0

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AcousticsAnswer):
            return f"Acoustics result: {answer}"

        lines = [
            "Acoustics Mathematics Expert Decision",
            "-------------------------------------",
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

    def _solve_speed(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        frequency = self._positive(p.data["frequency"], "frequency")
        wavelength = self._positive(p.data["wavelength"], "wavelength")
        speed = frequency * wavelength

        answer = AcousticsAnswer(
            topic="wave_speed",
            conclusion="Applied the acoustic wave speed relation v = fλ.",
            result={"speed": speed, "unit": "m/s"},
            assumptions=["Frequency is in hertz.", "Wavelength is in meters."],
            checks=[f"v = {frequency} * {wavelength} = {speed}"],
            confidence=0.99,
            next_steps=["Ask for wavelength, frequency, period, or angular frequency."],
        )

        return answer, [Step("Use wave speed formula", f"v = fλ = {frequency} * {wavelength} = {speed}")]

    def _solve_frequency(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        speed = self._positive(p.data["speed"], "speed")
        wavelength = self._positive(p.data["wavelength"], "wavelength")
        frequency = speed / wavelength

        answer = AcousticsAnswer(
            topic="frequency",
            conclusion="Rearranged v = fλ to solve for frequency.",
            result={"frequency": frequency, "unit": "Hz"},
            assumptions=["Speed is in m/s.", "Wavelength is in meters."],
            checks=[f"f = {speed} / {wavelength} = {frequency}"],
            confidence=0.99,
            next_steps=["Ask for period using T = 1/f."],
        )

        return answer, [Step("Solve for frequency", f"f = v/λ = {speed}/{wavelength} = {frequency}")]

    def _solve_wavelength(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        speed = self._positive(p.data["speed"], "speed")
        frequency = self._positive(p.data["frequency"], "frequency")
        wavelength = speed / frequency

        answer = AcousticsAnswer(
            topic="wavelength",
            conclusion="Rearranged v = fλ to solve for wavelength.",
            result={"wavelength": wavelength, "unit": "m"},
            assumptions=["Speed is in m/s.", "Frequency is in hertz."],
            checks=[f"λ = {speed} / {frequency} = {wavelength}"],
            confidence=0.99,
            next_steps=["Ask for period or angular frequency."],
        )

        return answer, [Step("Solve for wavelength", f"λ = v/f = {speed}/{frequency} = {wavelength}")]

    def _solve_period(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        frequency = self._positive(p.data["frequency"], "frequency")
        period = 1 / frequency

        answer = AcousticsAnswer(
            topic="period",
            conclusion="Used T = 1/f.",
            result={"period": period, "unit": "s"},
            assumptions=["Frequency is in hertz."],
            checks=[f"T = 1/{frequency} = {period}"],
            confidence=0.99,
            next_steps=["Ask for angular frequency using ω = 2πf."],
        )

        return answer, [Step("Use period formula", f"T = 1/f = 1/{frequency} = {period}")]

    def _solve_angular_frequency(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        frequency = self._positive(p.data["frequency"], "frequency")
        omega = 2 * math.pi * frequency

        answer = AcousticsAnswer(
            topic="angular_frequency",
            conclusion="Used ω = 2πf.",
            result={"angular_frequency": omega, "unit": "rad/s"},
            assumptions=["Frequency is in hertz."],
            checks=[f"ω = 2π({frequency}) = {omega}"],
            confidence=0.99,
            next_steps=["Ask for period or wave speed."],
        )

        return answer, [Step("Use angular frequency formula", f"ω = 2πf = 2π({frequency}) = {omega}")]

    def _solve_decibel_level(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        ratio = self._positive(p.data["ratio"], "intensity ratio")
        db = 10 * math.log10(ratio)

        answer = AcousticsAnswer(
            topic="decibel_intensity_level",
            conclusion="Used β = 10 log10(I/I0).",
            result={"decibels": db, "unit": "dB"},
            assumptions=["Ratio means I/I0.", "Reference intensity is consistent."],
            checks=[f"β = 10 log10({ratio}) = {db}"],
            confidence=0.98,
            next_steps=["Ask for intensity ratio from decibels."],
        )

        return answer, [Step("Apply decibel intensity formula", f"β = 10 log10(I/I0) = {db}")]

    def _solve_intensity_ratio(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        db = p.data["db"]
        ratio = 10 ** (db / 10)

        answer = AcousticsAnswer(
            topic="intensity_ratio",
            conclusion="Inverted β = 10 log10(I/I0).",
            result={"ratio": ratio},
            assumptions=["Decibels use the same reference intensity I0."],
            checks=[f"I/I0 = 10^({db}/10) = {ratio}"],
            confidence=0.98,
            next_steps=["Ask for absolute intensity using I0 = 1e-12 W/m²."],
        )

        return answer, [Step("Invert decibel intensity formula", f"I/I0 = 10^(β/10) = {ratio}")]

    def _solve_sound_pressure_level(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        pressure = self._positive(p.data["pressure"], "pressure")
        spl = 20 * math.log10(pressure / self.REFERENCE_PRESSURE)

        answer = AcousticsAnswer(
            topic="sound_pressure_level",
            conclusion="Used Lp = 20 log10(p/p0).",
            result={"sound_pressure_level": spl, "unit": "dB SPL"},
            assumptions=["Reference pressure p0 = 20 µPa in air."],
            checks=[f"Lp = 20 log10({pressure}/{self.REFERENCE_PRESSURE}) = {spl}"],
            confidence=0.98,
            next_steps=["Ask for pressure ratio or pressure from SPL."],
        )

        return answer, [Step("Apply SPL formula", f"Lp = 20 log10(p/p0) = {spl}")]

    def _solve_pressure_ratio(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        db = p.data["db"]
        ratio = 10 ** (db / 20)

        answer = AcousticsAnswer(
            topic="pressure_ratio",
            conclusion="Inverted Lp = 20 log10(p/p0).",
            result={"ratio": ratio},
            assumptions=["Decibels refer to pressure amplitude ratio."],
            checks=[f"p/p0 = 10^({db}/20) = {ratio}"],
            confidence=0.98,
            next_steps=["Ask for actual pressure using p0 = 20 µPa."],
        )

        return answer, [Step("Invert pressure decibel formula", f"p/p0 = 10^(Lp/20) = {ratio}")]

    def _solve_beat_frequency(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        f1 = self._positive(p.data["f1"], "first frequency")
        f2 = self._positive(p.data["f2"], "second frequency")
        beat = abs(f2 - f1)

        answer = AcousticsAnswer(
            topic="beat_frequency",
            conclusion="Beat frequency equals the absolute difference between two frequencies.",
            result={"beat_frequency": beat, "unit": "Hz"},
            assumptions=["Both frequencies are in hertz."],
            checks=[f"f_beat = |{f2} - {f1}| = {beat}"],
            confidence=0.99,
            next_steps=["Ask for interference or resonance analysis."],
        )

        return answer, [Step("Compute beat frequency", f"fbeat = |f2 - f1| = {beat}")]

    def _solve_harmonic_frequency(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        harmonic = int(self._positive(p.data["harmonic"], "harmonic number"))
        fundamental = self._positive(p.data["fundamental_frequency"], "fundamental frequency")
        frequency = harmonic * fundamental

        answer = AcousticsAnswer(
            topic="harmonic_frequency",
            conclusion=f"Computed the {harmonic} harmonic frequency.",
            result={"harmonic": harmonic, "frequency": frequency, "unit": "Hz"},
            assumptions=["Ideal harmonic series.", "Harmonic number is a positive integer."],
            checks=[f"f_n = n f_1 = {harmonic} * {fundamental} = {frequency}"],
            confidence=0.98,
            next_steps=["Ask for open-pipe or closed-pipe resonance."],
        )

        return answer, [Step("Use harmonic relation", f"fn = n f1 = {frequency}")]

    def _solve_open_pipe(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        length = self._positive(p.data["length"], "pipe length")
        speed = self._positive(p.data.get("speed", self.SPEED_OF_SOUND_AIR_20C), "sound speed")
        harmonic = int(self._positive(p.data.get("harmonic", 1), "harmonic number"))
        frequency = harmonic * speed / (2 * length)

        answer = AcousticsAnswer(
            topic="open_pipe_resonance",
            conclusion="Used open-open pipe resonance formula f_n = n v / (2L).",
            result={"pipe": "open", "harmonic": harmonic, "frequency": frequency, "unit": "Hz"},
            assumptions=["Both ends open.", "Ideal pipe.", "End correction ignored unless specified."],
            checks=[f"f_n = {harmonic} * {speed} / (2 * {length}) = {frequency}"],
            confidence=0.96,
            next_steps=["Ask for end correction or closed-pipe comparison."],
        )

        return answer, [Step("Apply open-pipe resonance", f"fn = n v/(2L) = {frequency}")]

    def _solve_closed_pipe(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        length = self._positive(p.data["length"], "pipe length")
        speed = self._positive(p.data.get("speed", self.SPEED_OF_SOUND_AIR_20C), "sound speed")
        harmonic = int(self._positive(p.data.get("harmonic", 1), "harmonic number"))

        if harmonic % 2 == 0:
            raise ValueError("Closed pipe resonance supports odd harmonics only: 1, 3, 5, ...")

        frequency = harmonic * speed / (4 * length)

        answer = AcousticsAnswer(
            topic="closed_pipe_resonance",
            conclusion="Used closed-open pipe resonance formula f_n = n v / (4L) for odd n.",
            result={"pipe": "closed", "harmonic": harmonic, "frequency": frequency, "unit": "Hz"},
            assumptions=["One end closed, one end open.", "Only odd harmonics are valid.", "End correction ignored."],
            checks=[f"f_n = {harmonic} * {speed} / (4 * {length}) = {frequency}"],
            confidence=0.96,
            next_steps=["Ask for the next odd harmonic or open-pipe comparison."],
        )

        return answer, [Step("Apply closed-pipe resonance", f"fn = n v/(4L), odd n only = {frequency}")]

    def _solve_doppler(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        observed = self._doppler_observed_frequency(**p.data)

        answer = AcousticsAnswer(
            topic="doppler_effect",
            conclusion="Computed observed frequency using the one-dimensional Doppler equation.",
            result={"observed_frequency": observed, "unit": "Hz"},
            assumptions=[
                "Medium is still air unless stated.",
                "Positive observer speed means moving toward source.",
                "Positive source speed means moving toward observer.",
            ],
            checks=[f"Observed frequency = {observed} Hz"],
            confidence=0.94,
            next_steps=["Specify approach/recede direction for more precise sign handling."],
        )

        return answer, [Step("Apply Doppler relation", f"f' = f(v + vo)/(v - vs) = {observed}")]

    def _solve_inverse_square_intensity(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        intensity_1 = self._positive(p.data["intensity_1"], "initial intensity")
        distance_1 = self._positive(p.data["distance_1"], "initial distance")
        distance_2 = self._positive(p.data["distance_2"], "final distance")
        intensity_2 = intensity_1 * (distance_1 / distance_2) ** 2

        answer = AcousticsAnswer(
            topic="inverse_square_intensity",
            conclusion="Used inverse-square spreading I2 = I1(r1/r2)^2.",
            result={"intensity_2": intensity_2, "unit": "W/m²"},
            assumptions=["Point source.", "Free-field propagation.", "No absorption or reflections."],
            checks=[f"I2 = {intensity_1} * ({distance_1}/{distance_2})² = {intensity_2}"],
            confidence=0.96,
            next_steps=["Ask for decibel drop with distance."],
        )

        return answer, [Step("Apply inverse-square law", f"I2 = I1(r1/r2)^2 = {intensity_2}")]

    def _solve_acoustic_impedance(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        density = self._positive(p.data["density"], "density")
        speed = self._positive(p.data["speed"], "sound speed")
        impedance = density * speed

        answer = AcousticsAnswer(
            topic="acoustic_impedance",
            conclusion="Computed characteristic acoustic impedance Z = ρc.",
            result={"impedance": impedance, "unit": "Rayl"},
            assumptions=["Plane wave approximation.", "Medium is homogeneous."],
            checks=[f"Z = {density} * {speed} = {impedance}"],
            confidence=0.97,
            next_steps=["Ask for reflection coefficient between two impedances."],
        )

        return answer, [Step("Compute acoustic impedance", f"Z = ρc = {impedance}")]

    def _solve_reflection_coefficient(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        z1 = self._positive(p.data["z1"], "first impedance")
        z2 = self._positive(p.data["z2"], "second impedance")
        pressure_reflection = (z2 - z1) / (z2 + z1)
        intensity_reflection = pressure_reflection**2

        answer = AcousticsAnswer(
            topic="reflection_coefficient",
            conclusion="Computed pressure and intensity reflection coefficients.",
            result={
                "pressure_reflection_coefficient": pressure_reflection,
                "intensity_reflection_coefficient": intensity_reflection,
            },
            assumptions=["Normal incidence.", "Plane wave.", "Lossless boundary approximation."],
            checks=[
                f"R_p = ({z2} - {z1}) / ({z2} + {z1}) = {pressure_reflection}",
                f"R_I = R_p² = {intensity_reflection}",
            ],
            confidence=0.96,
            next_steps=["Ask for transmission coefficient."],
        )

        return answer, [Step("Compute reflection", f"Rp = (Z2-Z1)/(Z2+Z1), RI = Rp² = {intensity_reflection}")]

    def _solve_transmission_coefficient(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        z1 = self._positive(p.data["z1"], "first impedance")
        z2 = self._positive(p.data["z2"], "second impedance")
        pressure_transmission = 2 * z2 / (z1 + z2)
        intensity_transmission = (4 * z1 * z2) / ((z1 + z2) ** 2)

        answer = AcousticsAnswer(
            topic="transmission_coefficient",
            conclusion="Computed pressure and intensity transmission coefficients.",
            result={
                "pressure_transmission_coefficient": pressure_transmission,
                "intensity_transmission_coefficient": intensity_transmission,
            },
            assumptions=["Normal incidence.", "Plane wave.", "Lossless boundary approximation."],
            checks=[
                f"T_p = 2Z2/(Z1+Z2) = {pressure_transmission}",
                f"T_I = 4Z1Z2/(Z1+Z2)^2 = {intensity_transmission}",
            ],
            confidence=0.96,
            next_steps=["Ask for reflection coefficient or impedance matching."],
        )

        return answer, [Step("Compute transmission", f"Tp = 2Z2/(Z1+Z2), TI = 4Z1Z2/(Z1+Z2)^2 = {intensity_transmission}")]

    def _solve_reverberation_time(self, p: AcousticsProblem) -> tuple[AcousticsAnswer, list[Step]]:
        volume = self._positive(p.data["volume"], "room volume")
        absorption = self._positive(p.data["absorption"], "total absorption area")
        reverberation_time = 0.161 * volume / absorption

        answer = AcousticsAnswer(
            topic="reverberation_basics",
            conclusion="Applied the Sabine reverberation-time approximation.",
            result={"reverberation_time": reverberation_time, "unit": "s"},
            assumptions=["Volume is measured in cubic meters.", "Absorption is the total absorption area in sabins."],
            checks=[f"T60 = 0.161 * {volume} / {absorption} = {reverberation_time}"],
            confidence=0.93,
            next_steps=["Ask for absorption coefficient changes or room-treatment effects."],
        )

        return answer, [Step("Apply Sabine formula", f"T60 = 0.161V/A = {reverberation_time}")]

    def _parse_pipe(self, raw: str, q: str, pipe_type: str) -> AcousticsProblem:
        length = self._extract_number_after(q, ("length", "l", "pipe", "is", "="))
        speed = self._extract_number_after_optional(q, ("speed", "velocity", "v", "sound speed", "is", "="))
        harmonic = self._extract_ordinal_or_number(q, default=1)

        return AcousticsProblem(
            kind=pipe_type,
            raw_query=raw,
            data={
                "length": length,
                "speed": speed if speed is not None else self.SPEED_OF_SOUND_AIR_20C,
                "harmonic": harmonic,
            },
        )

    def _parse_doppler(self, raw: str, q: str) -> AcousticsProblem:
        source_frequency = self._extract_number_after(q, ("source frequency", "frequency", "f", "is", "="))
        sound_speed = self._extract_number_after_optional(q, ("sound speed", "speed of sound", "v", "is", "="))
        observer_speed = self._extract_number_after_optional(q, ("observer speed", "observer", "vo", "is", "="))
        source_speed = self._extract_number_after_optional(q, ("source speed", "source", "vs", "is", "="))

        return AcousticsProblem(
            kind="doppler_effect",
            raw_query=raw,
            data={
                "source_frequency": source_frequency,
                "sound_speed": sound_speed if sound_speed is not None else self.SPEED_OF_SOUND_AIR_20C,
                "observer_speed": observer_speed if observer_speed is not None else 0.0,
                "source_speed": source_speed if source_speed is not None else 0.0,
            },
        )

    @staticmethod
    def _doppler_observed_frequency(
        source_frequency: float,
        sound_speed: float,
        observer_speed: float = 0.0,
        source_speed: float = 0.0,
    ) -> float:
        denominator = sound_speed - source_speed
        if denominator == 0:
            raise ZeroDivisionError("Doppler denominator cannot be zero.")
        return source_frequency * (sound_speed + observer_speed) / denominator

    def _coerce(self, problem: dict[str, Any]) -> AcousticsProblem:
        if isinstance(problem, AcousticsProblem):
            return problem
        return AcousticsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("λ", " lambda ").split())

    @staticmethod
    def _mentions(query: str, *terms: str) -> bool:
        return any(term in query for term in terms)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    def _extract_two_numbers(self, query: str) -> tuple[float, float]:
        numbers = self._extract_numbers(query)
        if len(numbers) < 2:
            raise ValueError("Expected at least two numeric values.")
        return numbers[0], numbers[1]

    def _count_numbers(self, query: str) -> int:
        return len(self._extract_numbers(query))

    def _extract_number_after_optional(self, query: str, anchors: tuple[str, ...]) -> float | None:
        for anchor in anchors:
            escaped = re.escape(anchor)
            patterns = [
                rf"{escaped}\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)",
                rf"(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*{escaped}",
            ]
            for pattern in patterns:
                match = re.search(pattern, query)
                if match:
                    return float(match.group(1))

        return None

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...]) -> float:
        for anchor in anchors:
            escaped = re.escape(anchor)
            patterns = [
                rf"{escaped}\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)",
                rf"(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*{escaped}",
            ]
            for pattern in patterns:
                match = re.search(pattern, query)
                if match:
                    return float(match.group(1))

        numbers = re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)
        if numbers:
            return float(numbers[0])

        raise ValueError("Could not find a numeric value in the acoustics query.")

    @staticmethod
    def _extract_number_near_db(query: str) -> float:
        patterns = [
            r"(-?\d+(?:\.\d+)?)\s*(?:db|decibel)",
            r"(?:db|decibel)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
        ]

        for pattern in patterns:
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        numbers = re.findall(r"-?\d+(?:\.\d+)?", query)
        if numbers:
            return float(numbers[0])

        raise ValueError("Could not find a decibel value.")

    @staticmethod
    def _extract_ordinal_or_number(query: str, default: int = 1) -> int:
        ordinal_map = {
            "first": 1,
            "second": 2,
            "third": 3,
            "fourth": 4,
            "fifth": 5,
            "sixth": 6,
            "seventh": 7,
            "eighth": 8,
            "ninth": 9,
            "tenth": 10,
        }

        for word, value in ordinal_map.items():
            if word in query:
                return value

        match = re.search(r"\b(\d+)(?:st|nd|rd|th)?\s+harmonic\b", query)
        if match:
            return int(match.group(1))

        return default

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _close(a: float, b: float) -> bool:
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)