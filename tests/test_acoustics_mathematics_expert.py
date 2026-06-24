"""Tests for the acoustics mathematics expert."""

from __future__ import annotations

import math

from math_agent.expert import AcousticsMathematicsExpert


def test_speed_from_frequency_and_wavelength() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("speed of sound when frequency is 170 Hz and wavelength is 2 m")
    assert result.ok
    assert math.isclose(result.answer.result["speed"], 340.0, rel_tol=1e-9)
    assert result.verified


def test_wavelength_from_speed_and_frequency() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("wavelength when speed is 340 m/s and frequency is 170 Hz")
    assert result.ok
    assert math.isclose(result.answer.result["wavelength"], 2.0, rel_tol=1e-9)
    assert result.verified


def test_period_from_frequency() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("period when frequency is 440 Hz")
    assert result.ok
    assert math.isclose(result.answer.result["period"], 1 / 440, rel_tol=1e-9)
    assert result.verified


def test_decibel_level() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("decibel level when intensity ratio is 1000")
    assert result.ok
    assert math.isclose(result.answer.result["decibels"], 30.0, rel_tol=1e-9)
    assert result.verified


def test_intensity_ratio() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("intensity ratio for 30 dB")
    assert result.ok
    assert math.isclose(result.answer.result["ratio"], 1000.0, rel_tol=1e-9)
    assert result.verified


def test_sound_pressure_level() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("sound pressure level when pressure is 0.2 Pa")
    assert result.ok
    assert math.isclose(result.answer.result["sound_pressure_level"], 80.0, rel_tol=1e-9)
    assert result.verified


def test_beat_frequency() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("beat frequency for 440 Hz and 445 Hz")
    assert result.ok
    assert result.answer.result["beat_frequency"] == 5.0
    assert result.verified


def test_open_pipe() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("open pipe fundamental frequency length 0.5 m")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 343.0, rel_tol=1e-9)
    assert result.verified


def test_closed_pipe() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("closed pipe fundamental frequency length 0.5 m")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 171.5, rel_tol=1e-9)
    assert result.verified


def test_acoustic_impedance() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("acoustic impedance density 1.2 speed 343")
    assert result.ok
    assert math.isclose(result.answer.result["impedance"], 411.6, rel_tol=1e-9)
    assert result.verified


def test_reflection_coefficient() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("reflection coefficient impedance 400 and 500")
    assert result.ok
    expected = ((500 - 400) / (500 + 400)) ** 2
    assert math.isclose(result.answer.result["intensity_reflection_coefficient"], expected, rel_tol=1e-9)
    assert result.verified


def test_transmission_coefficient() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("transmission coefficient impedance 400 and 500")
    assert result.ok
    expected = (4 * 400 * 500) / ((400 + 500) ** 2)
    assert math.isclose(result.answer.result["intensity_transmission_coefficient"], expected, rel_tol=1e-9)
    assert result.verified


def test_reverberation_time() -> None:
    expert = AcousticsMathematicsExpert()
    result = expert.run("reverberation time volume 200 absorption 40")
    assert result.ok
    assert math.isclose(result.answer.result["reverberation_time"], 0.161 * 200 / 40, rel_tol=1e-9)
    assert result.verified


def test_examples() -> None:
    expert = AcousticsMathematicsExpert()
    for query in expert.examples():
        assert expert.run(query).ok
