"""Tests for FourierAnalysisExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FourierAnalysisExpert


@pytest.fixture()
def expert() -> FourierAnalysisExpert:
    return FourierAnalysisExpert()


def test_define_fourier_analysis(expert: FourierAnalysisExpert) -> None:
    result = expert.run("define fourier analysis")
    assert result.ok
    assert "definition" in result.answer.result


def test_fundamental_frequency(expert: FourierAnalysisExpert) -> None:
    result = expert.run("fundamental frequency period 0.02")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 50.0)


def test_cosine_coefficient(expert: FourierAnalysisExpert) -> None:
    result = expert.run("cosine coefficient amplitude 5 phase 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["coefficient"], 5 * math.cos(0.3))


def test_sine_coefficient(expert: FourierAnalysisExpert) -> None:
    result = expert.run("sine coefficient amplitude 5 phase 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["coefficient"], -5 * math.sin(0.3))


def test_dft_bin_frequency(expert: FourierAnalysisExpert) -> None:
    result = expert.run("dft bin frequency fs 1000 n 8 k 3")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 375.0)


def test_parseval_energy_check_true(expert: FourierAnalysisExpert) -> None:
    result = expert.run("parseval energy check signal 1 2 3 4 spectrum_real 10 -2 -2 -2 spectrum_imag 0 2 0 -2")
    assert result.ok
    assert result.answer.result["consistent"] is True


def test_angular_frequency_from_period(expert: FourierAnalysisExpert) -> None:
    result = expert.run("angular frequency period 0.02")
    assert result.ok
    assert math.isclose(result.answer.result["angular_frequency"], 2.0 * math.pi / 0.02)


def test_period_from_frequency(expert: FourierAnalysisExpert) -> None:
    result = expert.run("period from frequency frequency 50")
    assert result.ok
    assert math.isclose(result.answer.result["period"], 0.02)


def test_harmonic_frequency(expert: FourierAnalysisExpert) -> None:
    result = expert.run("harmonic frequency fundamental 50 harmonic 3")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 150.0)


def test_amplitude_phase_from_ab(expert: FourierAnalysisExpert) -> None:
    result = expert.run("amplitude phase from ab a 2 b -3")
    assert result.ok
    assert math.isclose(result.answer.result["amplitude"], math.hypot(2.0, -3.0))


def test_complex_coefficient_from_ab(expert: FourierAnalysisExpert) -> None:
    result = expert.run("complex coefficient from ab a 2 b -3")
    assert result.ok
    assert math.isclose(result.answer.result["real"], 1.0)
    assert math.isclose(result.answer.result["imag"], 1.5)


def test_ab_from_complex_coefficient(expert: FourierAnalysisExpert) -> None:
    result = expert.run("ab from complex coefficient real 1.5 imag -0.4")
    assert result.ok
    assert math.isclose(result.answer.result["a"], 3.0)
    assert math.isclose(result.answer.result["b"], 0.8)


def test_sinusoid_rms(expert: FourierAnalysisExpert) -> None:
    result = expert.run("sinusoid rms amplitude 10")
    assert result.ok
    assert math.isclose(result.answer.result["rms"], 10 / math.sqrt(2.0))


def test_dft_bin_angular_frequency(expert: FourierAnalysisExpert) -> None:
    result = expert.run("dft bin angular frequency fs 1000 n 8 k 3")
    assert result.ok
    assert math.isclose(result.answer.result["angular_frequency"], 2.0 * math.pi * 375.0)


def test_dft_resolution(expert: FourierAnalysisExpert) -> None:
    result = expert.run("dft resolution fs 1000 n 256")
    assert result.ok
    assert math.isclose(result.answer.result["resolution"], 1000.0 / 256.0)


def test_nyquist_frequency(expert: FourierAnalysisExpert) -> None:
    result = expert.run("nyquist frequency fs 1000")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 500.0)


def test_alias_frequency(expert: FourierAnalysisExpert) -> None:
    result = expert.run("alias frequency f 1300 fs 1000")
    assert result.ok
    assert math.isclose(result.answer.result["alias_frequency"], 300.0)


def test_zero_padding_resolution(expert: FourierAnalysisExpert) -> None:
    result = expert.run("zero padding resolution fs 1000 n 128 pad_n 512")
    assert result.ok
    assert math.isclose(result.answer.result["padded_resolution"], 1000.0 / 512.0)


def test_spectral_centroid(expert: FourierAnalysisExpert) -> None:
    result = expert.run("spectral centroid frequencies 100 200 300 magnitudes 1 2 1")
    assert result.ok
    assert math.isclose(result.answer.result["centroid"], 200.0)


def test_spectral_bandwidth(expert: FourierAnalysisExpert) -> None:
    result = expert.run("spectral bandwidth frequencies 100 200 300 magnitudes 1 2 1")
    assert result.ok
    assert math.isclose(result.answer.result["bandwidth"], math.sqrt(5000.0), rel_tol=1e-8)


def test_window_coherent_gain(expert: FourierAnalysisExpert) -> None:
    result = expert.run("window coherent gain coefficients 0.5 1 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["gain"], 2.0 / 3.0)


def test_leakage_cycles(expert: FourierAnalysisExpert) -> None:
    result = expert.run("leakage cycles frequency 60 fs 1000 n 128")
    assert result.ok
    assert result.answer.result["coherent"] is False


def test_linear_convolution_length(expert: FourierAnalysisExpert) -> None:
    result = expert.run("linear convolution length n 5 m 7")
    assert result.ok
    assert result.answer.result["length"] == 11


def test_circular_convolution_length(expert: FourierAnalysisExpert) -> None:
    result = expert.run("circular convolution length n 8")
    assert result.ok
    assert result.answer.result["length"] == 8


def test_fft_complexity_estimate(expert: FourierAnalysisExpert) -> None:
    result = expert.run("fft complexity estimate n 1024")
    assert result.ok
    assert math.isclose(result.answer.result["n_log2_n"], 1024 * 10.0)


def test_stft_frame_count(expert: FourierAnalysisExpert) -> None:
    result = expert.run("stft frame count signal_length 16000 frame_length 400 hop 160")
    assert result.ok
    assert result.answer.result["frames"] == 98


def test_phase_unwrap_step(expert: FourierAnalysisExpert) -> None:
    result = expert.run("phase unwrap step prev_phase 2.8 next_phase -2.9")
    assert result.ok
    assert math.isclose(result.answer.result["unwrapped_next"], 3.3831853071795863, rel_tol=1e-8)


def test_power_db(expert: FourierAnalysisExpert) -> None:
    result = expert.run("power db power 0.5 ref 1")
    assert result.ok
    assert math.isclose(result.answer.result["db"], -3.010299956639812)


def test_idft_reconstruction_error(expert: FourierAnalysisExpert) -> None:
    result = expert.run("idft reconstruction error original 1 2 3 reconstructed 1 2 3.001")
    assert result.ok
    assert math.isclose(result.answer.result["max_abs_error"], 0.001, rel_tol=1e-8)


def test_invalid_query(expert: FourierAnalysisExpert) -> None:
    result = expert.run("this is not a fourier question")
    assert result.ok is False