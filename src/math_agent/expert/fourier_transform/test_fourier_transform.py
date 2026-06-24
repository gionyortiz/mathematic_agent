"""Tests for FourierTransformExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FourierTransformExpert


@pytest.fixture()
def expert() -> FourierTransformExpert:
    return FourierTransformExpert()


def test_define_fourier_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("define fourier transform")
    assert result.ok
    assert "definition" in result.answer.result


def test_time_shift_phase(expert: FourierTransformExpert) -> None:
    result = expert.run("time shift phase frequency 50 shift 0.01")
    assert result.ok
    assert math.isclose(result.answer.result["phase_shift_radians"], -math.pi)


def test_time_scaling_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("time scaling transform scale 2")
    assert result.ok
    assert math.isclose(result.answer.result["magnitude_scale"], 0.5)


def test_time_reversal_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("time reversal transform omega 3")
    assert result.ok
    assert math.isclose(result.answer.result["mirrored_omega"], -3.0)


def test_modulation_shift(expert: FourierTransformExpert) -> None:
    result = expert.run("frequency shift modulation base 100 carrier 20")
    assert result.ok
    assert result.answer.result["sidebands"] == [80.0, 120.0]


def test_complex_modulation_shift(expert: FourierTransformExpert) -> None:
    result = expert.run("complex modulation shift center 80 mod 30")
    assert result.ok
    assert math.isclose(result.answer.result["shifted_frequency"], 110.0)


def test_gaussian_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("gaussian transform sigma 2 omega 1")
    assert result.ok
    expected = 2 * math.sqrt(2 * math.pi) * math.exp(-2)
    assert math.isclose(result.answer.result["transform_value"], expected)


def test_rect_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("rect transform amplitude 2 width 0.5 omega 0")
    assert result.ok
    assert math.isclose(result.answer.result["transform_value"], 1.0)


def test_tri_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("tri transform amplitude 1 width 0.5 omega 0")
    assert result.ok
    assert math.isclose(result.answer.result["transform_value"], 0.5)


def test_sinc_transform_inside_band(expert: FourierTransformExpert) -> None:
    result = expert.run("sinc transform amplitude 3 bandwidth 20 frequency 5")
    assert result.ok
    assert math.isclose(result.answer.result["transform_value"], 3.0)


def test_exponential_decay_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("exponential decay transform amplitude 2 alpha 3 omega 1")
    assert result.ok
    assert math.isclose(result.answer.result["real"], 0.6)


def test_derivative_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("derivative transform order 2 omega 4")
    assert result.ok
    assert math.isclose(result.answer.result["multiplier_magnitude"], 16.0)


def test_integration_transform(expert: FourierTransformExpert) -> None:
    result = expert.run("integration transform omega 5")
    assert result.ok
    assert math.isclose(result.answer.result["multiplier_magnitude"], 0.2)


def test_convolution_theorem_gain(expert: FourierTransformExpert) -> None:
    result = expert.run("convolution theorem gain gain1 2 gain2 3")
    assert result.ok
    assert math.isclose(result.answer.result["combined_gain"], 6.0)


def test_correlation_spectrum(expert: FourierTransformExpert) -> None:
    result = expert.run("correlation spectrum x_power 4 y_power 5")
    assert result.ok
    assert math.isclose(result.answer.result["peak_bound"], math.sqrt(20.0))


def test_parseval_transform_check(expert: FourierTransformExpert) -> None:
    result = expert.run("parseval transform check time_energy 20 freq_energy 20")
    assert result.ok
    assert result.answer.result["consistent"] is True


def test_inverse_single_tone(expert: FourierTransformExpert) -> None:
    result = expert.run("inverse single tone amplitude 3 frequency 5 phase 0.2 time 0.1")
    assert result.ok
    expected = 3 * math.cos(2 * math.pi * 5 * 0.1 + 0.2)
    assert math.isclose(result.answer.result["value"], expected)


def test_inverse_two_tone(expert: FourierTransformExpert) -> None:
    result = expert.run(
        "inverse two tone amplitude1 2 frequency1 10 phase1 0 amplitude2 1 frequency2 20 phase2 0.5 time 0.1"
    )
    assert result.ok


def test_dtft_frequency_from_omega(expert: FourierTransformExpert) -> None:
    result = expert.run("dtft frequency from omega omega 1.57 fs 1000")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 1.57 * 1000 / (2 * math.pi), rel_tol=1e-8)


def test_dtft_omega_from_frequency(expert: FourierTransformExpert) -> None:
    result = expert.run("omega from frequency frequency 50 fs 1000")
    assert result.ok
    assert math.isclose(result.answer.result["omega"], 2 * math.pi * 50 / 1000)


def test_ctft_frequency_from_omega(expert: FourierTransformExpert) -> None:
    result = expert.run("ctft frequency from omega omega 20")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 20 / (2 * math.pi))


def test_ctft_omega_from_frequency(expert: FourierTransformExpert) -> None:
    result = expert.run("ctft omega from frequency frequency 5")
    assert result.ok
    assert math.isclose(result.answer.result["omega"], 2 * math.pi * 5)


def test_frequency_resolution(expert: FourierTransformExpert) -> None:
    result = expert.run("frequency resolution observation_time 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["resolution"], 5.0)


def test_sampling_theorem_check(expert: FourierTransformExpert) -> None:
    result = expert.run("sampling theorem check max_frequency 300 sample_rate 1000")
    assert result.ok
    assert result.answer.result["satisfied"] is True


def test_aliasing_frequency(expert: FourierTransformExpert) -> None:
    result = expert.run("aliasing frequency input_frequency 1300 sample_rate 1000")
    assert result.ok
    assert math.isclose(result.answer.result["alias_frequency"], 300.0)


def test_phase_from_complex(expert: FourierTransformExpert) -> None:
    result = expert.run("phase from complex real 1 imag -1")
    assert result.ok
    assert math.isclose(result.answer.result["phase"], -math.pi / 4)


def test_magnitude_from_complex(expert: FourierTransformExpert) -> None:
    result = expert.run("magnitude from complex real 3 imag 4")
    assert result.ok
    assert math.isclose(result.answer.result["magnitude"], 5.0)


def test_complex_from_magnitude_phase(expert: FourierTransformExpert) -> None:
    result = expert.run("complex from magnitude phase magnitude 5 phase 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["real"], 5 * math.cos(0.5))


def test_group_delay_from_phase_slope(expert: FourierTransformExpert) -> None:
    result = expert.run("group delay from phase slope slope -0.02")
    assert result.ok
    assert math.isclose(result.answer.result["group_delay"], 0.02)


def test_gaussian_bandwidth_from_sigma(expert: FourierTransformExpert) -> None:
    result = expert.run("bandwidth from sigma sigma 2")
    assert result.ok
    assert math.isclose(result.answer.result["std_omega"], 0.5)


def test_energy_spectral_density_gaussian(expert: FourierTransformExpert) -> None:
    result = expert.run("energy spectral density at frequency amplitude 3 sigma 2 frequency 1")
    assert result.ok
    assert result.answer.result["esd"] >= 0.0


def test_white_noise_psd(expert: FourierTransformExpert) -> None:
    result = expert.run("power spectral density white noise level 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["psd"], 0.1)


def test_invalid_query_raises(expert: FourierTransformExpert) -> None:
    with pytest.raises(ValueError):
        expert.parse("unknown transform operation")
