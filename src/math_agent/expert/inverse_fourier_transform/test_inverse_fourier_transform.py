import math

from math_agent.expert.inverse_fourier_transform.expert import InverseFourierTransformExpert


def test_define_inverse_fourier_transform():
    expert = InverseFourierTransformExpert()
    result = expert.run("define inverse fourier transform")
    assert result.ok
    assert "definition" in result.answer.result


def test_idft_1d():
    expert = InverseFourierTransformExpert()
    result = expert.run("idft sequence 1 1 1 1")
    assert result.ok
    assert result.answer.result["sequence"] == [1.0, 0.0, 0.0, 0.0]


def test_ifft_1d():
    expert = InverseFourierTransformExpert()
    result = expert.run("ifft sequence 1 1 1 1")
    assert result.ok
    assert result.answer.result["sequence"] == [1.0, 0.0, 0.0, 0.0]


def test_idft_2d():
    expert = InverseFourierTransformExpert()
    result = expert.run("idft2d matrix 1 0; 0 0")
    assert result.ok
    assert result.answer.result["matrix"] == [[0.25, 0.25], [0.25, 0.25]]


def test_inverse_frequency_numerical():
    expert = InverseFourierTransformExpert()
    result = expert.run("inverse transform frequency frequencies -1 0 1 real 0 1 0 imag 0 0 0 time 0")
    assert result.ok
    assert math.isclose(result.answer.result["real"], 1.0)
    assert math.isclose(result.answer.result["imag"], 0.0)


def test_inverse_angular_numerical():
    expert = InverseFourierTransformExpert()
    result = expert.run("inverse transform angular omegas -1 0 1 real 0 1 0 imag 0 0 0 time 0")
    assert result.ok
    assert math.isclose(result.answer.result["real"], 1 / (2 * math.pi))
    assert math.isclose(result.answer.result["imag"], 0.0)


def test_time_series_reconstruction():
    expert = InverseFourierTransformExpert()
    result = expert.run("time series reconstruction real 10 -2 -2 -2 imag 0 0 0 0")
    assert result.ok
    assert result.answer.result["sequence"] == [1.0, 3.0, 3.0, 3.0]


def test_conjugate_symmetry_check():
    expert = InverseFourierTransformExpert()
    result = expert.run("conjugate symmetry check real 1 2 3 2 imag 0 -1 0 1")
    assert result.ok
    assert result.answer.result["conjugate_symmetric"] is True


def test_fftshift():
    expert = InverseFourierTransformExpert()
    result = expert.run("fftshift sequence 0 1 2 3")
    assert result.ok
    assert result.answer.result["sequence"] == [2, 3, 0, 1]


def test_ifftshift():
    expert = InverseFourierTransformExpert()
    result = expert.run("ifftshift sequence 2 3 0 1")
    assert result.ok
    assert result.answer.result["sequence"] == [0, 1, 2, 3]


def test_frequency_bins():
    expert = InverseFourierTransformExpert()
    result = expert.run("frequency bins n 4 sample_rate 8")
    assert result.ok
    assert result.answer.result["bins"] == [0.0, 2.0, -4.0, -2.0]


def test_sample_times():
    expert = InverseFourierTransformExpert()
    result = expert.run("sample times n 4 sample_rate 8")
    assert result.ok
    assert result.answer.result["times"] == [0.0, 0.125, 0.25, 0.375]


def test_polar_to_complex():
    expert = InverseFourierTransformExpert()
    result = expert.run("polar to complex amplitudes 1 2 phases 0 1.5707963267948966")
    assert result.ok
    assert math.isclose(result.answer.result["real"][0], 1.0)
    assert math.isclose(result.answer.result["imag"][0], 0.0)
    assert math.isclose(result.answer.result["real"][1], 0.0, abs_tol=1e-12)
    assert math.isclose(result.answer.result["imag"][1], 2.0)


def test_cosine_synthesis():
    expert = InverseFourierTransformExpert()
    result = expert.run("cosine synthesis amplitudes 1 0.5 frequencies 1 2 phases 0 0 time 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["value"], -0.5)


def test_rectangular_spectrum_inverse():
    expert = InverseFourierTransformExpert()
    result = expert.run("rectangular spectrum inverse amplitude 1 bandwidth 2 time 0")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 4.0)


def test_gaussian_spectrum_inverse():
    expert = InverseFourierTransformExpert()
    result = expert.run("gaussian spectrum inverse amplitude 1 sigma 1 time 0")
    assert result.ok
    assert math.isclose(result.answer.result["value"], math.sqrt(2 * math.pi))


def test_lorentzian_spectrum_inverse():
    expert = InverseFourierTransformExpert()
    result = expert.run("lorentzian spectrum inverse amplitude 1 gamma 2 time 0")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 2 * math.pi)


def test_spectral_delta_inverse():
    expert = InverseFourierTransformExpert()
    result = expert.run("spectral delta amplitude 2 frequency 3 time 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["real"], 0.0, abs_tol=1e-12)
    assert math.isclose(result.answer.result["imag"], -2.0)


def test_symmetric_delta_inverse():
    expert = InverseFourierTransformExpert()
    result = expert.run("symmetric delta amplitude 2 frequency 3 time 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 0.0, abs_tol=1e-12)


def test_time_shift_phase_factor():
    expert = InverseFourierTransformExpert()
    result = expert.run("time shift phase factor frequency 2 shift 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["real"], -1.0)
    assert math.isclose(result.answer.result["imag"], 0.0, abs_tol=1e-12)


def test_frequency_shift_modulation_factor():
    expert = InverseFourierTransformExpert()
    result = expert.run("frequency shift modulation factor frequency 2 time 0.25")
    assert result.ok
    assert math.isclose(result.answer.result["real"], -1.0)
    assert math.isclose(result.answer.result["imag"], 0.0, abs_tol=1e-12)


def test_parseval_identity_check():
    expert = InverseFourierTransformExpert()
    result = expert.run("parseval check sequence 1 2 3 4")
    assert result.ok
    assert result.answer.result["matches"] is True


def test_dft_idft_round_trip_diagnostic():
    expert = InverseFourierTransformExpert()
    result = expert.run("dft idft round trip sequence 1 2 3 4")
    assert result.ok
    assert result.answer.result["max_error"] < 1e-12


def test_ifftshift_routed_before_ifft():
    expert = InverseFourierTransformExpert()
    parsed = expert.parse("ifftshift sequence 2 3 0 1")
    assert parsed["kind"] == "ifftshift"
