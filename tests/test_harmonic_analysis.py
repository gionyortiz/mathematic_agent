import math

from src.math_agent.expert.harmonic_analysis.expert import HarmonicAnalysisExpert


def test_define_harmonic_analysis():
    expert = HarmonicAnalysisExpert()
    result = expert.run("define harmonic analysis")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_fourier_transform():
    expert = HarmonicAnalysisExpert()
    result = expert.run("define fourier transform")
    assert result.ok
    assert "definition" in result.answer.result


def test_angular_frequency():
    expert = HarmonicAnalysisExpert()
    result = expert.run("angular frequency frequency 5")
    assert result.ok
    assert math.isclose(result.answer.result["omega"], 10 * math.pi)


def test_frequency_from_angular():
    expert = HarmonicAnalysisExpert()
    result = expert.run("frequency from angular omega 31.4159265359")
    assert result.ok
    assert math.isclose(result.answer.result["frequency"], 5, rel_tol=1e-8)


def test_period_frequency():
    expert = HarmonicAnalysisExpert()
    assert expert.run("period from frequency frequency 5").answer.result["period"] == 0.2
    assert expert.run("frequency from period period 0.2").answer.result["frequency"] == 5


def test_inner_product():
    expert = HarmonicAnalysisExpert()
    result = expert.run("inner product real a 1 2 3 b 4 5 6")
    assert result.ok
    assert result.answer.result["inner_product"] == 32


def test_l2_norm():
    expert = HarmonicAnalysisExpert()
    result = expert.run("l2 norm values 3 4")
    assert result.ok
    assert result.answer.result["norm"] == 5


def test_signal_energy_power():
    expert = HarmonicAnalysisExpert()
    energy = expert.run("signal energy values 1 2 3")
    power = expert.run("signal power values 1 2 3")
    assert energy.ok
    assert power.ok
    assert energy.answer.result["energy"] == 14
    assert math.isclose(power.answer.result["power"], 14 / 3)


def test_discrete_convolution():
    expert = HarmonicAnalysisExpert()
    result = expert.run("discrete convolution a 1 2 b 3 4")
    assert result.ok
    assert result.answer.result["convolution"] == [3.0, 10.0, 8.0]


def test_circular_convolution():
    expert = HarmonicAnalysisExpert()
    result = expert.run("circular convolution a 1 2 b 3 4")
    assert result.ok
    assert result.answer.result["convolution"] == [11.0, 10.0]


def test_dft_impulse():
    expert = HarmonicAnalysisExpert()
    result = expert.run("dft values 1 0 0 0")
    assert result.ok
    assert result.answer.result["spectrum"] == [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]


def test_inverse_dft_constant():
    expert = HarmonicAnalysisExpert()
    result = expert.run("inverse dft real 1 1 1 1 imag 0 0 0 0")
    assert result.ok
    assert result.answer.result["values"] == [1.0, 0.0, 0.0, 0.0]


def test_parseval_dft():
    expert = HarmonicAnalysisExpert()
    result = expert.run("parseval dft values 1 2 3")
    assert result.ok
    assert math.isclose(result.answer.result["time_energy"], result.answer.result["frequency_energy_scaled"])
    assert result.answer.result["matches"] is True


def test_fourier_dc_samples():
    expert = HarmonicAnalysisExpert()
    result = expert.run("fourier dc samples values 1 2 3 4")
    assert result.ok
    assert result.answer.result["dc"] == 2.5


def test_trig_coefficient_samples():
    expert = HarmonicAnalysisExpert()
    result = expert.run("trig coefficient samples values 1 0 -1 0 harmonic 1")
    assert result.ok
    assert math.isclose(result.answer.result["a_n"], 1.0)
    assert math.isclose(result.answer.result["b_n"], 0.0, abs_tol=1e-9)


def test_square_wave_sine_coefficient():
    expert = HarmonicAnalysisExpert()
    result = expert.run("square wave sine coefficient n 3 amplitude 1")
    assert result.ok
    assert math.isclose(result.answer.result["coefficient"], 4 / (3 * math.pi))


def test_sawtooth_sine_coefficient():
    expert = HarmonicAnalysisExpert()
    result = expert.run("sawtooth sine coefficient n 2 amplitude 1")
    assert result.ok
    assert result.answer.result["coefficient"] == -1


def test_dirichlet_kernel():
    expert = HarmonicAnalysisExpert()
    result = expert.run("dirichlet kernel n 2 x 0")
    assert result.ok
    assert result.answer.result["value"] == 5


def test_fejer_kernel():
    expert = HarmonicAnalysisExpert()
    result = expert.run("fejer kernel n 3 x 0")
    assert result.ok
    assert result.answer.result["value"] == 3


def test_poisson_kernel():
    expert = HarmonicAnalysisExpert()
    result = expert.run("poisson kernel r 0.5 theta 0")
    assert result.ok
    assert result.answer.result["value"] == 3


def test_sinc():
    expert = HarmonicAnalysisExpert()
    result = expert.run("sinc x 0")
    assert result.ok
    assert result.answer.result["value"] == 1


def test_nyquist_rate():
    expert = HarmonicAnalysisExpert()
    result = expert.run("nyquist rate max_frequency 100")
    assert result.ok
    assert result.answer.result["nyquist_rate"] == 200


def test_alias_frequency():
    expert = HarmonicAnalysisExpert()
    result = expert.run("alias frequency frequency 750 sampling_rate 1000")
    assert result.ok
    assert result.answer.result["alias_frequency"] == -250


def test_band_limit_check():
    expert = HarmonicAnalysisExpert()
    result = expert.run("band limit check max_frequency 100 sampling_rate 250")
    assert result.ok
    assert result.answer.result["passes"] is True
    assert result.answer.result["required_sampling_rate"] == 200


def test_fourier_mode_decay():
    expert = HarmonicAnalysisExpert()
    result = expert.run("fourier mode decay coefficient 1 alpha 0.5 n 2 time 3")
    assert result.ok
    assert math.isclose(result.answer.result["coefficient"], math.exp(-6))


def test_uncertainty_product():
    expert = HarmonicAnalysisExpert()
    result = expert.run("uncertainty product sigma_time 2 sigma_frequency 0.3")
    assert result.ok
    assert result.answer.result["product"] == 0.6
    assert result.answer.result["satisfies_lower_bound"] is True


def test_modulation_shift():
    expert = HarmonicAnalysisExpert()
    result = expert.run("modulation shift carrier 100 base_frequency 20")
    assert result.ok
    assert result.answer.result["shifted_frequencies"] == [80, 120]


def test_low_pass_filter_check():
    expert = HarmonicAnalysisExpert()
    result = expert.run("low pass pass frequency 50 cutoff 100")
    assert result.ok
    assert result.answer.result["passes"] is True
