import math

from math_agent.expert import DigitalSignalProcessingExpert


def test_define_dsp() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("define digital signal processing")
    assert result.ok
    assert "definition" in result.answer.result


def test_sampling_period() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("sampling period fs 48000")
    assert result.ok
    assert math.isclose(result.answer.result["period"], 1 / 48000)


def test_sampling_frequency() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("sampling frequency period 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["fs"], 1000)


def test_nyquist_frequency() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("nyquist frequency fs 48000")
    assert result.ok
    assert result.answer.result["nyquist"] == 24000


def test_alias_check() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("alias check signal 30000 fs 48000")
    assert result.ok
    assert result.answer.result["aliases"] is True


def test_alias_frequency() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("alias frequency signal 30000 fs 48000")
    assert result.ok
    assert result.answer.result["alias_frequency"] == 18000


def test_energy() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("energy signal 1 2 3")
    assert result.ok
    assert result.answer.result["energy"] == 14


def test_power() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("power signal 1 2 3")
    assert result.ok
    assert math.isclose(result.answer.result["power"], 14 / 3)


def test_mean() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("mean signal 1 2 3 4")
    assert result.ok
    assert result.answer.result["mean"] == 2.5


def test_rms() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("rms signal 1 2 3")
    assert result.ok
    assert math.isclose(result.answer.result["rms"], math.sqrt(14 / 3))


def test_normalize_peak() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("normalize peak signal -2 1 4")
    assert result.ok
    assert result.answer.result["normalized"] == [-0.5, 0.25, 1.0]


def test_moving_average() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("moving average signal 1 2 3 4 5 window 3")
    assert result.ok
    assert result.answer.result["filtered"] == [2.0, 3.0, 4.0]


def test_convolution() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("convolution x 1 2 3 h 1 1")
    assert result.ok
    assert result.answer.result["convolution"] == [1.0, 3.0, 5.0, 3.0]


def test_correlation() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("correlation x 1 2 3 y 1 1")
    assert result.ok
    assert result.answer.result["correlation"] == [1.0, 3.0, 5.0, 3.0]


def test_dft() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("dft signal 1 0 0 0")
    assert result.ok
    assert result.answer.result["real"] == [1.0, 1.0, 1.0, 1.0]


def test_idft() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("idft real 1 1 1 1 imag 0 0 0 0")
    assert result.ok
    assert math.isclose(result.answer.result["signal"][0], 1.0)
    assert all(math.isclose(x, 0.0, abs_tol=1e-9) for x in result.answer.result["signal"][1:])


def test_frequency_bin() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("frequency bin k 3 n 8 fs 8000")
    assert result.ok
    assert result.answer.result["frequency"] == 3000


def test_magnitude_spectrum() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("magnitude spectrum real 1 0 imag 0 1")
    assert result.ok
    assert result.answer.result["magnitude"] == [1.0, 1.0]


def test_phase_spectrum() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("phase spectrum real 1 0 imag 0 1")
    assert result.ok
    assert math.isclose(result.answer.result["phase"][0], 0.0)
    assert math.isclose(result.answer.result["phase"][1], math.pi / 2)


def test_hann_window() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("hann window n 8")
    assert result.ok
    assert len(result.answer.result["window"]) == 8


def test_hamming_window() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("hamming window n 8")
    assert result.ok
    assert len(result.answer.result["window"]) == 8


def test_fir_filter() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("fir filter x 1 2 3 4 h 0.5 0.5")
    assert result.ok
    assert result.answer.result["filtered"] == [0.5, 1.5, 2.5, 3.5, 2.0]


def test_iir_first_order() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("iir first order signal 1 2 3 alpha 0.5")
    assert result.ok
    assert result.answer.result["filtered"] == [1.0, 1.5, 2.25]


def test_db_amplitude() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("db amplitude ratio 2")
    assert result.ok
    assert math.isclose(result.answer.result["db"], 20 * math.log10(2))


def test_db_power() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("db power ratio 10")
    assert result.ok
    assert result.answer.result["db"] == 10


def test_snr() -> None:
    expert = DigitalSignalProcessingExpert()
    result = expert.run("snr signal_power 100 noise_power 1")
    assert result.ok
    assert result.answer.result["snr"] == 100
    assert result.answer.result["snr_db"] == 20
