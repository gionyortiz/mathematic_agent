"""Tests for FastFourierTransformExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FastFourierTransformExpert


@pytest.fixture()
def expert() -> FastFourierTransformExpert:
    return FastFourierTransformExpert()


def test_define_fft(expert: FastFourierTransformExpert) -> None:
    result = expert.run("define fast fourier transform")
    assert result.ok
    assert "definition" in result.answer.result


def test_dft_impulse(expert: FastFourierTransformExpert) -> None:
    result = expert.run("dft sequence 1 0 0 0")
    assert result.ok
    assert result.answer.result["real"] == [1.0, 1.0, 1.0, 1.0]


def test_idft_constant_spectrum(expert: FastFourierTransformExpert) -> None:
    result = expert.run("idft sequence 1 1 1 1")
    assert result.ok
    seq = result.answer.result["sequence"]
    assert math.isclose(seq[0], 1.0)
    assert all(math.isclose(value, 0.0, abs_tol=1e-9) for value in seq[1:])


def test_fft_radix2(expert: FastFourierTransformExpert) -> None:
    result = expert.run("fft radix2 sequence 1 2 3 4")
    assert result.ok
    assert len(result.answer.result["real"]) == 4
    assert math.isclose(result.answer.result["real"][0], 10.0)


def test_ifft_radix2(expert: FastFourierTransformExpert) -> None:
    result = expert.run("ifft radix2 sequence 10 -2 -2 -2")
    assert result.ok
    assert all(math.isclose(a, b) for a, b in zip(result.answer.result["sequence"], [1.0, 3.0, 3.0, 3.0]))


def test_linear_convolution_fft(expert: FastFourierTransformExpert) -> None:
    result = expert.run("linear convolution fft a 1 2 3 b 4 5")
    assert result.ok
    expected = [4.0, 13.0, 22.0, 15.0]
    assert all(math.isclose(a, b, abs_tol=1e-8) for a, b in zip(result.answer.result["convolution"], expected))


def test_frequency_bins(expert: FastFourierTransformExpert) -> None:
    result = expert.run("frequency bins n 8 sample_rate 16")
    assert result.ok
    assert result.answer.result["bins"] == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]


def test_power_spectrum_impulse(expert: FastFourierTransformExpert) -> None:
    result = expert.run("power spectrum sequence 1 0 0 0")
    assert result.ok
    assert result.answer.result["power"] == [1.0, 1.0, 1.0, 1.0]