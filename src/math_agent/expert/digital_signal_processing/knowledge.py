"""Knowledge base for the Digital Signal Processing Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "digital_signal_processing": (
        "Digital signal processing studies sampled signals and algorithms for filtering, transforming, "
        "compressing, analyzing, and modifying discrete-time data."
    ),
    "sampling": (
        "Sampling converts a continuous signal into discrete samples taken at sampling frequency fs."
    ),
    "sampling_period": (
        "The sampling period is Ts=1/fs."
    ),
    "sampling_frequency": (
        "Sampling frequency fs is the number of samples per second."
    ),
    "nyquist_frequency": (
        "The Nyquist frequency is fs/2, the highest frequency representable without aliasing under ideal sampling."
    ),
    "aliasing": (
        "Aliasing occurs when frequencies above Nyquist fold into lower apparent frequencies."
    ),
    "signal_energy": (
        "Discrete signal energy is sum |x[n]|^2."
    ),
    "signal_power": (
        "Average discrete signal power is the mean of squared sample values."
    ),
    "root_mean_square": (
        "RMS is sqrt(mean(x[n]^2)) and represents effective signal magnitude."
    ),
    "dc_component": (
        "The DC component of a finite signal is its mean value."
    ),
    "normalization": (
        "Peak normalization scales a signal so its maximum absolute sample equals 1."
    ),
    "moving_average": (
        "A moving-average filter smooths a signal by averaging samples inside a sliding window."
    ),
    "convolution": (
        "Convolution combines an input signal with an impulse response: y[n]=sum_k x[k]h[n-k]."
    ),
    "correlation": (
        "Correlation measures similarity between signals as a function of lag."
    ),
    "discrete_fourier_transform": (
        "The DFT converts a finite discrete-time signal into frequency-domain coefficients."
    ),
    "inverse_discrete_fourier_transform": (
        "The IDFT reconstructs a time-domain sequence from DFT coefficients."
    ),
    "frequency_bins": (
        "DFT bin k maps to frequency f_k=k*fs/N."
    ),
    "spectrum": (
        "A spectrum describes magnitude and phase across frequency components."
    ),
    "window_function": (
        "A window function tapers a finite signal segment to reduce spectral leakage."
    ),
    "hann_window": (
        "The Hann window is w[n]=0.5-0.5cos(2*pi*n/(N-1))."
    ),
    "hamming_window": (
        "The Hamming window is w[n]=0.54-0.46cos(2*pi*n/(N-1))."
    ),
    "fir_filter": (
        "An FIR filter has finite impulse response and can be implemented by convolution."
    ),
    "iir_filter": (
        "An IIR filter uses feedback and can have an infinite impulse response."
    ),
    "decibels": (
        "Amplitude ratios use 20log10(ratio) dB; power ratios use 10log10(ratio) dB."
    ),
    "signal_to_noise_ratio": (
        "SNR compares signal power to noise power, commonly expressed as 10log10(signal/noise) dB."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["digital_signal_processing", "sampling", "discrete_fourier_transform"],
    "sampling_period": ["sampling_period", "sampling"],
    "sampling_frequency": ["sampling_frequency", "sampling"],
    "nyquist_frequency": ["nyquist_frequency", "sampling"],
    "alias_check": ["aliasing", "nyquist_frequency"],
    "alias_frequency": ["aliasing", "sampling"],
    "signal_energy": ["signal_energy"],
    "signal_power": ["signal_power"],
    "signal_mean": ["dc_component"],
    "signal_rms": ["root_mean_square"],
    "normalize_peak": ["normalization"],
    "moving_average": ["moving_average", "fir_filter"],
    "convolution": ["convolution"],
    "correlation": ["correlation"],
    "dft": ["discrete_fourier_transform", "spectrum"],
    "idft": ["inverse_discrete_fourier_transform"],
    "frequency_bin": ["frequency_bins"],
    "magnitude_spectrum": ["spectrum"],
    "phase_spectrum": ["spectrum"],
    "hann_window": ["hann_window", "window_function"],
    "hamming_window": ["hamming_window", "window_function"],
    "fir_filter": ["fir_filter", "convolution"],
    "iir_first_order": ["iir_filter"],
    "db_amplitude_ratio": ["decibels"],
    "db_power_ratio": ["decibels"],
    "snr_db": ["signal_to_noise_ratio", "decibels"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "digital_signal_processing"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
