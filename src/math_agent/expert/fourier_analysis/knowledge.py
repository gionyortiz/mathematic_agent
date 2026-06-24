"""Knowledge base for the Fourier Analysis expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "fourier_analysis": (
        "Fourier analysis represents signals as weighted sums of complex exponentials or sinusoids across frequency."
    ),
    "fundamental_frequency": "For period T, f0 = 1/T and angular frequency is omega0 = 2*pi/T.",
    "angular_frequency": "Angular frequency omega in rad/s links to frequency f by omega = 2*pi*f.",
    "harmonic_frequency": "The h-th harmonic is f_h = h * f0 for integer h >= 1.",
    "coefficient_conversion": "A*cos(theta)+B*sin(theta) can be mapped to amplitude-phase and complex coefficients consistently.",
    "rms": "A zero-mean sinusoid with peak amplitude A has RMS value A/sqrt(2).",
    "dft_bin_frequency": "For sampling rate fs and N-point DFT, bin k maps to f_k = k*fs/N.",
    "dft_resolution": "DFT bin spacing is Delta f = fs/N; larger N yields finer sampled frequency grid.",
    "nyquist": "Nyquist frequency is fs/2 and bounds unaliased content for ideal sampling assumptions.",
    "aliasing": "Aliasing folds frequencies modulo sampling rate into the principal Nyquist interval.",
    "zero_padding": "Zero padding interpolates spectral samples on a denser grid without increasing true resolving power.",
    "parseval": "Parseval equates time-domain energy and scaled frequency-domain energy under consistent normalization.",
    "spectral_centroid": "Spectral centroid is a magnitude-weighted frequency average.",
    "spectral_bandwidth": "Spectral bandwidth is the square root of weighted second central moment around centroid.",
    "windowing": "Window coherent gain is the mean window value and affects amplitude calibration.",
    "leakage": "Spectral leakage increases when observation window contains non-integer cycles.",
    "convolution": "Linear convolution length is n+m-1; circular convolution length equals transform length N.",
    "fft_complexity": "FFT cost grows approximately as O(N log2 N).",
    "stft": "STFT frame count depends on frame length and hop with floor-based sliding segmentation.",
    "phase_unwrap": "Phase unwrapping removes 2*pi jumps to preserve local continuity.",
    "power_db": "Power ratio in dB is 10*log10(P/Pref) for positive powers.",
    "reconstruction": "IDFT reconstruction error is commonly summarized by max absolute error and MSE.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["fourier_analysis"],
    "fundamental_frequency": ["fundamental_frequency", "angular_frequency"],
    "angular_frequency_from_period": ["angular_frequency", "fundamental_frequency"],
    "period_from_frequency": ["fundamental_frequency"],
    "harmonic_frequency": ["harmonic_frequency", "fundamental_frequency"],
    "cosine_coefficient": ["coefficient_conversion"],
    "sine_coefficient": ["coefficient_conversion"],
    "amplitude_phase_from_ab": ["coefficient_conversion"],
    "complex_coefficient_from_ab": ["coefficient_conversion"],
    "ab_from_complex_coefficient": ["coefficient_conversion"],
    "sinusoid_rms": ["rms"],
    "dft_bin_frequency": ["dft_bin_frequency", "dft_resolution"],
    "dft_bin_angular_frequency": ["dft_bin_frequency", "angular_frequency"],
    "dft_resolution": ["dft_resolution"],
    "nyquist_frequency": ["nyquist", "aliasing"],
    "alias_frequency": ["aliasing", "nyquist"],
    "zero_padding_resolution": ["zero_padding", "dft_resolution"],
    "parseval_energy_check": ["parseval"],
    "spectral_centroid": ["spectral_centroid"],
    "spectral_bandwidth": ["spectral_bandwidth", "spectral_centroid"],
    "window_coherent_gain": ["windowing"],
    "leakage_cycles": ["leakage", "dft_resolution"],
    "linear_convolution_length": ["convolution"],
    "circular_convolution_length": ["convolution"],
    "fft_complexity_estimate": ["fft_complexity"],
    "stft_frame_count": ["stft"],
    "phase_unwrap_step": ["phase_unwrap"],
    "power_db": ["power_db"],
    "idft_reconstruction_error": ["reconstruction"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "fourier_analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]