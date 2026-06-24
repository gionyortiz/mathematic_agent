"""Knowledge base for the Harmonic Analysis Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "harmonic_analysis": (
        "Harmonic analysis studies functions and signals by decomposing them into oscillatory components, "
        "especially through Fourier series, Fourier transforms, and related frequency-domain tools."
    ),
    "fourier_analysis": (
        "Fourier analysis represents signals as combinations of sinusoidal or complex exponential modes."
    ),
    "fourier_series": (
        "A Fourier series represents a periodic function as a sum of sine, cosine, or complex exponential terms."
    ),
    "fourier_transform": (
        "The Fourier transform maps a function from time or space into frequency, revealing oscillatory content."
    ),
    "discrete_fourier_transform": (
        "The DFT maps a finite sequence to discrete frequency coefficients."
    ),
    "convolution": (
        "Convolution combines two signals by sliding and summing; Fourier transforms convert convolution into multiplication."
    ),
    "parseval_identity": (
        "Parseval's identity relates signal energy in the original domain to energy in the frequency domain."
    ),
    "plancherel_theorem": (
        "Plancherel's theorem says the Fourier transform preserves L2 energy up to convention-dependent constants."
    ),
    "inner_product": (
        "Inner products measure correlation or projection between signals."
    ),
    "l2_norm": (
        "The L2 norm measures signal magnitude through the square root of integrated or summed squared magnitude."
    ),
    "signal_energy": (
        "Discrete signal energy is the sum of squared sample magnitudes."
    ),
    "signal_power": (
        "Average discrete signal power is mean squared magnitude."
    ),
    "dirichlet_kernel": (
        "The Dirichlet kernel is the partial-sum kernel for Fourier series."
    ),
    "fejer_kernel": (
        "The Fejer kernel averages Dirichlet kernels and produces Cesaro means of Fourier series."
    ),
    "poisson_kernel": (
        "The Poisson kernel gives harmonic extensions of boundary functions on the disk."
    ),
    "sinc_function": (
        "The normalized sinc function is sinc(x)=sin(pi*x)/(pi*x), with sinc(0)=1."
    ),
    "nyquist_sampling": (
        "Nyquist sampling requires sampling rate at least twice the maximum frequency of a band-limited signal."
    ),
    "aliasing": (
        "Aliasing occurs when sampling folds higher frequencies into lower apparent frequencies."
    ),
    "fourier_mode_decay": (
        "Fourier modes in diffusion or heat equations often decay exponentially with rate proportional to n^2."
    ),
    "uncertainty_principle": (
        "Fourier uncertainty principles limit simultaneous concentration in time and frequency."
    ),
    "modulation": (
        "Modulation by a carrier shifts spectral content to sidebands around the carrier frequency."
    ),
    "filtering": (
        "Frequency-domain filtering passes or attenuates selected frequency ranges."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["harmonic_analysis", "fourier_analysis", "fourier_transform"],
    "angular_frequency": ["fourier_analysis"],
    "frequency_from_angular": ["fourier_analysis"],
    "period_from_frequency": ["fourier_analysis"],
    "frequency_from_period": ["fourier_analysis"],
    "real_inner_product": ["inner_product"],
    "l2_norm": ["l2_norm"],
    "signal_energy": ["signal_energy", "parseval_identity"],
    "signal_power": ["signal_power"],
    "discrete_convolution": ["convolution"],
    "circular_convolution": ["convolution", "discrete_fourier_transform"],
    "dft": ["discrete_fourier_transform"],
    "inverse_dft": ["discrete_fourier_transform"],
    "parseval_dft": ["parseval_identity", "discrete_fourier_transform"],
    "fourier_dc_samples": ["fourier_series"],
    "trig_coefficient_samples": ["fourier_series"],
    "square_wave_sine_coefficient": ["fourier_series"],
    "sawtooth_sine_coefficient": ["fourier_series"],
    "dirichlet_kernel": ["dirichlet_kernel", "fourier_series"],
    "fejer_kernel": ["fejer_kernel", "fourier_series"],
    "poisson_kernel": ["poisson_kernel"],
    "sinc": ["sinc_function"],
    "nyquist_rate": ["nyquist_sampling"],
    "alias_frequency": ["aliasing", "nyquist_sampling"],
    "band_limit_sampling_check": ["nyquist_sampling"],
    "fourier_mode_decay": ["fourier_mode_decay"],
    "uncertainty_product": ["uncertainty_principle"],
    "modulation_shift": ["modulation"],
    "low_pass_filter_check": ["filtering"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "harmonic_analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
