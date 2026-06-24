"""Knowledge base for the Fourier Transform expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "fourier_transform": (
        "The Fourier transform maps time-domain signals into frequency-domain representations using complex exponentials."
    ),
    "time_shift_phase": "x(t-t0) transforms to X(omega) * exp(-j*omega*t0), adding linear phase.",
    "time_scaling": "x(a t) transforms to (1/|a|) X(omega/a), trading time scaling for frequency scaling.",
    "time_reversal": "x(-t) transforms to X(-omega), mirroring the spectrum.",
    "modulation_shift": "Real cosine modulation shifts spectrum to sidebands at plus/minus carrier offsets.",
    "complex_modulation": "Complex exponential modulation creates a single directed frequency shift.",
    "gaussian_transform": "A Gaussian remains Gaussian under Fourier transform up to normalization/scaling constants.",
    "rect_transform": "A rectangular pulse transforms to a sinc-shaped spectrum.",
    "tri_transform": "A triangular pulse transforms to a squared-sinc spectrum.",
    "sinc_transform": "A sinc pulse in time corresponds to an ideal rectangular spectrum.",
    "exponential_decay": "A one-sided decaying exponential transforms to a first-order rational spectrum.",
    "derivative_property": "Time differentiation maps to multiplication by (j*omega)^n in frequency.",
    "integration_property": "Time integration maps to division by j*omega, with special care at DC.",
    "convolution_theorem": "Convolution in time corresponds to multiplication in frequency.",
    "correlation_spectrum": "Cross-correlation spectrum obeys magnitude bounds from auto-spectral terms.",
    "parseval": "Parseval equates energy computed in time and frequency under compatible normalization.",
    "inverse_transform": "Inverse Fourier synthesis reconstructs signals from spectral components.",
    "dtft_frequency_mapping": "Discrete-time normalized radian frequency maps to Hz via sample rate.",
    "ctft_frequency_mapping": "Continuous-time omega (rad/s) maps to Hz by division by 2*pi.",
    "frequency_resolution": "Observation duration controls approximate frequency resolution Delta f ~ 1/T.",
    "sampling_theorem": "Avoid aliasing by sampling at or above twice highest signal frequency.",
    "aliasing": "Aliasing folds out-of-band frequencies into principal Nyquist interval.",
    "complex_geometry": "Complex magnitude/phase and rectangular forms are equivalent coordinate descriptions.",
    "group_delay": "Group delay equals negative slope of phase versus angular frequency.",
    "spectral_density": "PSD/ESD quantify distribution of signal/noise power or energy over frequency.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["fourier_transform"],
    "time_shift_phase": ["time_shift_phase", "fourier_transform"],
    "time_scaling_transform": ["time_scaling", "fourier_transform"],
    "time_reversal_transform": ["time_reversal", "fourier_transform"],
    "modulation_shift": ["modulation_shift", "fourier_transform"],
    "complex_modulation_shift": ["complex_modulation", "modulation_shift"],
    "gaussian_transform": ["gaussian_transform", "fourier_transform"],
    "rect_transform": ["rect_transform", "fourier_transform"],
    "tri_transform": ["tri_transform", "fourier_transform"],
    "sinc_transform": ["sinc_transform", "fourier_transform"],
    "exponential_decay_transform": ["exponential_decay", "fourier_transform"],
    "derivative_transform": ["derivative_property", "fourier_transform"],
    "integration_transform": ["integration_property", "fourier_transform"],
    "convolution_theorem_gain": ["convolution_theorem", "fourier_transform"],
    "correlation_spectrum": ["correlation_spectrum", "fourier_transform"],
    "parseval_transform_check": ["parseval", "fourier_transform"],
    "inverse_single_tone": ["inverse_transform", "fourier_transform"],
    "inverse_two_tone": ["inverse_transform", "fourier_transform"],
    "dtft_frequency_from_omega": ["dtft_frequency_mapping"],
    "dtft_omega_from_frequency": ["dtft_frequency_mapping"],
    "ctft_frequency_from_omega": ["ctft_frequency_mapping"],
    "ctft_omega_from_frequency": ["ctft_frequency_mapping"],
    "frequency_resolution": ["frequency_resolution"],
    "sampling_theorem_check": ["sampling_theorem", "aliasing"],
    "aliasing_frequency": ["aliasing", "sampling_theorem"],
    "phase_from_complex": ["complex_geometry"],
    "magnitude_from_complex": ["complex_geometry"],
    "complex_from_magnitude_phase": ["complex_geometry"],
    "group_delay_from_phase_slope": ["group_delay"],
    "gaussian_bandwidth_from_sigma": ["gaussian_transform", "spectral_density"],
    "energy_spectral_density_gaussian": ["spectral_density", "gaussian_transform"],
    "white_noise_psd": ["spectral_density"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "fourier_transform"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
