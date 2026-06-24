"""Knowledge base for the Inverse Fourier Transform Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "inverse_fourier_transform": (
        "The inverse Fourier transform reconstructs a signal from its spectrum by summing or integrating "
        "complex exponentials weighted by spectral coefficients."
    ),
    "idft": "IDFT reconstructs finite sequences from DFT coefficients.",
    "ifft": "IFFT is an efficient algorithm for inverse discrete Fourier transform.",
    "ifftshift": "ifftshift undoes fftshift by moving the zero-frequency component back to index 0.",
    "fftshift": "fftshift centers the zero-frequency component in the middle of the spectrum.",
    "conjugate_symmetry": "Real time-domain signals have conjugate-symmetric spectra.",
    "parseval": "Parseval relates time-domain energy and frequency-domain energy.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["inverse_fourier_transform", "idft", "ifft"],
    "idft_1d": ["idft"],
    "ifft_1d": ["ifft"],
    "idft_2d": ["idft"],
    "inverse_frequency": ["inverse_fourier_transform"],
    "inverse_angular": ["inverse_fourier_transform"],
    "time_series_reconstruction": ["idft"],
    "conjugate_symmetry_check": ["conjugate_symmetry"],
    "fftshift": ["fftshift"],
    "ifftshift": ["ifftshift", "fftshift"],
    "frequency_bins": ["idft"],
    "sample_times": ["idft"],
    "polar_to_complex": ["idft"],
    "cosine_synthesis": ["inverse_fourier_transform"],
    "rectangular_inverse": ["inverse_fourier_transform"],
    "gaussian_inverse": ["inverse_fourier_transform"],
    "lorentzian_inverse": ["inverse_fourier_transform"],
    "spectral_delta": ["inverse_fourier_transform"],
    "symmetric_delta": ["inverse_fourier_transform"],
    "time_shift_phase_factor": ["inverse_fourier_transform"],
    "frequency_shift_modulation_factor": ["inverse_fourier_transform"],
    "parseval_check": ["parseval"],
    "round_trip": ["idft", "parseval"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "inverse_fourier_transform"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
