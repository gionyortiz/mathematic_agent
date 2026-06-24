"""Knowledge base for the Fast Fourier Transform Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "fast_fourier_transform": (
        "The FFT computes the same transform as the DFT but in O(n log n) time for structured lengths."
    ),
    "dft": "The discrete Fourier transform maps a finite sequence to frequency-domain coefficients.",
    "idft": "The inverse DFT reconstructs the original sequence from frequency coefficients.",
    "radix2_fft": "A radix-2 FFT recursively splits even/odd indices and combines with twiddle factors.",
    "convolution_theorem": "Linear convolution in time equals pointwise multiplication in frequency.",
    "frequency_bins": "DFT frequency bins are k*fs/n for k=0,...,n-1.",
    "power_spectrum": "Power spectrum for each bin is |X[k]|^2.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["fast_fourier_transform", "dft"],
    "dft": ["dft"],
    "idft": ["idft"],
    "fft_radix2": ["radix2_fft", "dft"],
    "ifft_radix2": ["radix2_fft", "idft"],
    "linear_convolution_fft": ["convolution_theorem", "fast_fourier_transform"],
    "frequency_bins": ["frequency_bins"],
    "power_spectrum": ["power_spectrum", "dft"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "fast_fourier_transform"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]