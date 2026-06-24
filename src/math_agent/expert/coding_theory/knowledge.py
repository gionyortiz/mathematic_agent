"""Knowledge base for the Coding Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "coding_theory": (
        "Coding theory studies how to encode information so errors can be detected or corrected "
        "during storage or transmission."
    ),
    "error_detection": ("Error detection identifies whether a received word contains errors."),
    "error_correction": (
        "Error correction attempts to recover the original transmitted codeword after errors occur."
    ),
    "hamming_distance": (
        "Hamming distance counts the number of positions where two equal-length words differ."
    ),
    "hamming_weight": (
        "Hamming weight counts the number of nonzero symbols in a word. For binary words, it counts 1 bits."
    ),
    "minimum_distance": (
        "Minimum distance is the smallest Hamming distance between distinct codewords in a code."
    ),
    "code_rate": (
        "Code rate is R=k/n, where k is the number of information symbols and n is the block length."
    ),
    "linear_block_code": ("A linear block code is a vector subspace over a finite field, commonly GF(2)."),
    "generator_matrix": (
        "A generator matrix encodes messages into codewords by multiplying the message vector by G over GF(2)."
    ),
    "parity_check_matrix": ("A parity-check matrix H verifies codewords by checking Hc^T=0 over GF(2)."),
    "syndrome": (
        "A syndrome is s=Hr^T. It indicates whether a received word violates parity checks and can identify error patterns."
    ),
    "hamming_code": ("Hamming codes are linear error-correcting codes that can correct single-bit errors."),
    "repetition_code": ("A repetition code repeats a bit multiple times and can be decoded by majority vote."),
    "parity_code": ("A parity code adds a parity bit so the total number of 1 bits is even or odd."),
    "cyclic_code": ("A cyclic code is a linear code where cyclic shifts of codewords remain codewords."),
    "binary_symmetric_channel": (
        "A binary symmetric channel flips each bit independently with probability p."
    ),
    "channel_capacity": (
        "Channel capacity is the maximum reliable communication rate. For a binary symmetric channel, C=1-H2(p)."
    ),
    "shannon_theory": ("Shannon theory establishes limits on reliable communication over noisy channels."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["coding_theory", "error_detection", "error_correction"],
    "hamming_distance": ["hamming_distance", "minimum_distance"],
    "hamming_weight": ["hamming_weight"],
    "code_rate": ["code_rate"],
    "minimum_distance": ["minimum_distance", "hamming_distance"],
    "detect_correct_capacity": ["minimum_distance", "error_detection", "error_correction"],
    "even_parity_encode": ["parity_code", "error_detection"],
    "even_parity_check": ["parity_code", "error_detection"],
    "repetition_encode": ["repetition_code", "error_correction"],
    "majority_decode": ["repetition_code", "error_correction"],
    "linear_encode": ["linear_block_code", "generator_matrix"],
    "syndrome": ["syndrome", "parity_check_matrix"],
    "hamming74_encode": ["hamming_code", "generator_matrix"],
    "hamming74_syndrome": ["hamming_code", "syndrome", "parity_check_matrix"],
    "hamming74_correct": ["hamming_code", "syndrome", "error_correction"],
    "binary_symmetric_capacity": ["binary_symmetric_channel", "channel_capacity", "shannon_theory"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "coding_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
