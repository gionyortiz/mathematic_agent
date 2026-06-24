"""Knowledge base for the Hash Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "hash_mathematics": (
        "Hash mathematics studies deterministic maps from large input spaces to smaller output spaces, "
        "including modular arithmetic, collision probability, load factors, rolling hashes, and probabilistic data structures."
    ),
    "hash_function": (
        "A hash function maps keys or data to numeric values, often to distribute items across buckets."
    ),
    "modular_hashing": (
        "Modular hashing maps a value to a residue class using h(x)=x mod m."
    ),
    "division_hashing": (
        "The division method maps a key to a table index using h(k)=k mod m."
    ),
    "multiplication_hashing": (
        "Multiplication hashing commonly uses h(k)=floor(m*frac(k*A)) for a multiplier A."
    ),
    "polynomial_hashing": (
        "Polynomial hashing treats a sequence as coefficients in a base-polynomial recurrence modulo m."
    ),
    "rolling_hash": (
        "A rolling hash updates a window hash efficiently when values are appended or removed."
    ),
    "universal_hashing": (
        "Universal hashing selects from a family of hash functions designed to limit collision probability."
    ),
    "checksum": (
        "A checksum is a simple error-detection hash, often using sums or modular sums."
    ),
    "load_factor": (
        "Hash-table load factor is alpha=n/m, where n is item count and m is bucket count."
    ),
    "collision_probability": (
        "Collision probability measures the chance that two or more inputs map to the same hash bucket."
    ),
    "birthday_bound": (
        "The birthday bound estimates collision probability as roughly 1-exp(-n(n-1)/(2m)) for n samples and m buckets."
    ),
    "expected_collisions": (
        "Under uniform hashing, expected pair collisions are n(n-1)/(2m)."
    ),
    "bloom_filter": (
        "A Bloom filter is a probabilistic set representation with false positives but no false negatives under ideal assumptions."
    ),
    "minhash": (
        "MinHash estimates Jaccard similarity by comparing matching positions in hash signatures."
    ),
    "avalanche_effect": (
        "The avalanche effect measures how much a hash output changes when the input changes slightly."
    ),
    "hamming_distance": (
        "Hamming distance counts positions where two equal-length strings differ."
    ),
    "open_addressing": (
        "Open addressing resolves hash-table collisions by probing alternative table locations."
    ),
    "perfect_hashing": (
        "A perfect hash is collision-free for a specified fixed key set."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["hash_mathematics", "hash_function", "collision_probability"],
    "modular_hash": ["modular_hashing"],
    "division_hash": ["division_hashing", "load_factor"],
    "multiplicative_hash": ["multiplication_hashing"],
    "polynomial_string_hash": ["polynomial_hashing", "rolling_hash"],
    "polynomial_vector_hash": ["polynomial_hashing"],
    "rolling_append": ["rolling_hash", "polynomial_hashing"],
    "rolling_slide": ["rolling_hash", "polynomial_hashing"],
    "universal_linear_hash": ["universal_hashing"],
    "checksum_mod": ["checksum"],
    "load_factor": ["load_factor"],
    "expected_collisions": ["expected_collisions", "collision_probability"],
    "birthday_collision_probability": ["birthday_bound", "collision_probability"],
    "birthday_samples_for_probability": ["birthday_bound"],
    "bloom_false_positive": ["bloom_filter"],
    "bloom_optimal_k": ["bloom_filter"],
    "minhash_jaccard_estimate": ["minhash"],
    "avalanche_score": ["avalanche_effect"],
    "hamming_distance": ["hamming_distance"],
    "linear_probe_sequence": ["open_addressing"],
    "double_hash_sequence": ["open_addressing"],
    "perfect_hash_check": ["perfect_hashing"],
    "index_range_check": ["division_hashing"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "hash_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
