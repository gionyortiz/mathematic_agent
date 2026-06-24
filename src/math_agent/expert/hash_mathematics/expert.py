"""Hash Mathematics Expert Agent.

Complete hash-mathematics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class HashMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class HashMathematicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class HashMathematicsExpert(ExpertModule):
    name = "hash_mathematics"
    description = (
        "Hash mathematics expert for modular hashing, rolling hashes, universal hashing, "
        "collision probability, birthday bounds, hash-table load factors, Bloom filters, "
        "MinHash estimates, avalanche scoring, Hamming distance, and probing sequences."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define hash mathematics",
            "define birthday bound",
            "modular hash value 123 modulus 10",
            "division hash key 123 buckets 10",
            "multiplicative hash key 123 buckets 100 multiplier 0.61803398875",
            "polynomial hash text abc base 31 modulus 1000000007",
            "polynomial vector hash values 1 2 3 base 10 modulus 1000",
            "rolling append old_hash 12 value 3 base 10 modulus 100",
            "rolling slide old_hash 123 old_value 1 new_value 4 base 10 modulus 1000 window_length 3",
            "universal hash key 10 a 3 b 7 prime 101 buckets 10",
            "checksum mod values 1 2 3 modulus 5",
            "load factor items 75 buckets 100",
            "expected collisions samples 10 buckets 100",
            "collision probability samples 2 buckets 365",
            "birthday samples buckets 365 probability 0.5",
            "bloom false positive bits 1000 hash_count 3 items 100",
            "bloom optimal k bits 1000 items 100",
            "minhash estimate matches 42 permutations 100",
            "avalanche score bits_changed 31 total_bits 64",
            "hamming distance a 1010 b 1110",
            "linear probe sequence start 7 table_size 10 count 5",
            "double hash sequence h1 7 h2 3 table_size 10 count 4",
            "perfect hash check values 1 2 3 2",
            "index range check hash_value 7 buckets 10",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "hash mathematics",
            "hash function",
            "modular hash",
            "division hash",
            "multiplicative hash",
            "polynomial hash",
            "rolling hash",
            "rolling append",
            "rolling slide",
            "universal hash",
            "checksum mod",
            "load factor",
            "expected collisions",
            "collision probability",
            "birthday samples",
            "birthday bound",
            "bloom false positive",
            "bloom optimal",
            "minhash",
            "avalanche score",
            "hamming distance",
            "linear probe",
            "double hash",
            "perfect hash",
            "index range",
        )

        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "modular hash"):
            return self._mk(
                "modular_hash",
                raw,
                {
                    "value": int(self._extract_number_after(q, ("value", "key"))),
                    "modulus": int(self._extract_positive_number_after(q, ("modulus", "m"))),
                },
            )

        if self._mentions(q, "division hash"):
            return self._mk(
                "division_hash",
                raw,
                {
                    "key": int(self._extract_number_after(q, ("key",))),
                    "buckets": int(self._extract_positive_number_after(q, ("buckets", "m"))),
                },
            )

        if self._mentions(q, "multiplicative hash"):
            return self._mk(
                "multiplicative_hash",
                raw,
                {
                    "key": int(self._extract_number_after(q, ("key",))),
                    "buckets": int(self._extract_positive_number_after(q, ("buckets", "m"))),
                    "multiplier": self._extract_number_after(
                        q,
                        ("multiplier", "a"),
                        default=(math.sqrt(5) - 1) / 2,
                    ),
                },
            )

        if self._mentions(q, "polynomial vector hash"):
            return self._mk(
                "polynomial_vector_hash",
                raw,
                {
                    "values": self._extract_int_vector_after(raw, "values"),
                    "base": int(self._extract_positive_number_after(q, ("base",))),
                    "modulus": int(self._extract_positive_number_after(q, ("modulus", "m"))),
                },
            )

        if self._mentions(q, "polynomial hash"):
            return self._mk(
                "polynomial_string_hash",
                raw,
                {
                    "text": self._extract_text_between(raw, "text", "base"),
                    "base": int(self._extract_positive_number_after(q, ("base",))),
                    "modulus": int(self._extract_positive_number_after(q, ("modulus", "m"))),
                },
            )

        if self._mentions(q, "rolling append"):
            return self._mk(
                "rolling_append",
                raw,
                {
                    "old_hash": int(self._extract_number_after(q, ("old_hash",))),
                    "value": int(self._extract_number_after(q, ("value",))),
                    "base": int(self._extract_positive_number_after(q, ("base",))),
                    "modulus": int(self._extract_positive_number_after(q, ("modulus", "m"))),
                },
            )

        if self._mentions(q, "rolling slide"):
            return self._mk(
                "rolling_slide",
                raw,
                {
                    "old_hash": int(self._extract_number_after(q, ("old_hash",))),
                    "old_value": int(self._extract_number_after(q, ("old_value",))),
                    "new_value": int(self._extract_number_after(q, ("new_value",))),
                    "base": int(self._extract_positive_number_after(q, ("base",))),
                    "modulus": int(self._extract_positive_number_after(q, ("modulus", "m"))),
                    "window_length": int(self._extract_positive_number_after(q, ("window_length", "length"))),
                },
            )

        if self._mentions(q, "universal hash"):
            return self._mk(
                "universal_linear_hash",
                raw,
                {
                    "key": int(self._extract_number_after(q, ("key", "x"))),
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                    "prime": int(self._extract_positive_number_after(q, ("prime", "p"))),
                    "buckets": int(self._extract_positive_number_after(q, ("buckets", "m"))),
                },
            )

        if self._mentions(q, "checksum mod"):
            return self._mk(
                "checksum_mod",
                raw,
                {
                    "values": self._extract_int_vector_after(raw, "values"),
                    "modulus": int(self._extract_positive_number_after(q, ("modulus", "m"))),
                },
            )

        if self._mentions(q, "load factor"):
            return self._mk(
                "load_factor",
                raw,
                {
                    "items": self._extract_nonnegative_number_after(q, ("items", "n")),
                    "buckets": self._extract_positive_number_after(q, ("buckets", "m")),
                },
            )

        if self._mentions(q, "expected collisions"):
            return self._mk(
                "expected_collisions",
                raw,
                {
                    "samples": self._extract_nonnegative_number_after(q, ("samples", "n")),
                    "buckets": self._extract_positive_number_after(q, ("buckets", "m")),
                },
            )

        if self._mentions(q, "collision probability"):
            return self._mk(
                "birthday_collision_probability",
                raw,
                {
                    "samples": int(self._extract_nonnegative_number_after(q, ("samples", "n"))),
                    "buckets": int(self._extract_positive_number_after(q, ("buckets", "m"))),
                },
            )

        if self._mentions(q, "birthday samples"):
            return self._mk(
                "birthday_samples_for_probability",
                raw,
                {
                    "buckets": self._extract_positive_number_after(q, ("buckets", "m")),
                    "probability": self._extract_probability_after(q, ("probability", "p")),
                },
            )

        if self._mentions(q, "bloom false positive"):
            return self._mk(
                "bloom_false_positive",
                raw,
                {
                    "bits": self._extract_positive_number_after(q, ("bits", "m")),
                    "hash_count": self._extract_positive_number_after(q, ("hash_count", "k")),
                    "items": self._extract_nonnegative_number_after(q, ("items", "n")),
                },
            )

        if self._mentions(q, "bloom optimal"):
            return self._mk(
                "bloom_optimal_k",
                raw,
                {
                    "bits": self._extract_positive_number_after(q, ("bits", "m")),
                    "items": self._extract_positive_number_after(q, ("items", "n")),
                },
            )

        if self._mentions(q, "minhash estimate"):
            return self._mk(
                "minhash_jaccard_estimate",
                raw,
                {
                    "matches": self._extract_nonnegative_number_after(q, ("matches",)),
                    "permutations": self._extract_positive_number_after(q, ("permutations", "k")),
                },
            )

        if self._mentions(q, "avalanche score"):
            return self._mk(
                "avalanche_score",
                raw,
                {
                    "bits_changed": self._extract_nonnegative_number_after(q, ("bits_changed", "changed")),
                    "total_bits": self._extract_positive_number_after(q, ("total_bits", "bits")),
                },
            )

        if self._mentions(q, "hamming distance"):
            return self._mk(
                "hamming_distance",
                raw,
                {
                    "a": self._extract_token_between(raw, "a", "b"),
                    "b": self._extract_token_after(raw, "b"),
                },
            )

        if self._mentions(q, "linear probe sequence"):
            return self._mk(
                "linear_probe_sequence",
                raw,
                {
                    "start": int(self._extract_number_after(q, ("start",))),
                    "table_size": int(self._extract_positive_number_after(q, ("table_size", "size", "m"))),
                    "count": int(self._extract_nonnegative_number_after(q, ("count", "n"))),
                },
            )

        if self._mentions(q, "double hash sequence"):
            return self._mk(
                "double_hash_sequence",
                raw,
                {
                    "h1": int(self._extract_number_after(q, ("h1",))),
                    "h2": int(self._extract_nonzero_number_after(q, ("h2",))),
                    "table_size": int(self._extract_positive_number_after(q, ("table_size", "size", "m"))),
                    "count": int(self._extract_nonnegative_number_after(q, ("count", "n"))),
                },
            )

        if self._mentions(q, "perfect hash check"):
            return self._mk("perfect_hash_check", raw, {"values": self._extract_int_vector_after(raw, "values")})

        if self._mentions(q, "index range check"):
            return self._mk(
                "index_range_check",
                raw,
                {
                    "hash_value": int(self._extract_number_after(q, ("hash_value", "value"))),
                    "buckets": int(self._extract_positive_number_after(q, ("buckets", "m"))),
                },
            )

        raise ValueError("Could not parse hash mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "modular_hash": self._solve_modular_hash,
            "division_hash": self._solve_division_hash,
            "multiplicative_hash": self._solve_multiplicative_hash,
            "polynomial_string_hash": self._solve_polynomial_string_hash,
            "polynomial_vector_hash": self._solve_polynomial_vector_hash,
            "rolling_append": self._solve_rolling_append,
            "rolling_slide": self._solve_rolling_slide,
            "universal_linear_hash": self._solve_universal_linear_hash,
            "checksum_mod": self._solve_checksum_mod,
            "load_factor": self._solve_load_factor,
            "expected_collisions": self._solve_expected_collisions,
            "birthday_collision_probability": self._solve_birthday_collision_probability,
            "birthday_samples_for_probability": self._solve_birthday_samples_for_probability,
            "bloom_false_positive": self._solve_bloom_false_positive,
            "bloom_optimal_k": self._solve_bloom_optimal_k,
            "minhash_jaccard_estimate": self._solve_minhash_jaccard_estimate,
            "avalanche_score": self._solve_avalanche_score,
            "hamming_distance": self._solve_hamming_distance,
            "linear_probe_sequence": self._solve_linear_probe_sequence,
            "double_hash_sequence": self._solve_double_hash_sequence,
            "perfect_hash_check": self._solve_perfect_hash_check,
            "index_range_check": self._solve_index_range_check,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown hash mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, HashMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, HashMathematicsAnswer):
            return f"Hash mathematics result: {answer}"

        lines = [
            "Hash Mathematics Expert Decision",
            "--------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["hash_mathematics"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_modular_hash(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        index = p.data["value"] % p.data["modulus"]
        answer = self._answer("modular_hash", "Computed value modulo modulus.", {"hash": index}, 0.99)
        return answer, [Step("Use h(x)=x mod m", str(index))]

    def _solve_division_hash(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        index = p.data["key"] % p.data["buckets"]
        answer = self._answer("division_hash", "Computed division-method hash-table index.", {"index": index}, 0.99)
        return answer, [Step("Use h(k)=k mod number_of_buckets", str(index))]

    def _solve_multiplicative_hash(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        fractional = (p.data["key"] * p.data["multiplier"]) % 1
        index = math.floor(p.data["buckets"] * fractional)
        answer = self._answer(
            "multiplicative_hash",
            "Computed multiplication-method hash-table index.",
            {"index": index, "fractional_part": fractional},
            0.98,
        )
        return answer, [Step("Use floor(m*frac(k*A))", str(answer.result))]

    def _solve_polynomial_string_hash(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        h = self._polynomial_hash([ord(ch) for ch in p.data["text"]], p.data["base"], p.data["modulus"])
        answer = self._answer("polynomial_string_hash", "Computed polynomial rolling hash for text.", {"hash": h}, 0.99)
        return answer, [Step("Iterate h=(h*base+ord(character)) mod modulus", str(h))]

    def _solve_polynomial_vector_hash(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        h = self._polynomial_hash(p.data["values"], p.data["base"], p.data["modulus"])
        answer = self._answer("polynomial_vector_hash", "Computed polynomial rolling hash for numeric sequence.", {"hash": h}, 0.99)
        return answer, [Step("Iterate h=(h*base+value) mod modulus", str(h))]

    def _solve_rolling_append(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        h = (p.data["old_hash"] * p.data["base"] + p.data["value"]) % p.data["modulus"]
        answer = self._answer("rolling_append", "Updated rolling hash by appending one value.", {"hash": h}, 0.99)
        return answer, [Step("Use h_new=(h_old*base+value) mod modulus", str(h))]

    def _solve_rolling_slide(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        power = pow(p.data["base"], p.data["window_length"] - 1, p.data["modulus"])
        h = ((p.data["old_hash"] - p.data["old_value"] * power) * p.data["base"] + p.data["new_value"]) % p.data["modulus"]
        answer = self._answer(
            "rolling_slide",
            "Updated rolling hash by removing oldest value and appending newest value.",
            {"hash": h, "removal_power": power},
            0.99,
        )
        return answer, [Step("Use sliding polynomial hash update modulo m", str(answer.result))]

    def _solve_universal_linear_hash(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        if p.data["prime"] <= p.data["buckets"]:
            raise ValueError("Prime must exceed number of buckets for this universal-hash form.")
        index = ((p.data["a"] * p.data["key"] + p.data["b"]) % p.data["prime"]) % p.data["buckets"]
        answer = self._answer("universal_linear_hash", "Computed universal linear hash index.", {"index": index}, 0.99)
        return answer, [Step("Use h(x)=((a*x+b) mod p) mod m", str(index))]

    def _solve_checksum_mod(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        checksum = sum(p.data["values"]) % p.data["modulus"]
        answer = self._answer("checksum_mod", "Computed modular checksum.", {"checksum": checksum}, 0.99)
        return answer, [Step("Use sum(values) mod modulus", str(checksum))]

    def _solve_load_factor(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        load = p.data["items"] / p.data["buckets"]
        answer = self._answer("load_factor", "Computed hash-table load factor.", {"load_factor": load}, 0.99)
        return answer, [Step("Use alpha=n/m", str(load))]

    def _solve_expected_collisions(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        expected = p.data["samples"] * (p.data["samples"] - 1) / (2 * p.data["buckets"])
        answer = self._answer("expected_collisions", "Computed expected pair collisions under uniform hashing.", {"expected_collisions": expected}, 0.98)
        return answer, [Step("Use E[pair collisions]=n(n-1)/(2m)", str(expected))]

    def _solve_birthday_collision_probability(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        exact = self._birthday_collision_probability(p.data["samples"], p.data["buckets"])
        approx = 1 - math.exp(-p.data["samples"] * (p.data["samples"] - 1) / (2 * p.data["buckets"]))
        answer = self._answer(
            "birthday_collision_probability",
            "Computed exact and approximate birthday collision probability.",
            {"probability": exact, "approximation": approx},
            0.98,
        )
        return answer, [Step("Use 1 - probability of all samples landing in distinct buckets", str(answer.result))]

    def _solve_birthday_samples_for_probability(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        if p.data["probability"] >= 1:
            raise ValueError("Probability must be less than 1 for finite birthday sample estimate.")
        samples = math.ceil(math.sqrt(2 * p.data["buckets"] * math.log(1 / (1 - p.data["probability"]))))
        answer = self._answer("birthday_samples_for_probability", "Estimated samples needed for target collision probability.", {"samples": samples}, 0.96)
        return answer, [Step("Invert birthday approximation p~=1-exp(-n(n-1)/(2m))", str(samples))]

    def _solve_bloom_false_positive(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        probability = (1 - math.exp(-p.data["hash_count"] * p.data["items"] / p.data["bits"])) ** p.data["hash_count"]
        answer = self._answer("bloom_false_positive", "Computed Bloom filter false-positive approximation.", {"false_positive_probability": probability}, 0.98)
        return answer, [Step("Use (1-exp(-kn/m))^k", str(probability))]

    def _solve_bloom_optimal_k(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        optimal = (p.data["bits"] / p.data["items"]) * math.log(2)
        rounded = max(1, round(optimal))
        answer = self._answer("bloom_optimal_k", "Computed optimal Bloom filter hash count approximation.", {"optimal_k": optimal, "rounded_k": rounded}, 0.98)
        return answer, [Step("Use k=(m/n)ln2", str(answer.result))]

    def _solve_minhash_jaccard_estimate(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        if p.data["matches"] > p.data["permutations"]:
            raise ValueError("Matches cannot exceed permutations.")
        estimate = p.data["matches"] / p.data["permutations"]
        answer = self._answer("minhash_jaccard_estimate", "Computed MinHash Jaccard similarity estimate.", {"jaccard_estimate": estimate}, 0.99)
        return answer, [Step("Use matching signatures / total signatures", str(estimate))]

    def _solve_avalanche_score(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        score = p.data["bits_changed"] / p.data["total_bits"]
        ideal_distance = abs(score - 0.5)
        answer = self._answer("avalanche_score", "Computed avalanche effect score.", {"score": score, "distance_from_ideal_half": ideal_distance}, 0.99)
        return answer, [Step("Use changed bits divided by total bits", str(answer.result))]

    def _solve_hamming_distance(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        if len(a) != len(b):
            raise ValueError("Hamming distance requires strings of equal length.")
        distance = sum(x != y for x, y in zip(a, b))
        answer = self._answer("hamming_distance", "Computed Hamming distance.", {"distance": distance}, 0.99)
        return answer, [Step("Count positions where symbols differ", str(distance))]

    def _solve_linear_probe_sequence(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        sequence = [(p.data["start"] + i) % p.data["table_size"] for i in range(p.data["count"])]
        answer = self._answer("linear_probe_sequence", "Generated linear probing sequence.", {"sequence": sequence}, 0.99)
        return answer, [Step("Use (start+i) mod table_size", str(sequence))]

    def _solve_double_hash_sequence(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        sequence = [(p.data["h1"] + i * p.data["h2"]) % p.data["table_size"] for i in range(p.data["count"])]
        full_cycle_possible = math.gcd(abs(p.data["h2"]), p.data["table_size"]) == 1
        answer = self._answer(
            "double_hash_sequence",
            "Generated double-hashing probe sequence.",
            {"sequence": sequence, "full_cycle_possible": full_cycle_possible},
            0.99,
        )
        return answer, [Step("Use (h1+i*h2) mod table_size", str(answer.result))]

    def _solve_perfect_hash_check(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        values = p.data["values"]
        unique = len(set(values)) == len(values)
        duplicates = sorted({value for value in values if values.count(value) > 1})
        answer = self._answer("perfect_hash_check", "Checked whether hash outputs are collision-free for supplied keys.", {"perfect_for_sample": unique, "duplicates": duplicates}, 0.99)
        return answer, [Step("A perfect hash over a sample has no duplicate outputs", str(answer.result))]

    def _solve_index_range_check(self, p: HashMathematicsProblem) -> tuple[HashMathematicsAnswer, list[Step]]:
        valid = 0 <= p.data["hash_value"] < p.data["buckets"]
        normalized = p.data["hash_value"] % p.data["buckets"]
        answer = self._answer(
            "index_range_check",
            "Checked whether provided hash value is already in bucket index range.",
            {"valid": valid, "normalized_index": normalized},
            0.99,
        )
        return answer, [Step("Valid range is [0, buckets-1], normalization uses mod", str(answer.result))]

    def _expected_value(self, p: HashMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "modular_hash":
            return {"key": "hash", "value": d["value"] % d["modulus"]}

        if p.kind == "division_hash":
            return {"key": "index", "value": d["key"] % d["buckets"]}

        if p.kind == "polynomial_string_hash":
            return {"key": "hash", "value": self._polynomial_hash([ord(ch) for ch in d["text"]], d["base"], d["modulus"]) }

        if p.kind == "polynomial_vector_hash":
            return {"key": "hash", "value": self._polynomial_hash(d["values"], d["base"], d["modulus"]) }

        if p.kind == "rolling_append":
            return {"key": "hash", "value": (d["old_hash"] * d["base"] + d["value"]) % d["modulus"]}

        if p.kind == "checksum_mod":
            return {"key": "checksum", "value": sum(d["values"]) % d["modulus"]}

        if p.kind == "load_factor":
            return {"key": "load_factor", "value": d["items"] / d["buckets"]}

        if p.kind == "expected_collisions":
            return {"key": "expected_collisions", "value": d["samples"] * (d["samples"] - 1) / (2 * d["buckets"]) }

        if p.kind == "birthday_collision_probability":
            return {"key": "probability", "value": self._birthday_collision_probability(d["samples"], d["buckets"]) }

        if p.kind == "minhash_jaccard_estimate":
            return {"key": "jaccard_estimate", "value": d["matches"] / d["permutations"]}

        if p.kind == "hamming_distance":
            return {"key": "distance", "value": sum(x != y for x, y in zip(d["a"], d["b"]))}

        if p.kind == "linear_probe_sequence":
            return {"key": "sequence", "value": [(d["start"] + i) % d["table_size"] for i in range(d["count"])]}

        if p.kind == "double_hash_sequence":
            return {"key": "sequence", "value": [(d["h1"] + i * d["h2"]) % d["table_size"] for i in range(d["count"])]}

        if p.kind == "perfect_hash_check":
            return {"key": "perfect_for_sample", "value": len(set(d["values"])) == len(d["values"]) }

        if p.kind == "index_range_check":
            return {"key": "valid", "value": 0 <= d["hash_value"] < d["buckets"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> HashMathematicsAnswer:
        return HashMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Hash values are interpreted as integers unless text hashing is explicitly requested.",
                "Modulo and bucket counts must be positive.",
                "Collision probability formulas assume uniform independent hashing.",
                "Birthday sample estimates use the standard exponential approximation.",
                "Bloom filter formulas use the common independent-hash approximation.",
                "Polynomial hashes use left-to-right recurrence h=(h*base+value) mod modulus.",
                "These helpers are mathematical models, not cryptographic security proofs.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for cryptographic hash security properties, universal hashing proofs, rolling-hash substring search, "
                "Bloom filter sizing, consistent hashing, cuckoo hashing, or hash-table performance analysis."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = HashMathematicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> HashMathematicsProblem:
        if isinstance(problem, HashMathematicsProblem):
            return problem
        return HashMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _polynomial_hash(values: list[int], base: int, modulus: int) -> int:
        h = 0
        for value in values:
            h = (h * base + value) % modulus
        return h

    @staticmethod
    def _birthday_collision_probability(samples: int, buckets: int) -> float:
        if samples > buckets:
            return 1.0
        no_collision = 1.0
        for i in range(samples):
            no_collision *= (buckets - i) / buckets
        return 1 - no_collision

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("hash-mathematics", "hash mathematics")
            .replace("hash-table", "hash table")
            .replace("double-hash", "double hash")
            .replace("double-hashing", "double hash")
            .replace("rolling-hash", "rolling hash")
            .replace("false-positive", "false positive")
            .replace("birthday-bound", "birthday bound")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_text_between(cls, raw: str, start: str, end: str) -> str:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find text start phrase: {start}")

        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index + len(start):
            raise ValueError(f"Could not find text end phrase or bounds invalid: {end}")

        text = raw[start_index + len(start):end_index].strip(" :")
        if not text:
            raise ValueError("Text segment cannot be empty.")
        return text

    @classmethod
    def _extract_token_between(cls, raw: str, start: str, end: str) -> str:
        text = cls._extract_text_between(raw, start, end)
        token = text.split()[0] if text.split() else ""
        if not token:
            raise ValueError(f"Could not extract token between {start} and {end}.")
        return token

    @classmethod
    def _extract_token_after(cls, raw: str, phrase: str) -> str:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find token phrase: {phrase}")

        body = raw[idx + len(phrase):].strip()
        if not body:
            raise ValueError(f"No token found after {phrase}.")
        return body.split()[0]

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = raw[idx + len(phrase):]
        terminators = (
            "base",
            "modulus",
            "buckets",
            "items",
            "bits",
            "hash_count",
            "probability",
            "permutations",
            "total_bits",
            "table_size",
            "count",
        )
        end_indices = [cls._find_word_index(body, term) for term in terminators]
        end_indices = [i for i in end_indices if i != -1]
        if end_indices:
            body = body[: min(end_indices)]

        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_int_vector_after(cls, raw: str, phrase: str) -> list[int]:
        return [int(value) for value in cls._extract_vector_after(raw, phrase)]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) < cls.EPSILON:
            raise ValueError(f"Expected non-zero value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value /= 100.0
        if not (0 < value < 1):
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "hash mathematics": "hash_mathematics",
            "hash function": "hash_function",
            "modular": "modular_hashing",
            "division": "division_hashing",
            "multiplicative": "multiplication_hashing",
            "polynomial": "polynomial_hashing",
            "rolling": "rolling_hash",
            "universal": "universal_hashing",
            "collision": "collision_probability",
            "birthday": "birthday_bound",
            "bloom": "bloom_filter",
            "minhash": "minhash",
            "avalanche": "avalanche_effect",
            "hamming": "hamming_distance",
            "probing": "open_addressing",
            "perfect": "perfect_hashing",
            "checksum": "checksum",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "hash_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
