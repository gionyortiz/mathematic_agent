"""Coding Theory Expert Agent.

Complete mathematical coding-theory reasoning subsystem.

Handles:
- binary words
- Hamming distance
- Hamming weight
- code rate
- minimum distance
- error detection capacity
- error correction capacity
- parity bit generation
- even parity checks
- repetition codes
- majority decoding
- linear block code encoding
- generator matrices
- parity-check matrices
- syndrome calculation
- simple syndrome decoding
- Hamming(7,4) encoding
- Hamming(7,4) syndrome correction
- Shannon channel capacity for binary symmetric channel
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CodingTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CodingTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CodingTheoryExpert(ExpertModule):
    name = "coding_theory"
    description = (
        "Coding theory expert for error detection, error correction, Hamming distance, "
        "Hamming weight, linear block codes, generator matrices, parity-check matrices, "
        "syndrome decoding, Hamming(7,4), repetition codes, code rate, and channel capacity."
    )

    HAMMING_7_4_G = [
        [1, 0, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ]

    HAMMING_7_4_H = [
        [1, 1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0, 1],
    ]

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define coding theory",
            "define hamming distance",
            "hamming distance 101101 and 100001",
            "hamming weight 101101",
            "code rate k 4 n 7",
            "minimum distance codewords 000 111 101",
            "detect correct from distance 3",
            "even parity encode 1011",
            "even parity check 10110",
            "repetition encode bit 1 n 5",
            "majority decode 11101",
            "linear encode message 101 generator 1 0 1;0 1 1;1 1 0",
            "syndrome word 1011011 parity check 1 0 1 1 0 0 0;0 1 1 0 1 0 0;1 1 0 0 0 1 0",
            "hamming74 encode 1011",
            "hamming74 syndrome 1011011",
            "hamming74 correct 1011011",
            "binary symmetric capacity p 0.1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "coding theory",
            "error correcting code",
            "error correction",
            "error detection",
            "hamming distance",
            "hamming weight",
            "hamming code",
            "hamming74",
            "hamming(7,4)",
            "linear block code",
            "generator matrix",
            "parity check",
            "parity-check",
            "syndrome",
            "syndrome decoding",
            "minimum distance",
            "code rate",
            "repetition code",
            "majority decode",
            "even parity",
            "binary symmetric",
            "channel capacity",
            "cyclic code",
            "shannon",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CodingTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "hamming distance"):
            words = self._extract_binary_words(q)
            self._require_count(words, 2, "Hamming distance requires two binary words.")
            return CodingTheoryProblem(
                kind="hamming_distance",
                raw_query=raw,
                data={"a": words[0], "b": words[1]},
            ).__dict__

        if self._mentions(q, "hamming weight"):
            word = self._extract_binary_words(q)[0]
            return CodingTheoryProblem(
                kind="hamming_weight",
                raw_query=raw,
                data={"word": word},
            ).__dict__

        if self._mentions(q, "code rate"):
            return CodingTheoryProblem(
                kind="code_rate",
                raw_query=raw,
                data={
                    "k": int(self._extract_number_after(q, ("k",))),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "minimum distance"):
            words = self._extract_binary_words(q)
            return CodingTheoryProblem(
                kind="minimum_distance",
                raw_query=raw,
                data={"codewords": words},
            ).__dict__

        if self._mentions(q, "detect correct from distance"):
            distance = int(self._extract_number_after(q, ("distance", "d"), default=self._last_number(q)))
            return CodingTheoryProblem(
                kind="detect_correct_capacity",
                raw_query=raw,
                data={"minimum_distance": distance},
            ).__dict__

        if self._mentions(q, "even parity encode"):
            word = self._extract_binary_words(q)[0]
            return CodingTheoryProblem(
                kind="even_parity_encode",
                raw_query=raw,
                data={"word": word},
            ).__dict__

        if self._mentions(q, "even parity check"):
            word = self._extract_binary_words(q)[0]
            return CodingTheoryProblem(
                kind="even_parity_check",
                raw_query=raw,
                data={"word": word},
            ).__dict__

        if self._mentions(q, "repetition encode"):
            bit = int(self._extract_number_after(q, ("bit",)))
            n = int(self._extract_number_after(q, ("n",)))
            return CodingTheoryProblem(
                kind="repetition_encode",
                raw_query=raw,
                data={"bit": bit, "n": n},
            ).__dict__

        if self._mentions(q, "majority decode"):
            word = self._extract_binary_words(q)[0]
            return CodingTheoryProblem(
                kind="majority_decode",
                raw_query=raw,
                data={"word": word},
            ).__dict__

        if self._mentions(q, "linear encode"):
            message = self._extract_binary_words(q)[0]
            matrix = self._extract_matrix_after(raw, "generator")
            return CodingTheoryProblem(
                kind="linear_encode",
                raw_query=raw,
                data={"message": message, "generator": matrix},
            ).__dict__

        if self._mentions(q, "hamming74 encode", "hamming(7,4) encode"):
            message = self._extract_binary_words(q)[0]
            return CodingTheoryProblem(
                kind="hamming74_encode",
                raw_query=raw,
                data={"message": message},
            ).__dict__

        if self._mentions(q, "hamming74 syndrome", "hamming(7,4) syndrome"):
            word = self._extract_binary_words(q)[0]
            return CodingTheoryProblem(
                kind="hamming74_syndrome",
                raw_query=raw,
                data={"word": word},
            ).__dict__

        if self._mentions(q, "hamming74 correct", "hamming(7,4) correct"):
            word = self._extract_binary_words(q)[0]
            return CodingTheoryProblem(
                kind="hamming74_correct",
                raw_query=raw,
                data={"word": word},
            ).__dict__

        if self._mentions(q, "syndrome"):
            word = self._extract_binary_words(q)[0]
            matrix = self._extract_matrix_after(raw, "parity check")
            return CodingTheoryProblem(
                kind="syndrome",
                raw_query=raw,
                data={"word": word, "parity_check": matrix},
            ).__dict__

        if self._mentions(q, "binary symmetric capacity", "channel capacity"):
            p_error = self._extract_probability_after(q, ("p", "error", "probability"))
            return CodingTheoryProblem(
                kind="binary_symmetric_capacity",
                raw_query=raw,
                data={"p": p_error},
            ).__dict__

        raise ValueError("Could not parse coding theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "hamming_distance": self._solve_hamming_distance,
            "hamming_weight": self._solve_hamming_weight,
            "code_rate": self._solve_code_rate,
            "minimum_distance": self._solve_minimum_distance,
            "detect_correct_capacity": self._solve_detect_correct_capacity,
            "even_parity_encode": self._solve_even_parity_encode,
            "even_parity_check": self._solve_even_parity_check,
            "repetition_encode": self._solve_repetition_encode,
            "majority_decode": self._solve_majority_decode,
            "linear_encode": self._solve_linear_encode,
            "syndrome": self._solve_syndrome,
            "hamming74_encode": self._solve_hamming74_encode,
            "hamming74_syndrome": self._solve_hamming74_syndrome,
            "hamming74_correct": self._solve_hamming74_correct,
            "binary_symmetric_capacity": self._solve_binary_symmetric_capacity,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown coding theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CodingTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CodingTheoryAnswer):
            return f"Coding theory result: {answer}"

        lines = [
            "Coding Theory Expert Decision",
            "-----------------------------",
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
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("coding_theory"))

        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_hamming_distance(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        a = self._validate_binary_word(p.data["a"])
        b = self._validate_binary_word(p.data["b"])

        if len(a) != len(b):
            raise ValueError("Hamming distance requires equal-length words.")

        distance = sum(x != y for x, y in zip(a, b))

        answer = self._answer(
            "hamming_distance",
            "Computed Hamming distance between two binary words.",
            {"a": a, "b": b, "hamming_distance": distance},
            0.99,
        )
        return answer, [Step("Count positions where bits differ", str(distance))]

    def _solve_hamming_weight(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        word = self._validate_binary_word(p.data["word"])
        weight = word.count("1")

        answer = self._answer(
            "hamming_weight",
            "Computed Hamming weight as number of 1 bits.",
            {"word": word, "hamming_weight": weight},
            0.99,
        )
        return answer, [Step("Count 1 bits", str(weight))]

    def _solve_code_rate(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        k = self._positive_int(p.data["k"], "k")
        n = self._positive_int(p.data["n"], "n")

        if k > n:
            raise ValueError("Code dimension k cannot exceed block length n.")

        rate = k / n

        answer = self._answer(
            "code_rate",
            "Computed code rate R=k/n.",
            {"k": k, "n": n, "rate": rate},
            0.99,
        )
        return answer, [Step("Divide dimension by block length", str(rate))]

    def _solve_minimum_distance(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        codewords = [self._validate_binary_word(word) for word in p.data["codewords"]]
        self._require_count(codewords, 2, "Minimum distance requires at least two codewords.")

        lengths = {len(word) for word in codewords}
        if len(lengths) != 1:
            raise ValueError("All codewords must have equal length.")

        distances = []
        minimum = math.inf

        for i, a in enumerate(codewords):
            for b in codewords[i + 1 :]:
                distance = sum(x != y for x, y in zip(a, b))
                distances.append({"a": a, "b": b, "distance": distance})
                minimum = min(minimum, distance)

        answer = self._answer(
            "minimum_distance",
            "Computed minimum pairwise Hamming distance of the code.",
            {"codewords": codewords, "pairwise_distances": distances, "minimum_distance": int(minimum)},
            0.99,
        )
        return answer, [Step("Compute all pairwise Hamming distances", str(minimum))]

    def _solve_detect_correct_capacity(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        d = self._positive_int(p.data["minimum_distance"], "minimum distance")
        detects = d - 1
        corrects = (d - 1) // 2

        answer = self._answer(
            "error_detection_correction_capacity",
            "Computed detection and correction capability from minimum distance.",
            {"minimum_distance": d, "detectable_errors": detects, "correctable_errors": corrects},
            0.99,
        )
        return answer, [Step("Use detect=d-1 and correct=floor((d-1)/2)", f"detect={detects}, correct={corrects}")]

    def _solve_even_parity_encode(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        word = self._validate_binary_word(p.data["word"])
        parity = word.count("1") % 2
        encoded = word + str(parity)

        answer = self._answer(
            "even_parity_encode",
            "Appended parity bit so total number of 1s is even.",
            {"word": word, "parity_bit": parity, "encoded": encoded},
            0.99,
        )
        return answer, [Step("Choose parity bit", f"parity={parity}, encoded={encoded}")]

    def _solve_even_parity_check(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        word = self._validate_binary_word(p.data["word"])
        valid = word.count("1") % 2 == 0

        answer = self._answer(
            "even_parity_check",
            "Checked whether binary word has even parity.",
            {"word": word, "valid_even_parity": valid},
            0.99,
        )
        return answer, [Step("Check total number of 1 bits is even", str(valid))]

    def _solve_repetition_encode(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        bit = int(p.data["bit"])
        n = self._positive_int(p.data["n"], "n")

        if bit not in {0, 1}:
            raise ValueError("bit must be 0 or 1.")

        encoded = str(bit) * n

        answer = self._answer(
            "repetition_code",
            "Encoded bit using repetition code.",
            {"bit": bit, "n": n, "encoded": encoded},
            0.99,
        )
        return answer, [Step("Repeat bit n times", encoded)]

    def _solve_majority_decode(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        word = self._validate_binary_word(p.data["word"])
        ones = word.count("1")
        zeros = word.count("0")

        if ones == zeros:
            decoded = None
            confidence_note = "tie"
        else:
            decoded = 1 if ones > zeros else 0
            confidence_note = "majority found"

        answer = self._answer(
            "majority_decode",
            "Decoded repetition word by majority vote.",
            {"word": word, "zeros": zeros, "ones": ones, "decoded": decoded, "status": confidence_note},
            0.98,
        )
        return answer, [Step("Compare zeros and ones", f"decoded={decoded}")]

    def _solve_linear_encode(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        message = self._validate_binary_word(p.data["message"])
        generator = self._validate_binary_matrix(p.data["generator"])

        if len(message) != len(generator):
            raise ValueError("Message length must equal number of generator rows.")

        encoded_bits = self._vector_matrix_mod2([int(bit) for bit in message], generator)
        encoded = "".join(str(bit) for bit in encoded_bits)

        answer = self._answer(
            "linear_block_code_encoding",
            "Encoded message using binary generator matrix over GF(2).",
            {"message": message, "generator": generator, "encoded": encoded},
            0.98,
        )
        return answer, [Step("Compute message x generator mod 2", encoded)]

    def _solve_syndrome(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        word = self._validate_binary_word(p.data["word"])
        h = self._validate_binary_matrix(p.data["parity_check"])
        syndrome_bits = self._syndrome(word, h)
        syndrome = "".join(str(bit) for bit in syndrome_bits)

        answer = self._answer(
            "syndrome",
            "Computed syndrome s = H c^T over GF(2).",
            {"word": word, "parity_check": h, "syndrome": syndrome, "is_codeword": syndrome == "0" * len(h)},
            0.98,
        )
        return answer, [Step("Compute H times word transpose mod 2", syndrome)]

    def _solve_hamming74_encode(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        message = self._validate_binary_word(p.data["message"])

        if len(message) != 4:
            raise ValueError("Hamming(7,4) encoding requires a 4-bit message.")

        bits = self._vector_matrix_mod2([int(bit) for bit in message], self.HAMMING_7_4_G)
        encoded = "".join(str(bit) for bit in bits)

        answer = self._answer(
            "hamming74_encode",
            "Encoded 4-bit message using Hamming(7,4) generator matrix.",
            {"message": message, "encoded": encoded},
            0.98,
        )
        return answer, [Step("Multiply message by Hamming(7,4) generator matrix mod 2", encoded)]

    def _solve_hamming74_syndrome(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        word = self._validate_binary_word(p.data["word"])

        if len(word) != 7:
            raise ValueError("Hamming(7,4) syndrome requires a 7-bit word.")

        syndrome_bits = self._syndrome(word, self.HAMMING_7_4_H)
        syndrome = "".join(str(bit) for bit in syndrome_bits)

        answer = self._answer(
            "hamming74_syndrome",
            "Computed Hamming(7,4) syndrome.",
            {"word": word, "syndrome": syndrome, "is_codeword": syndrome == "000"},
            0.98,
        )
        return answer, [Step("Compute Hamming(7,4) syndrome", syndrome)]

    def _solve_hamming74_correct(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        word = self._validate_binary_word(p.data["word"])

        if len(word) != 7:
            raise ValueError("Hamming(7,4) correction requires a 7-bit word.")

        syndrome_bits = self._syndrome(word, self.HAMMING_7_4_H)
        syndrome = "".join(str(bit) for bit in syndrome_bits)

        error_position = self._hamming74_error_position(syndrome_bits)
        corrected = list(word)

        if error_position is not None:
            corrected[error_position] = "1" if corrected[error_position] == "0" else "0"

        corrected_word = "".join(corrected)

        answer = self._answer(
            "hamming74_correction",
            "Corrected a single-bit error using Hamming(7,4) syndrome.",
            {
                "received": word,
                "syndrome": syndrome,
                "error_position_zero_indexed": error_position,
                "corrected": corrected_word,
            },
            0.96,
        )
        return answer, [Step("Map syndrome to error column and flip bit", corrected_word)]

    def _solve_binary_symmetric_capacity(self, p: CodingTheoryProblem) -> tuple[CodingTheoryAnswer, list[Step]]:
        error_probability = self._probability(p.data["p"], "p")
        entropy = self._binary_entropy(error_probability)
        capacity = 1 - entropy

        answer = self._answer(
            "binary_symmetric_channel_capacity",
            "Computed binary symmetric channel capacity C = 1 - H2(p).",
            {"p": error_probability, "binary_entropy": entropy, "capacity": capacity},
            0.99,
        )
        return answer, [Step("Use C=1-H2(p)", str(capacity))]

    def _expected_value(self, p: CodingTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "hamming_distance":
            return {"key": "hamming_distance", "value": sum(a != b for a, b in zip(d["a"], d["b"]))}

        if p.kind == "hamming_weight":
            return {"key": "hamming_weight", "value": d["word"].count("1")}

        if p.kind == "code_rate":
            return {"key": "rate", "value": d["k"] / d["n"]}

        if p.kind == "minimum_distance":
            words = d["codewords"]
            minimum = min(sum(x != y for x, y in zip(a, b)) for i, a in enumerate(words) for b in words[i + 1 :])
            return {"key": "minimum_distance", "value": minimum}

        if p.kind == "detect_correct_capacity":
            return {"key": "correctable_errors", "value": (d["minimum_distance"] - 1) // 2}

        if p.kind == "even_parity_encode":
            parity = d["word"].count("1") % 2
            return {"key": "encoded", "value": d["word"] + str(parity)}

        if p.kind == "even_parity_check":
            return {"key": "valid_even_parity", "value": d["word"].count("1") % 2 == 0}

        if p.kind == "repetition_encode":
            return {"key": "encoded", "value": str(d["bit"]) * d["n"]}

        if p.kind == "majority_decode":
            word = d["word"]
            ones = word.count("1")
            zeros = word.count("0")
            decoded = None if ones == zeros else 1 if ones > zeros else 0
            return {"key": "decoded", "value": decoded}

        if p.kind == "linear_encode":
            bits = self._vector_matrix_mod2([int(bit) for bit in d["message"]], d["generator"])
            return {"key": "encoded", "value": "".join(str(bit) for bit in bits)}

        if p.kind == "syndrome":
            syndrome = self._syndrome(d["word"], d["parity_check"])
            return {"key": "syndrome", "value": "".join(str(bit) for bit in syndrome)}

        if p.kind == "hamming74_encode":
            bits = self._vector_matrix_mod2([int(bit) for bit in d["message"]], self.HAMMING_7_4_G)
            return {"key": "encoded", "value": "".join(str(bit) for bit in bits)}

        if p.kind == "hamming74_syndrome":
            syndrome = self._syndrome(d["word"], self.HAMMING_7_4_H)
            return {"key": "syndrome", "value": "".join(str(bit) for bit in syndrome)}

        if p.kind == "hamming74_correct":
            syndrome_bits = self._syndrome(d["word"], self.HAMMING_7_4_H)
            error_position = self._hamming74_error_position(syndrome_bits)
            corrected = list(d["word"])
            if error_position is not None:
                corrected[error_position] = "1" if corrected[error_position] == "0" else "0"
            return {"key": "corrected", "value": "".join(corrected)}

        if p.kind == "binary_symmetric_capacity":
            return {"key": "capacity", "value": 1 - self._binary_entropy(d["p"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CodingTheoryAnswer:
        return CodingTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Binary codes are over GF(2).",
                "Matrix operations are performed modulo 2.",
                "Words are interpreted as strings of 0s and 1s.",
                "Syndrome correction is limited to single-error correction for the implemented Hamming(7,4) helper.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for BCH, Reed-Solomon, cyclic codes, LDPC, or full syndrome decoder tables."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CodingTheoryProblem:
        if isinstance(problem, CodingTheoryProblem):
            return problem
        return CodingTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _validate_binary_word(word: str) -> str:
        cleaned = word.strip()
        if not cleaned or any(bit not in "01" for bit in cleaned):
            raise ValueError("Expected a nonempty binary word.")
        return cleaned

    @staticmethod
    def _validate_binary_matrix(matrix: list[list[int]]) -> list[list[int]]:
        if not matrix or not matrix[0]:
            raise ValueError("Matrix cannot be empty.")

        width = len(matrix[0])
        for row in matrix:
            if len(row) != width:
                raise ValueError("Matrix rows must have equal length.")
            if any(value not in {0, 1} for value in row):
                raise ValueError("Matrix entries must be 0 or 1.")

        return matrix

    @staticmethod
    def _vector_matrix_mod2(vector: list[int], matrix: list[list[int]]) -> list[int]:
        if len(vector) != len(matrix):
            raise ValueError("Vector length must equal number of matrix rows.")

        output_length = len(matrix[0])
        result = []

        for col in range(output_length):
            value = sum(vector[row] * matrix[row][col] for row in range(len(vector))) % 2
            result.append(value)

        return result

    @staticmethod
    def _syndrome(word: str, parity_check: list[list[int]]) -> list[int]:
        bits = [int(bit) for bit in word]

        if any(len(row) != len(bits) for row in parity_check):
            raise ValueError("Parity-check matrix width must match word length.")

        return [sum(row[i] * bits[i] for i in range(len(bits))) % 2 for row in parity_check]

    @classmethod
    def _hamming74_error_position(cls, syndrome_bits: list[int]) -> int | None:
        if syndrome_bits == [0, 0, 0]:
            return None

        columns = list(zip(*cls.HAMMING_7_4_H))
        syndrome_tuple = tuple(syndrome_bits)

        for index, column in enumerate(columns):
            if tuple(column) == syndrome_tuple:
                return index

        return None

    @staticmethod
    def _binary_entropy(p: float) -> float:
        if p in {0.0, 1.0}:
            return 0.0
        return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("parity-check", "parity check")
            .replace("hamming(7,4)", "hamming74")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_binary_words(query: str) -> list[str]:
        return re.findall(r"\b[01]{2,}\b|\b[01]\b", query)

    @staticmethod
    def _require_count(values: list[Any], minimum: int, message: str) -> None:
        if len(values) < minimum:
            raise ValueError(message)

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
    def _last_number(cls, query: str) -> float:
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query)]
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        return cls._probability(float(value), anchors[0])

    @staticmethod
    def _extract_matrix_after(raw: str, phrase: str) -> list[list[int]]:
        low = raw.lower()
        idx = low.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")

        body = raw[idx + len(phrase) :].strip(" :")
        rows = [row.strip() for row in body.split(";") if row.strip()]
        matrix = []

        for row in rows:
            values = [int(value) for value in re.findall(r"\b[01]\b", row)]
            if not values:
                compact = re.findall(r"\b[01]{2,}\b", row)
                if compact:
                    values = [int(bit) for bit in compact[0]]
            if values:
                matrix.append(values)

        return matrix

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "coding theory": "coding_theory",
            "error correction": "error_correction",
            "error detection": "error_detection",
            "hamming distance": "hamming_distance",
            "hamming weight": "hamming_weight",
            "hamming code": "hamming_code",
            "linear block code": "linear_block_code",
            "generator matrix": "generator_matrix",
            "parity check": "parity_check_matrix",
            "syndrome": "syndrome",
            "minimum distance": "minimum_distance",
            "code rate": "code_rate",
            "repetition code": "repetition_code",
            "binary symmetric": "binary_symmetric_channel",
            "channel capacity": "channel_capacity",
            "cyclic code": "cyclic_code",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "coding_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
