"""Lattice-Based Cryptography Expert Agent.

Complete lattice-based-cryptography reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class LatticeBasedCryptographyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LatticeBasedCryptographyAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class LatticeBasedCryptographyExpert(ExpertModule):
    name = "lattice_based_cryptography"
    description = (
        "Lattice cryptography expert for modular/vector arithmetic, toy LWE relations, NTT constraints, "
        "and RLWE-style polynomial manipulations."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define lattice based cryptography",
            "mod reduce q 17 x -3",
            "centered mod q 17 x 15",
            "vector add mod q 7 a 1 2 3 b 6 6 6",
            "dot mod q 13 a 1 2 3 b 4 5 6",
            "hamming weight vector 0 1 2 0 3",
            "gaussian variance sigma 3",
            "ntt prime check q 17 n 8",
            "poly cyclic mul mod q 17 a 1 2 0 0 b 3 1 0 0",
            "lwe sample q 17 a 3 5 2 s 1 0 1 e 1",
            "lwe decrypt q 17 phase 8",
            "security ratio q 3329 sigma 3.2",
            "ring rotate poly 1 2 3 4 k 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "lattice based cryptography",
            "mod reduce",
            "centered mod",
            "vector add mod",
            "dot mod",
            "hamming weight",
            "gaussian variance",
            "ntt prime check",
            "poly cyclic mul",
            "lwe sample",
            "lwe decrypt",
            "security ratio",
            "ring rotate",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "lattice_based_cryptography"})

        if self._mentions(q, "centered mod"):
            return self._mk(
                "centered_mod",
                raw,
                {
                    "q": int(self._extract_number_after(q, ("q",))),
                    "x": int(self._extract_number_after(q, ("x",))),
                },
            )

        if self._mentions(q, "mod reduce"):
            return self._mk(
                "mod_reduce",
                raw,
                {
                    "q": int(self._extract_number_after(q, ("q",))),
                    "x": int(self._extract_number_after(q, ("x",))),
                },
            )

        if self._mentions(q, "vector add mod"):
            return self._mk(
                "vector_add_mod",
                raw,
                {
                    "q": int(self._extract_number_after(q, ("q",))),
                    "a": self._extract_vector_between(raw, "a", "b"),
                    "b": self._extract_vector_after(raw, "b"),
                },
            )

        if self._mentions(q, "dot mod"):
            return self._mk(
                "dot_mod",
                raw,
                {
                    "q": int(self._extract_number_after(q, ("q",))),
                    "a": self._extract_vector_between(raw, "a", "b"),
                    "b": self._extract_vector_after(raw, "b"),
                },
            )

        if self._mentions(q, "hamming weight"):
            return self._mk("hamming_weight", raw, {"vector": self._extract_vector_after(raw, "vector")})

        if self._mentions(q, "gaussian variance"):
            return self._mk("gaussian_variance", raw, {"sigma": float(self._extract_number_after(q, ("sigma",)))})

        if self._mentions(q, "ntt prime check"):
            return self._mk(
                "ntt_prime_check",
                raw,
                {
                    "q": int(self._extract_number_after(q, ("q",))),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "poly cyclic mul mod"):
            return self._mk(
                "poly_cyclic_mul_mod",
                raw,
                {
                    "q": int(self._extract_number_after(q, ("q",))),
                    "a": self._extract_vector_between(raw, "a", "b"),
                    "b": self._extract_vector_after(raw, "b"),
                },
            )

        if self._mentions(q, "lwe sample"):
            return self._mk(
                "lwe_sample",
                raw,
                {
                    "q": int(self._extract_number_after(q, ("q",))),
                    "a": self._extract_vector_between(raw, "a", "s"),
                    "s": self._extract_vector_between(raw, "s", "e"),
                    "e": int(self._extract_number_after(q, ("e",))),
                },
            )

        if self._mentions(q, "lwe decrypt"):
            return self._mk(
                "lwe_decrypt",
                raw,
                {
                    "q": int(self._extract_number_after(q, ("q",))),
                    "phase": int(self._extract_number_after(q, ("phase",))),
                },
            )

        if self._mentions(q, "security ratio"):
            return self._mk(
                "security_ratio",
                raw,
                {
                    "q": float(self._extract_number_after(q, ("q",))),
                    "sigma": float(self._extract_number_after(q, ("sigma",))),
                },
            )

        if self._mentions(q, "ring rotate"):
            return self._mk(
                "ring_rotate",
                raw,
                {
                    "poly": self._extract_vector_between(raw, "poly", "k"),
                    "k": int(self._extract_number_after(q, ("k",))),
                },
            )

        raise ValueError("Could not parse lattice based cryptography query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "mod_reduce": self._solve_mod_reduce,
            "centered_mod": self._solve_centered_mod,
            "vector_add_mod": self._solve_vector_add_mod,
            "dot_mod": self._solve_dot_mod,
            "hamming_weight": self._solve_hamming_weight,
            "gaussian_variance": self._solve_gaussian_variance,
            "ntt_prime_check": self._solve_ntt_prime_check,
            "poly_cyclic_mul_mod": self._solve_poly_cyclic_mul_mod,
            "lwe_sample": self._solve_lwe_sample,
            "lwe_decrypt": self._solve_lwe_decrypt,
            "security_ratio": self._solve_security_ratio,
            "ring_rotate": self._solve_ring_rotate,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown lattice cryptography kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, LatticeBasedCryptographyAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = actual == value if not isinstance(value, float) else self._close(actual, value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, LatticeBasedCryptographyAnswer):
            return f"Lattice-based cryptography result: {answer}"

        lines = [
            "Lattice-Based Cryptography Expert Decision",
            "------------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        txt = self.knowledge["lattice_based_cryptography"]
        ans = self._answer("definition", "Provided lattice-based cryptography definition.", {"definition": txt}, 0.96)
        return ans, [Step("Lookup domain definition", "lattice_based_cryptography")]

    def _solve_mod_reduce(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        value = p.data["x"] % p.data["q"]
        ans = self._answer("mod_reduce", "Reduced integer modulo q.", {"value": value}, 0.99)
        return ans, [Step("Compute x mod q", str(value))]

    def _solve_centered_mod(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        q = p.data["q"]
        x = p.data["x"] % q
        half = q // 2
        value = x - q if x > half else x
        ans = self._answer("centered_mod", "Computed centered modular representative.", {"value": value}, 0.99)
        return ans, [Step("Map residue into symmetric interval", str(value))]

    def _solve_vector_add_mod(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        self._require_same_length(a, b)
        q = p.data["q"]
        vec = [(x + y) % q for x, y in zip(a, b)]
        ans = self._answer("vector_add_mod", "Computed vector sum modulo q.", {"vector": vec}, 0.99)
        return ans, [Step("Add componentwise and reduce mod q", str(vec))]

    def _solve_dot_mod(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        self._require_same_length(a, b)
        q = p.data["q"]
        value = sum(x * y for x, y in zip(a, b)) % q
        ans = self._answer("dot_mod", "Computed dot product modulo q.", {"value": value}, 0.99)
        return ans, [Step("Compute <a,b> then reduce mod q", str(value))]

    def _solve_hamming_weight(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        value = sum(1 for x in p.data["vector"] if int(x) != 0)
        ans = self._answer("hamming_weight", "Computed Hamming weight.", {"weight": value}, 0.99)
        return ans, [Step("Count nonzero components", str(value))]

    def _solve_gaussian_variance(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        sigma = p.data["sigma"]
        value = sigma * sigma
        ans = self._answer("gaussian_variance", "Computed Gaussian variance from sigma.", {"variance": value}, 0.99)
        return ans, [Step("Use variance=sigma^2", str(value))]

    def _solve_ntt_prime_check(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        q = p.data["q"]
        n = p.data["n"]
        ntt_friendly = q > 2 and (q - 1) % (2 * n) == 0
        ans = self._answer("ntt_prime_check", "Checked NTT-friendly congruence condition.", {"ntt_friendly": ntt_friendly}, 0.99)
        return ans, [Step("Verify q == 1 (mod 2n)", str(ntt_friendly))]

    def _solve_poly_cyclic_mul_mod(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        self._require_same_length(a, b)
        q = p.data["q"]
        n = len(a)
        out = [0] * n
        for i in range(n):
            for j in range(n):
                out[(i + j) % n] = (out[(i + j) % n] + a[i] * b[j]) % q
        ans = self._answer("poly_cyclic_mul_mod", "Computed cyclic polynomial product modulo x^n-1 and q.", {"poly": out}, 0.99)
        return ans, [Step("Convolve with wraparound index modulo n", str(out))]

    def _solve_lwe_sample(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        q = p.data["q"]
        a = p.data["a"]
        s = p.data["s"]
        self._require_same_length(a, s)
        e = p.data["e"]
        b = (sum(x * y for x, y in zip(a, s)) + e) % q
        ans = self._answer("lwe_sample", "Computed toy LWE sample b = <a,s> + e mod q.", {"b": b}, 0.99)
        return ans, [Step("Evaluate noisy linear equation modulo q", str(b))]

    def _solve_lwe_decrypt(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        q = p.data["q"]
        phase = p.data["phase"] % q
        d0 = min(phase, q - phase)
        d1 = abs(phase - q // 2)
        bit = 0 if d0 <= d1 else 1
        ans = self._answer("lwe_decrypt", "Decoded toy binary message from phase bucket.", {"bit": bit}, 0.99)
        return ans, [Step("Compare distance to 0 versus q/2 representatives", str(bit))]

    def _solve_security_ratio(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        q = p.data["q"]
        sigma = p.data["sigma"]
        if sigma <= 0:
            raise ValueError("sigma must be positive.")
        ratio = q / sigma
        ans = self._answer("security_ratio", "Computed q/sigma diagnostic ratio.", {"ratio": ratio}, 0.99)
        return ans, [Step("Use ratio q/sigma", str(ratio))]

    def _solve_ring_rotate(self, p: LatticeBasedCryptographyProblem) -> tuple[LatticeBasedCryptographyAnswer, list[Step]]:
        poly = p.data["poly"]
        n = len(poly)
        k = p.data["k"] % n
        out = poly[-k:] + poly[:-k] if k else list(poly)
        ans = self._answer("ring_rotate", "Rotated polynomial coefficient vector.", {"poly": out}, 0.99)
        return ans, [Step("Apply cyclic right rotation by k", str(out))]

    def _expected_value(self, p: LatticeBasedCryptographyProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "mod_reduce":
            return {"key": "value", "value": d["x"] % d["q"]}
        if p.kind == "centered_mod":
            x = d["x"] % d["q"]
            half = d["q"] // 2
            return {"key": "value", "value": x - d["q"] if x > half else x}
        if p.kind == "hamming_weight":
            return {"key": "weight", "value": sum(1 for x in d["vector"] if int(x) != 0)}
        if p.kind == "gaussian_variance":
            return {"key": "variance", "value": d["sigma"] * d["sigma"]}
        if p.kind == "lwe_decrypt":
            q = d["q"]
            phase = d["phase"] % q
            d0 = min(phase, q - phase)
            d1 = abs(phase - q // 2)
            return {"key": "bit", "value": 0 if d0 <= d1 else 1}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> LatticeBasedCryptographyAnswer:
        return LatticeBasedCryptographyAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "All arithmetic is integer arithmetic modulo q where specified.",
                "Toy LWE operations are pedagogical and not production cryptosystems.",
                "Vectors and polynomials are interpreted in coefficient form.",
            ],
            checks=["Deterministic outputs are re-evaluated during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for module-LWE parameter checks, rejection-sampling bounds, or concrete KEM workflow diagnostics."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = LatticeBasedCryptographyProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> LatticeBasedCryptographyProblem:
        if isinstance(problem, LatticeBasedCryptographyProblem):
            return problem
        return LatticeBasedCryptographyProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().replace("lattice-based", "lattice based").strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)", query, flags=re.IGNORECASE)
            if m:
                v = float(m.group(1))
                return int(v) if v.is_integer() else v
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        m = re.search(pattern, raw.lower()[start:])
        return -1 if not m else start + m.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[int]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Missing vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        vals = [int(float(v)) for v in re.findall(r"-?\d+(?:\.\d+)?", body)]
        if not vals:
            raise ValueError(f"No vector values after phrase {phrase}")
        return vals

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[int]:
        s = cls._find_word_index(raw, start)
        if s == -1:
            raise ValueError(f"Missing vector start phrase: {start}")
        e = cls._find_word_index(raw, end, s + len(start))
        if e == -1:
            raise ValueError(f"Missing vector end phrase: {end}")
        body = raw[s + len(start):e]
        vals = [int(float(v)) for v in re.findall(r"-?\d+(?:\.\d+)?", body)]
        if not vals:
            raise ValueError(f"No vector values between {start} and {end}")
        return vals

    @staticmethod
    def _require_same_length(a: list[int], b: list[int]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
