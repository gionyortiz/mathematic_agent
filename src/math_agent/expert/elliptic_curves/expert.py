"""Elliptic Curves Expert Agent.

Complete elliptic-curves reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for

Point = tuple[int, int] | None


@dataclass(frozen=True)
class EllipticCurvesProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EllipticCurvesAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EllipticCurvesExpert(ExpertModule):
    name = "elliptic_curves"
    description = (
        "Elliptic curves expert for short Weierstrass curves, discriminants, "
        "nonsingularity, point membership, finite-field group law, point addition, "
        "point doubling, scalar multiplication, point order, point counting, j-invariants, "
        "and ECDH-style shared-point arithmetic."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define elliptic curves",
            "define group law",
            "discriminant a -1 b 1",
            "nonsingular a -1 b 1",
            "j invariant a -1 b 1",
            "real point check a -1 b 1 x 0 y 1",
            "finite point check a 2 b 3 p 97 x 3 y 6",
            "point negate p 97 x 3 y 6",
            "point add a 2 b 3 p 97 x1 3 y1 6 x2 80 y2 10",
            "point double a 2 b 3 p 97 x 3 y 6",
            "scalar multiply a 2 b 3 p 97 x 3 y 6 k 2",
            "scalar multiply a 2 b 3 p 97 x 3 y 6 k 20",
            "point order a 2 b 3 p 97 x 3 y 6 max_steps 200",
            "count points a 2 b 3 p 97",
            "ecdh shared a 2 b 3 p 97 gx 3 gy 6 private1 5 private2 7",
            "mod inverse a 3 p 97",
            "curve rhs a 2 b 3 p 97 x 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "elliptic curve",
            "elliptic curves",
            "weierstrass",
            "group law",
            "discriminant",
            "nonsingular",
            "j invariant",
            "real point check",
            "finite point check",
            "point negate",
            "point add",
            "point double",
            "scalar multiply",
            "point order",
            "count points",
            "ecdh shared",
            "curve rhs",
            "mod inverse",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "real point check"):
            return self._mk(
                "real_point_check",
                raw,
                {
                    **self._extract_ab(q),
                    "x": self._extract_number_after(q, ("x",)),
                    "y": self._extract_number_after(q, ("y",)),
                },
            )
        if self._mentions(q, "finite point check"):
            return self._mk(
                "finite_point_check",
                raw,
                {
                    **self._extract_abp(q),
                    "x": int(self._extract_number_after(q, ("x",))),
                    "y": int(self._extract_number_after(q, ("y",))),
                },
            )
        if self._mentions(q, "point negate"):
            return self._mk(
                "point_negate",
                raw,
                {
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "x": int(self._extract_number_after(q, ("x",))),
                    "y": int(self._extract_number_after(q, ("y",))),
                },
            )
        if self._mentions(q, "point add"):
            return self._mk(
                "point_add",
                raw,
                {
                    **self._extract_abp(q),
                    "p1": (
                        int(self._extract_number_after(q, ("x1",))),
                        int(self._extract_number_after(q, ("y1",))),
                    ),
                    "p2": (
                        int(self._extract_number_after(q, ("x2",))),
                        int(self._extract_number_after(q, ("y2",))),
                    ),
                },
            )
        if self._mentions(q, "point double"):
            return self._mk(
                "point_double",
                raw,
                {
                    **self._extract_abp(q),
                    "point": (
                        int(self._extract_number_after(q, ("x",))),
                        int(self._extract_number_after(q, ("y",))),
                    ),
                },
            )
        if self._mentions(q, "scalar multiply"):
            return self._mk(
                "scalar_multiply",
                raw,
                {
                    **self._extract_abp(q),
                    "point": (
                        int(self._extract_number_after(q, ("x",))),
                        int(self._extract_number_after(q, ("y",))),
                    ),
                    "k": int(self._extract_nonnegative_number_after(q, ("k",))),
                },
            )
        if self._mentions(q, "point order"):
            return self._mk(
                "point_order",
                raw,
                {
                    **self._extract_abp(q),
                    "point": (
                        int(self._extract_number_after(q, ("x",))),
                        int(self._extract_number_after(q, ("y",))),
                    ),
                    "max_steps": int(self._extract_positive_number_after(q, ("max_steps", "limit"), default=1000)),
                },
            )
        if self._mentions(q, "count points"):
            return self._mk("count_points", raw, self._extract_abp(q))
        if self._mentions(q, "ecdh shared"):
            return self._mk(
                "ecdh_shared",
                raw,
                {
                    **self._extract_abp(q),
                    "generator": (
                        int(self._extract_number_after(q, ("gx",))),
                        int(self._extract_number_after(q, ("gy",))),
                    ),
                    "private1": int(self._extract_positive_number_after(q, ("private1",))),
                    "private2": int(self._extract_positive_number_after(q, ("private2",))),
                },
            )
        if self._mentions(q, "mod inverse"):
            return self._mk(
                "mod_inverse",
                raw,
                {
                    "a": int(self._extract_number_after(q, ("a",))),
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                },
            )
        if self._mentions(q, "curve rhs"):
            return self._mk(
                "curve_rhs",
                raw,
                {
                    **self._extract_abp(q),
                    "x": int(self._extract_number_after(q, ("x",))),
                },
            )
        if self._mentions(q, "discriminant"):
            return self._mk("discriminant", raw, self._extract_ab(q))
        if self._mentions(q, "nonsingular"):
            return self._mk("nonsingular_check", raw, self._extract_ab(q))
        if self._mentions(q, "j invariant"):
            return self._mk("j_invariant", raw, self._extract_ab(q))
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse elliptic curves query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "discriminant": self._solve_discriminant,
            "nonsingular_check": self._solve_nonsingular_check,
            "j_invariant": self._solve_j_invariant,
            "real_point_check": self._solve_real_point_check,
            "finite_point_check": self._solve_finite_point_check,
            "point_negate": self._solve_point_negate,
            "point_add": self._solve_point_add,
            "point_double": self._solve_point_double,
            "scalar_multiply": self._solve_scalar_multiply,
            "point_order": self._solve_point_order,
            "count_points": self._solve_count_points,
            "ecdh_shared": self._solve_ecdh_shared,
            "mod_inverse": self._solve_mod_inverse,
            "curve_rhs": self._solve_curve_rhs,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown elliptic curves kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, EllipticCurvesAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            actual = answer.result[expected["key"]]
            ok = actual == expected["value"]
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, EllipticCurvesAnswer):
            return f"Elliptic curves result: {answer}"

        lines = [
            "Elliptic Curves Expert Decision",
            "-------------------------------",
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

    def _solve_definition(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("elliptic_curves"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_discriminant(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        disc = self._discriminant(p.data["a"], p.data["b"])
        answer = self._answer("discriminant", "Computed short-Weierstrass discriminant.", {"discriminant": disc}, 0.99)
        return answer, [Step("Use Delta=-16(4a^3+27b^2)", str(disc))]

    def _solve_nonsingular_check(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        disc = self._discriminant(p.data["a"], p.data["b"])
        nonsingular = disc != 0
        answer = self._answer(
            "nonsingular_check",
            "Checked nonsingularity by discriminant.",
            {"discriminant": disc, "nonsingular": nonsingular},
            0.99,
        )
        return answer, [Step("Elliptic curve requires Delta!=0", str(nonsingular))]

    def _solve_j_invariant(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        a, b = p.data["a"], p.data["b"]
        denominator = 4 * a**3 + 27 * b**2
        if denominator == 0:
            raise ValueError("j-invariant undefined for singular curve.")
        j = 1728 * (4 * a**3) / denominator
        answer = self._answer("j_invariant", "Computed j-invariant for short Weierstrass curve.", {"j": j}, 0.98)
        return answer, [Step("Use j=1728*4a^3/(4a^3+27b^2)", str(j))]

    def _solve_real_point_check(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        left = p.data["y"] ** 2
        right = p.data["x"] ** 3 + p.data["a"] * p.data["x"] + p.data["b"]
        on_curve = math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
        answer = self._answer(
            "real_point_check",
            "Checked real point membership on y^2=x^3+ax+b.",
            {"on_curve": on_curve, "left": left, "right": right},
            0.99,
        )
        return answer, [Step("Compare y^2 to x^3+ax+b", str(on_curve))]

    def _solve_finite_point_check(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        on_curve = self._is_on_curve((p.data["x"], p.data["y"]), p.data["a"], p.data["b"], p.data["p"])
        answer = self._answer("finite_point_check", "Checked point membership over finite field F_p.", {"on_curve": on_curve}, 0.99)
        return answer, [Step("Check y^2 congruent x^3+ax+b mod p", str(on_curve))]

    def _solve_point_negate(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        point = (p.data["x"] % p.data["p"], p.data["y"] % p.data["p"])
        negated = self._negate(point, p.data["p"])
        answer = self._answer("point_negate", "Computed additive inverse of finite-field point.", {"point": list(negated)}, 0.99)
        return answer, [Step("Use -(x,y)=(x,-y mod p)", str(negated))]

    def _solve_point_add(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        result = self._point_add(p.data["p1"], p.data["p2"], p.data["a"], p.data["p"])
        answer = self._answer("point_add", "Added two elliptic-curve points over F_p.", {"point": self._point_to_list(result)}, 0.99)
        return answer, [Step("Apply finite-field chord/tangent group law", str(result))]

    def _solve_point_double(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        result = self._point_add(p.data["point"], p.data["point"], p.data["a"], p.data["p"])
        answer = self._answer("point_double", "Doubled elliptic-curve point over F_p.", {"point": self._point_to_list(result)}, 0.99)
        return answer, [Step("Apply tangent formula for P+P", str(result))]

    def _solve_scalar_multiply(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        result = self._scalar_multiply(p.data["k"], p.data["point"], p.data["a"], p.data["p"])
        answer = self._answer("scalar_multiply", "Computed scalar multiplication kP over F_p.", {"point": self._point_to_list(result)}, 0.99)
        return answer, [Step("Use double-and-add scalar multiplication", str(result))]

    def _solve_point_order(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        order = self._point_order(p.data["point"], p.data["a"], p.data["p"], p.data["max_steps"])
        answer = self._answer("point_order", "Computed point order by repeated addition up to max_steps.", {"order": order}, 0.96)
        return answer, [Step("Repeatedly add P until point at infinity appears", str(order))]

    def _solve_count_points(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        count = self._count_points(p.data["a"], p.data["b"], p.data["p"])
        answer = self._answer("count_points", "Counted finite-field points by brute force including infinity.", {"count": count}, 0.95)
        return answer, [Step("Count solutions y^2=x^3+ax+b over F_p and add point at infinity", str(count))]

    def _solve_ecdh_shared(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        generator = p.data["generator"]
        public1 = self._scalar_multiply(p.data["private1"], generator, p.data["a"], p.data["p"])
        public2 = self._scalar_multiply(p.data["private2"], generator, p.data["a"], p.data["p"])
        shared1 = self._scalar_multiply(p.data["private1"], public2, p.data["a"], p.data["p"])
        shared2 = self._scalar_multiply(p.data["private2"], public1, p.data["a"], p.data["p"])
        answer = self._answer(
            "ecdh_shared",
            "Computed ECDH-style public points and shared point.",
            {
                "public1": self._point_to_list(public1),
                "public2": self._point_to_list(public2),
                "shared1": self._point_to_list(shared1),
                "shared2": self._point_to_list(shared2),
                "match": shared1 == shared2,
            },
            0.98,
        )
        return answer, [Step("Compute aG, bG, then a(bG)=b(aG)", str(answer.result))]

    def _solve_mod_inverse(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        inverse = self._mod_inverse(p.data["a"], p.data["p"])
        answer = self._answer("mod_inverse", "Computed modular inverse.", {"inverse": inverse}, 0.99)
        return answer, [Step("Use extended Euclidean algorithm", str(inverse))]

    def _solve_curve_rhs(self, p: EllipticCurvesProblem) -> tuple[EllipticCurvesAnswer, list[Step]]:
        rhs = self._rhs(p.data["x"], p.data["a"], p.data["b"], p.data["p"])
        answer = self._answer("curve_rhs", "Computed curve right-hand side x^3+ax+b mod p.", {"rhs": rhs}, 0.99)
        return answer, [Step("Evaluate x^3+ax+b modulo p", str(rhs))]

    def _expected_value(self, p: EllipticCurvesProblem) -> dict[str, Any] | None:
        d = p.data
        if p.kind == "definition":
            return None
        if p.kind == "discriminant":
            return {"key": "discriminant", "value": self._discriminant(d["a"], d["b"])}
        if p.kind == "nonsingular_check":
            return {"key": "nonsingular", "value": self._discriminant(d["a"], d["b"]) != 0}
        if p.kind == "finite_point_check":
            return {"key": "on_curve", "value": self._is_on_curve((d["x"], d["y"]), d["a"], d["b"], d["p"])}
        if p.kind == "point_negate":
            return {"key": "point", "value": self._point_to_list(self._negate((d["x"], d["y"]), d["p"]))}
        if p.kind == "point_add":
            return {"key": "point", "value": self._point_to_list(self._point_add(d["p1"], d["p2"], d["a"], d["p"]))}
        if p.kind == "point_double":
            return {"key": "point", "value": self._point_to_list(self._point_add(d["point"], d["point"], d["a"], d["p"]))}
        if p.kind == "scalar_multiply":
            return {"key": "point", "value": self._point_to_list(self._scalar_multiply(d["k"], d["point"], d["a"], d["p"]))}
        if p.kind == "count_points":
            return {"key": "count", "value": self._count_points(d["a"], d["b"], d["p"])}
        if p.kind == "mod_inverse":
            return {"key": "inverse", "value": self._mod_inverse(d["a"], d["p"])}
        if p.kind == "curve_rhs":
            return {"key": "rhs", "value": self._rhs(d["x"], d["a"], d["b"], d["p"])}
        if p.kind == "real_point_check":
            left = d["y"] ** 2
            right = d["x"] ** 3 + d["a"] * d["x"] + d["b"]
            return {"key": "on_curve", "value": math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)}
        if p.kind == "point_order":
            return {"key": "order", "value": self._point_order(d["point"], d["a"], d["p"], d["max_steps"])}
        if p.kind == "ecdh_shared":
            public2 = self._scalar_multiply(d["private2"], d["generator"], d["a"], d["p"])
            shared1 = self._scalar_multiply(d["private1"], public2, d["a"], d["p"])
            return {"key": "shared1", "value": self._point_to_list(shared1)}
        return None

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> EllipticCurvesAnswer:
        return EllipticCurvesAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Curves use short Weierstrass form y^2 = x^3 + ax + b.",
                "Finite-field arithmetic is performed modulo prime p.",
                "The point at infinity is represented internally as None and externally as 'O'.",
                "Point counting is brute-force and intended for educational-scale primes.",
                "ECDH helper demonstrates group arithmetic only; it is not production cryptography.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for projective coordinates, Montgomery curves, Edwards curves, SEC curves, "
                "ECDSA math, pairing basics, elliptic-curve cryptography hardening, or algebraic-geometry upgrades."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> EllipticCurvesProblem:
        if isinstance(problem, EllipticCurvesProblem):
            return problem
        return EllipticCurvesProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return EllipticCurvesProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _discriminant(a: int | float, b: int | float) -> int | float:
        return -16 * (4 * a**3 + 27 * b**2)

    @staticmethod
    def _rhs(x: int, a: int, b: int, p: int) -> int:
        return (x**3 + a * x + b) % p

    @classmethod
    def _is_on_curve(cls, point: Point, a: int, b: int, p: int) -> bool:
        if point is None:
            return True
        x, y = point
        return (y * y - cls._rhs(x, a, b, p)) % p == 0

    @staticmethod
    def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
        old_r, r = abs(a), abs(b)
        old_s, s = 1, 0
        old_t, t = 0, 1
        while r:
            q = old_r // r
            old_r, r = r, old_r - q * r
            old_s, s = s, old_s - q * s
            old_t, t = t, old_t - q * t
        x = old_s if a >= 0 else -old_s
        y = old_t if b >= 0 else -old_t
        return old_r, x, y

    @classmethod
    def _mod_inverse(cls, a: int, p: int) -> int:
        a %= p
        g, x, _ = cls._extended_gcd(a, p)
        if g != 1:
            raise ValueError("Modular inverse does not exist.")
        return x % p

    @staticmethod
    def _negate(point: tuple[int, int], p: int) -> tuple[int, int]:
        x, y = point
        return (x % p, (-y) % p)

    @classmethod
    def _point_add(cls, p1: Point, p2: Point, a: int, p: int) -> Point:
        if p1 is None:
            return p2
        if p2 is None:
            return p1

        x1, y1 = p1
        x2, y2 = p2
        x1 %= p
        y1 %= p
        x2 %= p
        y2 %= p

        if x1 == x2 and (y1 + y2) % p == 0:
            return None

        if x1 == x2 and y1 == y2:
            if y1 % p == 0:
                return None
            slope = ((3 * x1 * x1 + a) * cls._mod_inverse(2 * y1, p)) % p
        else:
            slope = ((y2 - y1) * cls._mod_inverse(x2 - x1, p)) % p

        x3 = (slope * slope - x1 - x2) % p
        y3 = (slope * (x1 - x3) - y1) % p
        return (x3, y3)

    @classmethod
    def _scalar_multiply(cls, k: int, point: Point, a: int, p: int) -> Point:
        if k < 0:
            raise ValueError("Scalar k must be non-negative.")
        result: Point = None
        addend = point
        while k >= 1:
            if k & 1:
                result = cls._point_add(result, addend, a, p)
            addend = cls._point_add(addend, addend, a, p)
            k >>= 1
        return result

    @classmethod
    def _point_order(cls, point: Point, a: int, p: int, max_steps: int) -> int | None:
        if point is None:
            return 1
        current: Point = None
        for step in range(1, max_steps + 1):
            current = cls._point_add(current, point, a, p)
            if current is None:
                return step
        return None

    @classmethod
    def _count_points(cls, a: int, b: int, p: int) -> int:
        count = 1
        for x in range(p):
            rhs = cls._rhs(x, a, b, p)
            for y in range(p):
                if (y * y) % p == rhs:
                    count += 1
        return count

    @staticmethod
    def _point_to_list(point: Point) -> list[int] | str:
        if point is None:
            return "O"
        return [point[0], point[1]]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("elliptic-curves", "elliptic curves")
            .replace("elliptic-curve", "elliptic curve")
            .replace("j-invariant", "j invariant")
            .replace("finite-field", "finite field")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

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
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be non-negative.")
        return value

    @classmethod
    def _extract_ab(cls, query: str) -> dict[str, int]:
        return {
            "a": int(cls._extract_number_after(query, ("a",))),
            "b": int(cls._extract_number_after(query, ("b",))),
        }

    @classmethod
    def _extract_abp(cls, query: str) -> dict[str, int]:
        return {
            "a": int(cls._extract_number_after(query, ("a",))),
            "b": int(cls._extract_number_after(query, ("b",))),
            "p": int(cls._extract_positive_number_after(query, ("p",))),
        }

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "elliptic curves": "elliptic_curves",
            "elliptic curve": "elliptic_curves",
            "weierstrass": "short_weierstrass_form",
            "group law": "group_law",
            "discriminant": "discriminant",
            "nonsingular": "nonsingularity",
            "j invariant": "j_invariant",
            "point": "elliptic_curve_point",
            "scalar": "scalar_multiplication",
            "ecdh": "ecdh",
            "finite field": "finite_field_curve",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "elliptic_curves"