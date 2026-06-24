"""Matrix Algebra expert module."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from src.math_agent.expert.base import ExpertModule, Step
from .knowledge import KNOWLEDGE, RELATED, notes_for


@dataclass(frozen=True)
class MatrixAlgebraProblem:
    kind: str
    raw: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MatrixAlgebraAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]


class MatrixAlgebraExpert(ExpertModule):
    """Expert for matrix algebra operations."""

    name = "matrix_algebra"
    description = "Expert for matrix operations including add/subtract/multiply, transpose, determinant, inverse, trace, rank, and related computations."

    def _build_knowledge(self) -> dict[str, str]:
        return KNOWLEDGE

    def examples(self) -> list[str]:
        return [
            "matrix addition A 1 2;3 4 B 5 6;7 8",
            "matrix multiplication A 1 2;3 4 B 2 0;1 2",
            "determinant A 4 7;2 6",
            "inverse A 4 7;2 6",
            "trace A 1 2;3 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        keywords = [
            "matrix",
            "determinant",
            "inverse",
            "transpose",
            "trace",
            "rank",
            "identity",
            "zero matrix",
            "hadamard",
            "scalar multiplication",
            "matrix vector",
            "definition",
            "define",
        ]
        return 0.95 if any(k in q for k in keywords) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        q = self._normalize(query)
        raw = query

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "matrix_algebra"})

        if self._mentions(q, "matrix vector", "matrix-vector"):
            a_text = self._extract_block(raw, "a", ["v"])
            v_text = self._extract_block(raw, "v", [])
            return self._mk("matrix_vector_multiplication", raw, {"a": self._parse_matrix(a_text), "v": self._parse_vector(v_text)})

        if self._mentions(q, "hadamard"):
            a_text = self._extract_block(raw, "a", ["b"])
            b_text = self._extract_block(raw, "b", [])
            return self._mk("hadamard_product", raw, {"a": self._parse_matrix(a_text), "b": self._parse_matrix(b_text)})

        if self._mentions(q, "matrix addition", "add matrices", "matrix add"):
            a_text = self._extract_block(raw, "a", ["b"])
            b_text = self._extract_block(raw, "b", [])
            return self._mk("matrix_addition", raw, {"a": self._parse_matrix(a_text), "b": self._parse_matrix(b_text)})

        if self._mentions(q, "matrix subtraction", "subtract matrices", "matrix subtract"):
            a_text = self._extract_block(raw, "a", ["b"])
            b_text = self._extract_block(raw, "b", [])
            return self._mk("matrix_subtraction", raw, {"a": self._parse_matrix(a_text), "b": self._parse_matrix(b_text)})

        if self._mentions(q, "matrix multiplication", "matrix multiply", "multiply matrices"):
            a_text = self._extract_block(raw, "a", ["b"])
            b_text = self._extract_block(raw, "b", [])
            return self._mk("matrix_multiplication", raw, {"a": self._parse_matrix(a_text), "b": self._parse_matrix(b_text)})

        if self._mentions(q, "transpose"):
            a_text = self._extract_block(raw, "a", [])
            return self._mk("matrix_transpose", raw, {"a": self._parse_matrix(a_text)})

        if self._mentions(q, "determinant"):
            a_text = self._extract_block(raw, "a", [])
            return self._mk("determinant_2x2", raw, {"a": self._parse_matrix(a_text)})

        if self._mentions(q, "inverse"):
            a_text = self._extract_block(raw, "a", [])
            return self._mk("inverse_2x2", raw, {"a": self._parse_matrix(a_text)})

        if self._mentions(q, "trace"):
            a_text = self._extract_block(raw, "a", [])
            return self._mk("trace", raw, {"a": self._parse_matrix(a_text)})

        if self._mentions(q, "rank"):
            a_text = self._extract_block(raw, "a", [])
            return self._mk("rank_2x2", raw, {"a": self._parse_matrix(a_text)})

        if self._mentions(q, "scalar multiplication", "scalar multiply"):
            k = self._extract_optional_number_after(q, ("k", "scalar"))
            a_text = self._extract_block(raw, "a", [])
            return self._mk("scalar_multiplication", raw, {"k": k, "a": self._parse_matrix(a_text)})

        if self._mentions(q, "identity matrix", "identity"):
            n = self._extract_optional_number_after(q, ("n", "size"))
            return self._mk("identity_matrix", raw, {"n": int(n) if n is not None else None})

        if self._mentions(q, "zero matrix", "zero"):
            rows = self._extract_optional_number_after(q, ("rows", "r"))
            cols = self._extract_optional_number_after(q, ("cols", "columns", "c"))
            return self._mk("zero_matrix", raw, {"rows": int(rows) if rows is not None else None, "cols": int(cols) if cols is not None else None})

        return self._mk("unknown", raw, {})

    def solve(self, problem: dict[str, Any]) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "matrix_addition": self._solve_matrix_addition,
            "matrix_subtraction": self._solve_matrix_subtraction,
            "matrix_multiplication": self._solve_matrix_multiplication,
            "matrix_transpose": self._solve_matrix_transpose,
            "determinant_2x2": self._solve_determinant_2x2,
            "inverse_2x2": self._solve_inverse_2x2,
            "trace": self._solve_trace,
            "rank_2x2": self._solve_rank_2x2,
            "scalar_multiplication": self._solve_scalar_multiplication,
            "identity_matrix": self._solve_identity_matrix,
            "zero_matrix": self._solve_zero_matrix,
            "matrix_vector_multiplication": self._solve_matrix_vector_multiplication,
            "hadamard_product": self._solve_hadamard_product,
        }
        if p.kind not in handlers:
            return self._answer("unknown", "Could not classify matrix algebra problem", {"error": "Unknown problem kind"}), [
                Step("Unrecognized problem type", f"Kind: {p.kind}")
            ]
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MatrixAlgebraAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            if key not in answer.result:
                return False, 0.0
            ok = self._deep_close(answer.result[key], expected["value"])
            return ok, 0.95 if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        p = self._coerce(problem)
        if not isinstance(answer, MatrixAlgebraAnswer):
            return "Invalid answer format"
        step_text = "\n".join(f"- {s.description}: {s.expression}" if s.expression else f"- {s.description}" for s in steps)
        notes_text = "\n".join(f"- {n}" for n in notes_for(p.kind))
        return f"{KNOWLEDGE.get(p.kind, '')}\n\nSteps:\n{step_text}\n\nNotes:\n{notes_text}\n\nResult: {answer.conclusion}"

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        keys = RELATED.get(p.kind, ["matrix_algebra"])
        return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

    def _coerce(self, problem: dict[str, Any]) -> MatrixAlgebraProblem:
        if isinstance(problem, MatrixAlgebraProblem):
            return problem
        return MatrixAlgebraProblem(problem.get("kind", ""), problem.get("raw", ""), problem.get("data", {}))

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any]) -> MatrixAlgebraAnswer:
        return MatrixAlgebraAnswer(topic=topic, conclusion=conclusion, result=result)

    def _expected_value(self, p: MatrixAlgebraProblem) -> dict[str, Any]:
        a = p.data.get("a")
        b = p.data.get("b")

        if p.kind == "definition":
            return {"key": "topic", "value": "matrix_algebra"}

        if p.kind == "matrix_addition" and self._same_shape(a, b):
            return {"key": "matrix", "value": [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]}

        if p.kind == "matrix_subtraction" and self._same_shape(a, b):
            return {"key": "matrix", "value": [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]}

        if p.kind == "matrix_multiplication" and a and b and len(a[0]) == len(b):
            return {"key": "matrix", "value": self._matmul(a, b)}

        if p.kind == "matrix_transpose" and a:
            return {"key": "matrix", "value": self._transpose(a)}

        if p.kind == "determinant_2x2" and self._is_2x2(a):
            det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
            return {"key": "determinant", "value": det}

        if p.kind == "inverse_2x2" and self._is_2x2(a):
            det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
            if det != 0:
                inv = [[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]]
                return {"key": "matrix", "value": inv}

        if p.kind == "trace" and self._is_square(a):
            return {"key": "trace", "value": sum(a[i][i] for i in range(len(a)))}

        if p.kind == "rank_2x2" and self._is_2x2(a):
            det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
            if det != 0:
                return {"key": "rank", "value": 2}
            if any(v != 0 for row in a for v in row):
                return {"key": "rank", "value": 1}
            return {"key": "rank", "value": 0}

        if p.kind == "scalar_multiplication" and a and p.data.get("k") is not None:
            k = p.data["k"]
            return {"key": "matrix", "value": [[k * v for v in row] for row in a]}

        if p.kind == "identity_matrix" and p.data.get("n") is not None and p.data["n"] > 0:
            n = p.data["n"]
            return {"key": "matrix", "value": [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]}

        if p.kind == "zero_matrix" and p.data.get("rows") is not None and p.data.get("cols") is not None and p.data["rows"] > 0 and p.data["cols"] > 0:
            r, c = p.data["rows"], p.data["cols"]
            return {"key": "matrix", "value": [[0.0 for _ in range(c)] for _ in range(r)]}

        if p.kind == "matrix_vector_multiplication" and a and p.data.get("v") and len(a[0]) == len(p.data["v"]):
            v = p.data["v"]
            out = [sum(row[j] * v[j] for j in range(len(v))) for row in a]
            return {"key": "vector", "value": out}

        if p.kind == "hadamard_product" and self._same_shape(a, b):
            return {"key": "matrix", "value": [[a[i][j] * b[i][j] for j in range(len(a[0]))] for i in range(len(a))]}

        raise ValueError("Not enough information for verification")

    def _solve_definition(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        _ = p
        return self._answer("definition", "Retrieved matrix algebra definition", {"topic": "matrix_algebra"}), [
            Step("Definition lookup", "Retrieved from knowledge base")
        ]

    def _solve_matrix_addition(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a, b = p.data.get("a"), p.data.get("b")
        if not self._same_shape(a, b):
            return self._answer("matrix_addition", "Could not add matrices", {"error": "Shape mismatch"}), [Step("Cannot compute", "Matrices must have same shape")]
        out = [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]
        return self._answer("matrix_addition", "Calculated matrix addition", {"matrix": out}), [Step("Element-wise addition", "(A+B)_ij = A_ij + B_ij")]

    def _solve_matrix_subtraction(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a, b = p.data.get("a"), p.data.get("b")
        if not self._same_shape(a, b):
            return self._answer("matrix_subtraction", "Could not subtract matrices", {"error": "Shape mismatch"}), [Step("Cannot compute", "Matrices must have same shape")]
        out = [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]
        return self._answer("matrix_subtraction", "Calculated matrix subtraction", {"matrix": out}), [Step("Element-wise subtraction", "(A-B)_ij = A_ij - B_ij")]

    def _solve_matrix_multiplication(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a, b = p.data.get("a"), p.data.get("b")
        if not a or not b or len(a[0]) != len(b):
            return self._answer("matrix_multiplication", "Could not multiply matrices", {"error": "Dimension mismatch"}), [Step("Cannot compute", "cols(A) must equal rows(B)")]
        out = self._matmul(a, b)
        return self._answer("matrix_multiplication", "Calculated matrix multiplication", {"matrix": out}), [Step("Apply matrix product", "(AB)_ij = Σ_k A_ik B_kj")]

    def _solve_matrix_transpose(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a = p.data.get("a")
        if not a:
            return self._answer("matrix_transpose", "Could not transpose matrix", {"error": "Missing matrix"}), [Step("Cannot compute", "No matrix provided")]
        return self._answer("matrix_transpose", "Calculated transpose", {"matrix": self._transpose(a)}), [Step("Swap rows/columns", "(A^T)_ij = A_ji")]

    def _solve_determinant_2x2(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a = p.data.get("a")
        if not self._is_2x2(a):
            return self._answer("determinant_2x2", "Could not compute determinant", {"error": "Need 2x2 matrix"}), [Step("Cannot compute", "Matrix must be 2x2")]
        det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
        return self._answer("determinant_2x2", "Calculated determinant", {"determinant": det}), [Step("Apply 2x2 determinant", f"det = ad - bc = {det}")]

    def _solve_inverse_2x2(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a = p.data.get("a")
        if not self._is_2x2(a):
            return self._answer("inverse_2x2", "Could not compute inverse", {"error": "Need 2x2 matrix"}), [Step("Cannot compute", "Matrix must be 2x2")]
        det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
        if det == 0:
            return self._answer("inverse_2x2", "Could not compute inverse", {"error": "Singular matrix"}), [Step("Cannot compute", "Determinant is zero")]
        inv = [[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]]
        return self._answer("inverse_2x2", "Calculated inverse", {"matrix": inv}), [Step("Apply 2x2 inverse", "A^{-1} = (1/det) [[d,-b],[-c,a]]")]

    def _solve_trace(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a = p.data.get("a")
        if not self._is_square(a):
            return self._answer("trace", "Could not compute trace", {"error": "Need square matrix"}), [Step("Cannot compute", "Matrix must be square")]
        tr = sum(a[i][i] for i in range(len(a)))
        return self._answer("trace", "Calculated trace", {"trace": tr}), [Step("Sum diagonal", f"trace = {tr}")]

    def _solve_rank_2x2(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a = p.data.get("a")
        if not self._is_2x2(a):
            return self._answer("rank_2x2", "Could not compute rank", {"error": "Need 2x2 matrix"}), [Step("Cannot compute", "Matrix must be 2x2")]
        det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
        if det != 0:
            rank = 2
        elif any(v != 0 for row in a for v in row):
            rank = 1
        else:
            rank = 0
        return self._answer("rank_2x2", "Calculated rank", {"rank": rank}), [Step("Use determinant and non-zero rows", f"rank = {rank}")]

    def _solve_scalar_multiplication(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a, k = p.data.get("a"), p.data.get("k")
        if not a or k is None:
            return self._answer("scalar_multiplication", "Could not scale matrix", {"error": "Need matrix and scalar"}), [Step("Cannot compute", "Missing scalar or matrix")]
        out = [[k * v for v in row] for row in a]
        return self._answer("scalar_multiplication", "Calculated scalar multiplication", {"matrix": out}), [Step("Scale all entries", "(kA)_ij = k * A_ij")]

    def _solve_identity_matrix(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        n = p.data.get("n")
        if n is None or n <= 0:
            return self._answer("identity_matrix", "Could not create identity matrix", {"error": "Need positive n"}), [Step("Cannot compute", "Invalid size")]
        out = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        return self._answer("identity_matrix", "Created identity matrix", {"matrix": out}), [Step("Set diagonal to 1", f"Constructed I_{n}")]

    def _solve_zero_matrix(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        r, c = p.data.get("rows"), p.data.get("cols")
        if r is None or c is None or r <= 0 or c <= 0:
            return self._answer("zero_matrix", "Could not create zero matrix", {"error": "Need positive rows and cols"}), [Step("Cannot compute", "Invalid dimensions")]
        out = [[0.0 for _ in range(c)] for _ in range(r)]
        return self._answer("zero_matrix", "Created zero matrix", {"matrix": out}), [Step("Fill all entries with zero", f"Constructed {r}x{c} zero matrix")]

    def _solve_matrix_vector_multiplication(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a, v = p.data.get("a"), p.data.get("v")
        if not a or not v or len(a[0]) != len(v):
            return self._answer("matrix_vector_multiplication", "Could not multiply matrix and vector", {"error": "Dimension mismatch"}), [Step("Cannot compute", "cols(A) must equal len(v)")]
        out = [sum(row[j] * v[j] for j in range(len(v))) for row in a]
        return self._answer("matrix_vector_multiplication", "Calculated matrix-vector product", {"vector": out}), [Step("Apply Av product", "(Av)_i = Σ_j A_ij v_j")]

    def _solve_hadamard_product(self, p: MatrixAlgebraProblem) -> tuple[MatrixAlgebraAnswer, list[Step]]:
        a, b = p.data.get("a"), p.data.get("b")
        if not self._same_shape(a, b):
            return self._answer("hadamard_product", "Could not compute Hadamard product", {"error": "Shape mismatch"}), [Step("Cannot compute", "Matrices must have same shape")]
        out = [[a[i][j] * b[i][j] for j in range(len(a[0]))] for i in range(len(a))]
        return self._answer("hadamard_product", "Calculated Hadamard product", {"matrix": out}), [Step("Element-wise multiplication", "(A∘B)_ij = A_ij * B_ij")]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _mk(kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        return {"kind": kind, "raw": raw, "data": data}

    @staticmethod
    def _deep_close(actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
        if isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
            return all(MatrixAlgebraExpert._deep_close(a, b, tol) for a, b in zip(actual, expected))
        return actual == expected

    @staticmethod
    def _same_shape(a: list[list[float]] | None, b: list[list[float]] | None) -> bool:
        if not a or not b:
            return False
        if len(a) != len(b):
            return False
        return all(len(a[i]) == len(b[i]) for i in range(len(a)))

    @staticmethod
    def _is_2x2(a: list[list[float]] | None) -> bool:
        return bool(a) and len(a) == 2 and all(len(row) == 2 for row in a)

    @staticmethod
    def _is_square(a: list[list[float]] | None) -> bool:
        return bool(a) and all(len(row) == len(a) for row in a)

    @staticmethod
    def _transpose(a: list[list[float]]) -> list[list[float]]:
        return [list(row) for row in zip(*a)]

    @staticmethod
    def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        rows, cols, shared = len(a), len(b[0]), len(b)
        out = [[0.0 for _ in range(cols)] for _ in range(rows)]
        for i in range(rows):
            for j in range(cols):
                out[i][j] = sum(a[i][k] * b[k][j] for k in range(shared))
        return out

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_optional_number_after(query: str, anchors: tuple[str, ...]) -> float | None:
        try:
            return MatrixAlgebraExpert._extract_number_after(query, anchors, None)
        except Exception:
            return None

    @staticmethod
    def _extract_block(raw: str, label: str, next_labels: list[str]) -> str:
        labels_pattern = "|".join(re.escape(nl) for nl in next_labels)
        if labels_pattern:
            pattern = rf"\b{re.escape(label)}\b\s*(.*?)(?=\b(?:{labels_pattern})\b|$)"
        else:
            pattern = rf"\b{re.escape(label)}\b\s*(.*)$"
        m = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _parse_matrix(text: str) -> list[list[float]]:
        if not text:
            return []
        rows = [r.strip() for r in text.split(";") if r.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            vals = [v for v in re.split(r"[\s,]+", row) if v]
            matrix.append([float(x) for x in vals])
        if not matrix:
            return []
        width = len(matrix[0])
        if any(len(r) != width for r in matrix):
            return []
        return matrix

    @staticmethod
    def _parse_vector(text: str) -> list[float]:
        if not text:
            return []
        vals = [v for v in re.split(r"[\s,;]+", text.strip()) if v]
        return [float(x) for x in vals]
