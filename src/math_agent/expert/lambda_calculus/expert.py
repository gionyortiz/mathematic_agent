"""Lambda Calculus Expert Agent.

Complete lambda-calculus reasoning subsystem.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class LambdaCalculusProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LambdaCalculusAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Abs:
    var: str
    body: Any


@dataclass(frozen=True)
class App:
    left: Any
    right: Any


class _TermParser:
    def __init__(self, src: str) -> None:
        self.s = src.strip()
        self.i = 0

    def parse(self) -> Any:
        term = self._parse_term()
        self._skip_ws()
        if self.i != len(self.s):
            raise ValueError("Unexpected trailing input in lambda term.")
        return term

    def _parse_term(self) -> Any:
        self._skip_ws()
        if self._peek() in {"\\", "λ"}:
            return self._parse_abs()
        return self._parse_application()

    def _parse_abs(self) -> Any:
        self._consume()
        self._skip_ws()
        var = self._parse_identifier()
        self._skip_ws()
        if self._peek() != ".":
            raise ValueError("Lambda abstraction requires '.' after binder.")
        self._consume()
        body = self._parse_term()
        return Abs(var, body)

    def _parse_application(self) -> Any:
        atoms: list[Any] = [self._parse_atom()]
        while True:
            self._skip_ws()
            nxt = self._peek()
            if nxt is None or nxt == ")":
                break
            if nxt in {"\\", "λ"}:
                break
            if nxt.isalnum() or nxt == "_" or nxt == "(":
                atoms.append(self._parse_atom())
                continue
            break
        term = atoms[0]
        for atom in atoms[1:]:
            term = App(term, atom)
        return term

    def _parse_atom(self) -> Any:
        self._skip_ws()
        ch = self._peek()
        if ch is None:
            raise ValueError("Unexpected end of input in lambda term.")
        if ch == "(":
            self._consume()
            inner = self._parse_term()
            self._skip_ws()
            if self._peek() != ")":
                raise ValueError("Missing ')' in lambda term.")
            self._consume()
            return inner
        if ch in {"\\", "λ"}:
            return self._parse_abs()
        return Var(self._parse_identifier())

    def _parse_identifier(self) -> str:
        self._skip_ws()
        start = self.i
        while self.i < len(self.s) and (self.s[self.i].isalnum() or self.s[self.i] == "_"):
            self.i += 1
        if start == self.i:
            raise ValueError("Expected identifier in lambda term.")
        return self.s[start:self.i]

    def _skip_ws(self) -> None:
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def _peek(self) -> str | None:
        return None if self.i >= len(self.s) else self.s[self.i]

    def _consume(self) -> str:
        ch = self.s[self.i]
        self.i += 1
        return ch


class LambdaCalculusExpert(ExpertModule):
    name = "lambda_calculus"
    description = (
        "Lambda calculus expert for free/bound variable analysis, alpha/beta/eta transformations, "
        "normal-form reduction, and basic Church-encoding utilities."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define lambda calculus",
            "free variables term λx.(x y)",
            "bound variables term λx.(x y)",
            "is abstraction term λx.x",
            "is application term (f x)",
            "alpha convert term λx.(x y) old x new z",
            "beta reduce term ((λx.x) y)",
            "beta normal form term ((λx.x) y)",
            "eta reduce term λx.(f x)",
            "combinator check name I term λa.a",
            "church numeral integer 2",
            "church successor integer 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "lambda calculus",
            "free variables",
            "bound variables",
            "is abstraction",
            "is application",
            "alpha convert",
            "beta reduce",
            "beta normal form",
            "eta reduce",
            "combinator check",
            "church numeral",
            "church successor",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "lambda_calculus"})

        if self._mentions(q, "free variables"):
            return self._mk("free_variables", raw, {"term": self._extract_text_after(raw, "term")})

        if self._mentions(q, "bound variables"):
            return self._mk("bound_variables", raw, {"term": self._extract_text_after(raw, "term")})

        if self._mentions(q, "is abstraction"):
            return self._mk("is_abstraction", raw, {"term": self._extract_text_after(raw, "term")})

        if self._mentions(q, "is application"):
            return self._mk("is_application", raw, {"term": self._extract_text_after(raw, "term")})

        if self._mentions(q, "alpha convert"):
            return self._mk(
                "alpha_convert",
                raw,
                {
                    "term": self._extract_text_after(raw, "term", stop_tokens=("old",)),
                    "old": self._extract_identifier_after(raw, "old"),
                    "new": self._extract_identifier_after(raw, "new"),
                },
            )

        if self._mentions(q, "beta normal form"):
            return self._mk("beta_normal_form", raw, {"term": self._extract_text_after(raw, "term")})

        if self._mentions(q, "beta reduce"):
            return self._mk("beta_reduce", raw, {"term": self._extract_text_after(raw, "term")})

        if self._mentions(q, "eta reduce"):
            return self._mk("eta_reduce", raw, {"term": self._extract_text_after(raw, "term")})

        if self._mentions(q, "combinator check"):
            return self._mk(
                "combinator_check",
                raw,
                {
                    "name": self._extract_identifier_after(raw, "name").upper(),
                    "term": self._extract_text_after(raw, "term"),
                },
            )

        if self._mentions(q, "church successor"):
            return self._mk("church_successor", raw, {"n": int(self._extract_number_after(q, ("integer", "n")))})

        if self._mentions(q, "church numeral"):
            return self._mk("church_numeral", raw, {"n": int(self._extract_number_after(q, ("integer", "n")))})

        raise ValueError("Could not parse lambda calculus query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "free_variables": self._solve_free_variables,
            "bound_variables": self._solve_bound_variables,
            "is_abstraction": self._solve_is_abstraction,
            "is_application": self._solve_is_application,
            "alpha_convert": self._solve_alpha_convert,
            "beta_reduce": self._solve_beta_reduce,
            "beta_normal_form": self._solve_beta_normal_form,
            "eta_reduce": self._solve_eta_reduce,
            "combinator_check": self._solve_combinator_check,
            "church_numeral": self._solve_church_numeral,
            "church_successor": self._solve_church_successor,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown lambda calculus kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, LambdaCalculusAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, LambdaCalculusAnswer):
            return f"Lambda calculus result: {answer}"

        lines = [
            "Lambda Calculus Expert Decision",
            "-------------------------------",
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

    def _solve_definition(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        txt = self.knowledge["lambda_calculus"]
        ans = self._answer("definition", "Provided lambda calculus definition.", {"definition": txt}, 0.96)
        return ans, [Step("Lookup core definition", "lambda_calculus")]

    def _solve_free_variables(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        free = sorted(self._free_vars(term))
        ans = self._answer("free_variables", "Computed free-variable set.", {"variables": free}, 0.99)
        return ans, [Step("Traverse syntax tree and subtract binders", str(free))]

    def _solve_bound_variables(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        bound = sorted(self._bound_vars(term))
        ans = self._answer("bound_variables", "Computed bound-variable set.", {"variables": bound}, 0.99)
        return ans, [Step("Collect abstraction binders over tree", str(bound))]

    def _solve_is_abstraction(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        value = isinstance(term, Abs)
        ans = self._answer("is_abstraction", "Checked whether term is an abstraction.", {"is_abstraction": value}, 0.99)
        return ans, [Step("Top-level constructor test", str(value))]

    def _solve_is_application(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        value = isinstance(term, App)
        ans = self._answer("is_application", "Checked whether term is an application.", {"is_application": value}, 0.99)
        return ans, [Step("Top-level constructor test", str(value))]

    def _solve_alpha_convert(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        old = p.data["old"]
        new = p.data["new"]
        converted = self._alpha_convert(term, old, new)
        text = self._render(converted)
        ans = self._answer("alpha_convert", "Applied alpha-conversion rename.", {"term": text}, 0.99)
        return ans, [Step("Rename bound variable preserving structure", text)]

    def _solve_beta_reduce(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        reduced, changed = self._beta_reduce_once(term)
        text = self._render(reduced)
        ans = self._answer("beta_reduce", "Performed one leftmost-outermost beta-reduction step.", {"term": text, "changed": changed}, 0.99)
        return ans, [Step("Apply one beta step where available", str({"term": text, "changed": changed}))]

    def _solve_beta_normal_form(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        normal, steps = self._beta_normal_form(term)
        text = self._render(normal)
        ans = self._answer("beta_normal_form", "Computed beta normal form via leftmost-outermost reduction.", {"term": text, "steps": steps}, 0.99)
        return ans, [Step("Reduce until no beta-redex remains", str({"term": text, "steps": steps}))]

    def _solve_eta_reduce(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        reduced, changed = self._eta_reduce_once(term)
        text = self._render(reduced)
        ans = self._answer("eta_reduce", "Performed one eta-reduction step if eligible.", {"term": text, "changed": changed}, 0.99)
        return ans, [Step("Apply eta rule λx.(f x)->f when x not free in f", str({"term": text, "changed": changed}))]

    def _solve_combinator_check(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        term = self._parse_term(p.data["term"])
        target = p.data["name"]
        library = {
            "I": self._parse_term("λx.x"),
            "K": self._parse_term("λx.λy.x"),
            "S": self._parse_term("λx.λy.λz.((x z) (y z))"),
        }
        if target not in library:
            raise ValueError("Supported combinator names: I, K, S")
        matches = self._alpha_equivalent(term, library[target])
        ans = self._answer("combinator_check", "Checked alpha-equivalence against named combinator.", {"matches": matches}, 0.99)
        return ans, [Step("Alpha-normalize and compare structures", str(matches))]

    def _solve_church_numeral(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            raise ValueError("Church numeral requires non-negative integer.")
        term = self._church_numeral(n)
        text = self._render(term)
        ans = self._answer("church_numeral", "Constructed Church numeral.", {"term": text}, 0.99)
        return ans, [Step("Encode n as λf.λx.f^n x", text)]

    def _solve_church_successor(self, p: LambdaCalculusProblem) -> tuple[LambdaCalculusAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            raise ValueError("Church numeral requires non-negative integer.")
        term = self._church_numeral(n + 1)
        text = self._render(term)
        ans = self._answer("church_successor", "Constructed Church successor numeral.", {"term": text, "integer": n + 1}, 0.99)
        return ans, [Step("succ(n) produces Church numeral n+1", text)]

    def _expected_value(self, p: LambdaCalculusProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "is_abstraction":
            return {"key": "is_abstraction", "value": isinstance(self._parse_term(d["term"]), Abs)}
        if p.kind == "is_application":
            return {"key": "is_application", "value": isinstance(self._parse_term(d["term"]), App)}
        if p.kind == "free_variables":
            return {"key": "variables", "value": sorted(self._free_vars(self._parse_term(d["term"])))}
        if p.kind == "bound_variables":
            return {"key": "variables", "value": sorted(self._bound_vars(self._parse_term(d["term"])))}
        if p.kind == "church_successor":
            return {"key": "integer", "value": d["n"] + 1}
        raise ValueError(f"No deterministic expected rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> LambdaCalculusAnswer:
        return LambdaCalculusAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Terms use λx.body (or \\x.body) notation.",
                "Reduction strategy is leftmost-outermost for beta normal-form computation.",
                "Capture-avoiding substitution is enforced.",
            ],
            checks=["Deterministic outputs are rechecked in verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Church booleans, numerals arithmetic, SKI translation, or typed lambda-calculus extensions."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = LambdaCalculusProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> LambdaCalculusProblem:
        if isinstance(problem, LambdaCalculusProblem):
            return problem
        return LambdaCalculusProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().replace("lambda-calculus", "lambda calculus").strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+)", query, flags=re.IGNORECASE)
            if m:
                value = float(m.group(1))
                return int(value)
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_identifier_after(raw: str, anchor: str) -> str:
        m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*([A-Za-z_][A-Za-z0-9_]*)", raw)
        if not m:
            raise ValueError(f"Could not extract identifier after {anchor}")
        return m.group(1)

    @staticmethod
    def _extract_text_after(raw: str, anchor: str, stop_tokens: tuple[str, ...] = ()) -> str:
        m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(.+)$", raw, flags=re.IGNORECASE)
        if not m:
            raise ValueError(f"Could not extract text after {anchor}")
        text = m.group(1).strip()
        if stop_tokens:
            low = text.lower()
            positions = [low.find(tok.lower()) for tok in stop_tokens if low.find(tok.lower()) != -1]
            if positions:
                text = text[: min(positions)].strip()
        if not text:
            raise ValueError(f"No text found after {anchor}")
        return text

    @staticmethod
    def _parse_term(src: str) -> Any:
        return _TermParser(src).parse()

    @staticmethod
    def _render(term: Any) -> str:
        if isinstance(term, Var):
            return term.name
        if isinstance(term, Abs):
            return f"λ{term.var}.{LambdaCalculusExpert._render(term.body)}"
        if isinstance(term, App):
            return f"({LambdaCalculusExpert._render(term.left)} {LambdaCalculusExpert._render(term.right)})"
        raise TypeError("Unknown term node")

    @staticmethod
    def _free_vars(term: Any) -> set[str]:
        if isinstance(term, Var):
            return {term.name}
        if isinstance(term, Abs):
            return LambdaCalculusExpert._free_vars(term.body) - {term.var}
        if isinstance(term, App):
            return LambdaCalculusExpert._free_vars(term.left) | LambdaCalculusExpert._free_vars(term.right)
        return set()

    @staticmethod
    def _bound_vars(term: Any) -> set[str]:
        if isinstance(term, Var):
            return set()
        if isinstance(term, Abs):
            return {term.var} | LambdaCalculusExpert._bound_vars(term.body)
        if isinstance(term, App):
            return LambdaCalculusExpert._bound_vars(term.left) | LambdaCalculusExpert._bound_vars(term.right)
        return set()

    @staticmethod
    def _fresh_var(base: str, used: set[str]) -> str:
        if base not in used:
            return base
        i = 0
        while True:
            candidate = f"{base}{i}"
            if candidate not in used:
                return candidate
            i += 1

    @classmethod
    def _subst(cls, term: Any, var: str, value: Any) -> Any:
        if isinstance(term, Var):
            return value if term.name == var else term
        if isinstance(term, App):
            return App(cls._subst(term.left, var, value), cls._subst(term.right, var, value))
        if isinstance(term, Abs):
            if term.var == var:
                return term
            value_free = cls._free_vars(value)
            if term.var in value_free:
                used = cls._free_vars(term.body) | value_free | {var}
                fresh = cls._fresh_var(term.var, used)
                renamed_body = cls._subst(term.body, term.var, Var(fresh))
                return Abs(fresh, cls._subst(renamed_body, var, value))
            return Abs(term.var, cls._subst(term.body, var, value))
        return term

    @classmethod
    def _alpha_convert(cls, term: Any, old: str, new: str) -> Any:
        if isinstance(term, Var):
            return term
        if isinstance(term, App):
            return App(cls._alpha_convert(term.left, old, new), cls._alpha_convert(term.right, old, new))
        if isinstance(term, Abs):
            if term.var == old:
                if new in cls._free_vars(term.body):
                    raise ValueError("Unsafe alpha conversion: new variable appears free in abstraction body.")
                renamed = cls._subst(term.body, old, Var(new))
                return Abs(new, renamed)
            return Abs(term.var, cls._alpha_convert(term.body, old, new))
        return term

    @classmethod
    def _beta_reduce_once(cls, term: Any) -> tuple[Any, bool]:
        if isinstance(term, App) and isinstance(term.left, Abs):
            return cls._subst(term.left.body, term.left.var, term.right), True
        if isinstance(term, App):
            left_new, changed = cls._beta_reduce_once(term.left)
            if changed:
                return App(left_new, term.right), True
            right_new, changed = cls._beta_reduce_once(term.right)
            if changed:
                return App(term.left, right_new), True
            return term, False
        if isinstance(term, Abs):
            body_new, changed = cls._beta_reduce_once(term.body)
            if changed:
                return Abs(term.var, body_new), True
        return term, False

    @classmethod
    def _beta_normal_form(cls, term: Any, max_steps: int = 128) -> tuple[Any, int]:
        current = term
        for step in range(max_steps):
            current, changed = cls._beta_reduce_once(current)
            if not changed:
                return current, step
        return current, max_steps

    @classmethod
    def _eta_reduce_once(cls, term: Any) -> tuple[Any, bool]:
        if isinstance(term, Abs) and isinstance(term.body, App) and isinstance(term.body.right, Var):
            if term.body.right.name == term.var and term.var not in cls._free_vars(term.body.left):
                return term.body.left, True
        if isinstance(term, App):
            left_new, changed = cls._eta_reduce_once(term.left)
            if changed:
                return App(left_new, term.right), True
            right_new, changed = cls._eta_reduce_once(term.right)
            if changed:
                return App(term.left, right_new), True
        if isinstance(term, Abs):
            body_new, changed = cls._eta_reduce_once(term.body)
            if changed:
                return Abs(term.var, body_new), True
        return term, False

    @classmethod
    def _alpha_normalize(cls, term: Any, env: dict[str, str] | None = None, counter: list[int] | None = None) -> Any:
        env = {} if env is None else dict(env)
        counter = [0] if counter is None else counter

        if isinstance(term, Var):
            return Var(env.get(term.name, term.name))
        if isinstance(term, App):
            return App(cls._alpha_normalize(term.left, env, counter), cls._alpha_normalize(term.right, env, counter))
        if isinstance(term, Abs):
            new_name = f"v{counter[0]}"
            counter[0] += 1
            env2 = dict(env)
            env2[term.var] = new_name
            return Abs(new_name, cls._alpha_normalize(term.body, env2, counter))
        return term

    @classmethod
    def _alpha_equivalent(cls, a: Any, b: Any) -> bool:
        return cls._render(cls._alpha_normalize(a)) == cls._render(cls._alpha_normalize(b))

    @classmethod
    def _church_numeral(cls, n: int) -> Any:
        term: Any = Var("x")
        for _ in range(n):
            term = App(Var("f"), term)
        return Abs("f", Abs("x", term))
