"""Measure Theory expert module."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from src.math_agent.expert.base import ExpertModule, Step
from .knowledge import KNOWLEDGE, RELATED, notes_for


@dataclass(frozen=True)
class MeasureTheoryProblem:
    kind: str
    raw: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MeasureTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]


class MeasureTheoryExpert(ExpertModule):
    """Expert for measure theory fundamentals and standard checks."""

    name = "measure_theory"
    description = "Expert for measure spaces, sigma-algebras, additivity, continuity properties, and foundational integration theorems."

    def _build_knowledge(self) -> dict[str, str]:
        return KNOWLEDGE

    def examples(self) -> list[str]:
        return [
            "measure monotonicity mu_a 2 mu_b 5",
            "countable additivity probs 0.1 0.2 0.3 total 0.6",
            "lebesgue measure interval a 2 b 7",
            "product measure rectangle mu_a 3 mu_b 4",
            "fatou lemma int_liminf 2 liminf_int 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        keys = [
            "measure theory",
            "measure space",
            "outer measure",
            "countable additivity",
            "continuity from below",
            "continuity from above",
            "caratheodory",
            "borel",
            "lebesgue",
            "product measure",
            "fatou",
            "fubini",
            "tonelli",
            "radon nikodym",
            "definition",
            "define",
        ]
        return 0.95 if any(k in q for k in keys) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        q = self._normalize(query)
        raw = query

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "measure_theory"})

        if self._mentions(q, "outer measure subadditivity", "subadditivity"):
            return self._mk(
                "outer_measure_subadditivity",
                raw,
                {
                    "lhs": self._extract_optional_number_after(q, ("lhs",)),
                    "rhs": self._extract_optional_number_after(q, ("rhs",)),
                },
            )

        if self._mentions(q, "measure monotonicity", "monotonicity"):
            return self._mk(
                "measure_monotonicity",
                raw,
                {
                    "mu_a": self._extract_optional_number_after(q, ("mu_a",)),
                    "mu_b": self._extract_optional_number_after(q, ("mu_b",)),
                },
            )

        if self._mentions(q, "countable additivity"):
            probs = self._extract_list_between_labels(q, "probs", "total")
            total = self._extract_optional_number_after(q, ("total",))
            return self._mk("countable_additivity", raw, {"probs": probs, "total": total})

        if self._mentions(q, "continuity from below", "continuity below"):
            return self._mk(
                "continuity_below",
                raw,
                {
                    "seq_last": self._extract_optional_number_after(q, ("seq_last",)),
                    "union": self._extract_optional_number_after(q, ("union",)),
                },
            )

        if self._mentions(q, "continuity from above", "continuity above"):
            return self._mk(
                "continuity_above",
                raw,
                {
                    "seq_last": self._extract_optional_number_after(q, ("seq_last",)),
                    "inter": self._extract_optional_number_after(q, ("inter",)),
                    "finite_first": self._extract_optional_bool_after(q, ("finite_first",)),
                },
            )

        if self._mentions(q, "caratheodory"):
            return self._mk(
                "caratheodory_criterion",
                raw,
                {
                    "mu_e": self._extract_optional_number_after(q, ("mu_e",)),
                    "mu_e_int": self._extract_optional_number_after(q, ("mu_e_int",)),
                    "mu_e_diff": self._extract_optional_number_after(q, ("mu_e_diff",)),
                },
            )

        if self._mentions(q, "completion measure space", "completion"):
            return self._mk(
                "completion_measure_space",
                raw,
                {"has_subsets": self._extract_optional_bool_after(q, ("has_subsets",))},
            )

        if self._mentions(q, "measure space"):
            return self._mk("measure_space", raw, {})

        if self._mentions(q, "null set subset", "subset of null set"):
            return self._mk(
                "null_set_subset",
                raw,
                {"subset_measure": self._extract_optional_number_after(q, ("subset_measure",))},
            )

        if self._mentions(q, "borel sigma algebra", "borel"):
            return self._mk(
                "borel_sigma_algebra",
                raw,
                {"generated_by_open_sets": self._extract_optional_bool_after(q, ("generated_by_open_sets", "open_sets"))},
            )

        if self._mentions(q, "lebesgue measure interval", "lebesgue interval"):
            return self._mk(
                "lebesgue_measure_interval",
                raw,
                {
                    "a": self._extract_optional_number_after(q, ("a",)),
                    "b": self._extract_optional_number_after(q, ("b",)),
                },
            )

        if self._mentions(q, "product measure rectangle", "product measure"):
            return self._mk(
                "product_measure_rectangle",
                raw,
                {
                    "mu_a": self._extract_optional_number_after(q, ("mu_a",)),
                    "mu_b": self._extract_optional_number_after(q, ("mu_b",)),
                },
            )

        if self._mentions(q, "fatou lemma", "fatou"):
            return self._mk(
                "fatou_lemma",
                raw,
                {
                    "int_liminf": self._extract_optional_number_after(q, ("int_liminf",)),
                    "liminf_int": self._extract_optional_number_after(q, ("liminf_int",)),
                },
            )

        if self._mentions(q, "tonelli", "fubini", "tonelli fubini"):
            return self._mk(
                "tonelli_fubini",
                raw,
                {
                    "integral_xy": self._extract_optional_number_after(q, ("integral_xy",)),
                    "integral_yx": self._extract_optional_number_after(q, ("integral_yx",)),
                    "nonnegative_or_integrable": self._extract_optional_bool_after(q, ("nonnegative_or_integrable", "valid_conditions")),
                },
            )

        if self._mentions(q, "radon nikodym", "radon-nikodym"):
            f_values = self._extract_list_between_labels(q, "f_values", "probs")
            probs = self._extract_list_after_label(q, "probs")
            return self._mk("radon_nikodym", raw, {"f_values": f_values, "probs": probs})

        return self._mk("unknown", raw, {})

    def solve(self, problem: dict[str, Any]) -> tuple[MeasureTheoryAnswer, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "measure_space": self._solve_measure_space,
            "outer_measure_subadditivity": self._solve_outer_measure_subadditivity,
            "measure_monotonicity": self._solve_measure_monotonicity,
            "countable_additivity": self._solve_countable_additivity,
            "continuity_below": self._solve_continuity_below,
            "continuity_above": self._solve_continuity_above,
            "caratheodory_criterion": self._solve_caratheodory_criterion,
            "null_set_subset": self._solve_null_set_subset,
            "completion_measure_space": self._solve_completion_measure_space,
            "borel_sigma_algebra": self._solve_borel_sigma_algebra,
            "lebesgue_measure_interval": self._solve_lebesgue_measure_interval,
            "product_measure_rectangle": self._solve_product_measure_rectangle,
            "fatou_lemma": self._solve_fatou_lemma,
            "tonelli_fubini": self._solve_tonelli_fubini,
            "radon_nikodym": self._solve_radon_nikodym,
        }
        if p.kind not in handlers:
            return self._answer("unknown", "Could not classify measure theory problem", {"error": "Unknown problem kind"}), [
                Step("Unrecognized problem type", f"Kind: {p.kind}")
            ]
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MeasureTheoryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            if key not in answer.result:
                return False, 0.0
            actual = answer.result[key]
            exp = expected["value"]
            if isinstance(actual, (int, float)) and isinstance(exp, (int, float)):
                return math.isclose(float(actual), float(exp), rel_tol=1e-8, abs_tol=1e-8), 0.95
            return actual == exp, 0.95
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        p = self._coerce(problem)
        if not isinstance(answer, MeasureTheoryAnswer):
            return "Invalid answer format"
        step_text = "\n".join(f"- {s.description}: {s.expression}" if s.expression else f"- {s.description}" for s in steps)
        notes_text = "\n".join(f"- {n}" for n in notes_for(p.kind))
        return f"{KNOWLEDGE.get(p.kind, '')}\n\nSteps:\n{step_text}\n\nNotes:\n{notes_text}\n\nResult: {answer.conclusion}"

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        keys = RELATED.get(p.kind, ["measure_theory"])
        return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

    def _coerce(self, problem: dict[str, Any]) -> MeasureTheoryProblem:
        if isinstance(problem, MeasureTheoryProblem):
            return problem
        return MeasureTheoryProblem(problem.get("kind", ""), problem.get("raw", ""), problem.get("data", {}))

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any]) -> MeasureTheoryAnswer:
        return MeasureTheoryAnswer(topic=topic, conclusion=conclusion, result=result)

    def _expected_value(self, p: MeasureTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            return {"key": "topic", "value": "measure_theory"}

        if p.kind == "measure_space":
            return {"key": "valid", "value": True}

        if p.kind == "outer_measure_subadditivity" and None not in (d.get("lhs"), d.get("rhs")):
            return {"key": "subadditivity_holds", "value": d["lhs"] <= d["rhs"]}

        if p.kind == "measure_monotonicity" and None not in (d.get("mu_a"), d.get("mu_b")):
            return {"key": "monotonicity_holds", "value": d["mu_a"] <= d["mu_b"]}

        if p.kind == "countable_additivity" and d.get("probs") and d.get("total") is not None:
            return {"key": "additivity_holds", "value": math.isclose(sum(d["probs"]), d["total"], rel_tol=1e-8, abs_tol=1e-8)}

        if p.kind == "continuity_below" and None not in (d.get("seq_last"), d.get("union")):
            return {"key": "continuity_below_holds", "value": math.isclose(d["seq_last"], d["union"], rel_tol=1e-8, abs_tol=1e-8)}

        if p.kind == "continuity_above" and None not in (d.get("seq_last"), d.get("inter"), d.get("finite_first")):
            holds = bool(d["finite_first"] and math.isclose(d["seq_last"], d["inter"], rel_tol=1e-8, abs_tol=1e-8))
            return {"key": "continuity_above_holds", "value": holds}

        if p.kind == "caratheodory_criterion" and None not in (d.get("mu_e"), d.get("mu_e_int"), d.get("mu_e_diff")):
            return {"key": "caratheodory_holds", "value": math.isclose(d["mu_e"], d["mu_e_int"] + d["mu_e_diff"], rel_tol=1e-8, abs_tol=1e-8)}

        if p.kind == "null_set_subset" and d.get("subset_measure") is not None:
            return {"key": "subset_null", "value": math.isclose(d["subset_measure"], 0.0, abs_tol=1e-8)}

        if p.kind == "completion_measure_space" and d.get("has_subsets") is not None:
            return {"key": "completion_valid", "value": bool(d["has_subsets"]) }

        if p.kind == "borel_sigma_algebra" and d.get("generated_by_open_sets") is not None:
            return {"key": "borel_valid", "value": bool(d["generated_by_open_sets"]) }

        if p.kind == "lebesgue_measure_interval" and None not in (d.get("a"), d.get("b")) and d["b"] >= d["a"]:
            return {"key": "interval_measure", "value": d["b"] - d["a"]}

        if p.kind == "product_measure_rectangle" and None not in (d.get("mu_a"), d.get("mu_b")):
            return {"key": "product_measure", "value": d["mu_a"] * d["mu_b"]}

        if p.kind == "fatou_lemma" and None not in (d.get("int_liminf"), d.get("liminf_int")):
            return {"key": "fatou_holds", "value": d["int_liminf"] <= d["liminf_int"]}

        if p.kind == "tonelli_fubini" and None not in (d.get("integral_xy"), d.get("integral_yx"), d.get("nonnegative_or_integrable")):
            holds = bool(d["nonnegative_or_integrable"] and math.isclose(d["integral_xy"], d["integral_yx"], rel_tol=1e-8, abs_tol=1e-8))
            return {"key": "tonelli_fubini_holds", "value": holds}

        if p.kind == "radon_nikodym":
            f_vals = d.get("f_values") or []
            probs = d.get("probs") or []
            if len(f_vals) == len(probs) and len(f_vals) > 0:
                return {"key": "rn_integral", "value": sum(f * pr for f, pr in zip(f_vals, probs))}

        raise ValueError("Not enough information for verification")

    def _solve_definition(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        _ = p
        return self._answer("definition", "Retrieved measure theory definition", {"topic": "measure_theory"}), [Step("Definition lookup", "Retrieved from knowledge base")]

    def _solve_measure_space(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        _ = p
        return self._answer("measure_space", "Provided measure space structure", {"valid": True, "triple": "(X, M, mu)"}), [Step("State formal object", "Measure space is (X, M, mu)")]

    def _solve_outer_measure_subadditivity(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        lhs, rhs = p.data.get("lhs"), p.data.get("rhs")
        if None in (lhs, rhs):
            return self._answer("outer_measure_subadditivity", "Could not verify subadditivity", {"error": "Need lhs and rhs"}), [Step("Cannot compute", "Missing inputs")]
        return self._answer("outer_measure_subadditivity", "Checked subadditivity", {"subadditivity_holds": lhs <= rhs}), [Step("Compare lhs and rhs", f"{lhs} <= {rhs}")]

    def _solve_measure_monotonicity(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        a, b = p.data.get("mu_a"), p.data.get("mu_b")
        if None in (a, b):
            return self._answer("measure_monotonicity", "Could not verify monotonicity", {"error": "Need mu_a and mu_b"}), [Step("Cannot compute", "Missing inputs")]
        return self._answer("measure_monotonicity", "Checked monotonicity", {"monotonicity_holds": a <= b}), [Step("Compare measures", f"mu(A)={a}, mu(B)={b}")]

    def _solve_countable_additivity(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        probs = p.data.get("probs") or []
        total = p.data.get("total")
        if not probs or total is None:
            return self._answer("countable_additivity", "Could not verify additivity", {"error": "Need probs list and total"}), [Step("Cannot compute", "Missing inputs")]
        return self._answer("countable_additivity", "Checked countable additivity", {"additivity_holds": math.isclose(sum(probs), total, rel_tol=1e-8, abs_tol=1e-8)}), [Step("Compare sum and total", f"sum={sum(probs)}, total={total}")]

    def _solve_continuity_below(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        s, u = p.data.get("seq_last"), p.data.get("union")
        if None in (s, u):
            return self._answer("continuity_below", "Could not verify continuity from below", {"error": "Need seq_last and union"}), [Step("Cannot compute", "Missing inputs")]
        return self._answer("continuity_below", "Checked continuity from below", {"continuity_below_holds": math.isclose(s, u, rel_tol=1e-8, abs_tol=1e-8)}), [Step("Compare limits", f"{s} vs {u}")]

    def _solve_continuity_above(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        s, inter, finite = p.data.get("seq_last"), p.data.get("inter"), p.data.get("finite_first")
        if None in (s, inter, finite):
            return self._answer("continuity_above", "Could not verify continuity from above", {"error": "Need seq_last, inter, finite_first"}), [Step("Cannot compute", "Missing inputs")]
        holds = bool(finite and math.isclose(s, inter, rel_tol=1e-8, abs_tol=1e-8))
        return self._answer("continuity_above", "Checked continuity from above", {"continuity_above_holds": holds}), [Step("Check finite-first and equality", f"Result={holds}")]

    def _solve_caratheodory_criterion(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        me, mi, md = p.data.get("mu_e"), p.data.get("mu_e_int"), p.data.get("mu_e_diff")
        if None in (me, mi, md):
            return self._answer("caratheodory_criterion", "Could not verify Caratheodory criterion", {"error": "Need mu_e, mu_e_int, mu_e_diff"}), [Step("Cannot compute", "Missing inputs")]
        holds = math.isclose(me, mi + md, rel_tol=1e-8, abs_tol=1e-8)
        return self._answer("caratheodory_criterion", "Checked Caratheodory criterion", {"caratheodory_holds": holds}), [Step("Check decomposition", f"mu*(A) vs mu*(A∩E)+mu*(A\\E)")]

    def _solve_null_set_subset(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        sm = p.data.get("subset_measure")
        if sm is None:
            return self._answer("null_set_subset", "Could not verify subset-null property", {"error": "Need subset_measure"}), [Step("Cannot compute", "Missing input")]
        return self._answer("null_set_subset", "Checked subset-null property", {"subset_null": math.isclose(sm, 0.0, abs_tol=1e-8)}), [Step("Check zero measure", f"subset measure={sm}")]

    def _solve_completion_measure_space(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        hs = p.data.get("has_subsets")
        if hs is None:
            return self._answer("completion_measure_space", "Could not verify completion", {"error": "Need has_subsets"}), [Step("Cannot compute", "Missing input")]
        return self._answer("completion_measure_space", "Checked completion property", {"completion_valid": bool(hs)}), [Step("Check subset inclusion", f"has_subsets={hs}")]

    def _solve_borel_sigma_algebra(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        g = p.data.get("generated_by_open_sets")
        if g is None:
            return self._answer("borel_sigma_algebra", "Could not verify Borel property", {"error": "Need generated_by_open_sets"}), [Step("Cannot compute", "Missing input")]
        return self._answer("borel_sigma_algebra", "Checked Borel sigma-algebra property", {"borel_valid": bool(g)}), [Step("Check generation property", f"generated_by_open_sets={g}")]

    def _solve_lebesgue_measure_interval(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        a, b = p.data.get("a"), p.data.get("b")
        if None in (a, b) or b < a:
            return self._answer("lebesgue_measure_interval", "Could not compute interval measure", {"error": "Need a<=b"}), [Step("Cannot compute", "Invalid interval")]
        return self._answer("lebesgue_measure_interval", "Computed interval measure", {"interval_measure": b - a}), [Step("Apply interval length", f"b-a={b-a}")]

    def _solve_product_measure_rectangle(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        ma, mb = p.data.get("mu_a"), p.data.get("mu_b")
        if None in (ma, mb):
            return self._answer("product_measure_rectangle", "Could not compute product measure", {"error": "Need mu_a and mu_b"}), [Step("Cannot compute", "Missing inputs")]
        return self._answer("product_measure_rectangle", "Computed product measure", {"product_measure": ma * mb}), [Step("Apply rectangle formula", f"mu(A)nu(B)={ma*mb}")]

    def _solve_fatou_lemma(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        il, li = p.data.get("int_liminf"), p.data.get("liminf_int")
        if None in (il, li):
            return self._answer("fatou_lemma", "Could not verify Fatou inequality", {"error": "Need int_liminf and liminf_int"}), [Step("Cannot compute", "Missing inputs")]
        return self._answer("fatou_lemma", "Checked Fatou inequality", {"fatou_holds": il <= li}), [Step("Compare sides", f"{il} <= {li}")]

    def _solve_tonelli_fubini(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        ixy, iyx, valid = p.data.get("integral_xy"), p.data.get("integral_yx"), p.data.get("nonnegative_or_integrable")
        if None in (ixy, iyx, valid):
            return self._answer("tonelli_fubini", "Could not verify Tonelli/Fubini", {"error": "Need integrals and condition flag"}), [Step("Cannot compute", "Missing inputs")]
        holds = bool(valid and math.isclose(ixy, iyx, rel_tol=1e-8, abs_tol=1e-8))
        return self._answer("tonelli_fubini", "Checked Tonelli/Fubini condition", {"tonelli_fubini_holds": holds}), [Step("Check condition and equality", f"Result={holds}")]

    def _solve_radon_nikodym(self, p: MeasureTheoryProblem) -> tuple[MeasureTheoryAnswer, list[Step]]:
        fv = p.data.get("f_values") or []
        pr = p.data.get("probs") or []
        if len(fv) != len(pr) or len(fv) == 0:
            return self._answer("radon_nikodym", "Could not compute RN integral", {"error": "Need matching f_values/probs"}), [Step("Cannot compute", "Invalid lists")]
        val = sum(f * p0 for f, p0 in zip(fv, pr))
        return self._answer("radon_nikodym", "Computed simple Radon-Nikodym integral", {"rn_integral": val}), [Step("Compute weighted integral", f"sum f_i p_i={val}")]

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
    def _extract_optional_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float | None:
        try:
            return MeasureTheoryExpert._extract_number_after(query, anchors, default)
        except Exception:
            return default

    @staticmethod
    def _extract_optional_bool_after(query: str, anchors: tuple[str, ...]) -> bool | None:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(true|false)", query, flags=re.IGNORECASE)
            if m:
                return m.group(1).lower() == "true"
        return None

    @staticmethod
    def _extract_list_after_label(query: str, label: str) -> list[float]:
        m = re.search(rf"\b{re.escape(label)}\b\s*(.*)$", query, flags=re.IGNORECASE)
        if not m:
            return []
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", m.group(1), flags=re.IGNORECASE)
        return [float(x) for x in nums]

    @staticmethod
    def _extract_list_between_labels(query: str, start_label: str, end_label: str) -> list[float]:
        m = re.search(
            rf"\b{re.escape(start_label)}\b\s*(.*?)\s*(?=\b{re.escape(end_label)}\b|$)",
            query,
            flags=re.IGNORECASE,
        )
        if not m:
            return []
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", m.group(1), flags=re.IGNORECASE)
        return [float(x) for x in nums]
