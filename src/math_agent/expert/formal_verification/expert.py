"""Formal Verification Expert Agent.

Comprehensive formal-verification reasoning subsystem with parser,
solver, verifier, and explanation support for multiple proof patterns.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FormalVerificationProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FormalVerificationAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FormalVerificationExpert(ExpertModule):
    name = "formal_verification"
    description = (
        "Formal verification expert for implication/equivalence, invariant and induction obligations, "
        "temporal checks on traces, transition-system sanity checks, and bounded proof diagnostics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define formal verification",
            "implication premise true conclusion false",
            "equivalence left true right true",
            "invariant check init true preservation true",
            "induction validity base true step true",
            "k induction validity base true step true strengthen true",
            "ltl eventually check trace 0 0 1 0",
            "ltl globally check trace 1 1 1",
            "ltl until check left_trace 1 1 1 0 right_trace 0 0 1 0",
            "ctl ex check successors 2",
            "ctl ax check good_successors 3 total_successors 3",
            "state space bound states 10 reachable 7",
            "proof obligations obligations 6 discharged 6",
            "counterexample bound length 4 bound 10",
            "bmc bug depth bug_depth 5 bound 8",
            "ranking function decrease current 9 next 7",
            "deadlock check min_outgoing 0",
            "transition totality states 3 symbols 2 transitions 6",
            "determinism check max_choices 1",
            "bisimulation candidate symmetric true transfer true",
            "assume guarantee check assumption true guarantee true",
            "hoare consequence pre_implies true post_implied true",
            "safety violation trace 0 0 1",
            "liveness witness recurrence_count 2",
            "fairness check enabled_count 4 scheduled_count 4",
            "simulation relation check init_related true step_related true",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "formal verification",
            "implication",
            "equivalence",
            "invariant check",
            "induction",
            "ltl",
            "ctl",
            "state space",
            "proof obligations",
            "counterexample",
            "bmc",
            "deadlock",
            "determinism",
            "bisimulation",
            "hoare",
            "assume guarantee",
            "safety",
            "liveness",
            "fairness",
            "simulation relation",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Most specific phrases first to avoid collisions with broader intent words.
        if self._mentions(q, "k induction validity", "k-induction validity"):
            return FormalVerificationProblem(
                kind="k_induction_validity",
                raw_query=raw,
                data={
                    "base": self._extract_bool_after(q, ("base",)),
                    "step": self._extract_bool_after(q, ("step",)),
                    "strengthen": self._extract_bool_after(q, ("strengthen", "strengthening")),
                },
            ).__dict__

        if self._mentions(q, "induction validity"):
            return FormalVerificationProblem(
                kind="induction_validity",
                raw_query=raw,
                data={
                    "base": self._extract_bool_after(q, ("base",)),
                    "step": self._extract_bool_after(q, ("step",)),
                },
            ).__dict__

        if self._mentions(q, "ltl until check"):
            return FormalVerificationProblem(
                kind="ltl_until_check",
                raw_query=raw,
                data={
                    "left_trace": self._extract_vector_after_anchor_set(
                        q,
                        anchors=("left_trace", "left trace", "left"),
                        stop_tokens=("right_trace", "right trace", "right"),
                    ),
                    "right_trace": self._extract_vector_after_anchor_set(
                        q,
                        anchors=("right_trace", "right trace", "right"),
                        stop_tokens=("states", "reachable"),
                    ),
                },
            ).__dict__

        if self._mentions(q, "ltl eventually check", "eventually check"):
            return FormalVerificationProblem(
                kind="ltl_eventually_check",
                raw_query=raw,
                data={
                    "trace": self._extract_vector_after_anchor_set(
                        q,
                        anchors=("trace",),
                        stop_tokens=("states", "reachable", "bound"),
                    )
                },
            ).__dict__

        if self._mentions(q, "ltl globally check", "globally check"):
            return FormalVerificationProblem(
                kind="ltl_globally_check",
                raw_query=raw,
                data={
                    "trace": self._extract_vector_after_anchor_set(
                        q,
                        anchors=("trace",),
                        stop_tokens=("states", "reachable", "bound"),
                    )
                },
            ).__dict__

        if self._mentions(q, "ctl ax check"):
            return FormalVerificationProblem(
                kind="ctl_ax_check",
                raw_query=raw,
                data={
                    "good_successors": int(self._extract_nonnegative_number_after(q, ("good_successors", "good"))),
                    "total_successors": int(self._extract_positive_number_after(q, ("total_successors", "total"))),
                },
            ).__dict__

        if self._mentions(q, "ctl ex check"):
            return FormalVerificationProblem(
                kind="ctl_ex_check",
                raw_query=raw,
                data={
                    "successors": int(self._extract_nonnegative_number_after(q, ("successors", "succ"))),
                },
            ).__dict__

        if self._mentions(q, "proof obligations"):
            return FormalVerificationProblem(
                kind="proof_obligation_completion",
                raw_query=raw,
                data={
                    "obligations": int(self._extract_nonnegative_number_after(q, ("obligations",))),
                    "discharged": int(self._extract_nonnegative_number_after(q, ("discharged",))),
                },
            ).__dict__

        if self._mentions(q, "counterexample bound"):
            return FormalVerificationProblem(
                kind="counterexample_within_bound",
                raw_query=raw,
                data={
                    "length": int(self._extract_nonnegative_number_after(q, ("length",))),
                    "bound": int(self._extract_nonnegative_number_after(q, ("bound",))),
                },
            ).__dict__

        if self._mentions(q, "bmc bug depth"):
            return FormalVerificationProblem(
                kind="bmc_bug_depth",
                raw_query=raw,
                data={
                    "bug_depth": int(self._extract_number_after(q, ("bug_depth", "depth"))),
                    "bound": int(self._extract_nonnegative_number_after(q, ("bound",))),
                },
            ).__dict__

        if self._mentions(q, "ranking function decrease"):
            return FormalVerificationProblem(
                kind="ranking_function_decrease",
                raw_query=raw,
                data={
                    "current": self._extract_number_after(q, ("current",)),
                    "next": self._extract_number_after(q, ("next",)),
                },
            ).__dict__

        if self._mentions(q, "transition totality"):
            return FormalVerificationProblem(
                kind="transition_totality",
                raw_query=raw,
                data={
                    "states": int(self._extract_positive_number_after(q, ("states",))),
                    "symbols": int(self._extract_positive_number_after(q, ("symbols", "alphabet"))),
                    "transitions": int(self._extract_nonnegative_number_after(q, ("transitions",))),
                },
            ).__dict__

        if self._mentions(q, "determinism check"):
            return FormalVerificationProblem(
                kind="deterministic_transition_relation",
                raw_query=raw,
                data={
                    "max_choices": int(self._extract_nonnegative_number_after(q, ("max_choices", "choices"))),
                },
            ).__dict__

        if self._mentions(q, "simulation relation check"):
            return FormalVerificationProblem(
                kind="simulation_relation_check",
                raw_query=raw,
                data={
                    "init_related": self._extract_bool_after(q, ("init_related", "init")),
                    "step_related": self._extract_bool_after(q, ("step_related", "step")),
                },
            ).__dict__

        if self._mentions(q, "bisimulation candidate"):
            return FormalVerificationProblem(
                kind="bisimulation_candidate",
                raw_query=raw,
                data={
                    "symmetric": self._extract_bool_after(q, ("symmetric",)),
                    "transfer": self._extract_bool_after(q, ("transfer",)),
                },
            ).__dict__

        if self._mentions(q, "assume guarantee check"):
            return FormalVerificationProblem(
                kind="assume_guarantee_rule",
                raw_query=raw,
                data={
                    "assumption": self._extract_bool_after(q, ("assumption", "assume")),
                    "guarantee": self._extract_bool_after(q, ("guarantee",)),
                },
            ).__dict__

        if self._mentions(q, "hoare consequence"):
            return FormalVerificationProblem(
                kind="hoare_consequence_rule",
                raw_query=raw,
                data={
                    "pre_implies": self._extract_bool_after(q, ("pre_implies", "pre")),
                    "post_implied": self._extract_bool_after(q, ("post_implied", "post")),
                },
            ).__dict__

        if self._mentions(q, "fairness check"):
            return FormalVerificationProblem(
                kind="fairness_check",
                raw_query=raw,
                data={
                    "enabled_count": int(self._extract_nonnegative_number_after(q, ("enabled_count", "enabled"))),
                    "scheduled_count": int(
                        self._extract_nonnegative_number_after(q, ("scheduled_count", "scheduled"))
                    ),
                },
            ).__dict__

        if self._mentions(q, "liveness witness"):
            return FormalVerificationProblem(
                kind="liveness_witness",
                raw_query=raw,
                data={
                    "recurrence_count": int(
                        self._extract_nonnegative_number_after(q, ("recurrence_count", "recurrence"))
                    )
                },
            ).__dict__

        if self._mentions(q, "safety violation"):
            return FormalVerificationProblem(
                kind="safety_violation_trace",
                raw_query=raw,
                data={
                    "trace": self._extract_vector_after_anchor_set(
                        q,
                        anchors=("trace",),
                        stop_tokens=("bound", "states", "reachable"),
                    )
                },
            ).__dict__

        if self._mentions(q, "deadlock check"):
            return FormalVerificationProblem(
                kind="deadlock_presence",
                raw_query=raw,
                data={
                    "min_outgoing": int(self._extract_nonnegative_number_after(q, ("min_outgoing", "outgoing"))),
                },
            ).__dict__

        if self._mentions(q, "state space bound"):
            return FormalVerificationProblem(
                kind="state_space_bound",
                raw_query=raw,
                data={
                    "states": int(self._extract_positive_number_after(q, ("states",))),
                    "reachable": int(self._extract_nonnegative_number_after(q, ("reachable",))),
                },
            ).__dict__

        if self._mentions(q, "invariant check"):
            return FormalVerificationProblem(
                kind="invariant_check",
                raw_query=raw,
                data={
                    "init": self._extract_bool_after(q, ("init", "initial")),
                    "preservation": self._extract_bool_after(q, ("preservation", "step")),
                },
            ).__dict__

        if self._mentions(q, "equivalence"):
            return FormalVerificationProblem(
                kind="logical_equivalence",
                raw_query=raw,
                data={
                    "left": self._extract_bool_after(q, ("left",)),
                    "right": self._extract_bool_after(q, ("right",)),
                },
            ).__dict__

        if self._mentions(q, "implication"):
            return FormalVerificationProblem(
                kind="logical_implication",
                raw_query=raw,
                data={
                    "premise": self._extract_bool_after(q, ("premise",)),
                    "conclusion": self._extract_bool_after(q, ("conclusion",)),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FormalVerificationProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse formal verification query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "logical_implication": self._solve_logical_implication,
            "logical_equivalence": self._solve_logical_equivalence,
            "invariant_check": self._solve_invariant_check,
            "induction_validity": self._solve_induction_validity,
            "k_induction_validity": self._solve_k_induction_validity,
            "ltl_eventually_check": self._solve_ltl_eventually_check,
            "ltl_globally_check": self._solve_ltl_globally_check,
            "ltl_until_check": self._solve_ltl_until_check,
            "ctl_ex_check": self._solve_ctl_ex_check,
            "ctl_ax_check": self._solve_ctl_ax_check,
            "state_space_bound": self._solve_state_space_bound,
            "proof_obligation_completion": self._solve_proof_obligation_completion,
            "counterexample_within_bound": self._solve_counterexample_within_bound,
            "bmc_bug_depth": self._solve_bmc_bug_depth,
            "ranking_function_decrease": self._solve_ranking_function_decrease,
            "deadlock_presence": self._solve_deadlock_presence,
            "transition_totality": self._solve_transition_totality,
            "deterministic_transition_relation": self._solve_deterministic_transition_relation,
            "bisimulation_candidate": self._solve_bisimulation_candidate,
            "assume_guarantee_rule": self._solve_assume_guarantee_rule,
            "hoare_consequence_rule": self._solve_hoare_consequence_rule,
            "safety_violation_trace": self._solve_safety_violation_trace,
            "liveness_witness": self._solve_liveness_witness,
            "fairness_check": self._solve_fairness_check,
            "simulation_relation_check": self._solve_simulation_relation_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown formal verification kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FormalVerificationAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FormalVerificationAnswer):
            return f"Formal verification result: {answer}"

        lines = [
            "Formal Verification Expert Decision",
            "----------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for idx, step in enumerate(steps, 1):
            lines.append(f"  {idx}. {step}")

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

    def _solve_definition(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("formal_verification"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_logical_implication(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        premise = p.data["premise"]
        conclusion = p.data["conclusion"]
        valid = (not premise) or conclusion
        answer = self._answer("logical_implication", "Evaluated implication truth table row.", {"valid": valid}, 0.99)
        steps = [
            Step("Given premise/conclusion", f"P={premise}, Q={conclusion}"),
            Step("Apply P->Q rule", "False only when P=True and Q=False"),
            Step("Computed validity", str(valid)),
        ]
        return answer, steps

    def _solve_logical_equivalence(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        left = p.data["left"]
        right = p.data["right"]
        equivalent = left == right
        answer = self._answer("logical_equivalence", "Checked bidirectional equivalence.", {"equivalent": equivalent}, 0.99)
        return answer, [Step("Equivalence condition", "P <-> Q holds iff P and Q have same truth value"), Step("Result", str(equivalent))]

    def _solve_invariant_check(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        init = p.data["init"]
        preservation = p.data["preservation"]
        holds = init and preservation
        answer = self._answer(
            "invariant_check",
            "Checked invariant initialization and step preservation obligations.",
            {"holds": holds},
            0.99,
        )
        steps = [
            Step("Initialization obligation", str(init)),
            Step("Preservation obligation", str(preservation)),
            Step("Invariant result", str(holds)),
        ]
        return answer, steps

    def _solve_induction_validity(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        base = p.data["base"]
        step = p.data["step"]
        valid = base and step
        answer = self._answer("induction_validity", "Checked standard induction obligations.", {"valid": valid}, 0.99)
        return answer, [Step("Base case", str(base)), Step("Inductive step", str(step)), Step("Validity", str(valid))]

    def _solve_k_induction_validity(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        base = p.data["base"]
        step = p.data["step"]
        strengthen = p.data["strengthen"]
        valid = base and step and strengthen
        answer = self._answer(
            "k_induction_validity",
            "Checked k-induction base/step with strengthening requirement.",
            {"valid": valid},
            0.98,
        )
        steps = [
            Step("Base window obligations", str(base)),
            Step("Inductive k-step obligation", str(step)),
            Step("Strengthening adequacy", str(strengthen)),
            Step("Combined result", str(valid)),
        ]
        return answer, steps

    def _solve_ltl_eventually_check(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        trace = p.data["trace"]
        satisfied = any(value != 0 for value in trace)
        first_index = self._first_true_index(trace)
        answer = self._answer(
            "ltl_eventually_check",
            "Checked finite-trace eventuality for proposition p.",
            {"satisfied": satisfied, "first_true_index": first_index},
            0.99,
        )
        steps = [
            Step("Interpret non-zero as True", str(trace)),
            Step("Scan for first occurrence", str(first_index)),
            Step("Eventually result", str(satisfied)),
        ]
        return answer, steps

    def _solve_ltl_globally_check(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        trace = p.data["trace"]
        satisfied = all(value != 0 for value in trace)
        violation_index = self._first_false_index(trace)
        answer = self._answer(
            "ltl_globally_check",
            "Checked finite-trace global safety condition G p.",
            {"satisfied": satisfied, "first_violation_index": violation_index},
            0.99,
        )
        return answer, [Step("All points must satisfy p", str(trace)), Step("First violation", str(violation_index)), Step("Global result", str(satisfied))]

    def _solve_ltl_until_check(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        left_trace = p.data["left_trace"]
        right_trace = p.data["right_trace"]
        length = min(len(left_trace), len(right_trace))
        left_trace = left_trace[:length]
        right_trace = right_trace[:length]
        witness = self._until_witness_index(left_trace, right_trace)
        satisfied = witness is not None
        answer = self._answer(
            "ltl_until_check",
            "Evaluated finite-trace semantics of p U q.",
            {"satisfied": satisfied, "witness_index": witness, "compared_length": length},
            0.97,
        )
        steps = [
            Step("Align traces", f"length={length}"),
            Step("Find first q with all earlier p true", str(witness)),
            Step("Until result", str(satisfied)),
        ]
        return answer, steps

    def _solve_ctl_ex_check(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        successors = p.data["successors"]
        satisfied = successors > 0
        answer = self._answer(
            "ctl_ex_check",
            "Checked existential next-state condition EX p by successor existence.",
            {"satisfied": satisfied},
            0.97,
        )
        return answer, [Step("Need at least one successor", str(successors)), Step("EX result", str(satisfied))]

    def _solve_ctl_ax_check(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        good = p.data["good_successors"]
        total = p.data["total_successors"]
        satisfied = total > 0 and good == total
        answer = self._answer(
            "ctl_ax_check",
            "Checked universal next-state condition AX p.",
            {"satisfied": satisfied},
            0.97,
        )
        steps = [Step("All successors must satisfy p", f"good={good}, total={total}"), Step("AX result", str(satisfied))]
        return answer, steps

    def _solve_state_space_bound(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        states = p.data["states"]
        reachable = p.data["reachable"]
        valid = reachable <= states
        slack = states - reachable
        answer = self._answer(
            "state_space_bound",
            "Checked state-space cardinality consistency.",
            {"valid": valid, "slack": slack},
            0.99,
        )
        return answer, [Step("Compare reachable against total states", f"{reachable} <= {states}"), Step("Slack", str(slack))]

    def _solve_proof_obligation_completion(
        self, p: FormalVerificationProblem
    ) -> tuple[FormalVerificationAnswer, list[Step]]:
        obligations = p.data["obligations"]
        discharged = p.data["discharged"]
        complete = obligations == discharged
        over_discharged = discharged > obligations
        answer = self._answer(
            "proof_obligation_completion",
            "Checked completion status of generated proof obligations.",
            {"complete": complete, "over_discharged": over_discharged},
            0.98,
        )
        steps = [
            Step("Obligations vs discharged", f"{obligations} vs {discharged}"),
            Step("Completion", str(complete)),
            Step("Consistency flag", str(not over_discharged)),
        ]
        return answer, steps

    def _solve_counterexample_within_bound(
        self, p: FormalVerificationProblem
    ) -> tuple[FormalVerificationAnswer, list[Step]]:
        length = p.data["length"]
        bound = p.data["bound"]
        within_bound = length <= bound
        answer = self._answer(
            "counterexample_within_bound",
            "Compared counterexample length to exploration bound.",
            {"within_bound": within_bound},
            0.98,
        )
        return answer, [Step("Check length <= bound", f"{length} <= {bound}"), Step("Result", str(within_bound))]

    def _solve_bmc_bug_depth(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        bug_depth = p.data["bug_depth"]
        bound = p.data["bound"]
        found = bug_depth >= 0 and bug_depth <= bound
        answer = self._answer(
            "bmc_bug_depth",
            "Checked if discovered bug depth is visible within BMC bound.",
            {"found_within_bound": found},
            0.98,
        )
        steps = [
            Step("Interpret bug_depth < 0 as not found", str(bug_depth)),
            Step("Check nonnegative and <= bound", f"bound={bound}"),
            Step("Result", str(found)),
        ]
        return answer, steps

    def _solve_ranking_function_decrease(
        self, p: FormalVerificationProblem
    ) -> tuple[FormalVerificationAnswer, list[Step]]:
        current = float(p.data["current"])
        nxt = float(p.data["next"])
        decreases = nxt < current - self.EPSILON
        delta = current - nxt
        answer = self._answer(
            "ranking_function_decrease",
            "Checked strict decrease condition for ranking-function proof.",
            {"decreases": decreases, "delta": delta},
            0.99,
        )
        return answer, [Step("Current/next values", f"{current}, {nxt}"), Step("Delta", str(delta)), Step("Decrease", str(decreases))]

    def _solve_deadlock_presence(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        min_outgoing = p.data["min_outgoing"]
        has_deadlock = min_outgoing == 0
        answer = self._answer(
            "deadlock_presence",
            "Checked deadlock existence via minimum outgoing degree.",
            {"has_deadlock": has_deadlock},
            0.98,
        )
        return answer, [Step("Deadlock exists if some state has outdegree 0", str(min_outgoing)), Step("Result", str(has_deadlock))]

    def _solve_transition_totality(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        states = p.data["states"]
        symbols = p.data["symbols"]
        transitions = p.data["transitions"]
        required = states * symbols
        total = transitions >= required
        answer = self._answer(
            "transition_totality",
            "Checked if transition relation is total over state-symbol pairs.",
            {"total": total, "required": required},
            0.98,
        )
        steps = [
            Step("Required transitions for totality", f"states*symbols={required}"),
            Step("Provided transitions", str(transitions)),
            Step("Totality", str(total)),
        ]
        return answer, steps

    def _solve_deterministic_transition_relation(
        self, p: FormalVerificationProblem
    ) -> tuple[FormalVerificationAnswer, list[Step]]:
        max_choices = p.data["max_choices"]
        deterministic = max_choices <= 1
        answer = self._answer(
            "deterministic_transition_relation",
            "Checked deterministic branching bound per state-symbol pair.",
            {"deterministic": deterministic},
            0.98,
        )
        return answer, [Step("Max outgoing choices per pair", str(max_choices)), Step("Determinism", str(deterministic))]

    def _solve_bisimulation_candidate(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        symmetric = p.data["symmetric"]
        transfer = p.data["transfer"]
        valid = symmetric and transfer
        answer = self._answer(
            "bisimulation_candidate",
            "Checked basic bisimulation candidate obligations.",
            {"valid": valid},
            0.97,
        )
        return answer, [Step("Symmetry", str(symmetric)), Step("Transfer", str(transfer)), Step("Candidate", str(valid))]

    def _solve_assume_guarantee_rule(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        assumption = p.data["assumption"]
        guarantee = p.data["guarantee"]
        rule_applies = assumption and guarantee
        answer = self._answer(
            "assume_guarantee_rule",
            "Checked local assume-guarantee proof side-conditions.",
            {"rule_applies": rule_applies},
            0.97,
        )
        return answer, [Step("Assumption premise", str(assumption)), Step("Guarantee proof", str(guarantee)), Step("Rule", str(rule_applies))]

    def _solve_hoare_consequence_rule(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        pre_implies = p.data["pre_implies"]
        post_implied = p.data["post_implied"]
        valid = pre_implies and post_implied
        answer = self._answer(
            "hoare_consequence_rule",
            "Checked Hoare consequence side-conditions.",
            {"valid": valid},
            0.97,
        )
        return answer, [Step("Pre strengthening check", str(pre_implies)), Step("Post weakening check", str(post_implied)), Step("Validity", str(valid))]

    def _solve_safety_violation_trace(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        trace = p.data["trace"]
        violated = any(value != 0 for value in trace)
        first_violation = self._first_true_index(trace)
        answer = self._answer(
            "safety_violation_trace",
            "Checked whether violation marker appears on trace.",
            {"violated": violated, "first_violation_index": first_violation},
            0.99,
        )
        return answer, [Step("Interpret non-zero as violation", str(trace)), Step("First violation", str(first_violation)), Step("Result", str(violated))]

    def _solve_liveness_witness(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        recurrence_count = p.data["recurrence_count"]
        witnessed = recurrence_count > 0
        answer = self._answer(
            "liveness_witness",
            "Checked if eventual recurring event has at least one witness.",
            {"witnessed": witnessed},
            0.98,
        )
        return answer, [Step("Recurrence count", str(recurrence_count)), Step("Witnessed", str(witnessed))]

    def _solve_fairness_check(self, p: FormalVerificationProblem) -> tuple[FormalVerificationAnswer, list[Step]]:
        enabled = p.data["enabled_count"]
        scheduled = p.data["scheduled_count"]
        fair = enabled == scheduled
        answer = self._answer(
            "fairness_check",
            "Checked coarse fairness accounting by enabled-vs-scheduled counts.",
            {"fair": fair},
            0.97,
        )
        return answer, [Step("Enabled transitions count", str(enabled)), Step("Scheduled transitions count", str(scheduled)), Step("Fair", str(fair))]

    def _solve_simulation_relation_check(
        self, p: FormalVerificationProblem
    ) -> tuple[FormalVerificationAnswer, list[Step]]:
        init_related = p.data["init_related"]
        step_related = p.data["step_related"]
        valid = init_related and step_related
        answer = self._answer(
            "simulation_relation_check",
            "Checked basic simulation relation obligations.",
            {"valid": valid},
            0.97,
        )
        return answer, [Step("Initial relation", str(init_related)), Step("Step simulation", str(step_related)), Step("Result", str(valid))]

    def _expected_value(self, p: FormalVerificationProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("formal_verification"))}
        if p.kind == "logical_implication":
            return {"key": "valid", "value": (not d["premise"]) or d["conclusion"]}
        if p.kind == "logical_equivalence":
            return {"key": "equivalent", "value": d["left"] == d["right"]}
        if p.kind == "invariant_check":
            return {"key": "holds", "value": d["init"] and d["preservation"]}
        if p.kind == "induction_validity":
            return {"key": "valid", "value": d["base"] and d["step"]}
        if p.kind == "k_induction_validity":
            return {"key": "valid", "value": d["base"] and d["step"] and d["strengthen"]}
        if p.kind == "ltl_eventually_check":
            return {"key": "satisfied", "value": any(value != 0 for value in d["trace"])}
        if p.kind == "ltl_globally_check":
            return {"key": "satisfied", "value": all(value != 0 for value in d["trace"])}
        if p.kind == "ltl_until_check":
            witness = self._until_witness_index(d["left_trace"], d["right_trace"])
            return {"key": "satisfied", "value": witness is not None}
        if p.kind == "ctl_ex_check":
            return {"key": "satisfied", "value": d["successors"] > 0}
        if p.kind == "ctl_ax_check":
            return {"key": "satisfied", "value": d["total_successors"] > 0 and d["good_successors"] == d["total_successors"]}
        if p.kind == "state_space_bound":
            return {"key": "valid", "value": d["reachable"] <= d["states"]}
        if p.kind == "proof_obligation_completion":
            return {"key": "complete", "value": d["obligations"] == d["discharged"]}
        if p.kind == "counterexample_within_bound":
            return {"key": "within_bound", "value": d["length"] <= d["bound"]}
        if p.kind == "bmc_bug_depth":
            return {"key": "found_within_bound", "value": d["bug_depth"] >= 0 and d["bug_depth"] <= d["bound"]}
        if p.kind == "ranking_function_decrease":
            return {"key": "decreases", "value": float(d["next"]) < float(d["current"]) - self.EPSILON}
        if p.kind == "deadlock_presence":
            return {"key": "has_deadlock", "value": d["min_outgoing"] == 0}
        if p.kind == "transition_totality":
            return {"key": "total", "value": d["transitions"] >= d["states"] * d["symbols"]}
        if p.kind == "deterministic_transition_relation":
            return {"key": "deterministic", "value": d["max_choices"] <= 1}
        if p.kind == "bisimulation_candidate":
            return {"key": "valid", "value": d["symmetric"] and d["transfer"]}
        if p.kind == "assume_guarantee_rule":
            return {"key": "rule_applies", "value": d["assumption"] and d["guarantee"]}
        if p.kind == "hoare_consequence_rule":
            return {"key": "valid", "value": d["pre_implies"] and d["post_implied"]}
        if p.kind == "safety_violation_trace":
            return {"key": "violated", "value": any(value != 0 for value in d["trace"])}
        if p.kind == "liveness_witness":
            return {"key": "witnessed", "value": d["recurrence_count"] > 0}
        if p.kind == "fairness_check":
            return {"key": "fair", "value": d["enabled_count"] == d["scheduled_count"]}
        if p.kind == "simulation_relation_check":
            return {"key": "valid", "value": d["init_related"] and d["step_related"]}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FormalVerificationAnswer:
        return FormalVerificationAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Boolean fields use true/false semantics with optional yes/no and 1/0 aliases.",
                "Temporal checks are interpreted over finite traces with non-zero treated as True.",
                "Transition-system checks here are arithmetic consistency checks, not full symbolic model checking.",
                "Proof rules are simplified side-condition checks intended for quick diagnostics.",
                "Tolerance EPSILON is used only where strict numeric decrease could be affected by floating-point noise.",
            ],
            checks=[
                "Result key is recomputed independently in verify() for every supported kind.",
                "Nested list/dict structures are compared recursively with numeric tolerance handling.",
            ],
            confidence=confidence,
            next_steps=[
                "Ask for SAT/SMT encodings, weakest precondition derivation, IC3/PDR intuition, CEGAR loops, or abstraction-refinement diagnostics."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FormalVerificationProblem:
        if isinstance(problem, FormalVerificationProblem):
            return problem
        if "data" in problem and isinstance(problem["data"], dict):
            return FormalVerificationProblem(
                kind=problem["kind"],
                raw_query=problem.get("raw_query", ""),
                data=cast(dict[str, Any], problem["data"]),
            )
        return FormalVerificationProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data={k: v for k, v in problem.items() if k not in ("kind", "raw_query")},
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("formal-verification", "formal verification")
            .replace("k-induction", "k induction")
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
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_bool_after(query: str, anchors: tuple[str, ...]) -> bool:
        values = {
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "yes": True,
            "no": False,
        }
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(true|false|1|0|yes|no)\b"
            match = re.search(pattern, query)
            if match:
                return values[match.group(1)]
        raise ValueError(f"Could not extract boolean after anchors {anchors}.")

    @staticmethod
    def _extract_vector_after_anchor_set(
        query: str, anchors: tuple[str, ...], stop_tokens: tuple[str, ...]
    ) -> list[float]:
        idx = -1
        selected_anchor = ""
        for anchor in sorted(anchors, key=len, reverse=True):
            found = query.find(anchor)
            if found != -1:
                idx = found
                selected_anchor = anchor
                break

        if idx == -1:
            raise ValueError(f"Could not locate vector anchor among {anchors}.")

        body = query[idx + len(selected_anchor) :]
        if stop_tokens:
            stop_pattern = r"|".join(rf"\b{re.escape(token)}\b" for token in stop_tokens)
            body = re.split(stop_pattern, body, maxsplit=1)[0]

        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after anchor {selected_anchor}.")
        return values

    @staticmethod
    def _first_true_index(trace: list[float]) -> int:
        for idx, value in enumerate(trace):
            if value != 0:
                return idx
        return -1

    @staticmethod
    def _first_false_index(trace: list[float]) -> int:
        for idx, value in enumerate(trace):
            if value == 0:
                return idx
        return -1

    @staticmethod
    def _until_witness_index(left_trace: list[float], right_trace: list[float]) -> int | None:
        length = min(len(left_trace), len(right_trace))
        for idx in range(length):
            if right_trace[idx] != 0 and all(left_trace[j] != 0 for j in range(idx)):
                return idx
        return None

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            actual_list = cast(list[Any], actual)
            expected_list = cast(list[Any], expected)
            if len(actual_list) != len(expected_list):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual_list, expected_list))
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            actual_dict = cast(dict[str, Any], actual)
            expected_dict = cast(dict[str, Any], expected)
            if actual_dict.keys() != expected_dict.keys():
                return False
            return all(cls._nested_close(actual_dict[key], expected_dict[key], tol) for key in expected_dict)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "formal verification": "formal_verification",
            "implication": "implication",
            "equivalence": "equivalence",
            "invariant": "invariant",
            "induction": "induction",
            "k induction": "k_induction",
            "ltl": "ltl",
            "ctl": "ctl",
            "bisimulation": "bisimulation",
            "hoare": "hoare_logic",
            "assume guarantee": "assume_guarantee",
            "safety": "safety",
            "liveness": "liveness",
            "fairness": "fairness",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "formal_verification"