"""Epidemiological Mathematics Expert Agent.

Complete epidemiological-mathematics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class EpidemiologicalMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EpidemiologicalMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EpidemiologicalMathematicsExpert(ExpertModule):
    name = "epidemiological_mathematics"
    description = (
        "Epidemiological mathematics expert for incidence, prevalence, attack rate, "
        "fatality ratios, reproduction numbers, herd immunity, vaccine effectiveness, "
        "exponential outbreak growth, doubling time, SIR/SEIR updates, diagnostic test math, "
        "force of infection, and secondary attack rates."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define epidemiological mathematics",
            "define basic reproduction number",
            "incidence new_cases 50 population 10000 multiplier 100000",
            "prevalence current_cases 200 population 10000 multiplier 100000",
            "attack rate cases 80 exposed 400",
            "case fatality deaths 10 confirmed_cases 500",
            "infection fatality deaths 10 infections 1000",
            "r0 beta 0.3 gamma 0.1",
            "rt r0 3 susceptible_fraction 0.4",
            "herd immunity threshold r0 3",
            "vaccine effectiveness risk_unvaccinated 0.2 risk_vaccinated 0.05",
            "exponential cases initial 100 growth_rate 0.2 time 10",
            "growth rate from r r 2 generation_time 5",
            "doubling time growth_rate 0.2",
            "sir step s 990 i 10 r 0 beta 0.3 gamma 0.1 dt 1",
            "seir step s 990 e 5 i 5 r 0 beta 0.3 sigma 0.2 gamma 0.1 dt 1",
            "force infection beta 0.3 infected 10 population 1000",
            "secondary attack rate secondary_cases 20 susceptible_contacts 100",
            "sensitivity true_positive 90 false_negative 10",
            "specificity true_negative 950 false_positive 50",
            "ppv sensitivity 0.9 specificity 0.95 prevalence 0.02",
            "npv sensitivity 0.9 specificity 0.95 prevalence 0.02",
            "screening expected population 10000 prevalence 0.02 sensitivity 0.9 specificity 0.95",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "epidemiological mathematics",
            "epidemiology math",
            "incidence",
            "prevalence",
            "attack rate",
            "case fatality",
            "infection fatality",
            "r0",
            "basic reproduction",
            "rt",
            "effective reproduction",
            "herd immunity",
            "vaccine effectiveness",
            "exponential cases",
            "growth rate from r",
            "doubling time",
            "sir step",
            "seir step",
            "force infection",
            "secondary attack",
            "sensitivity",
            "specificity",
            "ppv",
            "npv",
            "screening expected",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "screening expected"):
            return self._mk(
                "screening_expected_counts",
                raw,
                {
                    "population": self._extract_positive_number_after(q, ("population", "n")),
                    **self._extract_test_params(q),
                },
            )
        if self._mentions(q, "ppv"):
            return self._mk("positive_predictive_value", raw, self._extract_test_params(q))
        if self._mentions(q, "npv"):
            return self._mk("negative_predictive_value", raw, self._extract_test_params(q))
        if self._mentions(q, "herd immunity"):
            return self._mk(
                "herd_immunity_threshold",
                raw,
                {"r0": self._extract_positive_number_after(q, ("r0",))},
            )
        if self._mentions(q, "rt"):
            return self._mk(
                "effective_reproduction_number",
                raw,
                {
                    "r0": self._extract_nonnegative_number_after(q, ("r0",)),
                    "susceptible_fraction": self._extract_probability_after(q, ("susceptible_fraction", "s")),
                },
            )
        if self._mentions(q, "r0"):
            return self._mk(
                "basic_reproduction_number",
                raw,
                {
                    "beta": self._extract_nonnegative_number_after(q, ("beta",)),
                    "gamma": self._extract_positive_number_after(q, ("gamma",)),
                },
            )
        if self._mentions(q, "attack rate") and not self._mentions(q, "secondary"):
            return self._mk(
                "attack_rate",
                raw,
                {
                    "cases": self._extract_nonnegative_number_after(q, ("cases",)),
                    "exposed": self._extract_positive_number_after(q, ("exposed",)),
                },
            )
        if self._mentions(q, "secondary attack"):
            return self._mk(
                "secondary_attack_rate",
                raw,
                {
                    "secondary_cases": self._extract_nonnegative_number_after(q, ("secondary_cases", "cases")),
                    "susceptible_contacts": self._extract_positive_number_after(q, ("susceptible_contacts", "contacts")),
                },
            )
        if self._mentions(q, "case fatality"):
            return self._mk(
                "case_fatality_ratio",
                raw,
                {
                    "deaths": self._extract_nonnegative_number_after(q, ("deaths",)),
                    "confirmed_cases": self._extract_positive_number_after(q, ("confirmed_cases", "cases")),
                },
            )
        if self._mentions(q, "infection fatality"):
            return self._mk(
                "infection_fatality_ratio",
                raw,
                {
                    "deaths": self._extract_nonnegative_number_after(q, ("deaths",)),
                    "infections": self._extract_positive_number_after(q, ("infections",)),
                },
            )
        if self._mentions(q, "vaccine effectiveness"):
            return self._mk(
                "vaccine_effectiveness",
                raw,
                {
                    "risk_unvaccinated": self._extract_probability_after(q, ("risk_unvaccinated", "ru")),
                    "risk_vaccinated": self._extract_probability_after(q, ("risk_vaccinated", "rv")),
                },
            )
        if self._mentions(q, "growth rate from r"):
            return self._mk(
                "growth_rate_from_reproduction",
                raw,
                {
                    "r": self._extract_positive_number_after(q, ("r", "rt")),
                    "generation_time": self._extract_positive_number_after(q, ("generation_time", "g")),
                },
            )
        if self._mentions(q, "exponential cases"):
            return self._mk(
                "exponential_cases",
                raw,
                {
                    "initial": self._extract_nonnegative_number_after(q, ("initial",)),
                    "growth_rate": self._extract_number_after(q, ("growth_rate", "r")),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            )
        if self._mentions(q, "doubling time"):
            return self._mk(
                "doubling_time",
                raw,
                {"growth_rate": self._extract_positive_number_after(q, ("growth_rate", "r"))},
            )
        if self._mentions(q, "seir step"):
            return self._mk(
                "seir_euler_step",
                raw,
                {
                    "s": self._extract_nonnegative_number_after(q, ("s",)),
                    "e": self._extract_nonnegative_number_after(q, ("e",)),
                    "i": self._extract_nonnegative_number_after(q, ("i",)),
                    "r": self._extract_nonnegative_number_after(q, ("r",)),
                    "beta": self._extract_nonnegative_number_after(q, ("beta",)),
                    "sigma": self._extract_nonnegative_number_after(q, ("sigma",)),
                    "gamma": self._extract_nonnegative_number_after(q, ("gamma",)),
                    "dt": self._extract_positive_number_after(q, ("dt",), default=1.0),
                },
            )
        if self._mentions(q, "sir step"):
            return self._mk(
                "sir_euler_step",
                raw,
                {
                    "s": self._extract_nonnegative_number_after(q, ("s",)),
                    "i": self._extract_nonnegative_number_after(q, ("i",)),
                    "r": self._extract_nonnegative_number_after(q, ("r",)),
                    "beta": self._extract_nonnegative_number_after(q, ("beta",)),
                    "gamma": self._extract_nonnegative_number_after(q, ("gamma",)),
                    "dt": self._extract_positive_number_after(q, ("dt",), default=1.0),
                },
            )
        if self._mentions(q, "force infection"):
            return self._mk(
                "force_of_infection",
                raw,
                {
                    "beta": self._extract_nonnegative_number_after(q, ("beta",)),
                    "infected": self._extract_nonnegative_number_after(q, ("infected",)),
                    "population": self._extract_positive_number_after(q, ("population", "n")),
                },
            )
        if self._mentions(q, "sensitivity") and not self._mentions(q, "ppv", "npv"):
            return self._mk(
                "sensitivity",
                raw,
                {
                    "true_positive": self._extract_nonnegative_number_after(q, ("true_positive", "tp")),
                    "false_negative": self._extract_nonnegative_number_after(q, ("false_negative", "fn")),
                },
            )
        if self._mentions(q, "specificity") and not self._mentions(q, "ppv", "npv"):
            return self._mk(
                "specificity",
                raw,
                {
                    "true_negative": self._extract_nonnegative_number_after(q, ("true_negative", "tn")),
                    "false_positive": self._extract_nonnegative_number_after(q, ("false_positive", "fp")),
                },
            )
        if self._mentions(q, "incidence"):
            return self._mk(
                "incidence_rate",
                raw,
                {
                    "new_cases": self._extract_nonnegative_number_after(q, ("new_cases", "cases")),
                    "population": self._extract_positive_number_after(q, ("population",)),
                    "multiplier": self._extract_positive_number_after(q, ("multiplier",), default=100000),
                },
            )
        if self._mentions(q, "prevalence"):
            return self._mk(
                "prevalence_rate",
                raw,
                {
                    "current_cases": self._extract_nonnegative_number_after(q, ("current_cases", "cases")),
                    "population": self._extract_positive_number_after(q, ("population",)),
                    "multiplier": self._extract_positive_number_after(q, ("multiplier",), default=100000),
                },
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk(
                "definition",
                raw,
                {"topic": self._detect_topic(q)},
            )

        raise ValueError("Could not parse epidemiological mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "incidence_rate": self._solve_incidence_rate,
            "prevalence_rate": self._solve_prevalence_rate,
            "attack_rate": self._solve_attack_rate,
            "case_fatality_ratio": self._solve_case_fatality_ratio,
            "infection_fatality_ratio": self._solve_infection_fatality_ratio,
            "basic_reproduction_number": self._solve_basic_reproduction_number,
            "effective_reproduction_number": self._solve_effective_reproduction_number,
            "herd_immunity_threshold": self._solve_herd_immunity_threshold,
            "vaccine_effectiveness": self._solve_vaccine_effectiveness,
            "exponential_cases": self._solve_exponential_cases,
            "growth_rate_from_reproduction": self._solve_growth_rate_from_reproduction,
            "doubling_time": self._solve_doubling_time,
            "sir_euler_step": self._solve_sir_euler_step,
            "seir_euler_step": self._solve_seir_euler_step,
            "force_of_infection": self._solve_force_of_infection,
            "secondary_attack_rate": self._solve_secondary_attack_rate,
            "sensitivity": self._solve_sensitivity,
            "specificity": self._solve_specificity,
            "positive_predictive_value": self._solve_positive_predictive_value,
            "negative_predictive_value": self._solve_negative_predictive_value,
            "screening_expected_counts": self._solve_screening_expected_counts,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown epidemiological mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, EpidemiologicalMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence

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
        if not isinstance(answer, EpidemiologicalMathematicsAnswer):
            return f"Epidemiological mathematics result: {answer}"

        lines = [
            "Epidemiological Mathematics Expert Decision",
            "-------------------------------------------",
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

    def _solve_definition(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("epidemiological_mathematics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_incidence_rate(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        rate = p.data["new_cases"] / p.data["population"] * p.data["multiplier"]
        answer = self._answer("incidence_rate", "Computed incidence rate.", {"incidence": rate}, 0.99)
        return answer, [Step("Use new_cases/population*multiplier", str(rate))]

    def _solve_prevalence_rate(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        rate = p.data["current_cases"] / p.data["population"] * p.data["multiplier"]
        answer = self._answer("prevalence_rate", "Computed prevalence rate.", {"prevalence": rate}, 0.99)
        return answer, [Step("Use current_cases/population*multiplier", str(rate))]

    def _solve_attack_rate(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        rate = p.data["cases"] / p.data["exposed"]
        answer = self._answer("attack_rate", "Computed attack rate.", {"attack_rate": rate}, 0.99)
        return answer, [Step("Use cases/exposed_population", str(rate))]

    def _solve_case_fatality_ratio(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        ratio = p.data["deaths"] / p.data["confirmed_cases"]
        answer = self._answer("case_fatality_ratio", "Computed case fatality ratio.", {"cfr": ratio}, 0.99)
        return answer, [Step("Use deaths/confirmed_cases", str(ratio))]

    def _solve_infection_fatality_ratio(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        ratio = p.data["deaths"] / p.data["infections"]
        answer = self._answer("infection_fatality_ratio", "Computed infection fatality ratio.", {"ifr": ratio}, 0.99)
        return answer, [Step("Use deaths/total_infections", str(ratio))]

    def _solve_basic_reproduction_number(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        r0 = round(p.data["beta"] / p.data["gamma"], 12)
        answer = self._answer("basic_reproduction_number", "Computed R0 for simple SIR-style model.", {"r0": r0}, 0.99)
        return answer, [Step("Use R0=beta/gamma", str(r0))]

    def _solve_effective_reproduction_number(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        rt = round(p.data["r0"] * p.data["susceptible_fraction"], 12)
        answer = self._answer("effective_reproduction_number", "Computed effective reproduction number.", {"rt": rt}, 0.99)
        return answer, [Step("Use Rt=R0*S_fraction", str(rt))]

    def _solve_herd_immunity_threshold(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        threshold = 0.0 if p.data["r0"] <= 1 else 1 - 1 / p.data["r0"]
        answer = self._answer("herd_immunity_threshold", "Computed herd-immunity threshold approximation.", {"threshold": threshold}, 0.99)
        return answer, [Step("Use max(0, 1 - 1/R0)", str(threshold))]

    def _solve_vaccine_effectiveness(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        if p.data["risk_unvaccinated"] < self.EPSILON:
            raise ValueError("risk_unvaccinated must be positive.")
        ve = 1 - p.data["risk_vaccinated"] / p.data["risk_unvaccinated"]
        answer = self._answer("vaccine_effectiveness", "Computed vaccine effectiveness from risks.", {"ve": ve}, 0.99)
        return answer, [Step("Use VE=1-(risk_vaccinated/risk_unvaccinated)", str(ve))]

    def _solve_exponential_cases(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        cases = p.data["initial"] * math.exp(p.data["growth_rate"] * p.data["time"])
        answer = self._answer("exponential_cases", "Computed exponential case growth.", {"cases": cases}, 0.99)
        return answer, [Step("Use C(t)=C0*exp(r*t)", str(cases))]

    def _solve_growth_rate_from_reproduction(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        growth_rate = math.log(p.data["r"]) / p.data["generation_time"]
        answer = self._answer(
            "growth_rate_from_reproduction",
            "Estimated exponential growth rate from reproduction number and generation time.",
            {"growth_rate": growth_rate},
            0.98,
        )
        return answer, [Step("Use r≈ln(R)/generation_time", str(growth_rate))]

    def _solve_doubling_time(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        time = math.log(2) / p.data["growth_rate"]
        answer = self._answer("doubling_time", "Computed doubling time from exponential growth rate.", {"doubling_time": time}, 0.99)
        return answer, [Step("Use T_d=ln(2)/growth_rate", str(time))]

    def _solve_sir_euler_step(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        s, i, r = p.data["s"], p.data["i"], p.data["r"]
        n = s + i + r
        if n < self.EPSILON:
            raise ValueError("Total population must be positive.")

        new_infections = p.data["beta"] * s * i / n
        new_recoveries = p.data["gamma"] * i

        dt = p.data["dt"]
        s_next = s - dt * new_infections
        i_next = i + dt * (new_infections - new_recoveries)
        r_next = r + dt * new_recoveries

        answer = self._answer(
            "sir_euler_step",
            "Computed one Euler step of SIR model.",
            {
                "s": s_next,
                "i": i_next,
                "r": r_next,
                "new_infections": new_infections,
                "new_recoveries": new_recoveries,
            },
            0.98,
        )
        return answer, [Step("Apply SIR differential equations with Euler update", str(answer.result))]

    def _solve_seir_euler_step(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        s, e, i, r = p.data["s"], p.data["e"], p.data["i"], p.data["r"]
        n = s + e + i + r
        if n < self.EPSILON:
            raise ValueError("Total population must be positive.")

        new_exposures = p.data["beta"] * s * i / n
        new_infectious = p.data["sigma"] * e
        new_recoveries = p.data["gamma"] * i

        dt = p.data["dt"]
        s_next = s - dt * new_exposures
        e_next = e + dt * (new_exposures - new_infectious)
        i_next = i + dt * (new_infectious - new_recoveries)
        r_next = r + dt * new_recoveries

        answer = self._answer(
            "seir_euler_step",
            "Computed one Euler step of SEIR model.",
            {
                "s": s_next,
                "e": e_next,
                "i": i_next,
                "r": r_next,
                "new_exposures": new_exposures,
                "new_infectious": new_infectious,
                "new_recoveries": new_recoveries,
            },
            0.98,
        )
        return answer, [Step("Apply SEIR differential equations with Euler update", str(answer.result))]

    def _solve_force_of_infection(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        force = p.data["beta"] * p.data["infected"] / p.data["population"]
        answer = self._answer("force_of_infection", "Computed force of infection.", {"lambda": force}, 0.99)
        return answer, [Step("Use lambda=beta*I/N", str(force))]

    def _solve_secondary_attack_rate(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        rate = p.data["secondary_cases"] / p.data["susceptible_contacts"]
        answer = self._answer("secondary_attack_rate", "Computed secondary attack rate.", {"secondary_attack_rate": rate}, 0.99)
        return answer, [Step("Use secondary_cases/susceptible_contacts", str(rate))]

    def _solve_sensitivity(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        denominator = p.data["true_positive"] + p.data["false_negative"]
        if denominator < self.EPSILON:
            raise ValueError("true_positive + false_negative must be positive.")
        value = p.data["true_positive"] / denominator
        answer = self._answer("sensitivity", "Computed test sensitivity.", {"sensitivity": value}, 0.99)
        return answer, [Step("Use TP/(TP+FN)", str(value))]

    def _solve_specificity(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        denominator = p.data["true_negative"] + p.data["false_positive"]
        if denominator < self.EPSILON:
            raise ValueError("true_negative + false_positive must be positive.")
        value = p.data["true_negative"] / denominator
        answer = self._answer("specificity", "Computed test specificity.", {"specificity": value}, 0.99)
        return answer, [Step("Use TN/(TN+FP)", str(value))]

    def _solve_positive_predictive_value(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        value = self._ppv(p.data["sensitivity"], p.data["specificity"], p.data["prevalence"])
        answer = self._answer("positive_predictive_value", "Computed positive predictive value.", {"ppv": value}, 0.99)
        return answer, [Step("Use Bayes formula for P(disease | positive)", str(value))]

    def _solve_negative_predictive_value(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        value = self._npv(p.data["sensitivity"], p.data["specificity"], p.data["prevalence"])
        answer = self._answer("negative_predictive_value", "Computed negative predictive value.", {"npv": value}, 0.99)
        return answer, [Step("Use Bayes formula for P(no disease | negative)", str(value))]

    def _solve_screening_expected_counts(self, p: EpidemiologicalMathematicsProblem) -> tuple[EpidemiologicalMathematicsAnswer, list[Step]]:
        population = p.data["population"]
        prevalence = p.data["prevalence"]
        sensitivity = p.data["sensitivity"]
        specificity = p.data["specificity"]

        diseased = population * prevalence
        non_diseased = population - diseased
        true_positive = sensitivity * diseased
        false_negative = diseased - true_positive
        true_negative = specificity * non_diseased
        false_positive = non_diseased - true_negative

        answer = self._answer(
            "screening_expected_counts",
            "Computed expected diagnostic screening counts.",
            {
                "diseased": diseased,
                "non_diseased": non_diseased,
                "true_positive": true_positive,
                "false_negative": false_negative,
                "true_negative": true_negative,
                "false_positive": false_positive,
            },
            0.99,
        )
        return answer, [Step("Apply sensitivity/specificity to diseased and non-diseased groups", str(answer.result))]

    def _expected_value(self, p: EpidemiologicalMathematicsProblem) -> dict[str, Any] | None:
        d = p.data

        if p.kind == "definition":
            return None
        if p.kind == "incidence_rate":
            return {"key": "incidence", "value": d["new_cases"] / d["population"] * d["multiplier"]}
        if p.kind == "prevalence_rate":
            return {"key": "prevalence", "value": d["current_cases"] / d["population"] * d["multiplier"]}
        if p.kind == "attack_rate":
            return {"key": "attack_rate", "value": d["cases"] / d["exposed"]}
        if p.kind == "case_fatality_ratio":
            return {"key": "cfr", "value": d["deaths"] / d["confirmed_cases"]}
        if p.kind == "infection_fatality_ratio":
            return {"key": "ifr", "value": d["deaths"] / d["infections"]}
        if p.kind == "basic_reproduction_number":
            return {"key": "r0", "value": d["beta"] / d["gamma"]}
        if p.kind == "effective_reproduction_number":
            return {"key": "rt", "value": d["r0"] * d["susceptible_fraction"]}
        if p.kind == "herd_immunity_threshold":
            return {"key": "threshold", "value": 0.0 if d["r0"] <= 1 else 1 - 1 / d["r0"]}
        if p.kind == "vaccine_effectiveness":
            return {"key": "ve", "value": 1 - d["risk_vaccinated"] / d["risk_unvaccinated"]}
        if p.kind == "exponential_cases":
            return {"key": "cases", "value": d["initial"] * math.exp(d["growth_rate"] * d["time"])}
        if p.kind == "growth_rate_from_reproduction":
            return {"key": "growth_rate", "value": math.log(d["r"]) / d["generation_time"]}
        if p.kind == "doubling_time":
            return {"key": "doubling_time", "value": math.log(2) / d["growth_rate"]}
        if p.kind == "force_of_infection":
            return {"key": "lambda", "value": d["beta"] * d["infected"] / d["population"]}
        if p.kind == "secondary_attack_rate":
            return {"key": "secondary_attack_rate", "value": d["secondary_cases"] / d["susceptible_contacts"]}
        if p.kind == "sensitivity":
            return {"key": "sensitivity", "value": d["true_positive"] / (d["true_positive"] + d["false_negative"]) }
        if p.kind == "specificity":
            return {"key": "specificity", "value": d["true_negative"] / (d["true_negative"] + d["false_positive"]) }
        if p.kind == "positive_predictive_value":
            return {"key": "ppv", "value": self._ppv(d["sensitivity"], d["specificity"], d["prevalence"])}
        if p.kind == "negative_predictive_value":
            return {"key": "npv", "value": self._npv(d["sensitivity"], d["specificity"], d["prevalence"])}
        return None

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> EpidemiologicalMathematicsAnswer:
        return EpidemiologicalMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Population counts are treated as nonnegative numeric values.",
                "Rates are returned as proportions unless a multiplier is explicitly provided.",
                "SIR/SEIR helpers use simple deterministic compartment models.",
                "Euler steps are educational numerical approximations, not calibrated forecasts.",
                "R0=beta/gamma assumes a simple homogeneous SIR-style model.",
                "Diagnostic test calculations assume sensitivity and specificity are known constants.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for full outbreak simulation, stochastic models, age-stratified compartments, next-generation matrix R0, Bayesian nowcasting, survival analysis, or policy scenario modeling."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> EpidemiologicalMathematicsProblem:
        if isinstance(problem, EpidemiologicalMathematicsProblem):
            return problem
        return EpidemiologicalMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return EpidemiologicalMathematicsProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _ppv(sensitivity: float, specificity: float, prevalence: float) -> float:
        denominator = sensitivity * prevalence + (1 - specificity) * (1 - prevalence)
        if denominator < 1e-12:
            raise ValueError("PPV denominator is zero.")
        return sensitivity * prevalence / denominator

    @staticmethod
    def _npv(sensitivity: float, specificity: float, prevalence: float) -> float:
        denominator = specificity * (1 - prevalence) + (1 - sensitivity) * prevalence
        if denominator < 1e-12:
            raise ValueError("NPV denominator is zero.")
        return specificity * (1 - prevalence) / denominator

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("epidemiological-mathematics", "epidemiological mathematics")
            .replace("case-fatality", "case fatality")
            .replace("infection-fatality", "infection fatality")
            .replace("herd-immunity", "herd immunity")
            .replace("vaccine-effectiveness", "vaccine effectiveness")
            .replace("force-of-infection", "force infection")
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
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @classmethod
    def _extract_test_params(cls, query: str) -> dict[str, float]:
        return {
            "sensitivity": cls._extract_probability_after(query, ("sensitivity", "sens")),
            "specificity": cls._extract_probability_after(query, ("specificity", "spec")),
            "prevalence": cls._extract_probability_after(query, ("prevalence", "prev")),
        }

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "epidemiological mathematics": "epidemiological_mathematics",
            "epidemiology": "epidemiology",
            "incidence": "incidence",
            "prevalence": "prevalence",
            "attack": "attack_rate",
            "fatality": "fatality_ratio",
            "r0": "basic_reproduction_number",
            "basic reproduction": "basic_reproduction_number",
            "rt": "effective_reproduction_number",
            "herd immunity": "herd_immunity_threshold",
            "vaccine": "vaccine_effectiveness",
            "sir": "sir_model",
            "seir": "seir_model",
            "sensitivity": "diagnostic_sensitivity",
            "specificity": "diagnostic_specificity",
            "ppv": "positive_predictive_value",
            "npv": "negative_predictive_value",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "epidemiological_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)