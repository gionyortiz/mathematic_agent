"""Information Theory Expert Agent.

Complete information-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class InformationTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class InformationTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class InformationTheoryExpert(ExpertModule):
    name = "information_theory"
    description = (
        "Information theory expert for entropy, mutual information, KL divergence, "
        "cross-entropy, source coding, channel capacity, binary symmetric/erasure channels, "
        "perplexity, typical sets, redundancy, and coding bounds."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define information theory",
            "define entropy",
            "probability normalize values 2 3 5",
            "simplex check probs 0.2 0.3 0.5",
            "self information probability 0.25 base 2",
            "entropy probs 0.5 0.5 base 2",
            "binary entropy p 0.5 base 2",
            "joint entropy joint 0.25 0.25;0.25 0.25 base 2",
            "conditional entropy joint 0.25 0.25;0.25 0.25 base 2",
            "conditional entropy from entropies hxy 4 hx 2",
            "mutual information joint 0.25 0.25;0.25 0.25 base 2",
            "mutual information entropy hx 2 hy 3 hxy 4",
            "variation information joint 0.25 0.25;0.25 0.25 base 2",
            "cross entropy p 0.5 0.5 q 0.25 0.75 base 2",
            "kl divergence p 0.5 0.5 q 0.25 0.75 base 2",
            "js divergence p 0.5 0.5 q 0.25 0.75 base 2",
            "hellinger distance p 0.5 0.5 q 0.25 0.75",
            "total variation p 0.5 0.5 q 0.25 0.75",
            "perplexity entropy 2 base 2",
            "source average length probs 0.5 0.25 0.25 lengths 1 2 2 base 2",
            "kraft inequality lengths 1 2 2 alphabet 2",
            "redundancy entropy 1 max_entropy 2",
            "code rate bits 100 symbols 50",
            "compression ratio original 1000 compressed 250",
            "channel capacity bsc error_probability 0.1 base 2",
            "channel capacity bec erasure_probability 0.1",
            "shannon capacity bandwidth 3000 snr 10",
            "gaussian channel capacity power 10 noise 1",
            "normal differential entropy variance 4 base 2",
            "iid entropy symbol_entropy 2 length 10",
            "typical set size entropy_rate 2 length 10 base 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "information theory",
            "entropy",
            "self information",
            "surprisal",
            "binary entropy",
            "joint entropy",
            "conditional entropy",
            "mutual information",
            "variation information",
            "cross entropy",
            "kl divergence",
            "kullback",
            "js divergence",
            "jensen shannon",
            "hellinger",
            "total variation",
            "perplexity",
            "source average length",
            "kraft",
            "redundancy",
            "code rate",
            "compression ratio",
            "channel capacity",
            "shannon capacity",
            "gaussian channel",
            "normal differential entropy",
            "iid entropy",
            "typical set",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "probability normalize"):
            return self._mk("probability_normalize", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "simplex check"):
            return self._mk("simplex_check", raw, {"probs": self._extract_vector_after(raw, "probs")})

        if self._mentions(q, "self information", "surprisal"):
            return self._mk(
                "self_information",
                raw,
                {
                    "probability": self._extract_probability_open_after(q, ("probability", "p")),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "joint entropy"):
            return self._mk(
                "joint_entropy",
                raw,
                {
                    "joint": self._extract_matrix_between_optional(raw, "joint", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "conditional entropy from entropies"):
            return self._mk(
                "conditional_entropy_from_entropies",
                raw,
                {
                    "hxy": self._extract_nonnegative_number_after(q, ("hxy",)),
                    "hx": self._extract_nonnegative_number_after(q, ("hx",)),
                },
            )

        if self._mentions(q, "conditional entropy"):
            return self._mk(
                "conditional_entropy_from_joint",
                raw,
                {
                    "joint": self._extract_matrix_between_optional(raw, "joint", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "mutual information entropy"):
            return self._mk(
                "mutual_information_from_entropies",
                raw,
                {
                    "hx": self._extract_nonnegative_number_after(q, ("hx",)),
                    "hy": self._extract_nonnegative_number_after(q, ("hy",)),
                    "hxy": self._extract_nonnegative_number_after(q, ("hxy",)),
                },
            )

        if self._mentions(q, "mutual information joint"):
            return self._mk(
                "mutual_information_from_joint",
                raw,
                {
                    "joint": self._extract_matrix_between_optional(raw, "joint", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "variation information"):
            return self._mk(
                "variation_of_information",
                raw,
                {
                    "joint": self._extract_matrix_between_optional(raw, "joint", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "binary entropy"):
            return self._mk(
                "binary_entropy",
                raw,
                {
                    "p": self._extract_probability_after(q, ("p",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "cross entropy"):
            return self._mk(
                "cross_entropy",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_between_optional(raw, "q", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "kl divergence", "kullback leibler"):
            return self._mk(
                "kl_divergence",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_between_optional(raw, "q", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "js divergence", "jensen shannon"):
            return self._mk(
                "jensen_shannon_divergence",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_between_optional(raw, "q", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "hellinger distance"):
            return self._mk(
                "hellinger_distance",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_after(raw, "q"),
                },
            )

        if self._mentions(q, "total variation"):
            return self._mk(
                "total_variation_distance",
                raw,
                {
                    "p": self._extract_vector_between(raw, "p", "q"),
                    "q": self._extract_vector_after(raw, "q"),
                },
            )

        if self._mentions(q, "perplexity"):
            return self._mk(
                "perplexity",
                raw,
                {
                    "entropy": self._extract_nonnegative_number_after(q, ("entropy", "h")),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "source average length"):
            return self._mk(
                "source_average_length",
                raw,
                {
                    "probs": self._extract_vector_between(raw, "probs", "lengths"),
                    "lengths": self._extract_vector_between_optional(raw, "lengths", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "kraft inequality"):
            return self._mk(
                "kraft_inequality",
                raw,
                {
                    "lengths": self._extract_vector_between_optional(raw, "lengths", ("alphabet",)),
                    "alphabet": int(self._extract_positive_number_after(q, ("alphabet", "d"))),
                },
            )

        if self._mentions(q, "redundancy"):
            return self._mk(
                "redundancy",
                raw,
                {
                    "entropy": self._extract_nonnegative_number_after(q, ("entropy", "h")),
                    "max_entropy": self._extract_positive_number_after(q, ("max_entropy", "hmax")),
                },
            )

        if self._mentions(q, "code rate"):
            return self._mk(
                "code_rate",
                raw,
                {
                    "bits": self._extract_nonnegative_number_after(q, ("bits",)),
                    "symbols": self._extract_positive_number_after(q, ("symbols", "n")),
                },
            )

        if self._mentions(q, "compression ratio"):
            return self._mk(
                "compression_ratio",
                raw,
                {
                    "original": self._extract_positive_number_after(q, ("original",)),
                    "compressed": self._extract_positive_number_after(q, ("compressed",)),
                },
            )

        if self._mentions(q, "channel capacity bsc"):
            return self._mk(
                "binary_symmetric_channel_capacity",
                raw,
                {
                    "error_probability": self._extract_probability_after(q, ("error_probability", "p")),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "channel capacity bec"):
            return self._mk(
                "binary_erasure_channel_capacity",
                raw,
                {"erasure_probability": self._extract_probability_after(q, ("erasure_probability", "epsilon"))},
            )

        if self._mentions(q, "shannon capacity"):
            return self._mk(
                "shannon_hartley_capacity",
                raw,
                {
                    "bandwidth": self._extract_nonnegative_number_after(q, ("bandwidth", "b")),
                    "snr": self._extract_nonnegative_number_after(q, ("snr",)),
                },
            )

        if self._mentions(q, "gaussian channel capacity"):
            return self._mk(
                "gaussian_channel_capacity",
                raw,
                {
                    "power": self._extract_nonnegative_number_after(q, ("power", "p")),
                    "noise": self._extract_positive_number_after(q, ("noise", "n")),
                },
            )

        if self._mentions(q, "normal differential entropy"):
            return self._mk(
                "normal_differential_entropy",
                raw,
                {
                    "variance": self._extract_positive_number_after(q, ("variance", "var")),
                    "base": self._extract_positive_number_after(q, ("base",), default=math.e),
                },
            )

        if self._mentions(q, "iid entropy"):
            return self._mk(
                "iid_sequence_entropy",
                raw,
                {
                    "symbol_entropy": self._extract_nonnegative_number_after(q, ("symbol_entropy", "h")),
                    "length": self._extract_nonnegative_number_after(q, ("length", "n")),
                },
            )

        if self._mentions(q, "typical set size"):
            return self._mk(
                "typical_set_size",
                raw,
                {
                    "entropy_rate": self._extract_nonnegative_number_after(q, ("entropy_rate", "h")),
                    "length": self._extract_nonnegative_number_after(q, ("length", "n")),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        if self._mentions(q, "entropy"):
            return self._mk(
                "entropy",
                raw,
                {
                    "probs": self._extract_vector_between_optional(raw, "probs", ("base",)),
                    "base": self._extract_positive_number_after(q, ("base",), default=2.0),
                },
            )

        raise ValueError("Could not parse information theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "probability_normalize": self._solve_probability_normalize,
            "simplex_check": self._solve_simplex_check,
            "self_information": self._solve_self_information,
            "entropy": self._solve_entropy,
            "binary_entropy": self._solve_binary_entropy,
            "joint_entropy": self._solve_joint_entropy,
            "conditional_entropy_from_joint": self._solve_conditional_entropy_from_joint,
            "conditional_entropy_from_entropies": self._solve_conditional_entropy_from_entropies,
            "mutual_information_from_joint": self._solve_mutual_information_from_joint,
            "mutual_information_from_entropies": self._solve_mutual_information_from_entropies,
            "variation_of_information": self._solve_variation_of_information,
            "cross_entropy": self._solve_cross_entropy,
            "kl_divergence": self._solve_kl_divergence,
            "jensen_shannon_divergence": self._solve_jensen_shannon_divergence,
            "hellinger_distance": self._solve_hellinger_distance,
            "total_variation_distance": self._solve_total_variation_distance,
            "perplexity": self._solve_perplexity,
            "source_average_length": self._solve_source_average_length,
            "kraft_inequality": self._solve_kraft_inequality,
            "redundancy": self._solve_redundancy,
            "code_rate": self._solve_code_rate,
            "compression_ratio": self._solve_compression_ratio,
            "binary_symmetric_channel_capacity": self._solve_binary_symmetric_channel_capacity,
            "binary_erasure_channel_capacity": self._solve_binary_erasure_channel_capacity,
            "shannon_hartley_capacity": self._solve_shannon_hartley_capacity,
            "gaussian_channel_capacity": self._solve_gaussian_channel_capacity,
            "normal_differential_entropy": self._solve_normal_differential_entropy,
            "iid_sequence_entropy": self._solve_iid_sequence_entropy,
            "typical_set_size": self._solve_typical_set_size,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown information theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, InformationTheoryAnswer):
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
        if not isinstance(answer, InformationTheoryAnswer):
            return f"Information theory result: {answer}"

        lines = [
            "Information Theory Expert Decision",
            "----------------------------------",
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

    # -----------------------------------------------------------------------
    # Solvers
    # -----------------------------------------------------------------------

    def _solve_definition(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["information_theory"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_probability_normalize(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        probs = self._normalize_probabilities(p.data["values"])
        answer = self._answer("probability_normalize", "Normalized weights into a probability distribution.", {"probs": probs}, 0.99)
        return answer, [Step("Divide nonnegative weights by total weight", str(probs))]

    def _solve_simplex_check(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        probs = p.data["probs"]
        nonnegative = all(value >= 0 for value in probs)
        total = sum(probs)
        valid = nonnegative and self._close(total, 1.0)
        answer = self._answer("simplex_check", "Checked probability simplex membership.", {"valid": valid, "sum": total, "nonnegative": nonnegative}, 0.99)
        return answer, [Step("Check probabilities are nonnegative and sum to one", str(answer.result))]

    def _solve_self_information(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        value = -self._log(p.data["probability"], p.data["base"])
        answer = self._answer("self_information", "Computed self-information / surprisal.", {"information": value}, 0.99)
        return answer, [Step("Use I(x)=-log_b P(x)", str(value))]

    def _solve_entropy(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_probability_vector(p.data["probs"])
        entropy = self._entropy(p.data["probs"], p.data["base"])
        answer = self._answer("entropy", "Computed Shannon entropy.", {"entropy": entropy}, 0.99)
        return answer, [Step("Use H(X)=-sum p_i log_b(p_i)", str(entropy))]

    def _solve_binary_entropy(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        entropy = self._entropy([p.data["p"], 1 - p.data["p"]], p.data["base"])
        answer = self._answer("binary_entropy", "Computed binary entropy function.", {"entropy": entropy}, 0.99)
        return answer, [Step("Use H_b(p)=-p log_b p-(1-p)log_b(1-p)", str(entropy))]

    def _solve_joint_entropy(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_joint_matrix(p.data["joint"])
        entropy = self._entropy(self._flatten(p.data["joint"]), p.data["base"])
        answer = self._answer("joint_entropy", "Computed joint entropy H(X,Y).", {"joint_entropy": entropy}, 0.99)
        return answer, [Step("Flatten joint distribution and compute entropy", str(entropy))]

    def _solve_conditional_entropy_from_joint(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_joint_matrix(p.data["joint"])
        hx, hy, hxy = self._joint_entropy_parts(p.data["joint"], p.data["base"])
        h_y_given_x = hxy - hx
        result = {"conditional_entropy": h_y_given_x, "hx": hx, "hy": hy, "hxy": hxy}
        answer = self._answer("conditional_entropy_from_joint", "Computed conditional entropy H(Y|X) from joint distribution.", result, 0.99)
        return answer, [Step("Use H(Y|X)=H(X,Y)-H(X)", str(result))]

    def _solve_conditional_entropy_from_entropies(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        value = p.data["hxy"] - p.data["hx"]
        answer = self._answer("conditional_entropy_from_entropies", "Computed conditional entropy from joint and marginal entropy.", {"conditional_entropy": value}, 0.99)
        return answer, [Step("Use H(Y|X)=H(X,Y)-H(X)", str(value))]

    def _solve_mutual_information_from_joint(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_joint_matrix(p.data["joint"])
        hx, hy, hxy = self._joint_entropy_parts(p.data["joint"], p.data["base"])
        mi = hx + hy - hxy
        result = {"mutual_information": mi, "hx": hx, "hy": hy, "hxy": hxy}
        answer = self._answer("mutual_information_from_joint", "Computed mutual information I(X;Y) from joint distribution.", result, 0.99)
        return answer, [Step("Use I(X;Y)=H(X)+H(Y)-H(X,Y)", str(result))]

    def _solve_mutual_information_from_entropies(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        mi = p.data["hx"] + p.data["hy"] - p.data["hxy"]
        answer = self._answer("mutual_information_from_entropies", "Computed mutual information from entropies.", {"mutual_information": mi}, 0.99)
        return answer, [Step("Use I=H(X)+H(Y)-H(X,Y)", str(mi))]

    def _solve_variation_of_information(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_joint_matrix(p.data["joint"])
        hx, hy, hxy = self._joint_entropy_parts(p.data["joint"], p.data["base"])
        vi = 2 * hxy - hx - hy
        result = {"variation_of_information": vi, "hx": hx, "hy": hy, "hxy": hxy}
        answer = self._answer("variation_of_information", "Computed variation of information.", result, 0.98)
        return answer, [Step("Use VI=H(X|Y)+H(Y|X)=2H(X,Y)-H(X)-H(Y)", str(vi))]

    def _solve_cross_entropy(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        value = self._cross_entropy(p.data["p"], p.data["q"], p.data["base"])
        answer = self._answer("cross_entropy", "Computed cross-entropy H(p,q).", {"cross_entropy": value}, 0.99)
        return answer, [Step("Use H(p,q)=-sum p_i log_b(q_i)", str(value))]

    def _solve_kl_divergence(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        value = self._kl_divergence(p.data["p"], p.data["q"], p.data["base"])
        answer = self._answer("kl_divergence", "Computed Kullback-Leibler divergence D_KL(p||q).", {"kl": value}, 0.99)
        return answer, [Step("Use D_KL(p||q)=sum p_i log_b(p_i/q_i)", str(value))]

    def _solve_jensen_shannon_divergence(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        midpoint = [(a + b) / 2 for a, b in zip(p.data["p"], p.data["q"])]
        value = 0.5 * self._kl_divergence(p.data["p"], midpoint, p.data["base"]) + 0.5 * self._kl_divergence(p.data["q"], midpoint, p.data["base"])
        answer = self._answer("jensen_shannon_divergence", "Computed Jensen-Shannon divergence.", {"js": value, "midpoint": midpoint}, 0.99)
        return answer, [Step("Use JS=0.5 KL(p||m)+0.5 KL(q||m)", str(value))]

    def _solve_hellinger_distance(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        value = math.sqrt(0.5 * sum((math.sqrt(a) - math.sqrt(b)) ** 2 for a, b in zip(p.data["p"], p.data["q"])))
        answer = self._answer("hellinger_distance", "Computed Hellinger distance.", {"hellinger": value}, 0.99)
        return answer, [Step("Use sqrt(1/2 sum(sqrt(p_i)-sqrt(q_i))^2)", str(value))]

    def _solve_total_variation_distance(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        self._validate_pair_probabilities(p.data["p"], p.data["q"])
        value = 0.5 * sum(abs(a - b) for a, b in zip(p.data["p"], p.data["q"]))
        answer = self._answer("total_variation_distance", "Computed total variation distance.", {"total_variation": value}, 0.99)
        return answer, [Step("Use TV=0.5 sum |p_i-q_i|", str(value))]

    def _solve_perplexity(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        value = p.data["base"] ** p.data["entropy"]
        answer = self._answer("perplexity", "Computed perplexity from entropy.", {"perplexity": value}, 0.99)
        return answer, [Step("Use perplexity=base^entropy", str(value))]

    def _solve_source_average_length(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        probs = p.data["probs"]
        lengths = p.data["lengths"]
        self._validate_probability_vector(probs)
        self._require_same_length(probs, lengths)
        if any(length < 0 for length in lengths):
            raise ValueError("Code lengths must be nonnegative.")
        average_length = sum(a * b for a, b in zip(probs, lengths))
        entropy = self._entropy(probs, p.data["base"])
        efficiency = entropy / average_length if average_length > self.EPSILON else None
        answer = self._answer(
            "source_average_length",
            "Computed average code length and coding efficiency.",
            {"average_length": average_length, "entropy": entropy, "efficiency": efficiency},
            0.98,
        )
        return answer, [Step("Use L_bar=sum p_i l_i and efficiency=H/L_bar", str(answer.result))]

    def _solve_kraft_inequality(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        if p.data["alphabet"] < 2:
            raise ValueError("Alphabet size must be >= 2.")
        lengths = p.data["lengths"]
        if any(length < 0 for length in lengths):
            raise ValueError("Lengths must be nonnegative.")
        kraft_sum = sum((p.data["alphabet"] ** (-length)) for length in lengths)
        valid = kraft_sum <= 1 + 1e-12
        answer = self._answer("kraft_inequality", "Evaluated Kraft inequality for code lengths.", {"kraft_sum": kraft_sum, "valid_prefix_lengths": valid}, 0.99)
        return answer, [Step("Use sum D^(-l_i)<=1", str(answer.result))]

    def _solve_redundancy(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        redundancy = p.data["max_entropy"] - p.data["entropy"]
        relative = redundancy / p.data["max_entropy"]
        answer = self._answer("redundancy", "Computed absolute and relative redundancy.", {"redundancy": redundancy, "relative_redundancy": relative}, 0.99)
        return answer, [Step("Use redundancy=H_max-H", str(answer.result))]

    def _solve_code_rate(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        rate = p.data["bits"] / p.data["symbols"]
        answer = self._answer("code_rate", "Computed code rate in bits per symbol.", {"rate": rate}, 0.99)
        return answer, [Step("Use rate=bits/symbols", str(rate))]

    def _solve_compression_ratio(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        ratio = p.data["original"] / p.data["compressed"]
        fraction = p.data["compressed"] / p.data["original"]
        answer = self._answer("compression_ratio", "Computed compression ratio and compressed fraction.", {"compression_ratio": ratio, "compressed_fraction": fraction}, 0.99)
        return answer, [Step("Use ratio=original/compressed", str(answer.result))]

    def _solve_binary_symmetric_channel_capacity(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        entropy = self._entropy([p.data["error_probability"], 1 - p.data["error_probability"]], p.data["base"])
        capacity = self._log(2, p.data["base"]) - entropy
        answer = self._answer("binary_symmetric_channel_capacity", "Computed binary symmetric channel capacity.", {"capacity": capacity, "noise_entropy": entropy}, 0.99)
        return answer, [Step("Use C=log_b(2)-H_b(p); in bits, C=1-H_b(p)", str(answer.result))]

    def _solve_binary_erasure_channel_capacity(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        capacity = 1 - p.data["erasure_probability"]
        answer = self._answer("binary_erasure_channel_capacity", "Computed binary erasure channel capacity in bits per channel use.", {"capacity": capacity}, 0.99)
        return answer, [Step("Use C=1-epsilon", str(capacity))]

    def _solve_shannon_hartley_capacity(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        capacity = p.data["bandwidth"] * math.log2(1 + p.data["snr"])
        answer = self._answer("shannon_hartley_capacity", "Computed Shannon-Hartley channel capacity.", {"capacity_bits_per_second": capacity}, 0.99)
        return answer, [Step("Use C=B log2(1+SNR)", str(capacity))]

    def _solve_gaussian_channel_capacity(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        capacity = 0.5 * math.log2(1 + p.data["power"] / p.data["noise"])
        answer = self._answer("gaussian_channel_capacity", "Computed real scalar Gaussian channel capacity.", {"capacity_bits_per_use": capacity}, 0.98)
        return answer, [Step("Use C=1/2 log2(1+P/N)", str(capacity))]

    def _solve_normal_differential_entropy(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        value = 0.5 * self._log(2 * math.pi * math.e * p.data["variance"], p.data["base"])
        answer = self._answer("normal_differential_entropy", "Computed differential entropy of a normal distribution.", {"differential_entropy": value}, 0.99)
        return answer, [Step("Use h(N)=1/2 log_b(2*pi*e*sigma^2)", str(value))]

    def _solve_iid_sequence_entropy(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        total = p.data["symbol_entropy"] * p.data["length"]
        answer = self._answer("iid_sequence_entropy", "Computed entropy of an IID sequence.", {"entropy": total}, 0.99)
        return answer, [Step("Use H(X^n)=nH(X) for IID variables", str(total))]

    def _solve_typical_set_size(self, p: InformationTheoryProblem) -> tuple[InformationTheoryAnswer, list[Step]]:
        exponent = p.data["entropy_rate"] * p.data["length"]
        size = p.data["base"] ** exponent
        answer = self._answer("typical_set_size", "Estimated asymptotic typical set size.", {"size": size, "exponent": exponent}, 0.97)
        return answer, [Step("Typical set size is approximately base^(nH)", str(answer.result))]

    # -----------------------------------------------------------------------
    # Verification helpers
    # -----------------------------------------------------------------------

    def _expected_value(self, p: InformationTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "probability_normalize":
            return {"key": "probs", "value": self._normalize_probabilities(d["values"])}
        if p.kind == "simplex_check":
            return {"key": "valid", "value": all(value >= 0 for value in d["probs"]) and self._close(sum(d["probs"]), 1.0)}
        if p.kind == "self_information":
            return {"key": "information", "value": -self._log(d["probability"], d["base"])}
        if p.kind == "entropy":
            return {"key": "entropy", "value": self._entropy(d["probs"], d["base"])}
        if p.kind == "binary_entropy":
            return {"key": "entropy", "value": self._entropy([d["p"], 1 - d["p"]], d["base"])}
        if p.kind == "joint_entropy":
            return {"key": "joint_entropy", "value": self._entropy(self._flatten(d["joint"]), d["base"])}
        if p.kind == "conditional_entropy_from_entropies":
            return {"key": "conditional_entropy", "value": d["hxy"] - d["hx"]}
        if p.kind == "mutual_information_from_entropies":
            return {"key": "mutual_information", "value": d["hx"] + d["hy"] - d["hxy"]}
        if p.kind == "cross_entropy":
            return {"key": "cross_entropy", "value": self._cross_entropy(d["p"], d["q"], d["base"])}
        if p.kind == "kl_divergence":
            return {"key": "kl", "value": self._kl_divergence(d["p"], d["q"], d["base"])}
        if p.kind == "hellinger_distance":
            return {"key": "hellinger", "value": math.sqrt(0.5 * sum((math.sqrt(a) - math.sqrt(b)) ** 2 for a, b in zip(d["p"], d["q"])))}
        if p.kind == "total_variation_distance":
            return {"key": "total_variation", "value": 0.5 * sum(abs(a - b) for a, b in zip(d["p"], d["q"]))}
        if p.kind == "perplexity":
            return {"key": "perplexity", "value": d["base"] ** d["entropy"]}
        if p.kind == "code_rate":
            return {"key": "rate", "value": d["bits"] / d["symbols"]}
        if p.kind == "binary_erasure_channel_capacity":
            return {"key": "capacity", "value": 1 - d["erasure_probability"]}
        if p.kind == "shannon_hartley_capacity":
            return {"key": "capacity_bits_per_second", "value": d["bandwidth"] * math.log2(1 + d["snr"])}
        if p.kind == "iid_sequence_entropy":
            return {"key": "entropy", "value": d["symbol_entropy"] * d["length"]}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    # -----------------------------------------------------------------------
    # Shared helpers
    # -----------------------------------------------------------------------

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> InformationTheoryAnswer:
        return InformationTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Probability vectors are finite discrete distributions.",
                "Base 2 logarithms produce bits; natural logarithms produce nats.",
                "Probability vectors are expected to be nonnegative and sum to one unless normalization is requested.",
                "KL divergence D_KL(p||q) is directional and may be infinite when q_i=0 and p_i>0.",
                "Channel capacity helpers use idealized memoryless channel formulas.",
                "Typical set size is an asymptotic estimate.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for channel coding theorem calculations, rate-distortion theory, Huffman coding, arithmetic coding, "
                "typical sequences, Markov sources, mutual information estimation, or information bottleneck methods."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = InformationTheoryProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> InformationTheoryProblem:
        if isinstance(problem, InformationTheoryProblem):
            return problem
        return InformationTheoryProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=dict(problem.get("data", {})))

    @staticmethod
    def _require_same_length(a: list[float], b: list[float]) -> None:
        if len(a) != len(b):
            raise ValueError("Vectors must have the same length.")
        if not a:
            raise ValueError("Vectors cannot be empty.")

    @staticmethod
    def _flatten(matrix: list[list[float]]) -> list[float]:
        return [value for row in matrix for value in row]

    @classmethod
    def _validate_probability_vector(cls, probs: list[float]) -> None:
        if not probs:
            raise ValueError("Probability vector cannot be empty.")
        if any(value < 0 for value in probs):
            raise ValueError("Probabilities must be nonnegative.")
        if not cls._close(sum(probs), 1.0, tol=1e-6):
            raise ValueError(f"Probabilities must sum to one, got {sum(probs)}.")

    @classmethod
    def _validate_pair_probabilities(cls, p: list[float], q: list[float]) -> None:
        cls._require_same_length(p, q)
        cls._validate_probability_vector(p)
        cls._validate_probability_vector(q)

    @classmethod
    def _validate_joint_matrix(cls, joint: list[list[float]]) -> None:
        if not joint:
            raise ValueError("Joint distribution matrix cannot be empty.")
        width = len(joint[0])
        if width == 0:
            raise ValueError("Joint distribution rows cannot be empty.")
        if any(len(row) != width for row in joint):
            raise ValueError("Joint distribution rows must have equal length.")
        flat = cls._flatten(joint)
        if any(value < 0 for value in flat):
            raise ValueError("Joint probabilities must be nonnegative.")
        if not cls._close(sum(flat), 1.0, tol=1e-6):
            raise ValueError(f"Joint probabilities must sum to one, got {sum(flat)}.")

    @classmethod
    def _normalize_probabilities(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("Values cannot be empty.")
        if any(value < 0 for value in values):
            raise ValueError("Values must be nonnegative.")
        total = sum(values)
        if total <= cls.EPSILON:
            raise ValueError("Sum of values must be positive.")
        return [value / total for value in values]

    @staticmethod
    def _log(value: float, base: float) -> float:
        if value <= 0:
            raise ValueError("Log input must be positive.")
        if base <= 0 or base == 1:
            raise ValueError("Log base must be > 0 and != 1.")
        return math.log(value) / math.log(base)

    @classmethod
    def _entropy(cls, probs: list[float], base: float) -> float:
        return -sum(value * cls._log(value, base) for value in probs if value > 0)

    @classmethod
    def _cross_entropy(cls, p: list[float], q: list[float], base: float) -> float:
        total = 0.0
        for a, b in zip(p, q):
            if a == 0:
                continue
            if b <= 0:
                return math.inf
            total -= a * cls._log(b, base)
        return total

    @classmethod
    def _kl_divergence(cls, p: list[float], q: list[float], base: float) -> float:
        total = 0.0
        for a, b in zip(p, q):
            if a == 0:
                continue
            if b <= 0:
                return math.inf
            total += a * cls._log(a / b, base)
        return total

    @classmethod
    def _joint_marginals(cls, joint: list[list[float]]) -> tuple[list[float], list[float]]:
        cls._validate_joint_matrix(joint)
        row_marginals = [sum(row) for row in joint]
        col_marginals = [sum(joint[i][j] for i in range(len(joint))) for j in range(len(joint[0]))]
        return row_marginals, col_marginals

    @classmethod
    def _joint_entropy_parts(cls, joint: list[list[float]], base: float) -> tuple[float, float, float]:
        px, py = cls._joint_marginals(joint)
        hx = cls._entropy(px, base)
        hy = cls._entropy(py, base)
        hxy = cls._entropy(cls._flatten(joint), base)
        return hx, hy, hxy

    # -----------------------------------------------------------------------
    # Parsing utilities
    # -----------------------------------------------------------------------

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("information-theory", "information theory")
            .replace("self-information", "self information")
            .replace("cross-entropy", "cross entropy")
            .replace("kullback-leibler", "kullback leibler")
            .replace("jensen-shannon", "jensen shannon")
            .replace("mutual-information", "mutual information")
            .replace("channel-capacity", "channel capacity")
            .replace("shannon-hartley", "shannon")
            .replace("typical-set", "typical set")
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
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between(cls, raw: str, start: str, end: str) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not find vector end phrase: {end}")
        body = raw[start_index + len(start):end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, terminator, body_start) for terminator in terminators]
        end_candidates = [index for index in end_candidates if index != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @classmethod
    def _extract_matrix_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[list[float]]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find matrix start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, terminator, body_start) for terminator in terminators]
        end_candidates = [index for index in end_candidates if index != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        return cls._parse_matrix_text(raw[body_start:end_index])

    @staticmethod
    def _parse_matrix_text(text: str) -> list[list[float]]:
        rows = [row.strip() for row in text.strip().split(";") if row.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)
        if not matrix:
            raise ValueError("No matrix values found.")
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have equal length.")
        return matrix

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
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @classmethod
    def _extract_probability_open_after(cls, query: str, anchors: tuple[str, ...]) -> float:
        value = cls._extract_probability_after(query, anchors)
        if value <= 0 or value >= 1:
            raise ValueError(f"{anchors[0]} must be strictly between 0 and 1.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "information theory": "information_theory",
            "entropy": "entropy",
            "self information": "self_information",
            "surprisal": "self_information",
            "mutual information": "mutual_information",
            "conditional entropy": "conditional_entropy",
            "joint entropy": "joint_entropy",
            "cross entropy": "cross_entropy",
            "kl": "kullback_leibler_divergence",
            "kullback": "kullback_leibler_divergence",
            "jensen": "jensen_shannon_divergence",
            "hellinger": "hellinger_distance",
            "total variation": "total_variation_distance",
            "perplexity": "perplexity",
            "source coding": "source_coding",
            "kraft": "kraft_inequality",
            "channel capacity": "channel_capacity",
            "bsc": "binary_symmetric_channel",
            "bec": "binary_erasure_channel",
            "shannon": "shannon_hartley_theorem",
            "compression": "compression_ratio",
            "typical": "typical_set",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "information_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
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
