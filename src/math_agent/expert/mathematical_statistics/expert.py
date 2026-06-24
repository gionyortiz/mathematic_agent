"""Mathematical Statistics expert module."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import multimode
from typing import Any

from src.math_agent.expert.base import ExpertModule, Step
from .knowledge import KNOWLEDGE, RELATED, notes_for


@dataclass(frozen=True)
class MathematicalStatisticsProblem:
    kind: str
    raw: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MathematicalStatisticsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]


class MathematicalStatisticsExpert(ExpertModule):
    """Expert for descriptive and inferential statistics."""

    name = "mathematical_statistics"
    description = "Expert for descriptive statistics, probability models, and statistical inference."

    def _build_knowledge(self) -> dict[str, str]:
        return KNOWLEDGE

    def examples(self) -> list[str]:
        return [
            "mean data 1 2 3 4 5",
            "variance sample data 2 4 6 8",
            "z score x 85 mean 70 std 10",
            "binomial probability n 5 k 2 p 0.4",
            "confidence interval mean 100 sigma 15 n 25 z 1.96",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        keywords = [
            "statistics",
            "mean",
            "median",
            "mode",
            "variance",
            "standard deviation",
            "stddev",
            "z score",
            "binomial",
            "poisson",
            "confidence interval",
            "covariance",
            "correlation",
            "t score",
            "define",
            "definition",
        ]
        return 0.95 if any(k in q for k in keywords) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        q = self._normalize(query)
        raw = query

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "mathematical_statistics"})

        if self._mentions(q, "variance sample", "sample variance"):
            return self._mk("variance_sample", raw, {"data": self._extract_data(q)})

        if self._mentions(q, "variance population", "population variance"):
            return self._mk("variance_population", raw, {"data": self._extract_data(q)})

        if self._mentions(q, "stddev sample", "sample stddev", "sample standard deviation"):
            return self._mk("stddev_sample", raw, {"data": self._extract_data(q)})

        if self._mentions(q, "stddev population", "population stddev", "population standard deviation"):
            return self._mk("stddev_population", raw, {"data": self._extract_data(q)})

        if self._mentions(q, "z score", "zscore"):
            return self._mk(
                "z_score",
                raw,
                {
                    "x": self._extract_optional_number_after(q, ("x",)),
                    "mean": self._extract_optional_number_after(q, ("mean", "mu")),
                    "std": self._extract_optional_number_after(q, ("std", "sigma")),
                },
            )

        if self._mentions(q, "binomial"):
            return self._mk(
                "binomial_probability",
                raw,
                {
                    "n": self._extract_optional_number_after(q, ("n",)),
                    "k": self._extract_optional_number_after(q, ("k",)),
                    "p": self._extract_optional_number_after(q, ("p",)),
                },
            )

        if self._mentions(q, "poisson"):
            return self._mk(
                "poisson_probability",
                raw,
                {
                    "lam": self._extract_optional_number_after(q, ("lam", "lambda")),
                    "k": self._extract_optional_number_after(q, ("k",)),
                },
            )

        if self._mentions(q, "confidence interval"):
            return self._mk(
                "confidence_interval_mean_known_sigma",
                raw,
                {
                    "mean": self._extract_optional_number_after(q, ("mean", "xbar")),
                    "sigma": self._extract_optional_number_after(q, ("sigma", "std")),
                    "n": self._extract_optional_number_after(q, ("n",)),
                    "z": self._extract_optional_number_after(q, ("z",)),
                },
            )

        if self._mentions(q, "covariance"):
            x_data, y_data = self._extract_xy_data(q)
            return self._mk("covariance", raw, {"x": x_data, "y": y_data})

        if self._mentions(q, "correlation"):
            x_data, y_data = self._extract_xy_data(q)
            return self._mk("correlation", raw, {"x": x_data, "y": y_data})

        if self._mentions(q, "t score", "t-score"):
            return self._mk(
                "t_score",
                raw,
                {
                    "xbar": self._extract_optional_number_after(q, ("xbar", "mean")),
                    "mu": self._extract_optional_number_after(q, ("mu",)),
                    "s": self._extract_optional_number_after(q, ("s", "std")),
                    "n": self._extract_optional_number_after(q, ("n",)),
                },
            )

        if self._mentions(q, "mean"):
            return self._mk("mean", raw, {"data": self._extract_data(q)})

        if self._mentions(q, "median"):
            return self._mk("median", raw, {"data": self._extract_data(q)})

        if self._mentions(q, "mode"):
            return self._mk("mode", raw, {"data": self._extract_data(q)})

        return self._mk("unknown", raw, {})

    def solve(self, problem: dict[str, Any]) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "mean": self._solve_mean,
            "median": self._solve_median,
            "mode": self._solve_mode,
            "variance_population": self._solve_variance_population,
            "variance_sample": self._solve_variance_sample,
            "stddev_population": self._solve_stddev_population,
            "stddev_sample": self._solve_stddev_sample,
            "z_score": self._solve_z_score,
            "binomial_probability": self._solve_binomial_probability,
            "poisson_probability": self._solve_poisson_probability,
            "confidence_interval_mean_known_sigma": self._solve_confidence_interval,
            "covariance": self._solve_covariance,
            "correlation": self._solve_correlation,
            "t_score": self._solve_t_score,
        }
        if p.kind not in handlers:
            return self._answer("unknown", "Could not classify statistics problem", {"error": "Unknown problem kind"}, 0.0), [
                Step("Unrecognized problem type", f"Kind: {p.kind}")
            ]
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MathematicalStatisticsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            if key not in answer.result:
                return False, 0.0
            actual_value = answer.result[key]
            expected_value = expected["value"]
            if isinstance(actual_value, (int, float)) and isinstance(expected_value, (int, float)):
                return self._close(actual_value, expected_value), 0.95
            return actual_value == expected_value, 0.95
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        p = self._coerce(problem)
        if not isinstance(answer, MathematicalStatisticsAnswer):
            return "Invalid answer format"
        step_text = "\n".join(f"- {s.description}: {s.expression}" if s.expression else f"- {s.description}" for s in steps)
        notes = notes_for(p.kind)
        notes_text = "\n".join(f"- {n}" for n in notes)
        return f"{KNOWLEDGE.get(p.kind, '')}\n\nSteps:\n{step_text}\n\nNotes:\n{notes_text}\n\nResult: {answer.conclusion}"

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        keys = RELATED.get(p.kind, ["mathematical_statistics"])
        return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

    def _coerce(self, problem: dict[str, Any]) -> MathematicalStatisticsProblem:
        if isinstance(problem, MathematicalStatisticsProblem):
            return problem
        return MathematicalStatisticsProblem(problem.get("kind", ""), problem.get("raw", ""), problem.get("data", {}))

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> MathematicalStatisticsAnswer:
        _ = confidence
        return MathematicalStatisticsAnswer(topic=topic, conclusion=conclusion, result=result)

    def _expected_value(self, p: MathematicalStatisticsProblem) -> dict[str, Any]:
        if p.kind == "definition":
            return {"key": "topic", "value": "mathematical_statistics"}

        data = p.data.get("data")

        if p.kind == "mean" and data:
            return {"key": "mean", "value": sum(data) / len(data)}

        if p.kind == "median" and data:
            s = sorted(data)
            n = len(s)
            if n % 2:
                v = s[n // 2]
            else:
                v = (s[n // 2 - 1] + s[n // 2]) / 2
            return {"key": "median", "value": v}

        if p.kind == "mode" and data:
            return {"key": "mode", "value": float(min(multimode(data)))}

        if p.kind == "variance_population" and data:
            mu = sum(data) / len(data)
            return {"key": "variance_population", "value": sum((x - mu) ** 2 for x in data) / len(data)}

        if p.kind == "variance_sample" and data and len(data) > 1:
            xbar = sum(data) / len(data)
            return {"key": "variance_sample", "value": sum((x - xbar) ** 2 for x in data) / (len(data) - 1)}

        if p.kind == "stddev_population" and data:
            mu = sum(data) / len(data)
            var = sum((x - mu) ** 2 for x in data) / len(data)
            return {"key": "stddev_population", "value": math.sqrt(var)}

        if p.kind == "stddev_sample" and data and len(data) > 1:
            xbar = sum(data) / len(data)
            var = sum((x - xbar) ** 2 for x in data) / (len(data) - 1)
            return {"key": "stddev_sample", "value": math.sqrt(var)}

        if p.kind == "z_score":
            x = p.data.get("x")
            mean = p.data.get("mean")
            std = p.data.get("std")
            if x is not None and mean is not None and std not in (None, 0):
                return {"key": "z_score", "value": (x - mean) / std}

        if p.kind == "binomial_probability":
            n = p.data.get("n")
            k = p.data.get("k")
            pr = p.data.get("p")
            if None not in (n, k, pr):
                ni = int(n)
                ki = int(k)
                v = math.comb(ni, ki) * (pr ** ki) * ((1 - pr) ** (ni - ki))
                return {"key": "binomial_probability", "value": v}

        if p.kind == "poisson_probability":
            lam = p.data.get("lam")
            k = p.data.get("k")
            if None not in (lam, k):
                ki = int(k)
                v = math.exp(-lam) * (lam ** ki) / math.factorial(ki)
                return {"key": "poisson_probability", "value": v}

        if p.kind == "confidence_interval_mean_known_sigma":
            mean = p.data.get("mean")
            sigma = p.data.get("sigma")
            n = p.data.get("n")
            z = p.data.get("z")
            if None not in (mean, sigma, n, z) and n > 0:
                margin = z * sigma / math.sqrt(n)
                return {"key": "ci_margin", "value": margin}

        if p.kind == "covariance":
            x = p.data.get("x") or []
            y = p.data.get("y") or []
            if len(x) == len(y) and len(x) > 1:
                xbar = sum(x) / len(x)
                ybar = sum(y) / len(y)
                cov = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / (len(x) - 1)
                return {"key": "covariance", "value": cov}

        if p.kind == "correlation":
            x = p.data.get("x") or []
            y = p.data.get("y") or []
            if len(x) == len(y) and len(x) > 1:
                xbar = sum(x) / len(x)
                ybar = sum(y) / len(y)
                cov = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / (len(x) - 1)
                sx = math.sqrt(sum((a - xbar) ** 2 for a in x) / (len(x) - 1))
                sy = math.sqrt(sum((b - ybar) ** 2 for b in y) / (len(y) - 1))
                if sx != 0 and sy != 0:
                    return {"key": "correlation", "value": cov / (sx * sy)}

        if p.kind == "t_score":
            xbar = p.data.get("xbar")
            mu = p.data.get("mu")
            s = p.data.get("s")
            n = p.data.get("n")
            if None not in (xbar, mu, s, n) and n > 0 and s != 0:
                return {"key": "t_score", "value": (xbar - mu) / (s / math.sqrt(n))}

        raise ValueError("Not enough information for verification")

    def _solve_definition(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        return self._answer("definition", "Retrieved statistics definition", {"topic": "mathematical_statistics"}, 0.95), [
            Step("Definition lookup", "Retrieved from knowledge base")
        ]

    def _solve_mean(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        data = p.data.get("data") or []
        if not data:
            return self._answer("mean", "Could not compute mean", {"error": "No data"}, 0.0), [Step("Cannot compute", "No data provided")]
        val = sum(data) / len(data)
        return self._answer("mean", "Calculated arithmetic mean", {"data": data, "mean": val}, 0.95), [Step("Apply mean formula", f"sum(data)/n = {val}")]

    def _solve_median(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        data = sorted(p.data.get("data") or [])
        if not data:
            return self._answer("median", "Could not compute median", {"error": "No data"}, 0.0), [Step("Cannot compute", "No data provided")]
        n = len(data)
        if n % 2:
            val = data[n // 2]
        else:
            val = (data[n // 2 - 1] + data[n // 2]) / 2
        return self._answer("median", "Calculated median", {"data": data, "median": val}, 0.95), [Step("Sort data and select middle", f"median = {val}")]

    def _solve_mode(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        data = p.data.get("data") or []
        if not data:
            return self._answer("mode", "Could not compute mode", {"error": "No data"}, 0.0), [Step("Cannot compute", "No data provided")]
        modes = multimode(data)
        mode_val = float(min(modes))
        return self._answer("mode", "Calculated mode", {"data": data, "mode": mode_val, "modes": modes}, 0.95), [Step("Find most frequent value", f"mode = {mode_val}")]

    def _solve_variance_population(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        data = p.data.get("data") or []
        if not data:
            return self._answer("variance_population", "Could not compute population variance", {"error": "No data"}, 0.0), [Step("Cannot compute", "No data provided")]
        mu = sum(data) / len(data)
        var = sum((x - mu) ** 2 for x in data) / len(data)
        return self._answer("variance_population", "Calculated population variance", {"variance_population": var}, 0.95), [Step("Apply population variance", f"sigma^2 = {var}")]

    def _solve_variance_sample(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        data = p.data.get("data") or []
        if len(data) < 2:
            return self._answer("variance_sample", "Could not compute sample variance", {"error": "Need at least 2 points"}, 0.0), [Step("Cannot compute", "Insufficient data")]
        xbar = sum(data) / len(data)
        var = sum((x - xbar) ** 2 for x in data) / (len(data) - 1)
        return self._answer("variance_sample", "Calculated sample variance", {"variance_sample": var}, 0.95), [Step("Apply sample variance", f"s^2 = {var}")]

    def _solve_stddev_population(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        data = p.data.get("data") or []
        if not data:
            return self._answer("stddev_population", "Could not compute population standard deviation", {"error": "No data"}, 0.0), [Step("Cannot compute", "No data provided")]
        mu = sum(data) / len(data)
        var = sum((x - mu) ** 2 for x in data) / len(data)
        std = math.sqrt(var)
        return self._answer("stddev_population", "Calculated population standard deviation", {"stddev_population": std}, 0.95), [Step("Take square root of population variance", f"sigma = {std}")]

    def _solve_stddev_sample(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        data = p.data.get("data") or []
        if len(data) < 2:
            return self._answer("stddev_sample", "Could not compute sample standard deviation", {"error": "Need at least 2 points"}, 0.0), [Step("Cannot compute", "Insufficient data")]
        xbar = sum(data) / len(data)
        var = sum((x - xbar) ** 2 for x in data) / (len(data) - 1)
        std = math.sqrt(var)
        return self._answer("stddev_sample", "Calculated sample standard deviation", {"stddev_sample": std}, 0.95), [Step("Take square root of sample variance", f"s = {std}")]

    def _solve_z_score(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        x = p.data.get("x")
        mean = p.data.get("mean")
        std = p.data.get("std")
        if None in (x, mean, std) or std == 0:
            return self._answer("z_score", "Could not compute z-score", {"error": "Need x, mean, and nonzero std"}, 0.0), [Step("Cannot compute", "Invalid inputs")]
        z = (x - mean) / std
        return self._answer("z_score", "Calculated z-score", {"z_score": z}, 0.95), [Step("Apply z formula", f"z = ({x} - {mean}) / {std} = {z}")]

    def _solve_binomial_probability(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        n = p.data.get("n")
        k = p.data.get("k")
        pr = p.data.get("p")
        if None in (n, k, pr):
            return self._answer("binomial_probability", "Could not compute binomial probability", {"error": "Need n, k, p"}, 0.0), [Step("Cannot compute", "Missing parameters")]
        ni = int(n)
        ki = int(k)
        val = math.comb(ni, ki) * (pr ** ki) * ((1 - pr) ** (ni - ki))
        return self._answer("binomial_probability", "Calculated binomial probability", {"binomial_probability": val}, 0.95), [Step("Apply binomial pmf", f"P(X={ki}) = {val}")]

    def _solve_poisson_probability(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        lam = p.data.get("lam")
        k = p.data.get("k")
        if None in (lam, k):
            return self._answer("poisson_probability", "Could not compute Poisson probability", {"error": "Need lambda and k"}, 0.0), [Step("Cannot compute", "Missing parameters")]
        ki = int(k)
        val = math.exp(-lam) * (lam ** ki) / math.factorial(ki)
        return self._answer("poisson_probability", "Calculated Poisson probability", {"poisson_probability": val}, 0.95), [Step("Apply Poisson pmf", f"P(X={ki}) = {val}")]

    def _solve_confidence_interval(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        mean = p.data.get("mean")
        sigma = p.data.get("sigma")
        n = p.data.get("n")
        z = p.data.get("z")
        if None in (mean, sigma, n, z) or n <= 0:
            return self._answer("confidence_interval", "Could not compute confidence interval", {"error": "Need mean, sigma, n, z"}, 0.0), [Step("Cannot compute", "Missing parameters")]
        margin = z * sigma / math.sqrt(n)
        lower = mean - margin
        upper = mean + margin
        result = {"mean": mean, "ci_margin": margin, "ci_lower": lower, "ci_upper": upper}
        return self._answer("confidence_interval", "Calculated confidence interval", result, 0.95), [Step("Apply confidence interval formula", f"x_bar +/- z*sigma/sqrt(n), margin = {margin}")]

    def _solve_covariance(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        x = p.data.get("x") or []
        y = p.data.get("y") or []
        if len(x) != len(y) or len(x) < 2:
            return self._answer("covariance", "Could not compute covariance", {"error": "Need paired data with n>=2"}, 0.0), [Step("Cannot compute", "Invalid paired data")]
        xbar = sum(x) / len(x)
        ybar = sum(y) / len(y)
        cov = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / (len(x) - 1)
        return self._answer("covariance", "Calculated covariance", {"covariance": cov}, 0.95), [Step("Apply sample covariance", f"cov = {cov}")]

    def _solve_correlation(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        x = p.data.get("x") or []
        y = p.data.get("y") or []
        if len(x) != len(y) or len(x) < 2:
            return self._answer("correlation", "Could not compute correlation", {"error": "Need paired data with n>=2"}, 0.0), [Step("Cannot compute", "Invalid paired data")]
        xbar = sum(x) / len(x)
        ybar = sum(y) / len(y)
        cov = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / (len(x) - 1)
        sx = math.sqrt(sum((a - xbar) ** 2 for a in x) / (len(x) - 1))
        sy = math.sqrt(sum((b - ybar) ** 2 for b in y) / (len(y) - 1))
        if sx == 0 or sy == 0:
            return self._answer("correlation", "Could not compute correlation", {"error": "Zero variance"}, 0.0), [Step("Cannot compute", "Zero variance")]
        r = cov / (sx * sy)
        return self._answer("correlation", "Calculated Pearson correlation", {"correlation": r}, 0.95), [Step("Apply Pearson formula", f"r = {r}")]

    def _solve_t_score(self, p: MathematicalStatisticsProblem) -> tuple[MathematicalStatisticsAnswer, list[Step]]:
        xbar = p.data.get("xbar")
        mu = p.data.get("mu")
        s = p.data.get("s")
        n = p.data.get("n")
        if None in (xbar, mu, s, n) or n <= 0 or s == 0:
            return self._answer("t_score", "Could not compute t-score", {"error": "Need xbar, mu, nonzero s, n"}, 0.0), [Step("Cannot compute", "Missing parameters")]
        t = (xbar - mu) / (s / math.sqrt(n))
        return self._answer("t_score", "Calculated t-score", {"t_score": t}, 0.95), [Step("Apply t formula", f"t = ({xbar} - {mu}) / ({s}/sqrt({n})) = {t}")]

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
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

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
            return MathematicalStatisticsExpert._extract_number_after(query, anchors, None)
        except Exception:
            return None

    @staticmethod
    def _extract_data(query: str) -> list[float]:
        if "data" in query:
            part = query.split("data", 1)[1]
        else:
            part = query
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", part, flags=re.IGNORECASE)
        return [float(n) for n in nums]

    @staticmethod
    def _extract_xy_data(query: str) -> tuple[list[float], list[float]]:
        m = re.search(r"\bx\b(.*?)\by\b(.*)$", query, flags=re.IGNORECASE)
        if not m:
            return [], []
        x_part = m.group(1)
        y_part = m.group(2)
        x_nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", x_part, flags=re.IGNORECASE)
        y_nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", y_part, flags=re.IGNORECASE)
        return [float(n) for n in x_nums], [float(n) for n in y_nums]
