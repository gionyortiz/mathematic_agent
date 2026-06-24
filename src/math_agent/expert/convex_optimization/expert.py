"""Convex Optimization Expert Agent.

Complete convex-optimization reasoning subsystem.

Handles:
- convex optimization definitions
- unconstrained quadratic minimization
- constrained scalar quadratic minimization
- gradient descent step
- projected gradient step
- proximal operator for L1 norm
- projection onto interval
- projection onto box
- first-order optimality check
- KKT stationarity concept
- Lagrangian construction concept
- primal/dual gap
- feasibility checks
- strong convexity for quadratic objectives
- Lipschitz gradient for quadratic objectives
- step-size safety for gradient descent
- penalty method basics
- barrier method basics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ConvexOptimizationProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ConvexOptimizationAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ConvexOptimizationExpert(ExpertModule):
    name = "convex_optimization"
    description = (
        "Convex optimization expert for convex minimization, quadratic objectives, "
        "gradient descent, projected gradient, proximal operators, feasibility, "
        "KKT conditions, duality, primal-dual gaps, strong convexity, Lipschitz "
        "gradients, penalty methods, and barrier methods."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define convex optimization",
            "define kkt conditions",
            "define proximal operator",
            "unconstrained quadratic a 2 b -8 c 1",
            "constrained quadratic interval a 2 b -8 c 1 lower 0 upper 1",
            "gradient descent step x 10 gradient 6 step 0.1",
            "projected gradient interval x 10 gradient 6 step 0.1 lower 0 upper 5",
            "projection interval value 12 lower 0 upper 10",
            "projection box point 3 -2 lower 0 0 upper 2 2",
            "prox l1 value 3 lambda 0.5",
            "prox l1 value -0.2 lambda 0.5",
            "first order optimality gradient norm 0.0001 tolerance 0.001",
            "feasibility interval value 5 lower 0 upper 10",
            "primal dual gap primal 10 dual 9.5",
            "relative gap primal 10 dual 9.5",
            "strong convex quadratic a 2",
            "lipschitz gradient quadratic a 3",
            "safe step size lipschitz 6",
            "kkt scalar quadratic a 2 b -8 lower 0 upper 10",
            "penalty objective original 10 violation 2 rho 100",
            "log barrier value x 2 lower 0 upper 10 mu 0.1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "convex optimization",
            "convex minimization",
            "kkt",
            "karush",
            "proximal",
            "prox l1",
            "projection interval",
            "projection box",
            "gradient descent",
            "projected gradient",
            "unconstrained quadratic",
            "constrained quadratic",
            "first order optimality",
            "feasibility interval",
            "primal dual gap",
            "relative gap",
            "strong convex",
            "lipschitz gradient",
            "safe step size",
            "penalty objective",
            "log barrier",
            "barrier method",
            "dual problem",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ConvexOptimizationProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "unconstrained quadratic"):
            return ConvexOptimizationProblem(
                kind="unconstrained_quadratic_minimize",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "constrained quadratic interval"):
            return ConvexOptimizationProblem(
                kind="constrained_quadratic_interval",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",), default=0.0),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "projected gradient interval"):
            return ConvexOptimizationProblem(
                kind="projected_gradient_interval",
                raw_query=raw,
                data={
                    "x": self._extract_number_after(q, ("x",)),
                    "gradient": self._extract_number_after(q, ("gradient", "grad")),
                    "step": self._extract_positive_number_after(q, ("step", "alpha")),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "gradient descent step"):
            return ConvexOptimizationProblem(
                kind="gradient_descent_step",
                raw_query=raw,
                data={
                    "x": self._extract_number_after(q, ("x",)),
                    "gradient": self._extract_number_after(q, ("gradient", "grad")),
                    "step": self._extract_positive_number_after(q, ("step", "alpha")),
                },
            ).__dict__

        if self._mentions(q, "projection interval"):
            return ConvexOptimizationProblem(
                kind="projection_interval",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "projection box"):
            return ConvexOptimizationProblem(
                kind="projection_box",
                raw_query=raw,
                data={
                    "point": self._extract_pair_after(q, "point"),
                    "lower": self._extract_pair_after(q, "lower"),
                    "upper": self._extract_pair_after(q, "upper"),
                },
            ).__dict__

        if self._mentions(q, "prox l1"):
            return ConvexOptimizationProblem(
                kind="prox_l1_scalar",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "lambda": self._extract_nonnegative_number_after(q, ("lambda", "lam")),
                },
            ).__dict__

        if self._mentions(q, "first order optimality"):
            return ConvexOptimizationProblem(
                kind="first_order_optimality",
                raw_query=raw,
                data={
                    "gradient_norm": self._extract_nonnegative_number_after(q, ("gradient norm", "grad")),
                    "tolerance": self._extract_positive_number_after(q, ("tolerance", "tol")),
                },
            ).__dict__

        if self._mentions(q, "feasibility interval"):
            return ConvexOptimizationProblem(
                kind="feasibility_interval",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "primal dual gap"):
            return ConvexOptimizationProblem(
                kind="primal_dual_gap",
                raw_query=raw,
                data={
                    "primal": self._extract_number_after(q, ("primal",)),
                    "dual": self._extract_number_after(q, ("dual",)),
                },
            ).__dict__

        if self._mentions(q, "relative gap"):
            return ConvexOptimizationProblem(
                kind="relative_gap",
                raw_query=raw,
                data={
                    "primal": self._extract_number_after(q, ("primal",)),
                    "dual": self._extract_number_after(q, ("dual",)),
                },
            ).__dict__

        if self._mentions(q, "strong convex quadratic"):
            return ConvexOptimizationProblem(
                kind="strong_convex_quadratic",
                raw_query=raw,
                data={"a": self._extract_number_after(q, ("a",))},
            ).__dict__

        if self._mentions(q, "lipschitz gradient quadratic"):
            return ConvexOptimizationProblem(
                kind="lipschitz_gradient_quadratic",
                raw_query=raw,
                data={"a": self._extract_number_after(q, ("a",))},
            ).__dict__

        if self._mentions(q, "safe step size"):
            return ConvexOptimizationProblem(
                kind="safe_step_size",
                raw_query=raw,
                data={"lipschitz": self._extract_positive_number_after(q, ("lipschitz", "l"))},
            ).__dict__

        if self._mentions(q, "kkt scalar quadratic"):
            return ConvexOptimizationProblem(
                kind="kkt_scalar_quadratic_interval",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                },
            ).__dict__

        if self._mentions(q, "penalty objective"):
            return ConvexOptimizationProblem(
                kind="quadratic_penalty_objective",
                raw_query=raw,
                data={
                    "original": self._extract_number_after(q, ("original",)),
                    "violation": self._extract_number_after(q, ("violation",)),
                    "rho": self._extract_positive_number_after(q, ("rho",)),
                },
            ).__dict__

        if self._mentions(q, "log barrier"):
            return ConvexOptimizationProblem(
                kind="log_barrier_interval",
                raw_query=raw,
                data={
                    "x": self._extract_number_after(q, ("x", "value")),
                    "lower": self._extract_number_after(q, ("lower",)),
                    "upper": self._extract_number_after(q, ("upper",)),
                    "mu": self._extract_positive_number_after(q, ("mu",)),
                },
            ).__dict__

        raise ValueError("Could not parse convex optimization query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "unconstrained_quadratic_minimize": self._solve_unconstrained_quadratic,
            "constrained_quadratic_interval": self._solve_constrained_quadratic_interval,
            "gradient_descent_step": self._solve_gradient_descent_step,
            "projected_gradient_interval": self._solve_projected_gradient_interval,
            "projection_interval": self._solve_projection_interval,
            "projection_box": self._solve_projection_box,
            "prox_l1_scalar": self._solve_prox_l1,
            "first_order_optimality": self._solve_first_order_optimality,
            "feasibility_interval": self._solve_feasibility_interval,
            "primal_dual_gap": self._solve_primal_dual_gap,
            "relative_gap": self._solve_relative_gap,
            "strong_convex_quadratic": self._solve_strong_convex_quadratic,
            "lipschitz_gradient_quadratic": self._solve_lipschitz_gradient_quadratic,
            "safe_step_size": self._solve_safe_step_size,
            "kkt_scalar_quadratic_interval": self._solve_kkt_scalar_quadratic_interval,
            "quadratic_penalty_objective": self._solve_quadratic_penalty_objective,
            "log_barrier_interval": self._solve_log_barrier_interval,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown convex optimization kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ConvexOptimizationAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, str):
                ok = actual == value
            else:
                ok = self._close(actual, value)

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ConvexOptimizationAnswer):
            return f"Convex optimization result: {answer}"

        lines = [
            "Convex Optimization Expert Decision",
            "-----------------------------------",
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

    def _solve_definition(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("convex_optimization"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_unconstrained_quadratic(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]

        if a <= 0:
            raise ValueError("Unconstrained scalar quadratic minimization requires a > 0.")

        x_star = -b / (2 * a)
        f_star = a * x_star**2 + b * x_star + c

        answer = self._answer(
            "unconstrained_quadratic_minimize",
            "Solved unconstrained scalar convex quadratic minimization.",
            {"x_star": x_star, "f_star": f_star},
            0.99,
        )
        return answer, [Step("Set derivative 2a*x+b=0", f"x*={x_star}, f*={f_star}")]

    def _solve_constrained_quadratic_interval(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])

        if a <= 0:
            raise ValueError("Constrained scalar convex quadratic minimization requires a > 0.")

        unconstrained = -b / (2 * a)
        x_star = self._project_interval(unconstrained, lower, upper)
        f_star = a * x_star**2 + b * x_star + c

        answer = self._answer(
            "constrained_quadratic_interval",
            "Solved interval-constrained scalar convex quadratic by projection of unconstrained minimizer.",
            {"x_star": x_star, "f_star": f_star, "unconstrained_x_star": unconstrained},
            0.99,
        )
        return answer, [Step("Project unconstrained minimizer onto interval", f"x*={x_star}")]

    def _solve_gradient_descent_step(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        x_next = p.data["x"] - p.data["step"] * p.data["gradient"]
        answer = self._answer(
            "gradient_descent_step",
            "Computed one gradient-descent update.",
            {"x_next": x_next},
            0.99,
        )
        return answer, [Step("Use x_next=x-alpha*gradient", str(x_next))]

    def _solve_projected_gradient_interval(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        raw = p.data["x"] - p.data["step"] * p.data["gradient"]
        projected = self._project_interval(raw, lower, upper)

        answer = self._answer(
            "projected_gradient_interval",
            "Computed one projected-gradient step onto interval.",
            {"raw_step": raw, "projected": projected},
            0.99,
        )
        return answer, [Step("Take gradient step then project onto feasible interval", f"raw={raw}, projected={projected}")]

    def _solve_projection_interval(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        projection = self._project_interval(p.data["value"], lower, upper)

        answer = self._answer(
            "projection_interval",
            "Projected scalar onto closed convex interval.",
            {"projection": projection},
            0.99,
        )
        return answer, [Step("Clamp value into interval", str(projection))]

    def _solve_projection_box(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        projection = self._project_box(p.data["point"], p.data["lower"], p.data["upper"])

        answer = self._answer(
            "projection_box",
            "Projected 2D point onto closed axis-aligned box.",
            {"projection": projection},
            0.99,
        )
        return answer, [Step("Clamp each coordinate independently", str(projection))]

    def _solve_prox_l1(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        value = p.data["value"]
        lam = p.data["lambda"]
        prox = math.copysign(max(abs(value) - lam, 0.0), value) if value != 0 else 0.0

        answer = self._answer(
            "prox_l1_scalar",
            "Computed scalar proximal operator of lambda*|x| using soft-thresholding.",
            {"prox": prox},
            0.99,
        )
        return answer, [Step("Use soft-thresholding sign(x)max(|x|-lambda,0)", str(prox))]

    def _solve_first_order_optimality(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        optimal = p.data["gradient_norm"] <= p.data["tolerance"]

        answer = self._answer(
            "first_order_optimality",
            "Checked approximate first-order optimality condition.",
            {
                "approximately_optimal": optimal,
                "gradient_norm": p.data["gradient_norm"],
                "tolerance": p.data["tolerance"],
            },
            0.99,
        )
        return answer, [Step("Check ||gradient|| <= tolerance", str(optimal))]

    def _solve_feasibility_interval(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        value = p.data["value"]

        if lower <= value <= upper:
            feasible = True
            violation = 0.0
        else:
            feasible = False
            violation = max(lower - value, value - upper, 0.0)

        answer = self._answer(
            "feasibility_interval",
            "Checked scalar interval feasibility and violation magnitude.",
            {"feasible": feasible, "violation": violation},
            0.99,
        )
        return answer, [Step("Feasible iff lower<=x<=upper", f"{feasible}, violation={violation}")]

    def _solve_primal_dual_gap(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        gap = p.data["primal"] - p.data["dual"]
        valid_bound = gap >= -self.EPSILON

        answer = self._answer(
            "primal_dual_gap",
            "Computed primal-dual gap.",
            {"gap": gap, "valid_dual_bound": valid_bound},
            0.98,
        )
        return answer, [Step("Use gap=primal-dual for minimization dual lower bound", str(gap))]

    def _solve_relative_gap(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        primal = p.data["primal"]
        dual = p.data["dual"]
        denominator = max(1.0, abs(primal))
        relative_gap = (primal - dual) / denominator

        answer = self._answer(
            "relative_gap",
            "Computed relative primal-dual gap.",
            {"relative_gap": relative_gap},
            0.98,
        )
        return answer, [Step("Use (primal-dual)/max(1,|primal|)", str(relative_gap))]

    def _solve_strong_convex_quadratic(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        a = p.data["a"]
        mu = 2 * a if a > 0 else 0.0
        strong = mu > 0

        answer = self._answer(
            "strong_convex_quadratic",
            "Computed scalar quadratic strong-convexity parameter.",
            {"is_strongly_convex": strong, "mu": mu},
            0.99,
        )
        return answer, [Step("For f=a*x^2, Hessian=2a, so mu=2a if positive", str(mu))]

    def _solve_lipschitz_gradient_quadratic(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        l_const = abs(2 * p.data["a"])

        answer = self._answer(
            "lipschitz_gradient_quadratic",
            "Computed gradient Lipschitz constant for scalar quadratic.",
            {"L": l_const},
            0.99,
        )
        return answer, [Step("For f=a*x^2, gradient=2a*x, so L=|2a|", str(l_const))]

    def _solve_safe_step_size(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        l_const = p.data["lipschitz"]
        step = 1 / l_const

        answer = self._answer(
            "safe_step_size",
            "Computed common safe gradient-descent step size 1/L.",
            {"step": step},
            0.97,
        )
        return answer, [Step("Use alpha=1/L for L-smooth convex objective", str(step))]

    def _solve_kkt_scalar_quadratic_interval(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])

        if a <= 0:
            raise ValueError("KKT scalar quadratic interval example expects a > 0.")

        unconstrained = -b / (2 * a)
        x_star = self._project_interval(unconstrained, lower, upper)
        gradient = 2 * a * x_star + b

        active_lower = math.isclose(x_star, lower, rel_tol=1e-9, abs_tol=1e-9)
        active_upper = math.isclose(x_star, upper, rel_tol=1e-9, abs_tol=1e-9)

        # Constraints: g1(x)=lower-x<=0, g2(x)=x-upper<=0.
        lambda_lower = max(gradient, 0.0) if active_lower else 0.0
        lambda_upper = max(-gradient, 0.0) if active_upper else 0.0

        stationarity = abs(gradient - lambda_lower + lambda_upper) <= 1e-9
        complementary = (
            abs(lambda_lower * (lower - x_star)) <= 1e-9
            and abs(lambda_upper * (x_star - upper)) <= 1e-9
        )
        dual_feasible = lambda_lower >= -1e-9 and lambda_upper >= -1e-9

        answer = self._answer(
            "kkt_scalar_quadratic_interval",
            "Constructed and checked scalar KKT components for interval-constrained quadratic.",
            {
                "x_star": x_star,
                "gradient": gradient,
                "lambda_lower": lambda_lower,
                "lambda_upper": lambda_upper,
                "active_lower": active_lower,
                "active_upper": active_upper,
                "satisfies_kkt": stationarity and complementary and dual_feasible,
            },
            0.96,
        )
        return answer, [Step("Check stationarity, complementarity, dual feasibility", str(answer.result["satisfies_kkt"]))]

    def _solve_quadratic_penalty_objective(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        value = p.data["original"] + 0.5 * p.data["rho"] * p.data["violation"] ** 2

        answer = self._answer(
            "quadratic_penalty_objective",
            "Computed quadratic penalty-augmented objective.",
            {"penalty_objective": value},
            0.99,
        )
        return answer, [Step("Use f(x)+0.5*rho*violation^2", str(value))]

    def _solve_log_barrier_interval(self, p: ConvexOptimizationProblem) -> tuple[ConvexOptimizationAnswer, list[Step]]:
        x = p.data["x"]
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        mu = p.data["mu"]

        if not lower < x < upper:
            raise ValueError("Log barrier is finite only for strictly interior points lower < x < upper.")

        barrier = -mu * (math.log(x - lower) + math.log(upper - x))

        answer = self._answer(
            "log_barrier_interval",
            "Computed interval log-barrier term.",
            {"barrier": barrier},
            0.99,
        )
        return answer, [Step("Use -mu*(log(x-lower)+log(upper-x))", str(barrier))]

    def _expected_value(self, p: ConvexOptimizationProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["convex_optimization"])}

        if p.kind == "unconstrained_quadratic_minimize":
            return {"key": "x_star", "value": -d["b"] / (2 * d["a"]) }

        if p.kind == "constrained_quadratic_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            return {"key": "x_star", "value": self._project_interval(-d["b"] / (2 * d["a"]), lower, upper)}

        if p.kind == "gradient_descent_step":
            return {"key": "x_next", "value": d["x"] - d["step"] * d["gradient"]}

        if p.kind == "projected_gradient_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            raw = d["x"] - d["step"] * d["gradient"]
            return {"key": "projected", "value": self._project_interval(raw, lower, upper)}

        if p.kind == "projection_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            return {"key": "projection", "value": self._project_interval(d["value"], lower, upper)}

        if p.kind == "projection_box":
            return {"key": "projection", "value": self._project_box(d["point"], d["lower"], d["upper"])}

        if p.kind == "prox_l1_scalar":
            x = d["value"]
            lam = d["lambda"]
            value = math.copysign(max(abs(x) - lam, 0.0), x) if x != 0 else 0.0
            return {"key": "prox", "value": value}

        if p.kind == "first_order_optimality":
            return {"key": "approximately_optimal", "value": d["gradient_norm"] <= d["tolerance"]}

        if p.kind == "feasibility_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            return {"key": "feasible", "value": lower <= d["value"] <= upper}

        if p.kind == "primal_dual_gap":
            return {"key": "gap", "value": d["primal"] - d["dual"]}

        if p.kind == "relative_gap":
            denominator = max(1.0, abs(d["primal"]))
            return {"key": "relative_gap", "value": (d["primal"] - d["dual"]) / denominator}

        if p.kind == "strong_convex_quadratic":
            return {"key": "mu", "value": 2 * d["a"] if d["a"] > 0 else 0.0}

        if p.kind == "lipschitz_gradient_quadratic":
            return {"key": "L", "value": abs(2 * d["a"]) }

        if p.kind == "safe_step_size":
            return {"key": "step", "value": 1 / d["lipschitz"]}

        if p.kind == "kkt_scalar_quadratic_interval":
            a = d["a"]
            b = d["b"]
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            x_star = self._project_interval(-b / (2 * a), lower, upper)
            return {"key": "x_star", "value": x_star}

        if p.kind == "quadratic_penalty_objective":
            return {"key": "penalty_objective", "value": d["original"] + 0.5 * d["rho"] * d["violation"] ** 2}

        if p.kind == "log_barrier_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            return {"key": "barrier", "value": -d["mu"] * (math.log(d["x"] - lower) + math.log(upper - d["x"]))}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ConvexOptimizationAnswer:
        return ConvexOptimizationAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Problems are interpreted as minimization problems unless stated otherwise.",
                "Scalar quadratic objective is f(x)=a*x^2+b*x+c.",
                "Convex quadratic formulas require a > 0 for unique finite minimizers.",
                "Projection is Euclidean projection onto closed convex sets.",
                "KKT calculations are baseline scalar examples, not a full nonlinear-programming engine.",
                "Numerical tolerances are used for approximate optimality and active constraints.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for full KKT systems, dual derivation, proximal gradient, ADMM, interior-point method, or CVXPY-style solver integration."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ConvexOptimizationProblem:
        if isinstance(problem, ConvexOptimizationProblem):
            return problem
        return ConvexOptimizationProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _project_interval(value: float, lower: float, upper: float) -> float:
        return min(max(value, lower), upper)

    @staticmethod
    def _project_box(point: list[float], lower: list[float], upper: list[float]) -> list[float]:
        if len(point) != len(lower) or len(point) != len(upper):
            raise ValueError("Point, lower, and upper must have matching dimensions.")
        if any(lo > hi for lo, hi in zip(lower, upper)):
            raise ValueError("Each lower bound must be <= upper bound.")
        return [min(max(value, lo), hi) for value, lo, hi in zip(point, lower, upper)]

    @staticmethod
    def _validate_interval(lower: float, upper: float) -> tuple[float, float]:
        if upper < lower:
            raise ValueError("Interval requires lower <= upper.")
        return lower, upper

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("convex-optimization", "convex optimization")
            .replace("first-order", "first order")
            .replace("primal-dual", "primal dual")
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
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value for anchors {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected non-negative value for anchors {anchors}, got {value}.")
        return value

    @staticmethod
    def _extract_pair_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find pair phrase: {phrase}")

        values = [
            float(item)
            for item in re.findall(
                r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?",
                query[idx + len(phrase) :],
            )
        ]

        if len(values) < 2:
            raise ValueError(f"Expected two values after {phrase}.")

        return values[:2]

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "convex optimization": "convex_optimization",
            "convex minimization": "convex_minimization",
            "kkt": "kkt_conditions",
            "karush": "kkt_conditions",
            "proximal": "proximal_operator",
            "prox l1": "proximal_l1",
            "gradient descent": "gradient_descent",
            "projected gradient": "projected_gradient",
            "projection": "projection",
            "primal dual": "duality",
            "dual": "duality",
            "strong convex": "strong_convexity",
            "lipschitz gradient": "lipschitz_gradient",
            "penalty": "penalty_method",
            "barrier": "barrier_method",
            "feasibility": "feasibility",
            "optimality": "optimality",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "convex_optimization"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
