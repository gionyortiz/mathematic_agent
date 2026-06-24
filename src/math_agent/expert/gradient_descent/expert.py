"""Gradient Descent Expert Implementation"""

from __future__ import annotations
from dataclasses import dataclass
import math
import re

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, RELATED, notes_for


@dataclass
class GradientDescentProblem:
    """Problem specification for gradient descent queries."""
    kind: str
    params: dict


@dataclass
class GradientDescentAnswer:
    """Answer to gradient descent problems."""
    result: dict
    explanation: str


class GradientDescentExpert(ExpertModule):
    """Expert for gradient descent optimization and learning rate analysis."""

    name = "gradient_descent"
    description = "Gradient descent optimization expert for update rules and optimizer behavior."

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def can_handle(self, query: str) -> float:
        """Return confidence this expert can answer the query."""
        return 0.95 if self.matches(query) else 0.0

    @staticmethod
    def matches(intent: str) -> bool:
        """Check if intent matches gradient descent domain."""
        keywords = [
            "gradient descent", "sgd", "batch gradient", "stochastic gradient",
            "batch gd", "gd",
            "learning rate", "optimizer", "adam", "rmsprop", "adagrad",
            "convergence", "momentum", "backprop", "decay", "update rule",
        ]
        intent_lower = intent.lower()
        return any(kw in intent_lower for kw in keywords)

    def parse(self, query: str) -> GradientDescentProblem | None:
        """Parse gradient descent query into structured problem."""
        query_lower = query.lower()

        # Optimizer comparisons should be parsed before optimizer-specific branches.
        if any(ph in query_lower for ph in ["compare", "vs", "versus", "difference"]):
            if any(opt in query_lower for opt in ["adam", "sgd", "rmsprop", "adagrad", "batch"]):
                return self._parse_optimizer_comparison(query)

        # RMSprop can mention "decay", so detect this before generic decay parsing.
        if any(ph in query_lower for ph in ["rmsprop", "adaptive learning"]):
            return self._parse_rmsprop(query)

        # Batch gradient descent update
        if any(ph in query_lower for ph in ["batch gradient", "batch update", "full dataset"]):
            return self._parse_batch_gd(query)

        # Common shorthand form for direct update-rule calculations.
        if (
            "theta" in query_lower
            and ("gradient" in query_lower or "grad" in query_lower)
            and ("learning rate" in query_lower or "alpha" in query_lower or "lr" in query_lower)
        ):
            return self._parse_batch_gd(query)

        # Stochastic gradient descent
        if any(ph in query_lower for ph in ["stochastic", "single sample", "sgd"]):
            return self._parse_sgd(query)

        # Convergence check
        if any(ph in query_lower for ph in ["converged", "converge", "convergence", "gradient norm"]):
            return self._parse_convergence(query)

        # Learning rate decay
        if any(ph in query_lower for ph in ["decay", "learning rate decay", "schedule"]):
            return self._parse_decay(query)

        # Momentum update
        if any(ph in query_lower for ph in ["momentum", "velocity", "accumulate"]):
            return self._parse_momentum(query)

        # Adam optimizer
        if any(ph in query_lower for ph in ["adam", "adaptive moment"]):
            return self._parse_adam(query)

        return None

    def _parse_batch_gd(self, query: str) -> GradientDescentProblem:
        """Parse batch gradient descent parameters."""
        # Extract theta (parameters), gradient, learning rate
        theta_match = re.search(r"theta\s*=\s*\[(.*?)\]", query, re.IGNORECASE)
        grad_match = re.search(r"gradient\s*=\s*\[(.*?)\]|grad\s*=\s*\[(.*?)\]", query, re.IGNORECASE)
        lr_match = re.search(r"learning\s*rate\s*=\s*([\d.]+)|alpha\s*=\s*([\d.]+)|lr\s*=\s*([\d.]+)", query, re.IGNORECASE)

        theta = self._parse_vector(theta_match.group(1)) if theta_match else [0.0, 0.0]
        gradient = self._parse_vector(grad_match.group(1) or grad_match.group(2)) if grad_match else [0.1, 0.2]
        lr = float(lr_match.group(1) or lr_match.group(2) or lr_match.group(3)) if lr_match else 0.01

        return GradientDescentProblem(
            kind="batch_gd_update",
            params={"theta": theta, "gradient": gradient, "learning_rate": lr}
        )

    def _parse_sgd(self, query: str) -> GradientDescentProblem:
        """Parse stochastic gradient descent parameters."""
        # Similar structure to batch GD
        theta_match = re.search(r"theta\s*=\s*\[(.*?)\]", query, re.IGNORECASE)
        sample_grad_match = re.search(r"sample\s*gradient|single\s*gradient", query, re.IGNORECASE)
        lr_match = re.search(r"learning\s*rate\s*=\s*([\d.]+)|alpha\s*=\s*([\d.]+)", query, re.IGNORECASE)

        theta = self._parse_vector(theta_match.group(1)) if theta_match else [0.0]
        lr = float(lr_match.group(1) or lr_match.group(2)) if lr_match else 0.01

        return GradientDescentProblem(
            kind="sgd_update",
            params={"theta": theta, "learning_rate": lr, "is_sgd": True}
        )

    def _parse_convergence(self, query: str) -> GradientDescentProblem:
        """Parse convergence check parameters."""
        norm_match = re.search(r"gradient\s*norm\s*[=≈]\s*([\d.e+-]+)", query, re.IGNORECASE)
        threshold_match = re.search(r"threshold\s*[=≈]\s*([\d.e+-]+)|epsilon\s*[=≈]\s*([\d.e+-]+)", query, re.IGNORECASE)

        grad_norm = float(norm_match.group(1)) if norm_match else 0.001
        threshold = float(threshold_match.group(1) or threshold_match.group(2)) if threshold_match else 0.001

        return GradientDescentProblem(
            kind="convergence_check",
            params={"gradient_norm": grad_norm, "threshold": threshold}
        )

    def _parse_decay(self, query: str) -> GradientDescentProblem:
        """Parse learning rate decay parameters."""
        lr0_match = re.search(r"initial\s*learning\s*rate\s*[=≈]\s*([\d.]+)|alpha_0\s*[=≈]\s*([\d.]+)", query, re.IGNORECASE)
        decay_match = re.search(r"decay\s*[=≈]\s*([\d.]+)|lambda\s*[=≈]\s*([\d.]+)", query, re.IGNORECASE)
        t_match = re.search(r"time\s*[=≈]\s*(\d+)|iteration\s*[=≈]\s*(\d+)|t\s*[=≈]\s*(\d+)", query, re.IGNORECASE)
        scheme_match = re.search(r"(linear|exponential|step)", query, re.IGNORECASE)

        lr0 = float(lr0_match.group(1) or lr0_match.group(2)) if lr0_match else 0.1
        decay = float(decay_match.group(1) or decay_match.group(2)) if decay_match else 0.01
        t = int(t_match.group(1) or t_match.group(2) or t_match.group(3)) if t_match else 10
        scheme = (scheme_match.group(1).lower()) if scheme_match else "linear"

        return GradientDescentProblem(
            kind="learning_rate_decay",
            params={"lr0": lr0, "decay": decay, "time": t, "scheme": scheme}
        )

    def _parse_momentum(self, query: str) -> GradientDescentProblem:
        """Parse momentum parameters."""
        beta_match = re.search(r"beta\s*[=≈]\s*([\d.]+)|momentum\s*[=≈]\s*([\d.]+)", query, re.IGNORECASE)
        grad_match = re.search(r"gradient\s*[=≈]\s*([\d.e+-]+)", query, re.IGNORECASE)
        v_match = re.search(r"velocity(?:_prev)?\s*[=≈]\s*([\d.e+-]+)", query, re.IGNORECASE)

        beta = float(beta_match.group(1) or beta_match.group(2)) if beta_match else 0.9
        grad = float(grad_match.group(1)) if grad_match else 0.1
        v_prev = float(v_match.group(1)) if v_match else 0.0

        return GradientDescentProblem(
            kind="momentum_update",
            params={"beta": beta, "gradient": grad, "velocity_prev": v_prev}
        )

    def _parse_adam(self, query: str) -> GradientDescentProblem:
        """Parse Adam optimizer parameters."""
        beta1_match = re.search(r"beta1\s*[=≈]\s*([\d.]+)|β1\s*[=≈]\s*([\d.]+)", query, re.IGNORECASE)
        beta2_match = re.search(r"beta2\s*[=≈]\s*([\d.]+)|β2\s*[=≈]\s*([\d.]+)", query, re.IGNORECASE)
        lr_match = re.search(r"learning\s*rate\s*[=≈]\s*([\d.]+)|alpha\s*[=≈]\s*([\d.]+)", query, re.IGNORECASE)

        beta1 = float(beta1_match.group(1) or beta1_match.group(2)) if beta1_match else 0.9
        beta2 = float(beta2_match.group(1) or beta2_match.group(2)) if beta2_match else 0.999
        lr = float(lr_match.group(1) or lr_match.group(2)) if lr_match else 0.001

        return GradientDescentProblem(
            kind="adam_info",
            params={"beta1": beta1, "beta2": beta2, "learning_rate": lr}
        )

    def _parse_rmsprop(self, query: str) -> GradientDescentProblem:
        """Parse RMSprop parameters."""
        decay_match = re.search(r"decay\s*[=≈]\s*([\d.]+)|rho\s*[=≈]\s*([\d.]+)", query, re.IGNORECASE)
        lr_match = re.search(r"learning\s*rate\s*[=≈]\s*([\d.]+)", query, re.IGNORECASE)

        decay = float(decay_match.group(1) or decay_match.group(2)) if decay_match else 0.99
        lr = float(lr_match.group(1)) if lr_match else 0.01

        return GradientDescentProblem(
            kind="rmsprop_info",
            params={"decay": decay, "learning_rate": lr}
        )

    def _parse_optimizer_comparison(self, query: str) -> GradientDescentProblem:
        """Parse optimizer comparison request."""
        optimizers = []
        for opt in ["adam", "sgd", "rmsprop", "adagrad", "momentum", "batch"]:
            if opt in query.lower():
                optimizers.append(opt)

        return GradientDescentProblem(
            kind="optimizer_comparison",
            params={"optimizers": optimizers[:2] if len(optimizers) >= 2 else optimizers}
        )

    def solve(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Solve gradient descent problem."""
        handlers = {
            "batch_gd_update": self._solve_batch_gd,
            "sgd_update": self._solve_sgd,
            "convergence_check": self._solve_convergence,
            "learning_rate_decay": self._solve_decay,
            "momentum_update": self._solve_momentum,
            "adam_info": self._solve_adam,
            "rmsprop_info": self._solve_rmsprop,
            "optimizer_comparison": self._solve_optimizer_comparison,
        }

        handler = handlers.get(problem.kind)
        if not handler:
            return GradientDescentAnswer(
                result={"error": f"Unknown problem kind: {problem.kind}"},
                explanation="Unable to solve this gradient descent problem."
            )

        return handler(problem)

    def _solve_batch_gd(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Solve batch GD update: θ_{t+1} = θ_t - α∇L"""
        theta = problem.params["theta"]
        gradient = problem.params["gradient"]
        lr = problem.params["learning_rate"]

        theta_new = [t - lr * g for t, g in zip(theta, gradient)]

        return GradientDescentAnswer(
            result={
                "theta_old": theta,
                "gradient": gradient,
                "learning_rate": lr,
                "theta_new": theta_new,
                "update": [u - t for u, t in zip(theta_new, theta)],
            },
            explanation=(
                f"Batch gradient descent update: θ ← θ - α∇L. "
                f"With θ={theta}, ∇L={gradient}, α={lr}, "
                f"new θ={[round(t, 6) for t in theta_new]}"
            )
        )

    def _solve_sgd(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Solve SGD explanation."""
        return GradientDescentAnswer(
            result={"method": "stochastic_gradient_descent", "note": "Uses single sample gradient"},
            explanation=(
                "Stochastic Gradient Descent (SGD) updates using one training sample at a time. "
                "Faster than batch GD but noisier. Better for large datasets and online learning."
            )
        )

    def _solve_convergence(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Check if converged based on gradient norm."""
        grad_norm = problem.params["gradient_norm"]
        threshold = problem.params["threshold"]
        converged = grad_norm < threshold

        return GradientDescentAnswer(
            result={
                "gradient_norm": grad_norm,
                "threshold": threshold,
                "converged": converged,
                "status": "converged" if converged else "not_converged",
            },
            explanation=(
                f"Convergence check: ||∇L|| = {grad_norm} {'<' if converged else '≥'} {threshold}. "
                f"Status: {'Converged' if converged else 'Not converged'}."
            )
        )

    def _solve_decay(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Compute learning rate after decay."""
        lr0 = problem.params["lr0"]
        decay = problem.params["decay"]
        t = problem.params["time"]
        scheme = problem.params["scheme"]

        if scheme == "linear":
            lr_t = lr0 / (1 + decay * t)
            formula = f"α_t = {lr0} / (1 + {decay}·{t})"
        elif scheme == "exponential":
            lr_t = lr0 * math.exp(-decay * t)
            formula = f"α_t = {lr0}·exp(-{decay}·{t})"
        else:  # step
            steps = t // max(1, int(10 / decay))
            lr_t = lr0 * (0.1 ** steps)
            formula = f"α_t = {lr0}·(0.1^⌊{t}/10⌋)"

        return GradientDescentAnswer(
            result={
                "lr0": lr0,
                "decay": decay,
                "time": t,
                "scheme": scheme,
                "lr_t": lr_t,
                "formula": formula,
            },
            explanation=(
                f"Learning rate decay ({scheme}): {formula} = {round(lr_t, 6)}. "
                f"Reduces α over time to fine-tune convergence."
            )
        )

    def _solve_momentum(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Compute momentum velocity update."""
        beta = problem.params["beta"]
        grad = problem.params["gradient"]
        v_prev = problem.params["velocity_prev"]

        v_t = beta * v_prev + grad
        theta_delta = -v_t  # Typical: θ ← θ - v_t (with learning rate α=1 implied)

        return GradientDescentAnswer(
            result={
                "beta": beta,
                "gradient": grad,
                "velocity_prev": v_prev,
                "velocity_current": round(v_t, 6),
                "acceleration": "yes" if beta > 0.8 else "moderate",
            },
            explanation=(
                f"Momentum update: v_t = β·v_{{t-1}} + g = {beta}·{v_prev} + {grad} = {round(v_t, 6)}. "
                f"Accumulates gradients for faster convergence through plateaus."
            )
        )

    def _solve_adam(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Return Adam optimizer explanation and typical values."""
        beta1 = problem.params["beta1"]
        beta2 = problem.params["beta2"]
        lr = problem.params["learning_rate"]

        return GradientDescentAnswer(
            result={
                "optimizer": "adam",
                "beta1": beta1,
                "beta2": beta2,
                "learning_rate": lr,
                "method": "adaptive_moment_estimation",
            },
            explanation=(
                f"Adam (Adaptive Moment Estimation) combines momentum (β₁={beta1}) "
                f"with RMSprop (β₂={beta2}). Learning rate α={lr}. "
                f"Robust default: typically requires minimal tuning."
            )
        )

    def _solve_rmsprop(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Return RMSprop optimizer explanation."""
        decay = problem.params["decay"]
        lr = problem.params["learning_rate"]

        return GradientDescentAnswer(
            result={
                "optimizer": "rmsprop",
                "decay_rate": decay,
                "learning_rate": lr,
                "method": "adaptive_learning_rate",
            },
            explanation=(
                f"RMSprop adapts learning rate per parameter using second moment. "
                f"Decay ρ={decay}, α={lr}. Good for non-stationary objectives."
            )
        )

    def _solve_optimizer_comparison(self, problem: GradientDescentProblem) -> GradientDescentAnswer:
        """Compare optimizers."""
        optimizers = problem.params.get("optimizers", ["sgd", "adam"])

        comparisons = {
            ("adam", "sgd"): (
                "SGD is simpler, parameter-efficient. Adam adapts per-parameter LR, "
                "generally converges faster but may overfit. Adam recommended for deep learning."
            ),
            ("sgd", "adam"): (
                "SGD is simpler, parameter-efficient. Adam adapts per-parameter LR, "
                "generally converges faster but may overfit. Adam recommended for deep learning."
            ),
            ("adam", "rmsprop"): (
                "Adam includes momentum on first moment. RMSprop only uses second moment. "
                "Adam often better; RMSprop good for non-stationary problems."
            ),
            ("batch", "sgd"): (
                "Batch: accurate gradient, stable, slower. SGD: noisy, faster, escapes local minima. "
                "Mini-batch balances both."
            ),
        }

        key = tuple(sorted([o.lower() for o in optimizers]))
        comparison_text = comparisons.get(key, "Different optimizers offer trade-offs between stability and speed.")

        return GradientDescentAnswer(
            result={"comparison": comparison_text, "optimizers": optimizers},
            explanation=comparison_text
        )

    def verify(self, problem: GradientDescentProblem, answer: GradientDescentAnswer) -> bool:
        """Verify gradient descent answer."""
        if problem.kind == "batch_gd_update":
            return self._verify_batch_gd(problem, answer)
        elif problem.kind == "convergence_check":
            return self._verify_convergence(problem, answer)
        elif problem.kind == "learning_rate_decay":
            return self._verify_decay(problem, answer)
        elif problem.kind == "momentum_update":
            return self._verify_momentum(problem, answer)
        return True

    def _verify_batch_gd(self, problem: GradientDescentProblem, answer: GradientDescentAnswer) -> bool:
        """Verify batch GD calculation."""
        theta = problem.params["theta"]
        gradient = problem.params["gradient"]
        lr = problem.params["learning_rate"]
        theta_expected = [t - lr * g for t, g in zip(theta, gradient)]

        theta_result = answer.result.get("theta_new", [])
        return all(
            abs(result - expected) < 1e-9
            for result, expected in zip(theta_result, theta_expected)
        )

    def _verify_convergence(self, problem: GradientDescentProblem, answer: GradientDescentAnswer) -> bool:
        """Verify convergence check."""
        grad_norm = problem.params["gradient_norm"]
        threshold = problem.params["threshold"]
        converged_expected = grad_norm < threshold
        return answer.result.get("converged") == converged_expected

    def _verify_decay(self, problem: GradientDescentProblem, answer: GradientDescentAnswer) -> bool:
        """Verify decay calculation."""
        lr0 = problem.params["lr0"]
        decay = problem.params["decay"]
        t = problem.params["time"]
        scheme = problem.params["scheme"]

        lr_result = answer.result.get("lr_t", 0)

        if scheme == "linear":
            lr_expected = lr0 / (1 + decay * t)
        elif scheme == "exponential":
            lr_expected = lr0 * math.exp(-decay * t)
        else:
            steps = t // max(1, int(10 / decay))
            lr_expected = lr0 * (0.1 ** steps)

        return abs(lr_result - lr_expected) < 1e-9

    def _verify_momentum(self, problem: GradientDescentProblem, answer: GradientDescentAnswer) -> bool:
        """Verify momentum calculation."""
        beta = problem.params["beta"]
        grad = problem.params["gradient"]
        v_prev = problem.params["velocity_prev"]
        v_expected = beta * v_prev + grad

        v_result = answer.result.get("velocity_current", 0)
        return abs(v_result - v_expected) < 1e-9

    def explain(self, problem: GradientDescentProblem, answer: GradientDescentAnswer) -> str:
        """Provide explanation of gradient descent concept."""
        return answer.explanation

    def relevant_knowledge(self, problem: GradientDescentProblem) -> list[str]:
        """Return relevant knowledge concepts for problem."""
        kind_map = {
            "batch_gd_update": ["batch_gradient_descent", "parameter_update", "learning_rate"],
            "sgd_update": ["stochastic_gradient_descent", "gradient", "batch_size"],
            "convergence_check": ["convergence", "gradient_norm", "gradient"],
            "learning_rate_decay": ["step_size_decay", "learning_rate", "epoch"],
            "momentum_update": ["momentum", "velocity", "gradient"],
            "adam_info": ["adam_optimizer", "learning_rate", "momentum"],
            "rmsprop_info": ["rmsprop_optimizer", "learning_rate", "gradient"],
            "optimizer_comparison": ["batch_gradient_descent", "stochastic_gradient_descent", "adam_optimizer"],
        }
        return kind_map.get(problem.kind, ["gradient_descent"])

    @staticmethod
    def _parse_vector(s: str) -> list[float]:
        """Parse comma-separated or space-separated numbers."""
        parts = re.split(r'[,\s]+', s.strip())
        return [float(p) for p in parts if p]
