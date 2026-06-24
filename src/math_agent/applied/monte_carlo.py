"""Monte Carlo simulation utilities.

Provides stochastic estimators for:
- pi estimation with dart-throwing
- 1D Monte Carlo integration over [a, b]
- 1D random-walk terminal statistics
"""

from __future__ import annotations

import math
import random
from typing import Any

import sympy as sp


class MonteCarlo:
    """Simple Monte Carlo simulation engine."""

    def estimate_pi(self, samples: int = 100_000, seed: int | None = None) -> dict[str, Any]:
        if samples <= 0:
            raise ValueError("samples must be positive")

        rng = random.Random(seed)
        inside = 0
        for _ in range(samples):
            x = rng.uniform(-1.0, 1.0)
            y = rng.uniform(-1.0, 1.0)
            if x * x + y * y <= 1.0:
                inside += 1

        estimate = 4.0 * inside / samples
        stderr = math.sqrt((estimate * (4.0 - estimate)) / samples)
        return {
            "samples": samples,
            "inside": inside,
            "pi_estimate": estimate,
            "standard_error": stderr,
            "ci95": [estimate - 1.96 * stderr, estimate + 1.96 * stderr],
        }

    def integrate(
        self,
        expression: str,
        a: float,
        b: float,
        samples: int = 100_000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if samples <= 0:
            raise ValueError("samples must be positive")
        if b < a:
            raise ValueError("integration bounds require b >= a")

        x = sp.Symbol("x")
        expr = sp.sympify(expression)
        f = sp.lambdify(x, expr, modules=["math"])

        rng = random.Random(seed)
        width = b - a
        values: list[float] = []
        for _ in range(samples):
            u = rng.uniform(a, b)
            values.append(float(f(u)))

        mean_f = sum(values) / samples
        variance_f = sum((value - mean_f) ** 2 for value in values) / (samples - 1 if samples > 1 else 1)
        estimate = width * mean_f
        stderr = width * math.sqrt(variance_f / samples)
        return {
            "expression": expression,
            "a": a,
            "b": b,
            "samples": samples,
            "estimate": estimate,
            "standard_error": stderr,
            "ci95": [estimate - 1.96 * stderr, estimate + 1.96 * stderr],
        }

    def random_walk_1d(self, steps: int = 100, trials: int = 10_000, seed: int | None = None) -> dict[str, Any]:
        if steps <= 0:
            raise ValueError("steps must be positive")
        if trials <= 0:
            raise ValueError("trials must be positive")

        rng = random.Random(seed)
        ends: list[int] = []
        for _ in range(trials):
            position = 0
            for _ in range(steps):
                position += 1 if rng.random() < 0.5 else -1
            ends.append(position)

        mean_end = sum(ends) / trials
        variance_end = sum((value - mean_end) ** 2 for value in ends) / (trials - 1 if trials > 1 else 1)
        return {
            "steps": steps,
            "trials": trials,
            "mean_terminal": mean_end,
            "variance_terminal": variance_end,
        }

    def estimate_pi_convergence(
        self,
        samples: int = 100_000,
        batch_size: int = 1_000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if samples <= 0:
            raise ValueError("samples must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        rng = random.Random(seed)
        inside = 0
        checkpoints: list[int] = []
        estimates: list[float] = []
        stderr_series: list[float] = []

        for i in range(1, samples + 1):
            x = rng.uniform(-1.0, 1.0)
            y = rng.uniform(-1.0, 1.0)
            if x * x + y * y <= 1.0:
                inside += 1

            if i % batch_size == 0 or i == samples:
                estimate = 4.0 * inside / i
                stderr = math.sqrt((estimate * (4.0 - estimate)) / i)
                checkpoints.append(i)
                estimates.append(estimate)
                stderr_series.append(stderr)

        final_estimate = estimates[-1]
        final_stderr = stderr_series[-1]
        return {
            "samples": samples,
            "batch_size": batch_size,
            "checkpoints": checkpoints,
            "estimates": estimates,
            "stderr": stderr_series,
            "pi_estimate": final_estimate,
            "standard_error": final_stderr,
            "ci95": [final_estimate - 1.96 * final_stderr, final_estimate + 1.96 * final_stderr],
        }

    def integrate_convergence(
        self,
        expression: str,
        a: float,
        b: float,
        samples: int = 100_000,
        batch_size: int = 1_000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if samples <= 0:
            raise ValueError("samples must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if b < a:
            raise ValueError("integration bounds require b >= a")

        x = sp.Symbol("x")
        expr = sp.sympify(expression)
        f = sp.lambdify(x, expr, modules=["math"])

        rng = random.Random(seed)
        width = b - a
        running_sum = 0.0
        running_sq_sum = 0.0

        checkpoints: list[int] = []
        estimates: list[float] = []
        stderr_series: list[float] = []

        for i in range(1, samples + 1):
            u = rng.uniform(a, b)
            value = float(f(u))
            running_sum += value
            running_sq_sum += value * value

            if i % batch_size == 0 or i == samples:
                mean_f = running_sum / i
                variance_f = 0.0
                if i > 1:
                    variance_f = (running_sq_sum - (running_sum * running_sum) / i) / (i - 1)
                estimate = width * mean_f
                stderr = width * math.sqrt(max(variance_f, 0.0) / i)
                checkpoints.append(i)
                estimates.append(estimate)
                stderr_series.append(stderr)

        final_estimate = estimates[-1]
        final_stderr = stderr_series[-1]
        return {
            "expression": expression,
            "a": a,
            "b": b,
            "samples": samples,
            "batch_size": batch_size,
            "checkpoints": checkpoints,
            "estimates": estimates,
            "stderr": stderr_series,
            "estimate": final_estimate,
            "standard_error": final_stderr,
            "ci95": [final_estimate - 1.96 * final_stderr, final_estimate + 1.96 * final_stderr],
        }

    def random_walk_1d_diagnostics(
        self,
        steps: int = 100,
        trials: int = 10_000,
        seed: int | None = None,
        sample_paths: int = 25,
    ) -> dict[str, Any]:
        if steps <= 0:
            raise ValueError("steps must be positive")
        if trials <= 0:
            raise ValueError("trials must be positive")
        if sample_paths < 0:
            raise ValueError("sample_paths must be non-negative")

        rng = random.Random(seed)
        terminals: list[int] = []
        sampled_paths: list[list[int]] = []

        max_paths = min(sample_paths, trials)
        for trial_index in range(trials):
            position = 0
            path = [position]
            for _ in range(steps):
                position += 1 if rng.random() < 0.5 else -1
                if trial_index < max_paths:
                    path.append(position)
            terminals.append(position)
            if trial_index < max_paths:
                sampled_paths.append(path)

        mean_terminal = sum(terminals) / trials
        variance_terminal = sum((value - mean_terminal) ** 2 for value in terminals) / (trials - 1 if trials > 1 else 1)
        rms_terminal = math.sqrt(sum(value * value for value in terminals) / trials)
        return {
            "steps": steps,
            "trials": trials,
            "mean_terminal": mean_terminal,
            "variance_terminal": variance_terminal,
            "rms_terminal": rms_terminal,
            "terminals": terminals,
            "sampled_paths": sampled_paths,
        }

    def integrate_antithetic(
        self,
        expression: str,
        a: float,
        b: float,
        pairs: int = 50_000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Integrate with antithetic variates on U~Uniform(0,1).

        Uses samples u and (1-u) transformed to [a,b], then averages each pair.
        """
        if pairs <= 0:
            raise ValueError("pairs must be positive")
        if b < a:
            raise ValueError("integration bounds require b >= a")

        x = sp.Symbol("x")
        expr = sp.sympify(expression)
        f = sp.lambdify(x, expr, modules=["math"])

        rng = random.Random(seed)
        width = b - a
        paired_values: list[float] = []
        raw_values: list[float] = []

        for _ in range(pairs):
            u = rng.random()
            x1 = a + width * u
            x2 = a + width * (1.0 - u)
            y1 = float(f(x1))
            y2 = float(f(x2))
            paired_values.append((y1 + y2) / 2.0)
            raw_values.extend([y1, y2])

        mean_paired = sum(paired_values) / pairs
        var_paired = sum((value - mean_paired) ** 2 for value in paired_values) / (pairs - 1 if pairs > 1 else 1)
        estimate = width * mean_paired
        stderr = width * math.sqrt(var_paired / pairs)

        n_raw = 2 * pairs
        mean_raw = sum(raw_values) / n_raw
        var_raw = sum((value - mean_raw) ** 2 for value in raw_values) / (n_raw - 1 if n_raw > 1 else 1)
        stderr_raw = width * math.sqrt(var_raw / n_raw)
        variance_reduction = 0.0
        if stderr_raw > 0:
            variance_reduction = 1.0 - (stderr * stderr) / (stderr_raw * stderr_raw)

        return {
            "expression": expression,
            "a": a,
            "b": b,
            "pairs": pairs,
            "samples": n_raw,
            "estimate": estimate,
            "standard_error": stderr,
            "baseline_standard_error": stderr_raw,
            "variance_reduction": variance_reduction,
            "ci95": [estimate - 1.96 * stderr, estimate + 1.96 * stderr],
        }

    def random_walk_2d_diagnostics(
        self,
        steps: int = 100,
        trials: int = 10_000,
        seed: int | None = None,
        sample_paths: int = 25,
    ) -> dict[str, Any]:
        if steps <= 0:
            raise ValueError("steps must be positive")
        if trials <= 0:
            raise ValueError("trials must be positive")
        if sample_paths < 0:
            raise ValueError("sample_paths must be non-negative")

        rng = random.Random(seed)
        terminals: list[tuple[int, int]] = []
        terminal_r2: list[int] = []
        sampled_paths: list[list[tuple[int, int]]] = []

        max_paths = min(sample_paths, trials)
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

        for trial_index in range(trials):
            x, y = 0, 0
            path = [(x, y)]
            for _ in range(steps):
                dx, dy = directions[rng.randrange(4)]
                x += dx
                y += dy
                if trial_index < max_paths:
                    path.append((x, y))
            terminals.append((x, y))
            terminal_r2.append(x * x + y * y)
            if trial_index < max_paths:
                sampled_paths.append(path)

        mean_r2 = sum(terminal_r2) / trials
        var_r2 = sum((value - mean_r2) ** 2 for value in terminal_r2) / (trials - 1 if trials > 1 else 1)
        return {
            "steps": steps,
            "trials": trials,
            "mean_terminal_r2": mean_r2,
            "variance_terminal_r2": var_r2,
            "sampled_paths": sampled_paths,
            "terminals": terminals,
        }

    def brownian_motion_1d(
        self,
        horizon: float = 1.0,
        steps: int = 500,
        paths: int = 2000,
        seed: int | None = None,
        sample_paths: int = 25,
    ) -> dict[str, Any]:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if steps <= 0:
            raise ValueError("steps must be positive")
        if paths <= 0:
            raise ValueError("paths must be positive")
        if sample_paths < 0:
            raise ValueError("sample_paths must be non-negative")

        rng = random.Random(seed)
        dt = horizon / steps
        sqrt_dt = math.sqrt(dt)
        terminals: list[float] = []
        sampled: list[list[float]] = []

        max_paths = min(sample_paths, paths)
        for path_index in range(paths):
            w = 0.0
            traj = [w]
            for _ in range(steps):
                w += rng.gauss(0.0, 1.0) * sqrt_dt
                if path_index < max_paths:
                    traj.append(w)
            terminals.append(w)
            if path_index < max_paths:
                sampled.append(traj)

        mean_terminal = sum(terminals) / paths
        var_terminal = sum((value - mean_terminal) ** 2 for value in terminals) / (paths - 1 if paths > 1 else 1)
        return {
            "horizon": horizon,
            "steps": steps,
            "paths": paths,
            "dt": dt,
            "mean_terminal": mean_terminal,
            "variance_terminal": var_terminal,
            "sampled_paths": sampled,
            "terminals": terminals,
        }

    def black_scholes_option_price_mc(
        self,
        s0: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        paths: int = 200_000,
        option_type: str = "call",
        antithetic: bool = True,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if s0 <= 0:
            raise ValueError("s0 must be positive")
        if strike <= 0:
            raise ValueError("strike must be positive")
        if maturity <= 0:
            raise ValueError("maturity must be positive")
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        if paths <= 0:
            raise ValueError("paths must be positive")

        kind = option_type.lower().strip()
        if kind not in {"call", "put"}:
            raise ValueError("option_type must be 'call' or 'put'")

        rng = random.Random(seed)
        drift = (rate - 0.5 * sigma * sigma) * maturity
        vol = sigma * math.sqrt(maturity)
        disc = math.exp(-rate * maturity)

        payoffs: list[float] = []
        if antithetic:
            pairs = paths // 2
            for _ in range(pairs):
                z = rng.gauss(0.0, 1.0)
                st_1 = s0 * math.exp(drift + vol * z)
                st_2 = s0 * math.exp(drift - vol * z)
                if kind == "call":
                    p1 = max(st_1 - strike, 0.0)
                    p2 = max(st_2 - strike, 0.0)
                else:
                    p1 = max(strike - st_1, 0.0)
                    p2 = max(strike - st_2, 0.0)
                payoffs.extend([p1, p2])
            if paths % 2 == 1:
                z = rng.gauss(0.0, 1.0)
                st = s0 * math.exp(drift + vol * z)
                payoff = max(st - strike, 0.0) if kind == "call" else max(strike - st, 0.0)
                payoffs.append(payoff)
        else:
            for _ in range(paths):
                z = rng.gauss(0.0, 1.0)
                st = s0 * math.exp(drift + vol * z)
                payoff = max(st - strike, 0.0) if kind == "call" else max(strike - st, 0.0)
                payoffs.append(payoff)

        n = len(payoffs)
        mean_payoff = sum(payoffs) / n
        variance_payoff = sum((value - mean_payoff) ** 2 for value in payoffs) / (n - 1 if n > 1 else 1)
        price = disc * mean_payoff
        stderr = disc * math.sqrt(variance_payoff / n)
        return {
            "option_type": kind,
            "s0": s0,
            "strike": strike,
            "maturity": maturity,
            "rate": rate,
            "sigma": sigma,
            "paths": n,
            "antithetic": antithetic,
            "price": price,
            "standard_error": stderr,
            "ci95": [price - 1.96 * stderr, price + 1.96 * stderr],
        }
