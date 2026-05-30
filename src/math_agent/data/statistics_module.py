"""Statistics: descriptive stats, regression, hypothesis testing, curve fitting."""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np
from scipy import optimize, stats


class Statistics:
    """Data analysis and inference."""

    def describe(self, data: Sequence[float]) -> Dict[str, float]:
        arr = np.array(data, dtype=float)
        return {
            "count": int(arr.size),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "variance": float(arr.var(ddof=1)) if arr.size > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    def linear_regression(
        self, x: Sequence[float], y: Sequence[float]
    ) -> Dict[str, float]:
        """Least-squares line y = slope*x + intercept (critical for trajectory fits)."""
        result = stats.linregress(x, y)
        return {
            "slope": float(result.slope),
            "intercept": float(result.intercept),
            "r_squared": float(result.rvalue ** 2),
            "p_value": float(result.pvalue),
            "std_err": float(result.stderr),
        }

    def t_test(
        self, sample1: Sequence[float], sample2: Sequence[float]
    ) -> Dict[str, float]:
        """Independent two-sample t-test."""
        statistic, p_value = stats.ttest_ind(sample1, sample2)
        return {"t_statistic": float(statistic), "p_value": float(p_value)}

    def curve_fit(
        self,
        model: Callable[..., float],
        x: Sequence[float],
        y: Sequence[float],
        initial_guess: Sequence[float] | None = None,
    ) -> List[float]:
        """Fit arbitrary model parameters to data via non-linear least squares."""
        params, _ = optimize.curve_fit(
            model, np.array(x, dtype=float), np.array(y, dtype=float), p0=initial_guess
        )
        return params.tolist()
