"""
expert.py – ProbabilityExpert Core
NexaQuantum Mathematical Intelligence System

Shared expert engine for the Probability + Statistics + Bayesian family.

Sub-families wired here
-----------------------
  ProbabilityExpert          – base (combinatorics, distributions, expectation)
  StatisticsExpert           – descriptive stats, hypothesis tests, regression
  BayesianExpert             – Bayes' theorem, posteriors, conjugate priors
  StochasticProcessExpert    – Markov chains, random walks, Poisson processes
  InformationTheoryExpert    – entropy, KL divergence, mutual information
"""

from __future__ import annotations

import math
import re
import statistics as _stats
from typing import Any

try:
    import sympy as sp
    from sympy import symbols, factorial, binomial, Rational, latex, simplify
    from sympy.stats import (
        Normal, Binomial as SPBinom, Poisson as SPPoisson,
        Exponential as SPExp, Uniform as SPUniform,
        E as Expectation, variance, std, P, density,
    )
    _SYMPY = True
except ImportError:
    _SYMPY = False

try:
    import numpy as np
    _NUMPY = True
except ImportError:
    _NUMPY = False


# ---------------------------------------------------------------------------
# Intent taxonomy
# ---------------------------------------------------------------------------
INTENTS = {
    "combination":    r"\b(combin\w*|choose|ncr|binomial coeff)\b|c\(\s*\d+\s*,\s*\d+\s*\)",
    "permutation":    r"\b(permut\w*|npr|arrangement)\b|p\(\s*\d+\s*,\s*\d+\s*\)",
    "expectation":    r"\b(expect\w*|mean|average)\b|e\[",
    "variance":       r"\b(variance|std|standard dev|sigma)\b",
    "distribution":   r"\b(distribut\w*|normal|gaussian|binomial|poisson|uniform|exponential|pdf|cdf|pmf)\b",
    "bayes":          r"\b(bayes|posterior|prior|likelihood|conditional|given)\b",
    "hypothesis":     r"\b(hypothesis|t-test|z-test|p-value|confidence interval|chi.square|anova)\b",
    "regression":     r"\b(regression|correlation|least squares|line of best fit|r²|r2)\b",
    "entropy":        r"\b(entropy|information|kl divergence|mutual information|bits?)\b",
    "markov":         r"\b(markov|transition matrix|steady.state|random walk|poisson process)\b",
    "descriptive":    r"\b(median|mode|range|quartile|percentile|iqr|skew|kurtosis)\b",
    "probability":    r"\b(probabilit\w*|chance|likelihood|pr\()\b",
}


def _detect_intent(query: str) -> str:
    q = query.lower()
    for intent, pattern in INTENTS.items():
        if re.search(pattern, q, re.I):
            return intent
    return "probability"


def _extract_numbers(query: str) -> list[float]:
    return [float(n) for n in re.findall(r'-?\d+\.?\d*(?:/\d+)?', query)
            if '/' not in n or True]


def _parse_fraction(s: str) -> float:
    """Convert '3/4' or '0.75' or '75%' to a float."""
    s = s.strip()
    if '%' in s:
        return float(s.replace('%', '')) / 100
    if '/' in s:
        a, b = s.split('/')
        return float(a) / float(b)
    return float(s)


def _extract_dataset(query: str) -> list[float]:
    """Pull a comma/space-separated list of numbers from the query."""
    m = re.search(r'\{([0-9,\s\.\-]+)\}|\[([0-9,\s\.\-]+)\]', query)
    if m:
        raw = m.group(1) or m.group(2)
        return [float(x) for x in re.findall(r'-?\d+\.?\d*', raw)]
    return []


# ---------------------------------------------------------------------------
# Base ProbabilityExpert
# ---------------------------------------------------------------------------

class ProbabilityExpert:
    DOMAIN = "probability"
    DESCRIPTION = "Probability theory: combinatorics, distributions, expectation, variance."

    # ------------------------------------------------------------------
    def parse(self, query: str) -> dict:
        intent  = _detect_intent(query)
        numbers = _extract_numbers(query)
        dataset = _extract_dataset(query)

        # Distribution name
        dist_m = re.search(
            r'\b(normal|gaussian|binomial|poisson|uniform|exponential|'
            r'geometric|hypergeometric|beta|gamma|chi.square|t-dist)\b',
            query, re.I,
        )
        dist = dist_m.group(1).lower().replace('-', '_') if dist_m else None

        # Event probabilities like P(A)=0.3
        probs = re.findall(r'[Pp]\s*\(\s*\w+\s*\)\s*=?\s*([\d./%]+)', query)
        parsed_probs = []
        for p in probs:
            try:
                parsed_probs.append(_parse_fraction(p))
            except ValueError:
                pass

        return {
            "intent":       intent,
            "numbers":      numbers,
            "dataset":      dataset,
            "distribution": dist,
            "probabilities": parsed_probs,
            "raw_query":    query,
        }

    # ------------------------------------------------------------------
    def solve(self, parsed: dict) -> dict:  # noqa: C901
        intent  = parsed["intent"]
        numbers = parsed["numbers"]
        dataset = parsed["dataset"]
        dist    = parsed.get("distribution")
        probs   = parsed.get("probabilities", [])
        result: dict = {"intent": intent}

        try:
            # ---- Combination nCr ----------------------------------------
            if intent == "combination":
                if len(numbers) >= 2:
                    n, r = int(numbers[0]), int(numbers[1])
                    val = math.comb(n, r)
                    result.update({"result": val,
                                   "latex": f"\\binom{{{n}}}{{{r}}} = {val}",
                                   "n": n, "r": r})
                else:
                    result["error"] = "Need n and r for C(n, r)."

            # ---- Permutation nPr ----------------------------------------
            elif intent == "permutation":
                if len(numbers) >= 2:
                    n, r = int(numbers[0]), int(numbers[1])
                    val  = math.perm(n, r)
                    result.update({"result": val,
                                   "latex": f"P({n},{r}) = {val}",
                                   "n": n, "r": r})
                else:
                    result["error"] = "Need n and r for P(n, r)."

            # ---- Probability (basic rules) --------------------------------
            elif intent == "probability":
                if probs:
                    # Union P(A ∪ B) = P(A) + P(B) − P(A ∩ B)
                    if len(probs) >= 2:
                        pA, pB = probs[0], probs[1]
                        pAB    = probs[2] if len(probs) > 2 else pA * pB  # independence assumption
                        union  = pA + pB - pAB
                        result.update({
                            "result": min(1.0, union),
                            "P_A": pA, "P_B": pB, "P_AB": pAB,
                            "P_union": min(1.0, union),
                            "latex": f"P(A \\cup B) = {pA}+{pB}-{pAB} = {union:.6g}",
                        })
                    else:
                        result.update({"result": probs[0],
                                       "latex": f"P = {probs[0]}"})
                elif numbers:
                    p = numbers[0]
                    result.update({"result": p,
                                   "complement": 1 - p,
                                   "latex": f"P = {p},\\quad P^c = {1-p:.6g}"})
                else:
                    result["error"] = "Provide probability values."

            # ---- Expectation ---------------------------------------------
            elif intent == "expectation":
                if dataset:
                    mu = sum(dataset) / len(dataset)
                    result.update({"result": mu,
                                   "latex": f"E[X] = \\bar{{x}} = {mu:.6g}",
                                   "n": len(dataset)})
                elif dist == "binomial" and len(numbers) >= 2:
                    n, p = int(numbers[0]), numbers[1]
                    if p > 1:
                        p = p / 100.0
                    result.update({"result": n * p,
                                   "latex": f"E[X] = np = {n*p:.6g}"})
                elif dist == "poisson" and numbers:
                    lam = numbers[-1]
                    result.update({"result": lam,
                                   "latex": f"E[X] = \\lambda = {lam}"})
                elif dist in ("normal", "gaussian") and len(numbers) >= 1:
                    mu = numbers[0]
                    result.update({"result": mu,
                                   "latex": f"E[X] = \\mu = {mu}"})
                else:
                    result["error"] = "Provide dataset or distribution parameters."

            # ---- Variance / Std dev --------------------------------------
            elif intent == "variance":
                if dataset:
                    mu   = sum(dataset) / len(dataset)
                    var  = sum((x - mu) ** 2 for x in dataset) / len(dataset)
                    std_ = math.sqrt(var)
                    result.update({"result": var,
                                   "std": std_,
                                   "mean": mu,
                                   "latex": f"\\sigma^2 = {var:.6g},\\quad \\sigma = {std_:.6g}"})
                elif dist == "binomial" and len(numbers) >= 2:
                    n, p = int(numbers[0]), numbers[1]
                    var  = n * p * (1 - p)
                    result.update({"result": var,
                                   "latex": f"\\sigma^2 = np(1-p) = {var:.6g}"})
                elif dist == "poisson" and numbers:
                    lam = numbers[0]
                    result.update({"result": lam,
                                   "latex": f"\\sigma^2 = \\lambda = {lam}"})
                else:
                    result["error"] = "Provide dataset or distribution parameters."

            # ---- Distribution PDF/CDF ------------------------------------
            elif intent == "distribution":
                if dist in ("normal", "gaussian") and len(numbers) >= 3:
                    mu, sigma, x_val = numbers[0], numbers[1], numbers[2]
                    z    = (x_val - mu) / sigma
                    pdf  = math.exp(-0.5 * z ** 2) / (sigma * math.sqrt(2 * math.pi))
                    cdf  = 0.5 * (1 + math.erf(z / math.sqrt(2)))
                    result.update({
                        "result": {"pdf": pdf, "cdf": cdf, "z": z},
                        "pdf": pdf, "cdf": cdf, "z_score": z,
                        "latex": f"f(x={x_val}) = {pdf:.6g},\\quad F(x={x_val}) = {cdf:.6g}",
                    })
                elif dist == "binomial" and len(numbers) >= 3:
                    n, p, k = int(numbers[0]), numbers[1], int(numbers[2])
                    pmf = math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))
                    result.update({
                        "result": pmf,
                        "pmf": pmf,
                        "latex": f"P(X={k}) = \\binom{{{n}}}{{{k}}}p^{k}(1-p)^{{{n-k}}} = {pmf:.6g}",
                    })
                elif dist == "poisson" and len(numbers) >= 2:
                    lam, k = numbers[0], int(numbers[1])
                    pmf = (math.exp(-lam) * lam ** k) / math.factorial(k)
                    result.update({
                        "result": pmf,
                        "pmf": pmf,
                        "latex": f"P(X={k}) = \\frac{{e^{{-\\lambda}}\\lambda^k}}{{k!}} = {pmf:.6g}",
                    })
                elif dist in ("exponential",) and len(numbers) >= 2:
                    lam, x_val = numbers[0], numbers[1]
                    pdf = lam * math.exp(-lam * x_val)
                    cdf = 1 - math.exp(-lam * x_val)
                    result.update({
                        "result": {"pdf": pdf, "cdf": cdf},
                        "latex": f"f(x={x_val}) = {pdf:.6g},\\quad F(x={x_val}) = {cdf:.6g}",
                    })
                else:
                    result["error"] = f"Distribution '{dist}' needs more parameters."

            # ---- Bayes (delegated to BayesianExpert.solve) ---------------
            elif intent == "bayes":
                if len(probs) >= 3:
                    pA, pB_given_A, pB = probs[0], probs[1], probs[2]
                    pA_given_B = (pB_given_A * pA) / (pB + 1e-300)
                    result.update({
                        "result": pA_given_B,
                        "posterior": pA_given_B,
                        "prior": pA,
                        "likelihood": pB_given_A,
                        "marginal": pB,
                        "latex": (
                            f"P(A|B) = \\frac{{P(B|A)P(A)}}{{P(B)}} = "
                            f"\\frac{{{pB_given_A}\\times{pA}}}{{{pB}}} = {pA_given_B:.6g}"
                        ),
                    })
                else:
                    result["error"] = "Need P(A), P(B|A), P(B) for Bayes' theorem."

            # ---- Descriptive stats ---------------------------------------
            elif intent == "descriptive":
                if dataset:
                    s = sorted(dataset)
                    n = len(s)
                    mu   = sum(s) / n
                    med  = s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2
                    mode_val = max(set(s), key=s.count)
                    rng  = s[-1] - s[0]
                    var  = sum((x-mu)**2 for x in s) / n
                    std_ = math.sqrt(var)
                    q1   = s[n//4]
                    q3   = s[3*n//4]
                    result.update({
                        "result": {
                            "mean": mu, "median": med, "mode": mode_val,
                            "range": rng, "std": std_, "variance": var,
                            "q1": q1, "q3": q3, "iqr": q3-q1,
                        },
                        "latex": f"\\bar{{x}}={mu:.4g},\\;s={std_:.4g},\\;med={med:.4g}",
                    })
                else:
                    result["error"] = "Provide dataset as {x1, x2, ...} or [x1, x2, ...]."

            # ---- Entropy -------------------------------------------------
            elif intent == "entropy":
                if probs:
                    probs_clean = [p for p in probs if 0 < p <= 1]
                    if probs_clean:
                        H = -sum(p * math.log2(p) for p in probs_clean)
                        result.update({
                            "result": H,
                            "latex": f"H = -{'+'.join(f'{p:.3g}\\log_2({p:.3g})' for p in probs_clean)} = {H:.6g}\\text{{ bits}}",
                        })
                    else:
                        result["error"] = "Probabilities must be in (0, 1]."
                else:
                    result["error"] = "Provide probability values for entropy calculation."

            # ---- Regression (simple linear) ------------------------------
            elif intent == "regression":
                if len(dataset) >= 4 and len(dataset) % 2 == 0:
                    mid = len(dataset) // 2
                    xs  = dataset[:mid]
                    ys  = dataset[mid:]
                    n   = len(xs)
                    x_bar = sum(xs) / n
                    y_bar = sum(ys) / n
                    Sxy = sum((xi - x_bar) * (yi - y_bar) for xi, yi in zip(xs, ys))
                    Sxx = sum((xi - x_bar) ** 2 for xi in xs)
                    b1  = Sxy / (Sxx + 1e-300)
                    b0  = y_bar - b1 * x_bar
                    # R²
                    ss_res = sum((yi - (b0 + b1*xi))**2 for xi,yi in zip(xs, ys))
                    ss_tot = sum((yi - y_bar)**2 for yi in ys)
                    r2  = 1 - ss_res / (ss_tot + 1e-300)
                    result.update({
                        "result": {"slope": b1, "intercept": b0, "r_squared": r2},
                        "slope": b1, "intercept": b0, "r_squared": r2,
                        "latex": f"y = {b1:.4g}x + {b0:.4g},\\quad R^2 = {r2:.4g}",
                    })
                else:
                    result["error"] = "Provide paired dataset: [x values, y values] same size."

            # ---- Hypothesis (z-test, t-test summary) ---------------------
            elif intent == "hypothesis":
                if len(numbers) >= 3:
                    x_bar, mu0, sigma = numbers[0], numbers[1], numbers[2]
                    n_samp = int(numbers[3]) if len(numbers) > 3 else 30
                    z      = (x_bar - mu0) / (sigma / math.sqrt(n_samp))
                    # Approximate two-tailed p-value from z
                    p_val  = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
                    result.update({
                        "result": {"z_stat": z, "p_value": p_val},
                        "z_stat": z, "p_value": p_val,
                        "reject_H0_at_5pct": p_val < 0.05,
                        "latex": f"z = {z:.4g},\\quad p = {p_val:.4g}",
                    })
                else:
                    result["error"] = "Need x̄, μ₀, σ (and optionally n) for z-test."

            # ---- Markov chain -------------------------------------------
            elif intent == "markov":
                result["result"] = (
                    "Markov chain query detected. Provide a transition matrix "
                    "as [[p00, p01], [p10, p11]] for steady-state computation."
                )
                if _NUMPY and len(numbers) == 4:
                    P_mat = np.array([[numbers[0], numbers[1]],
                                      [numbers[2], numbers[3]]])
                    # Steady-state: πP = π, π1=1
                    vals, vecs = np.linalg.eig(P_mat.T)
                    idx = np.argmin(np.abs(vals - 1))
                    pi  = np.real(vecs[:, idx])
                    pi  = pi / pi.sum()
                    result.update({"result": pi.tolist(),
                                   "steady_state": pi.tolist(),
                                   "latex": f"\\pi = {list(round(v,4) for v in pi.tolist())}"})

            else:
                result["result"] = "Recognised as probability query — provide parameters."

        except Exception as exc:
            result["error"] = str(exc)

        return result

    # ------------------------------------------------------------------
    def verify(self, solution: dict) -> bool:
        if "error" in solution or "result" not in solution:
            return False
        intent = solution.get("intent")
        res    = solution.get("result")

        if intent == "probability":
            if isinstance(res, (int, float)):
                return 0.0 <= res <= 1.0
        if intent in ("combination", "permutation"):
            return isinstance(res, int) and res >= 0
        if intent == "variance":
            return isinstance(res, (int, float)) and res >= 0
        if intent == "entropy":
            return isinstance(res, (int, float)) and res >= 0
        return True

    # ------------------------------------------------------------------
    def explain(self, solution: dict) -> str:
        if "error" in solution:
            return f"⚠ Could not solve: {solution['error']}"

        intent = solution.get("intent", "compute")
        res    = solution.get("result", "?")
        lx     = solution.get("latex", str(res))
        lines: list[str] = []

        if intent == "combination":
            n, r = solution.get("n", "?"), solution.get("r", "?")
            lines = [
                f"**Combination**  C({n}, {r})",
                f"  Formula: n! / (r! (n-r)!)",
                f"  Result:  {res}",
                f"  LaTeX:   ${lx}$",
            ]
        elif intent == "permutation":
            n, r = solution.get("n", "?"), solution.get("r", "?")
            lines = [
                f"**Permutation**  P({n}, {r})",
                f"  Formula: n! / (n-r)!",
                f"  Result:  {res}",
            ]
        elif intent == "probability":
            lines = [
                "**Probability**",
                f"  P = {res}",
                f"  LaTeX: ${lx}$",
            ]
            if "complement" in solution:
                lines.append(f"  Complement: P(Aᶜ) = {solution['complement']:.6g}")
        elif intent == "expectation":
            lines = [
                f"**Expected Value**  E[X] = {res:.6g}",
                f"  LaTeX: ${lx}$",
            ]
        elif intent == "variance":
            lines = [
                f"**Variance**  σ² = {res:.6g}",
                f"  Std Dev:  σ = {solution.get('std', math.sqrt(res)):.6g}",
                f"  LaTeX: ${lx}$",
            ]
        elif intent == "distribution":
            pdf  = solution.get("pdf") or solution.get("pmf")
            cdf  = solution.get("cdf")
            lines = ["**Distribution Evaluation**"]
            if pdf  is not None: lines.append(f"  PDF/PMF = {pdf:.6g}")
            if cdf  is not None: lines.append(f"  CDF     = {cdf:.6g}")
            if "z_score" in solution: lines.append(f"  Z-score = {solution['z_score']:.4g}")
            lines.append(f"  LaTeX: ${lx}$")
        elif intent == "bayes":
            lines = [
                "**Bayes' Theorem**",
                f"  P(A|B) = P(B|A)·P(A) / P(B)",
                f"  Posterior P(A|B) = {res:.6g}",
                f"  LaTeX: ${lx}$",
            ]
        elif intent == "descriptive":
            if isinstance(res, dict):
                lines = [
                    "**Descriptive Statistics**",
                    f"  Mean:    {res.get('mean',  '?'):.4g}",
                    f"  Median:  {res.get('median','?'):.4g}",
                    f"  Mode:    {res.get('mode',  '?')}",
                    f"  Std Dev: {res.get('std',   '?'):.4g}",
                    f"  IQR:     {res.get('iqr',   '?'):.4g}",
                ]
        elif intent == "entropy":
            lines = [
                f"**Shannon Entropy**  H = {res:.6g} bits",
                "  Formula: H = −∑ pᵢ log₂(pᵢ)",
                f"  LaTeX: ${lx}$",
            ]
        elif intent == "regression":
            if isinstance(res, dict):
                lines = [
                    "**Simple Linear Regression**",
                    f"  ŷ = {res.get('slope',0):.4g} x + {res.get('intercept',0):.4g}",
                    f"  R² = {res.get('r_squared',0):.4g}",
                    f"  LaTeX: ${lx}$",
                ]
        elif intent == "hypothesis":
            if isinstance(res, dict):
                lines = [
                    "**Hypothesis Test (Z-test)**",
                    f"  z-statistic = {res.get('z_stat',0):.4g}",
                    f"  p-value     = {res.get('p_value',1):.4g}",
                    f"  Reject H₀ at 5%: {solution.get('reject_H0_at_5pct', False)}",
                ]
        else:
            lines = [f"**Result ({intent}):** {res}"]

        return "\n".join(lines)

    # ------------------------------------------------------------------
    def run(self, query: str) -> dict:
        parsed      = self.parse(query)
        solution    = self.solve(parsed)
        verified    = self.verify(solution)
        explanation = self.explain(solution)
        return {
            "domain": self.DOMAIN, "query": query,
            "parsed": parsed, "solution": solution,
            "verified": verified, "explanation": explanation,
        }


# ---------------------------------------------------------------------------
# Sub-family specialisations
# ---------------------------------------------------------------------------

class StatisticsExpert(ProbabilityExpert):
    DOMAIN = "statistics"
    DESCRIPTION = "Descriptive and inferential statistics, hypothesis testing, regression, ANOVA."

    def parse(self, query: str) -> dict:
        p = super().parse(query)
        if p["intent"] not in ("descriptive", "hypothesis", "regression", "variance"):
            p["intent"] = "descriptive"
        return p


class BayesianExpert(ProbabilityExpert):
    DOMAIN = "bayesian_inference"
    DESCRIPTION = ("Bayes' theorem, conjugate priors, posterior distributions, "
                   "MCMC concepts, credible intervals.")

    def parse(self, query: str) -> dict:
        p = super().parse(query)
        p["intent"] = "bayes"
        return p

    def explain(self, solution: dict) -> str:
        base = super().explain(solution)
        return (base +
                "\n  [Bayesian context: posterior ∝ likelihood × prior; "
                "normalise over all hypotheses.]")


class StochasticProcessExpert(ProbabilityExpert):
    DOMAIN = "stochastic_processes"
    DESCRIPTION = ("Markov chains, random walks, Brownian motion, "
                   "Poisson processes, birth-death chains.")

    def parse(self, query: str) -> dict:
        p = super().parse(query)
        p["intent"] = "markov"
        return p


class InformationTheoryExpert(ProbabilityExpert):
    DOMAIN = "information_theory"
    DESCRIPTION = ("Shannon entropy, KL divergence, mutual information, "
                   "channel capacity, data compression bounds.")

    def parse(self, query: str) -> dict:
        p = super().parse(query)
        p["intent"] = "entropy"
        return p

    def solve(self, parsed: dict) -> dict:
        sol = super().solve(parsed)
        # Add KL divergence if two probability distributions provided
        nums = parsed.get("numbers", [])
        # If even number of probs: treat first half as P, second as Q
        if len(nums) >= 4 and len(nums) % 2 == 0:
            mid = len(nums) // 2
            P_dist = nums[:mid]
            Q_dist = nums[mid:]
            try:
                kl = sum(
                    p * math.log2(p / q)
                    for p, q in zip(P_dist, Q_dist)
                    if p > 0 and q > 0
                )
                sol["kl_divergence"] = kl
                sol["kl_latex"] = f"D_{{KL}}(P\\|Q) = {kl:.6g}\\text{{ bits}}"
            except Exception:
                pass
        return sol
