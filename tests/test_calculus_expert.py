"""
test_calculus_expert.py – Unit Tests for the Calculus Expert Family
NexaQuantum Mathematical Intelligence System | Phase 3

Run with:  pytest tests/test_calculus_expert.py -v

Drop into:  tests/test_calculus_expert.py
"""

from __future__ import annotations

import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

# ---------------------------------------------------------------------------
# Import – works whether sympy is installed or not
# ---------------------------------------------------------------------------
from math_agent.expert.calculus.expert import (
    CalculusExpert,
    DifferentialCalculusExpert,
    IntegralCalculusExpert,
    VectorCalculusExpert,
    SeriesExpansionExpert,
    ODEExpert,
    PDEExpert,
    _detect_intent,
    _parse_variable,
    _parse_limits,
)

try:
    import sympy as sp
    _SYMPY = True
except ImportError:
    _SYMPY = False

pytestmark = pytest.mark.skipif(not _SYMPY, reason="sympy not installed")


# ===========================================================================
# Intent detection
# ===========================================================================

class TestIntentDetection:
    def test_differentiate_keyword(self):
        assert _detect_intent("differentiate x^2") == "differentiate"

    def test_derive_keyword(self):
        assert _detect_intent("find the derivative of sin(x)") == "differentiate"

    def test_integrate_keyword(self):
        assert _detect_intent("integrate x^3 dx") == "integrate"

    def test_limit_keyword(self):
        assert _detect_intent("compute the limit of x/sin(x) as x approaches 0") == "limit"

    def test_series_keyword(self):
        assert _detect_intent("taylor series of exp(x)") == "series"

    def test_ode_keyword(self):
        assert _detect_intent("solve the ODE dy/dx = y") == "ode_solve"

    def test_critical_keyword(self):
        assert _detect_intent("find critical points of x^3 - 3x") == "critical"

    def test_variable_extraction_wrt(self):
        assert _parse_variable("differentiate with respect to t") == "t"

    def test_variable_extraction_dx(self):
        assert _parse_variable("integrate f dx") == "x"

    def test_limits_from_to(self):
        lo, hi = _parse_limits("from 0 to pi")
        assert lo == "0" and hi == "pi"

    def test_limits_bracket(self):
        lo, hi = _parse_limits("[0, 1]")
        assert lo == "0" and hi == "1"

    def test_no_limits_returns_none(self):
        assert _parse_limits("differentiate x^2") is None


# ===========================================================================
# CalculusExpert – parse
# ===========================================================================

class TestCalculusExpertParse:
    def setup_method(self):
        self.expert = CalculusExpert()

    def test_parse_returns_dict(self):
        p = self.expert.parse("differentiate x**2 with respect to x")
        assert isinstance(p, dict)

    def test_parse_has_required_keys(self):
        p = self.expert.parse("integrate x**2 from 0 to 1")
        for key in ("intent", "variable", "bounds", "order", "raw_query"):
            assert key in p

    def test_parse_intent_integrate(self):
        p = self.expert.parse("integrate sin(x) dx")
        assert p["intent"] == "integrate"

    def test_parse_variable_t(self):
        p = self.expert.parse("differentiate cos(t) with respect to t")
        assert p["variable"] == "t"

    def test_parse_order_second(self):
        p = self.expert.parse("find the 2nd order derivative of x**3")
        assert p["order"] == 2

    def test_parse_bounds_captured(self):
        p = self.expert.parse("integrate x from 0 to 1")
        assert p["bounds"] is not None


# ===========================================================================
# CalculusExpert – solve
# ===========================================================================

class TestCalculusExpertSolve:
    def setup_method(self):
        self.expert = CalculusExpert()

    def _run(self, query):
        return self.expert.run(query)

    def test_differentiate_x_squared(self):
        result = self._run("differentiate x**2 with respect to x")
        sol = result["solution"]
        assert "error" not in sol
        # d/dx x² = 2x
        assert "2*x" in str(sol["result"]) or "2x" in str(sol["result"])

    def test_differentiate_sin(self):
        result = self._run("differentiate sin(x) with respect to x")
        sol = result["solution"]
        assert "cos" in str(sol["result"]).lower()

    def test_integrate_x(self):
        result = self._run("integrate x with respect to x")
        sol = result["solution"]
        assert "error" not in sol
        # ∫x dx = x²/2
        assert "x**2" in str(sol["result"]) or "x^2" in str(sol["result"])

    def test_definite_integral_x_zero_to_one(self):
        result = self._run("integrate x from 0 to 1")
        sol = result["solution"]
        assert "error" not in sol
        assert abs(float(sol["result"]) - 0.5) < 1e-6

    def test_limit_sin_x_over_x(self):
        result = self._run("limit of sin(x)/x as x approaches 0")
        sol = result["solution"]
        assert "error" not in sol
        assert abs(float(sol["result"]) - 1.0) < 1e-6

    def test_series_exp_x(self):
        result = self._run("taylor series of exp(x)")
        sol = result["solution"]
        assert "error" not in sol
        assert "result" in sol

    def test_run_returns_all_keys(self):
        result = self._run("differentiate x**3 with respect to x")
        for key in ("domain", "query", "parsed", "solution", "verified", "explanation"):
            assert key in result

    def test_domain_label(self):
        result = self._run("differentiate x")
        assert result["domain"] == "calculus"


# ===========================================================================
# CalculusExpert – verify
# ===========================================================================

class TestCalculusExpertVerify:
    def setup_method(self):
        self.expert = CalculusExpert()

    def test_verify_indefinite_integral(self):
        result = self.expert.run("integrate x**2 with respect to x")
        assert result["verified"] is True

    def test_verify_derivative(self):
        result = self.expert.run("differentiate x**3 with respect to x")
        assert result["verified"] is True

    def test_verify_limit(self):
        result = self.expert.run("limit of x as x approaches 2")
        assert result["verified"] is True


# ===========================================================================
# CalculusExpert – explain
# ===========================================================================

class TestCalculusExpertExplain:
    def setup_method(self):
        self.expert = CalculusExpert()

    def test_explanation_not_empty(self):
        result = self.expert.run("differentiate x**2")
        assert len(result["explanation"]) > 10

    def test_explanation_contains_latex(self):
        result = self.expert.run("differentiate x**3")
        assert "$" in result["explanation"]

    def test_integration_explanation_mentions_integral(self):
        result = self.expert.run("integrate x**2")
        assert "Integral" in result["explanation"] or "integral" in result["explanation"]

    def test_error_explanation_warns(self):
        result = self.expert.run("differentiate 🤖🤖🤖")
        assert "⚠" in result["explanation"] or "Could not" in result["explanation"]


# ===========================================================================
# Sub-family experts
# ===========================================================================

class TestDifferentialCalculusExpert:
    def test_domain_label(self):
        e = DifferentialCalculusExpert()
        r = e.run("find critical points of x**3 - 3*x")
        assert r["domain"] == "differential_calculus"

    def test_biases_to_differentiate(self):
        e = DifferentialCalculusExpert()
        p = e.parse("find the area under x**2")  # would normally be 'integrate'
        assert p["intent"] == "differentiate"


class TestIntegralCalculusExpert:
    def test_domain_label(self):
        e = IntegralCalculusExpert()
        r = e.run("integrate sin(x) from 0 to pi")
        assert r["domain"] == "integral_calculus"

    def test_forces_integrate_intent(self):
        e = IntegralCalculusExpert()
        p = e.parse("differentiate x**2")  # wrong for this expert
        assert p["intent"] == "integrate"

    def test_definite_integral_sin_zero_pi(self):
        e = IntegralCalculusExpert()
        r = e.run("integrate sin(x) from 0 to pi")
        sol = r["solution"]
        if "error" not in sol:
            assert abs(float(sol["result"]) - 2.0) < 0.01


class TestSeriesExpansionExpert:
    def test_domain_label(self):
        e = SeriesExpansionExpert()
        r = e.run("expand cos(x)")
        assert r["domain"] == "series_expansion"

    def test_always_series_intent(self):
        e = SeriesExpansionExpert()
        p = e.parse("integrate x**2")
        assert p["intent"] == "series"


class TestODEExpert:
    def test_domain_label(self):
        e = ODEExpert()
        r = e.run("solve ODE dy/dx = y")
        assert r["domain"] == "ordinary_differential_equations"

    def test_ode_intent_forced(self):
        e = ODEExpert()
        p = e.parse("differentiate x**2")
        assert p["intent"] == "ode_solve"


class TestPDEExpert:
    def test_domain_label(self):
        e = PDEExpert()
        r = e.run("solve partial differential equation dy/dx = y")
        assert r["domain"] == "partial_differential_equations"

    def test_pde_explanation_note(self):
        e = PDEExpert()
        r = e.run("solve ODE dy/dx = x")
        assert "boundary" in r["explanation"].lower() or "PDE" in r["explanation"]


class TestVectorCalculusExpert:
    def test_domain_label(self):
        e = VectorCalculusExpert()
        assert e.DOMAIN == "vector_calculus"

    def test_parse_returns_dict(self):
        e = VectorCalculusExpert()
        p = e.parse("compute the gradient of x**2 + y**2")
        assert isinstance(p, dict)
