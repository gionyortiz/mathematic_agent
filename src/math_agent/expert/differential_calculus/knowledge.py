"""Knowledge base for the Differential Calculus Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "differential_calculus": (
        "Differential calculus studies rates of change and slopes of curves using derivatives."
    ),
    "derivative": (
        "The derivative measures instantaneous rate of change: f'(x)=lim_{h->0}(f(x+h)-f(x))/h."
    ),
    "second_derivative": (
        "The second derivative measures how the rate of change itself changes, often indicating concavity."
    ),
    "power_rule": (
        "The power rule states d/dx[x^n]=n*x^(n-1)."
    ),
    "product_rule": (
        "The product rule states (fg)'=f'g+fg'."
    ),
    "quotient_rule": (
        "The quotient rule states (f/g)'=(f'g-fg')/g^2."
    ),
    "chain_rule": (
        "The chain rule states d/dx[F(g(x))]=F'(g(x))*g'(x)."
    ),
    "exponential_derivative": (
        "The derivative of e^x is e^x. More generally, d/dx[a^x]=a^x ln(a)."
    ),
    "logarithmic_derivative": (
        "The derivative of ln(x) is 1/x for x>0."
    ),
    "trigonometric_derivatives": (
        "Core trig derivatives include d/dx[sin x]=cos x and d/dx[cos x]=-sin x."
    ),
    "tangent_line": (
        "The tangent line at x=a is y-f(a)=f'(a)(x-a)."
    ),
    "normal_line": (
        "The normal line is perpendicular to the tangent line and has slope -1/f'(a) when f'(a) is nonzero."
    ),
    "critical_point": (
        "Critical points occur where f'(x)=0 or where f'(x) is undefined."
    ),
    "increasing_decreasing": (
        "A function is increasing where f'(x)>0 and decreasing where f'(x)<0."
    ),
    "concavity": (
        "A function is concave up where f''(x)>0 and concave down where f''(x)<0."
    ),
    "inflection_point": (
        "Inflection points can occur where concavity changes sign, often near f''(x)=0 or undefined."
    ),
    "linearization": (
        "Linearization near x=a uses L(x)=f(a)+f'(a)(x-a)."
    ),
    "newton_method": (
        "Newton update is x_(n+1)=x_n-f(x_n)/f'(x_n)."
    ),
    "optimization": (
        "For one-variable optimization, use critical points and second-derivative or sign tests."
    ),
    "implicit_differentiation": (
        "Implicit differentiation differentiates both sides of F(x,y)=0 treating y as y(x)."
    ),
    "related_rates": (
        "Related rates connect time derivatives of linked variables via differentiation rules."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["differential_calculus", "derivative"],
    "derivative": ["derivative"],
    "second_derivative": ["second_derivative", "derivative"],
    "nth_derivative": ["derivative"],
    "power_rule": ["power_rule"],
    "product_rule": ["product_rule"],
    "quotient_rule": ["quotient_rule"],
    "chain_rule": ["chain_rule"],
    "evaluate_derivative": ["derivative"],
    "tangent_line": ["tangent_line", "derivative"],
    "normal_line": ["normal_line", "tangent_line"],
    "critical_points": ["critical_point", "derivative"],
    "increasing_check": ["increasing_decreasing", "derivative"],
    "concavity_check": ["concavity", "second_derivative"],
    "inflection_candidates": ["inflection_point", "concavity"],
    "linearization": ["linearization", "tangent_line"],
    "newton_step": ["newton_method", "derivative"],
    "optimize_quadratic": ["optimization", "critical_point"],
    "implicit_derivative": ["implicit_differentiation", "derivative"],
    "related_rate_circle": ["related_rates", "derivative"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "differential_calculus"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
