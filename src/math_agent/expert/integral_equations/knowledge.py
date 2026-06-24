"""Knowledge base for the Integral Equations Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "integral_equations": (
        "Integral equations are equations in which an unknown function appears under an integral sign, "
        "often together with a known forcing term and kernel."
    ),
    "kernel": (
        "The kernel K(x,t) determines how the unknown function is weighted inside the integral operator."
    ),
    "fredholm_integral_equation": (
        "A Fredholm integral equation has fixed integration limits, commonly over a fixed interval [a,b]."
    ),
    "volterra_integral_equation": (
        "A Volterra integral equation has at least one variable integration limit, such as an upper limit x."
    ),
    "first_kind_equation": (
        "A first-kind integral equation usually has the unknown function only under the integral sign."
    ),
    "second_kind_equation": (
        "A second-kind integral equation usually has the unknown function both outside and inside the integral, such as u=f+lambda*K u."
    ),
    "fredholm_second_kind": (
        "A Fredholm second-kind equation has form u(x)=f(x)+lambda integral_a^b K(x,t)u(t)dt."
    ),
    "fredholm_first_kind": (
        "A Fredholm first-kind equation has form integral_a^b K(x,t)u(t)dt=g(x)."
    ),
    "volterra_second_kind": (
        "A Volterra second-kind equation has form u(x)=f(x)+lambda integral_a^x K(x,t)u(t)dt."
    ),
    "neumann_series": (
        "The Neumann series solves u=f+lambda*K u as u=sum_{n>=0}(lambda*K)^n f when the series converges."
    ),
    "successive_approximation": (
        "Successive approximation iterates u_{n+1}=f+lambda*K u_n, often starting from u_0=f."
    ),
    "resolvent_kernel": (
        "A resolvent kernel represents the inverse effect of I-lambda*K when the inverse exists."
    ),
    "fredholm_alternative": (
        "The Fredholm alternative says that for compact operators, either I-lambda*K is invertible or the homogeneous equation has nontrivial solutions."
    ),
    "hilbert_schmidt_operator": (
        "A Hilbert-Schmidt integral operator has square-integrable kernel, with norm based on integral integral |K(x,t)|^2 dx dt."
    ),
    "degenerate_kernel": (
        "A degenerate kernel is finite-rank or separable, often expressible as a finite sum of products a_i(x)b_i(t)."
    ),
    "nystrom_method": (
        "The Nystrom method discretizes an integral equation using quadrature points and weights."
    ),
    "collocation_method": (
        "A collocation method enforces the integral equation at selected sample points."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["integral_equations", "fredholm_integral_equation", "volterra_integral_equation"],
    "classify_equation": ["fredholm_integral_equation", "volterra_integral_equation", "first_kind_equation", "second_kind_equation"],
    "quadrature_integral": ["nystrom_method"],
    "operator_apply": ["kernel", "nystrom_method"],
    "fredholm_first_kind_residual": ["fredholm_first_kind"],
    "fredholm_second_kind_residual": ["fredholm_second_kind"],
    "fredholm_second_kind_solve": ["fredholm_second_kind", "nystrom_method"],
    "volterra_triangle_check": ["volterra_integral_equation"],
    "volterra_forward_solve": ["volterra_second_kind"],
    "neumann_convergence_check": ["neumann_series"],
    "neumann_error_bound": ["neumann_series"],
    "successive_approximation_first": ["successive_approximation", "neumann_series"],
    "collocation_matrix_second_kind": ["collocation_method", "fredholm_second_kind"],
    "fredholm_determinant_discrete": ["fredholm_alternative", "fredholm_second_kind"],
    "hilbert_schmidt_norm": ["hilbert_schmidt_operator"],
    "kernel_symmetry_check": ["kernel"],
    "degenerate_kernel_rank": ["degenerate_kernel"],
    "fredholm_alternative_scalar": ["fredholm_alternative"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "integral_equations"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
