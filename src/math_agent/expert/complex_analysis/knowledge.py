"""Knowledge base for the Complex Analysis Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "complex_analysis": (
        "Complex analysis studies functions of complex variables, especially holomorphic "
        "functions, contour integrals, residues, conformal maps, singularities, and series expansions."
    ),
    "complex_number": ("A complex number has form z=a+bi, where a is the real part and b is the imaginary part."),
    "modulus": ("The modulus of z=a+bi is |z|=sqrt(a^2+b^2)."),
    "argument": ("The argument of a complex number is the angle it makes with the positive real axis."),
    "polar_form": ("Polar form writes z=r(cos theta+i sin theta), where r=|z| and theta=arg(z)."),
    "euler_form": ("Euler form writes z=r*e^(i*theta), using Euler's identity e^(i*theta)=cos(theta)+i*sin(theta)."),
    "conjugate": ("The conjugate of a+bi is a-bi."),
    "cauchy_riemann": ("For f(z)=u(x,y)+iv(x,y), the Cauchy-Riemann equations are u_x=v_y and u_y=-v_x."),
    "holomorphic": (
        "A function is holomorphic on a domain if it is complex differentiable at every point in that domain."
    ),
    "analytic_function": (
        "An analytic function has a convergent power series representation near each point in its domain."
    ),
    "complex_derivative": (
        "The complex derivative is stricter than the real derivative because it must be independent of approach direction."
    ),
    "contour_integral": ("A contour integral integrates a complex function along a path in the complex plane."),
    "cauchy_integral_formula": (
        "Cauchy's integral formula states integral f(z)/(z-a) dz = 2*pi*i*f(a) for holomorphic f and a inside the contour."
    ),
    "residue": ("The residue of f at a point is the coefficient of (z-a)^(-1) in the Laurent expansion."),
    "pole": (
        "A pole is an isolated singularity where a function behaves like a finite negative power of z-a."
    ),
    "singularity": ("A singularity is a point where a complex function fails to be holomorphic."),
    "removable_singularity": (
        "A removable singularity can be redefined so the function becomes holomorphic there."
    ),
    "laurent_series": (
        "A Laurent series is a power series allowing negative powers and is used near isolated singularities."
    ),
    "taylor_series": ("A Taylor series is a power series using nonnegative powers around a point."),
    "conformal_map": (
        "A conformal map preserves angles locally where the complex derivative is nonzero."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["complex_analysis", "holomorphic", "residue"],
    "modulus": ["modulus", "complex_number"],
    "argument": ["argument", "polar_form"],
    "polar_form": ["polar_form", "modulus", "argument"],
    "euler_form": ["euler_form", "polar_form"],
    "conjugate": ["conjugate"],
    "complex_multiply": ["complex_number", "polar_form"],
    "complex_divide": ["complex_number", "conjugate"],
    "complex_power": ["euler_form", "polar_form"],
    "complex_roots": ["euler_form", "polar_form"],
    "cauchy_riemann_check": ["cauchy_riemann", "holomorphic"],
    "complex_derivative": ["complex_derivative", "holomorphic"],
    "residue": ["residue", "laurent_series"],
    "pole_order": ["pole", "singularity"],
    "singularity_type": ["singularity", "removable_singularity", "pole"],
    "taylor_series": ["taylor_series", "analytic_function"],
    "laurent_series": ["laurent_series", "singularity"],
    "cauchy_integral_basic": ["cauchy_integral_formula", "contour_integral"],
    "conformal_map_derivative": ["conformal_map", "complex_derivative"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "complex_analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
