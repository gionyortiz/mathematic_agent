"""Knowledge base for the Fractal Geometry expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "fractal_geometry": "Fractal geometry studies scale-dependent structure, self-similarity, and non-integer dimensions.",
    "self_similarity": "Similarity dimension uses D = log(N) / log(r) for N copies at linear scale ratio r.",
    "cantor_set": "Cantor set similarity dimension is log(2)/log(3).",
    "sierpinski_triangle": "Sierpinski triangle similarity dimension is log(3)/log(2).",
    "koch_curve": "Koch curve similarity dimension is log(4)/log(3).",
    "menger_sponge": "Menger sponge similarity dimension is log(20)/log(3).",
    "box_counting": "Box-counting/capacity dimension estimates slope of log N(eps) vs log(1/eps).",
    "mass_radius": "Mass-radius method estimates D from slope of log M(r) vs log r.",
    "correlation_dimension": "Correlation dimension uses scaling of pair-count correlation sum C(r).",
    "multifractal": "Multifractal relation tau(q) = (q-1)D_q links Renyi dimensions and scaling exponents.",
    "hurst": "For rough 1D graph-like signals, a common relation is D = 2 - H.",
    "fbm": "Fractional Brownian style PSD exponent beta often maps to slope -(2H+1).",
    "weierstrass": "Classical Weierstrass graph estimate D = 2 + log(a)/log(b) with 0<a<1<b.",
    "scaling_measures": "Fractal measures frequently scale as M(s) ~ s^D over suitable ranges.",
    "lacunarity": "Lacunarity quantifies texture heterogeneity or gap distribution variability.",
    "mandelbrot": "Mandelbrot set uses z_{n+1}=z_n^2+c and escape-time classification from z0=0.",
    "julia": "Julia sets fix c and iterate z_{n+1}=z_n^2+c from varying initial points z0.",
    "burning_ship": "Burning Ship uses z <- (|Re z| + i|Im z|)^2 + c, producing distinct fractal morphology.",
    "escape_time": "Smooth escape-time coloring refines integer iteration counts with logarithmic correction.",
    "newton_fractal": "Newton fractals classify initial conditions by root attraction basins under Newton iteration.",
    "lyapunov": "Positive Lyapunov exponent indicates sensitive dependence and chaotic dynamics.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["fractal_geometry", "self_similarity"],
    "cantor_dimension": ["cantor_set", "self_similarity"],
    "sierpinski_dimension": ["sierpinski_triangle", "self_similarity"],
    "koch_dimension": ["koch_curve", "self_similarity"],
    "menger_dimension": ["menger_sponge", "self_similarity"],
    "similarity_dimension": ["self_similarity"],
    "scale_ratio_from_dimension": ["self_similarity"],
    "copies_from_dimension": ["self_similarity"],
    "box_counting_dimension": ["box_counting"],
    "box_counting_local_slopes": ["box_counting"],
    "mass_radius_dimension": ["mass_radius", "box_counting"],
    "capacity_dimension_two_scale": ["box_counting"],
    "correlation_dimension_pair_count": ["correlation_dimension"],
    "multifractal_tau_q": ["multifractal"],
    "hurst_to_fractal_dimension": ["hurst"],
    "fbm_psd_slope": ["fbm", "hurst"],
    "weierstrass_dimension_estimate": ["weierstrass"],
    "perimeter_scaling_ratio": ["scaling_measures"],
    "area_scaling_ratio": ["scaling_measures"],
    "coastline_resolution_length": ["scaling_measures", "box_counting"],
    "branching_fractal_nodes": ["self_similarity"],
    "lacunarity_from_counts": ["lacunarity"],
    "mandelbrot_escape": ["mandelbrot", "escape_time"],
    "julia_escape": ["julia", "escape_time"],
    "burning_ship_escape": ["burning_ship", "escape_time"],
    "escape_time_smooth": ["escape_time", "mandelbrot"],
    "newton_fractal_step": ["newton_fractal"],
    "lyapunov_logistic": ["lyapunov"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "fractal_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
