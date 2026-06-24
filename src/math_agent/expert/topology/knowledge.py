"""Knowledge base for the Topology expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "topology": (
        "Topology studies properties of spaces preserved under continuous deformations such as stretching and bending, "
        "without tearing or gluing."
    ),
    "euler_characteristic": (
        "The Euler characteristic chi = V - E + F is a topological invariant. "
        "For a convex polyhedron, chi = 2. More generally chi = sum_i (-1)^i * rank(H_i)."
    ),
    "genus": (
        "The genus of a closed orientable surface is the number of handles. "
        "A sphere has genus 0, a torus has genus 1."
    ),
    "euler_genus_relation": (
        "For a closed orientable surface of genus g, chi = 2 - 2g."
    ),
    "betti_numbers": (
        "Betti numbers b_k count the rank of the k-th homology group. "
        "For an n-sphere: b_0 = b_n = 1 and all other Betti numbers are 0."
    ),
    "continuity": (
        "A function f is continuous at x=a when lim_{x->a} f(x) = f(a) and the limit exists finitely."
    ),
    "surface_classification": (
        "Every closed surface is homeomorphic to either a sphere, a connected sum of tori, "
        "or a connected sum of projective planes (classification theorem)."
    ),
    "sphere": "S^2 has chi=2, genus 0, is simply connected, and orientable.",
    "torus": "T^2 has chi=0, genus 1, is orientable, and pi_1 = Z x Z.",
    "klein_bottle": "Klein bottle has chi=0, is non-orientable, and cannot be embedded in R^3 without self-intersection.",
    "projective_plane": "RP^2 has chi=1, is non-orientable, and pi_1 = Z/2Z.",
    "fundamental_group": (
        "The fundamental group pi_1(X) classifies loops up to homotopy. "
        "pi_1(S^2) = 1, pi_1(T^2) = Z x Z, pi_1(RP^2) = Z/2Z."
    ),
    "covering_space": (
        "For a covering space p: X_tilde -> X of degree d, chi(X_tilde) = d * chi(X)."
    ),
    "cw_complex": (
        "A CW-complex Euler characteristic is chi = sum_k (-1)^k * c_k where c_k is the number of k-cells."
    ),
    "handlebody": (
        "A genus-g handlebody is a solid 3-manifold with boundary an orientable surface of genus g."
    ),
    "orientable": (
        "A manifold is orientable if it has a consistent choice of orientation at every point. "
        "Spheres and tori are orientable; the Klein bottle and RP^2 are not."
    ),
    "homeomorphism": (
        "Two spaces are homeomorphic if there exists a continuous bijection with continuous inverse. "
        "For closed orientable surfaces, the genus is a complete invariant."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["topology"],
    "euler_characteristic": ["euler_characteristic"],
    "euler_from_genus": ["euler_genus_relation", "genus"],
    "genus_from_euler": ["genus", "euler_genus_relation"],
    "betti_numbers_sphere": ["betti_numbers", "sphere"],
    "is_continuous": ["continuity"],
    "surface_info": ["surface_classification"],
    "orientable_surface": ["orientable", "genus", "euler_genus_relation"],
    "non_orientable_surface": ["orientable", "klein_bottle", "projective_plane"],
    "cw_euler_characteristic": ["cw_complex", "euler_characteristic"],
    "fundamental_group": ["fundamental_group"],
    "covering_euler": ["covering_space", "euler_characteristic"],
    "handlebody": ["handlebody", "genus"],
    "compare_invariants": ["homeomorphism", "euler_characteristic", "genus"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "topology"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
