"""Knowledge base for the Homological Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "homological_algebra": (
        "Homological algebra studies algebraic structures through chain complexes, exact sequences, "
        "homology, cohomology, derived functors, Ext, Tor, and related invariants."
    ),
    "chain_complex": "A chain complex has differentials with consecutive composition zero: d_n d_{n+1}=0.",
    "cochain_complex": "A cochain complex has d^{n+1} d^n = 0.",
    "boundary_map": "A boundary map is a differential; every boundary has zero boundary.",
    "cycle": "A cycle lies in the kernel of a boundary map.",
    "boundary": "A boundary lies in the image of the next boundary map.",
    "homology": "Homology is H_n = ker(d_n) / im(d_{n+1}).",
    "cohomology": "Cohomology is the dual theory for cochain complexes.",
    "exact_sequence": "A sequence is exact when image of each map equals kernel of the next.",
    "short_exact_sequence": "A short exact sequence 0->A->B->C->0 gives dim(B)=dim(A)+dim(C) in finite dimension.",
    "kernel": "Kernel is the subspace mapped to zero.",
    "image": "Image is the subspace attained by the map.",
    "rank_nullity": "Rank-nullity: dim(domain)=rank+nullity.",
    "betti_number": "A Betti number is the dimension (or rank) of a homology group.",
    "euler_characteristic": "Euler characteristic is an alternating sum of chain dimensions or Betti numbers.",
    "chain_map": "A chain map commutes with differentials.",
    "chain_homotopy": "Chain-homotopic maps induce the same map on homology.",
    "quotient_space": "For finite-dimensional vector spaces, dim(V/W)=dim(V)-dim(W).",
    "direct_sum": "dim(direct sum)=sum of dimensions.",
    "tensor_product": "For finite-dimensional spaces, dim(V tensor W)=dim(V)dim(W).",
    "hom_functor": "For finite-dimensional spaces, dim Hom(V,W)=dim(V)dim(W).",
    "tor_functor": "Over Z, Tor_1(Z/m,Z/n) is Z/gcd(m,n)Z.",
    "ext_functor": "Over Z, Ext^1(Z/m,Z/n) is Z/gcd(m,n)Z.",
    "derived_functor": "Derived functors measure failure of exactness preservation.",
    "projective_resolution": "A projective resolution replaces an object with projectives.",
    "injective_resolution": "An injective resolution replaces an object with injectives.",
    "spectral_sequence": "A spectral sequence computes invariants through successive pages.",
    "graph_homology": "For a graph, beta0=components and beta1=E-V+components.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["homological_algebra", "chain_complex", "exact_sequence"],
    "matrix_rank": ["rank_nullity"],
    "kernel_dimension": ["kernel", "rank_nullity"],
    "image_dimension": ["image", "rank_nullity"],
    "rank_nullity": ["rank_nullity"],
    "chain_complex_check": ["chain_complex", "boundary_map"],
    "boundary_square_zero": ["boundary_map", "chain_complex"],
    "homology_dimension": ["homology", "cycle", "boundary"],
    "betti_numbers": ["betti_number", "homology"],
    "euler_characteristic": ["euler_characteristic"],
    "exactness_check": ["exact_sequence", "kernel", "image"],
    "short_exact_dimension_check": ["short_exact_sequence"],
    "chain_map_check": ["chain_map"],
    "quotient_dimension": ["quotient_space"],
    "direct_sum_dimension": ["direct_sum"],
    "tensor_product_dimension": ["tensor_product"],
    "hom_vector_space_dimension": ["hom_functor"],
    "hom_cyclic_order": ["hom_functor"],
    "tor_cyclic_order": ["tor_functor"],
    "ext_cyclic_order": ["ext_functor"],
    "graph_homology": ["graph_homology", "betti_number"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "homological_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
