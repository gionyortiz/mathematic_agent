"""Knowledge base for the Extremal Combinatorics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "extremal_combinatorics": (
        "Extremal combinatorics studies the largest or smallest possible size of finite structures "
        "that avoid forbidden configurations."
    ),
    "mantel_theorem": "Mantel's theorem gives ex(n, K3) = floor(n^2/4).",
    "turan_theorem": "Turan's theorem gives ex(n, Kr) via the complete (r-1)-partite Turan graph.",
    "erdos_ko_rado": (
        "For n >= 2k, the largest intersecting family of k-subsets of [n] has size C(n-1, k-1)."
    ),
    "sperner_theorem": "The largest antichain in 2^[n] has size C(n, floor(n/2)).",
    "kst_theorem": (
        "The KST bound gives an upper bound on edges in K_{s,t}-free bipartite graphs."
    ),
    "caro_wei": "The Caro-Wei bound gives alpha(G) >= sum_v 1/(deg(v)+1).",
    "density": "Edge density in a simple graph is m / C(n,2).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["extremal_combinatorics"],
    "mantel_max_edges": ["mantel_theorem", "turan_theorem"],
    "turan_max_edges_kr_free": ["turan_theorem"],
    "erdos_ko_rado_bound": ["erdos_ko_rado"],
    "sperner_bound": ["sperner_theorem"],
    "kst_bipartite_upper_bound": ["kst_theorem"],
    "edge_density": ["density"],
    "average_degree": ["density"],
    "caro_wei_lower_bound": ["caro_wei"],
    "complete_graph_edges": ["density"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "extremal_combinatorics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]