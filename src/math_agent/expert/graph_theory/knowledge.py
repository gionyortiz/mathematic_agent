"""Knowledge base for Graph Theory expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "graph_theory": (
        "Graph theory studies vertices (nodes) and edges (links) and properties such as "
        "connectivity, paths, cycles, and coloring."
    ),
    "graph": "A graph G = (V, E) consists of a vertex set V and an edge set E.",
    "vertex": "A vertex (node) is an element of V in a graph G = (V, E).",
    "edge": "An edge connects two vertices; in simple undirected graphs edges are unordered pairs.",
    "degree": "The degree of a vertex is the number of incident edges.",
    "handshaking_lemma": "In any undirected graph, sum of degrees equals 2|E|.",
    "complete_graph": "Complete graph K_n has every pair of distinct vertices adjacent.",
    "tree": "A tree is a connected acyclic graph with |E| = |V| - 1.",
    "path": "A path is a sequence of vertices with adjacent consecutive vertices.",
    "cycle": "A cycle is a closed path with no repeated vertices except start/end.",
    "connected_graph": "A graph is connected if every pair of vertices has a path between them.",
    "bipartite_graph": "A graph is bipartite if vertices can be split into two sets with edges only across sets.",
    "eulerian_graph": "An undirected connected graph is Eulerian iff every vertex has even degree.",
    "planar_graph": "A graph is planar if it can be embedded in the plane with no edge crossings.",
    "euler_formula": "For connected planar graphs: |V| - |E| + |F| = 2.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["graph_theory", "graph"],
    "handshaking_edges_from_degree_sum": ["handshaking_lemma", "degree", "edge"],
    "complete_graph_edges": ["complete_graph", "edge"],
    "tree_edges": ["tree", "connected_graph"],
    "eulerian_check": ["eulerian_graph", "degree"],
    "planar_faces_from_ve": ["euler_formula", "planar_graph"],
    "bipartite_definition": ["bipartite_graph"],
    "connected_definition": ["connected_graph", "path"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, ["graph_theory", "graph"])
    return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]
