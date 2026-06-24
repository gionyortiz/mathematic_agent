"""Knowledge base for geometry experts."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "distance": "Distance is the length between two points.",
    "angle": "An angle is measured between two vectors or segments.",
    "polygon_area": "Polygon area can be found with the shoelace formula.",
    "triangle_area": "A triangle is a 3-vertex polygon.",
    "circle": "A circle is defined by a fixed radius from a center.",
    "sphere": "A sphere extends the circle concept into 3D space.",
}

RELEVANCE: dict[str, list[str]] = {
    "distance": ["distance"],
    "angle": ["angle"],
    "polygon_area": ["polygon_area"],
    "triangle_area": ["triangle_area", "polygon_area"],
    "circle": ["circle"],
    "sphere": ["sphere"],
}


def notes_for(kind: str) -> list[str]:
    return [KNOWLEDGE[key] for key in RELEVANCE.get(kind, []) if key in KNOWLEDGE]
