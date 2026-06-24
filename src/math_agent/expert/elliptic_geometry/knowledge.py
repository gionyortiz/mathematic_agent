"""Knowledge base for the Elliptic Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "elliptic_geometry": (
        "Elliptic geometry is a non-Euclidean geometry of positive curvature. "
        "In elliptic geometry, geodesic lines eventually meet and there are no parallel lines."
    ),
    "spherical_model": (
        "The spherical model represents elliptic-style geometry on a sphere using great circles as geodesics."
    ),
    "projective_model": (
        "In the projective elliptic plane, antipodal points on a sphere are identified as the same elliptic point."
    ),
    "great_circle": (
        "A great circle is the intersection of a sphere with a plane through the sphere's center. "
        "Great circles are geodesics on the sphere."
    ),
    "geodesics": (
        "Geodesics are locally shortest paths. In the spherical model, geodesics are arcs of great circles."
    ),
    "no_parallel_lines": (
        "Elliptic geometry has no parallel lines: any two geodesic lines intersect."
    ),
    "antipodal_identification": (
        "Antipodal identification treats points x and -x on the sphere as the same point in projective elliptic geometry."
    ),
    "spherical_distance": (
        "Spherical distance is arc length s=Rtheta, where theta is central angle in radians."
    ),
    "central_angle": (
        "The central angle between unit vectors u and v is arccos(u dot v)."
    ),
    "angle_excess": (
        "A spherical triangle has angle excess E=A+B+C-pi, unlike Euclidean triangles whose angles sum to pi."
    ),
    "spherical_triangle_area": (
        "Girard's theorem says spherical triangle area is R^2 E, where E is angle excess in radians."
    ),
    "positive_curvature": (
        "A sphere of radius R has constant positive Gaussian curvature K=1/R^2."
    ),
    "spherical_law_of_cosines": (
        "The spherical law of cosines is cos c = cos a cos b + sin a sin b cos C."
    ),
    "spherical_law_of_sines": (
        "The spherical law of sines is sin a/sin A = sin b/sin B = sin c/sin C."
    ),
    "chord_distance": (
        "Chord distance through Euclidean space is 2R sin(theta/2), while geodesic distance is Rtheta."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["elliptic_geometry", "great_circle", "no_parallel_lines"],
    "parallel_property": ["no_parallel_lines"],
    "antipodal_identification": ["antipodal_identification", "projective_model"],
    "lat_lon_unit_vector": ["spherical_model"],
    "central_angle_vectors": ["central_angle"],
    "spherical_distance_from_angle": ["spherical_distance"],
    "great_circle_distance_lat_lon": ["great_circle", "spherical_distance"],
    "chord_distance": ["chord_distance"],
    "arc_length": ["spherical_distance"],
    "angle_excess": ["angle_excess"],
    "triangle_area_from_angles": ["angle_excess", "spherical_triangle_area"],
    "triangle_area_from_excess": ["spherical_triangle_area"],
    "spherical_law_cosines_side": ["spherical_law_of_cosines"],
    "spherical_law_sines_side": ["spherical_law_of_sines"],
    "curvature_from_radius": ["positive_curvature"],
    "radius_from_curvature": ["positive_curvature"],
    "sphere_great_circle_circumference": ["great_circle", "spherical_model"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "elliptic_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]