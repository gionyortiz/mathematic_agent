"""
expert.py – GeometryExpert Core
NexaQuantum Mathematical Intelligence System

Shared expert engine for the Geometry + Topology family.

Sub-families wired here
-----------------------
  GeometryExpert               – base (Euclidean / analytic geometry)
  AnalyticGeometryExpert       – conics, lines, circles, distance/angle
  DifferentialGeometryExpert   – curvature, geodesics, manifolds
  AlgebraicGeometryExpert      – varieties, curves, Bézout
  TopologyExpert               – connectivity, Euler characteristic, homeomorphism
  ProjectiveGeometryExpert     – homogeneous coords, cross-ratio, duality
"""

from __future__ import annotations

import math
import re
from typing import Any

try:
    import sympy as sp
    from sympy import (
        symbols, sqrt, pi, Rational, simplify, expand,
        solve as sp_solve, cos, sin, tan, atan2, latex,
        Point, Line, Circle, Triangle, Segment,
        Matrix, det,
    )
    from sympy.geometry import (
        Point2D, Point3D, Line2D, Line3D,
        Circle as GCircle, Triangle as GTriangle,
        Ellipse, Polygon,
    )
    _SYMPY = True
except ImportError:
    _SYMPY = False


# ---------------------------------------------------------------------------
# Intent taxonomy
# ---------------------------------------------------------------------------
INTENTS = {
    "distance":      r"\b(distance|length|magnitude|norm|how far)\b",
    "area":          r"\b(area|surface area|region)\b",
    "perimeter":     r"\b(perimeter|circumference|boundary length)\b",
    "angle":         r"\b(angle|degrees?|radians?|between.*line|between.*vector)\b",
    "intersection":  r"\b(intersect|meet|crossing|collision)\b",
    "midpoint":      r"\b(midpoint|bisect|centre|center)\b",
    "curvature":     r"\b(curvature|radius of curvature|osculating|geodesic)\b",
    "conic":         r"\b(conic|ellipse|parabola|hyperbola|circle|focus|directrix)\b",
    "topology":      r"\b(homeomorphic|homotopy|euler\s+char(?:acteristic)?|genus|connected|compact|open set|closed set|manifold)\b",
    "transform":     r"\b(rotation|reflection|translation|scaling|affine|projective)\b",
    "volume":        r"\b(volume|solid|sphere|cylinder|cone|cube|prism)\b",
}


def _detect_intent(query: str) -> str:
    q = query.lower()
    for intent, pattern in INTENTS.items():
        if re.search(pattern, q, re.I):
            return intent
    return "distance"


def _extract_coords(query: str) -> list[tuple]:
    """Pull coordinate pairs/triples like (1,2), (3,4) from the query."""
    patterns = re.findall(r'\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)(?:\s*,\s*(-?[\d.]+))?\s*\)', query)
    coords = []
    for m in patterns:
        if m[2]:  # 3D
            coords.append((float(m[0]), float(m[1]), float(m[2])))
        else:      # 2D
            coords.append((float(m[0]), float(m[1])))
    return coords


def _extract_numbers(query: str) -> list[float]:
    nums = re.findall(r'-?\d+\.?\d*', query)
    return [float(n) for n in nums]


# ---------------------------------------------------------------------------
# Base GeometryExpert
# ---------------------------------------------------------------------------

class GeometryExpert:
    DOMAIN = "geometry"
    DESCRIPTION = "Euclidean geometry: distance, area, angles, intersections, transformations."

    # ------------------------------------------------------------------
    def parse(self, query: str) -> dict:
        intent  = _detect_intent(query)
        coords  = _extract_coords(query)
        numbers = _extract_numbers(query)
        shape_m = re.search(
            r'\b(triangle|circle|rectangle|square|polygon|ellipse|sphere|cylinder|cone|cube|line|segment)\b',
            query, re.I,
        )
        shape = shape_m.group(1).lower() if shape_m else None
        return {
            "intent":  intent,
            "coords":  coords,
            "numbers": numbers,
            "shape":   shape,
            "raw_query": query,
        }

    # ------------------------------------------------------------------
    def solve(self, parsed: dict) -> dict:
        intent  = parsed["intent"]
        coords  = parsed["coords"]
        numbers = parsed["numbers"]
        shape   = parsed.get("shape")
        result: dict = {"intent": intent, "shape": shape}

        try:
            # ---- Distance ------------------------------------------------
            if intent == "distance":
                if len(coords) >= 2:
                    p1, p2 = coords[0], coords[1]
                    if len(p1) == 3 and len(p2) == 3:
                        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))
                    else:
                        d = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
                    result.update({"result": d, "latex": f"{d:.6g}", "points": [p1, p2]})
                else:
                    result["error"] = "Need at least two coordinate points."

            # ---- Area ----------------------------------------------------
            elif intent == "area":
                if shape == "circle":
                    r = numbers[0] if numbers else 1.0
                    a = math.pi * r ** 2
                    result.update({"result": a, "latex": f"\\pi r^2 = {a:.6g}", "radius": r})
                elif shape in ("rectangle", "square"):
                    sides = numbers[:2] if len(numbers) >= 2 else [numbers[0]] * 2
                    a = sides[0] * sides[1]
                    result.update({"result": a, "latex": f"l \\times w = {a:.6g}"})
                elif shape == "triangle":
                    if len(coords) == 3:
                        # Shoelace formula
                        (x1,y1),(x2,y2),(x3,y3) = coords[0],coords[1],coords[2]
                        a = abs((x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2)) / 2)
                        result.update({"result": a, "latex": f"{a:.6g}"})
                    elif len(numbers) >= 2:
                        # base × height / 2
                        a = 0.5 * numbers[0] * numbers[1]
                        result.update({"result": a, "latex": f"\\frac{{bh}}{{2}} = {a:.6g}"})
                    else:
                        result["error"] = "Need 3 vertices or base+height."
                elif shape == "sphere":
                    r = numbers[0] if numbers else 1.0
                    a = 4 * math.pi * r ** 2
                    result.update({"result": a, "latex": f"4\\pi r^2 = {a:.6g}"})
                elif len(coords) >= 3:
                    area = 0.0
                    for i in range(len(coords)):
                        x1, y1 = coords[i][:2]
                        x2, y2 = coords[(i + 1) % len(coords)][:2]
                        area += x1 * y2 - x2 * y1
                    area = abs(area) / 2.0
                    result.update({"result": area, "latex": f"{area:.6g}"})
                else:
                    result["error"] = f"Area formula not implemented for shape: {shape}"

            # ---- Perimeter -----------------------------------------------
            elif intent == "perimeter":
                if shape == "circle":
                    r = numbers[0] if numbers else 1.0
                    p = 2 * math.pi * r
                    result.update({"result": p, "latex": f"2\\pi r = {p:.6g}"})
                elif shape in ("rectangle",):
                    sides = numbers[:2] if len(numbers) >= 2 else [numbers[0]] * 2
                    p = 2 * (sides[0] + sides[1])
                    result.update({"result": p, "latex": f"2(l+w) = {p:.6g}"})
                elif shape == "square":
                    s = numbers[0] if numbers else 1.0
                    result.update({"result": 4 * s, "latex": f"4s = {4*s:.6g}"})
                else:
                    if len(coords) >= 2:
                        total = 0.0
                        for i in range(len(coords)):
                            p1, p2 = coords[i], coords[(i+1) % len(coords)]
                            total += math.sqrt(sum((a-b)**2 for a,b in zip(p1,p2)))
                        result.update({"result": total, "latex": f"{total:.6g}"})
                    else:
                        result["error"] = "Need vertex coordinates or shape dimensions."

            # ---- Angle ---------------------------------------------------
            elif intent == "angle":
                if len(coords) == 3:
                    # Default: angle at coords[1]. If query says "angle at (...)"
                    # then first extracted coordinate is the vertex.
                    if re.search(r"\bangle\s+at\b", parsed.get("raw_query", ""), re.I):
                        B, A, C = coords[0], coords[1], coords[2]
                    else:
                        A, B, C = coords[0], coords[1], coords[2]
                    ba = (A[0]-B[0], A[1]-B[1])
                    bc = (C[0]-B[0], C[1]-B[1])
                    cos_a = (ba[0]*bc[0]+ba[1]*bc[1]) / (
                        math.sqrt(ba[0]**2+ba[1]**2) * math.sqrt(bc[0]**2+bc[1]**2) + 1e-15
                    )
                    angle_deg = math.degrees(math.acos(max(-1, min(1, cos_a))))
                    result.update({"result": angle_deg,
                                   "latex": f"{angle_deg:.4f}^\\circ"})
                elif len(coords) == 2:
                    u, v = coords[0], coords[1]
                    dot = sum(a * b for a, b in zip(u, v))
                    nu = math.sqrt(sum(a * a for a in u))
                    nv = math.sqrt(sum(b * b for b in v))
                    if nu == 0 or nv == 0:
                        result["error"] = "Vectors must be non-zero."
                    else:
                        cos_theta = max(-1.0, min(1.0, dot / (nu * nv)))
                        angle_rad = math.acos(cos_theta)
                        result.update({"result": angle_rad, "latex": f"{angle_rad:.6g}"})
                else:
                    result["error"] = "Need 3 coordinate points (A, vertex, C)."

            # ---- Midpoint ------------------------------------------------
            elif intent == "midpoint":
                if len(coords) >= 2:
                    p1, p2 = coords[0], coords[1]
                    mid = tuple((a + b) / 2 for a, b in zip(p1, p2))
                    result.update({"result": mid, "latex": str(mid)})
                else:
                    result["error"] = "Need two coordinate points."

            # ---- Volume --------------------------------------------------
            elif intent == "volume":
                if shape == "sphere":
                    r = numbers[0] if numbers else 1.0
                    v = (4/3) * math.pi * r**3
                    result.update({"result": v, "latex": f"\\frac{{4}}{{3}}\\pi r^3 = {v:.6g}"})
                elif shape == "cylinder":
                    r, h = (numbers[0], numbers[1]) if len(numbers)>=2 else (1.0, 1.0)
                    v = math.pi * r**2 * h
                    result.update({"result": v, "latex": f"\\pi r^2 h = {v:.6g}"})
                elif shape == "cone":
                    r, h = (numbers[0], numbers[1]) if len(numbers)>=2 else (1.0, 1.0)
                    v = (1/3) * math.pi * r**2 * h
                    result.update({"result": v, "latex": f"\\frac{{1}}{{3}}\\pi r^2 h = {v:.6g}"})
                elif shape in ("cube",):
                    s = numbers[0] if numbers else 1.0
                    result.update({"result": s**3, "latex": f"s^3 = {s**3:.6g}"})
                else:
                    result["error"] = f"Volume formula not implemented for: {shape}"

            # ---- Intersection (line-line, line-circle) --------------------
            elif intent == "intersection":
                if _SYMPY and len(coords) >= 4:
                    try:
                        p1 = Point2D(*coords[0][:2])
                        p2 = Point2D(*coords[1][:2])
                        p3 = Point2D(*coords[2][:2])
                        p4 = Point2D(*coords[3][:2])
                        l1 = Line2D(p1, p2)
                        l2 = Line2D(p3, p4)
                        pts = l1.intersection(l2)
                        result.update({"result": str(pts), "latex": str(pts)})
                    except Exception as exc:
                        result["error"] = str(exc)
                else:
                    result["error"] = "Need 4 coordinate points for line-line intersection."

            # ---- Curvature -----------------------------------------------
            elif intent == "curvature":
                # κ = |y''| / (1 + y'²)^(3/2) — ask for expression
                result["result"] = "Provide curve as y=f(x); curvature requires symbolic derivative."
                result["note"] = "Use CalculusExpert for symbolic curvature computation."

            # ---- Topology ------------------------------------------------
            elif intent == "topology":
                result["result"] = "Topology query detected."
                result["note"] = "Use TopologyExpert for Euler characteristic and connectivity."

            # ---- Conic ---------------------------------------------------
            elif intent == "conic":
                if shape == "circle":
                    if len(coords) >= 1 and numbers:
                        cx, cy = coords[0][:2]
                        r = numbers[-1]
                        result.update({
                            "result": f"(x - {cx})² + (y - {cy})² = {r}²",
                            "latex": f"(x-{cx})^2+(y-{cy})^2={r}^2",
                            "center": (cx, cy), "radius": r,
                        })
                    elif numbers:
                        r = numbers[-1]
                        result.update({
                            "result": f"x² + y² = {r}²",
                            "latex": f"x^2+y^2={r}^2",
                            "center": (0.0, 0.0), "radius": r,
                        })
                    else:
                        result["error"] = "Need center (x,y) and radius."
                elif shape == "ellipse":
                    axes = numbers[:2] if len(numbers) >= 2 else [1.0, 1.0]
                    a, b = axes
                    result.update({
                        "result": f"x²/{a}² + y²/{b}² = 1",
                        "latex": f"\\frac{{x^2}}{{{a}^2}}+\\frac{{y^2}}{{{b}^2}}=1",
                        "semi_major": a, "semi_minor": b,
                        "eccentricity": math.sqrt(1 - (min(a,b)/max(a,b))**2),
                    })
                else:
                    result["error"] = f"Conic type not recognised: {shape}"

            # ---- Default -------------------------------------------------
            else:
                result["result"] = "Query received — provide specific geometric parameters."

        except Exception as exc:
            result["error"] = str(exc)

        return result

    # ------------------------------------------------------------------
    def verify(self, solution: dict) -> bool:
        """Sanity-check: non-negative distances/areas/volumes."""
        if "error" in solution or "result" not in solution:
            return False
        res = solution["result"]
        if isinstance(res, (int, float)):
            return res >= 0
        return True

    # ------------------------------------------------------------------
    def explain(self, solution: dict) -> str:
        if "error" in solution:
            return f"⚠ Could not solve: {solution['error']}"
        intent = solution.get("intent", "compute")
        res    = solution.get("result", "?")
        lx     = solution.get("latex", str(res))
        shape  = solution.get("shape", "shape")
        lines: list[str] = []

        if intent == "distance":
            pts = solution.get("points", [])
            lines = [
                f"**Distance** between {pts[0]} and {pts[1]}",
                f"  d = √(Δx² + Δy²) = {res:.6g}",
                f"  LaTeX: $d = {lx}$",
            ]
        elif intent == "area":
            lines = [
                f"**Area** of {shape}",
                f"  A = {res:.6g}  square units",
                f"  LaTeX: $A = {lx}$",
            ]
        elif intent == "perimeter":
            lines = [
                f"**Perimeter** of {shape}",
                f"  P = {res:.6g}  units",
                f"  LaTeX: $P = {lx}$",
            ]
        elif intent == "angle":
            lines = [
                f"**Angle** (at vertex)  =  {res:.4f}°",
                f"  Method: dot product formula  cos θ = (u·v)/(|u||v|)",
            ]
        elif intent == "midpoint":
            lines = [
                f"**Midpoint** = {res}",
                f"  Formula: M = ((x₁+x₂)/2, (y₁+y₂)/2)",
            ]
        elif intent == "volume":
            lines = [
                f"**Volume** of {shape}",
                f"  V = {res:.6g}  cubic units",
                f"  LaTeX: $V = {lx}$",
            ]
        elif intent == "conic":
            lines = [
                f"**Conic Section** — {shape}",
                f"  Equation: {res}",
                f"  LaTeX: ${lx}$",
            ]
            if "eccentricity" in solution:
                lines.append(f"  Eccentricity: e = {solution['eccentricity']:.6g}")
        else:
            lines = [f"**Result ({intent}):** {res}"]

        return "\n".join(lines)

    # ------------------------------------------------------------------
    def run(self, query: str) -> dict:
        parsed      = self.parse(query)
        solution    = self.solve(parsed)
        verified    = self.verify(solution)
        explanation = self.explain(solution)
        answer_value: Any = solution.get("result")
        if parsed.get("intent") == "angle" and len(parsed.get("coords", [])) == 2 and isinstance(answer_value, (int, float)):
            answer_value = answer_value
        if parsed.get("shape") == "circle" and parsed.get("intent") == "conic" and "radius" in solution:
            radius = float(solution["radius"])
            answer_value = {
                "circumference": 2 * math.pi * radius,
                "area": math.pi * radius * radius,
            }

        return _GeometryRunResult({
            "domain": self.DOMAIN, "query": query,
            "parsed": parsed, "solution": solution,
            "verified": verified, "explanation": explanation,
            "answer": answer_value,
            "error": solution.get("error"),
        })


class _GeometryRunResult(dict):
    @property
    def ok(self) -> bool:
        return self.get("error") is None and "error" not in self.get("solution", {})

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - compatibility shim
            raise AttributeError(name) from exc


# ---------------------------------------------------------------------------
# Sub-family specialisations
# ---------------------------------------------------------------------------

class AnalyticGeometryExpert(GeometryExpert):
    DOMAIN = "analytic_geometry"
    DESCRIPTION = "Lines, conics, 3D surfaces, coordinate geometry, transformations."

    def parse(self, query: str) -> dict:
        p = super().parse(query)
        if p["intent"] not in ("conic", "distance", "intersection", "midpoint", "angle"):
            p["intent"] = "distance"
        return p


class DifferentialGeometryExpert(GeometryExpert):
    DOMAIN = "differential_geometry"
    DESCRIPTION = "Curves, surfaces, curvature, Gaussian/mean curvature, geodesics, Riemannian metrics."

    def parse(self, query: str) -> dict:
        p = super().parse(query)
        p["intent"] = "curvature"
        return p

    def explain(self, solution: dict) -> str:
        base = super().explain(solution)
        return base + "\n  [DiffGeom: pair with CalculusExpert for symbolic curvature.]"


class AlgebraicGeometryExpert(GeometryExpert):
    DOMAIN = "algebraic_geometry"
    DESCRIPTION = "Algebraic curves/varieties, Bézout's theorem, Zariski topology, sheaves."

    def solve(self, parsed: dict) -> dict:
        sol = super().solve(parsed)
        sol["note"] = ("Algebraic geometry queries require polynomial system solvers. "
                       "Use SymPy's groebner/resultant for full computation.")
        return sol


class TopologyExpert(GeometryExpert):
    DOMAIN = "topology"
    DESCRIPTION = ("Point-set and algebraic topology: Euler characteristic, genus, "
                   "homeomorphism, homotopy groups, homology.")

    # Topology-specific intent override
    def parse(self, query: str) -> dict:
        p = super().parse(query)
        p["intent"] = "topology"

        # Extract Euler characteristic inputs: V - E + F
        vef = re.findall(r'\b([VEF])\s*=\s*(\d+)', query, re.I)
        p["vef"] = {k.upper(): int(v) for k, v in vef}

        # Detect surface names
        surf_m = re.search(r'\b(torus|sphere|klein bottle|möbius|projective plane|genus[\s-]\d+)\b', query, re.I)
        p["surface"] = surf_m.group(1).lower() if surf_m else None
        return p

    def solve(self, parsed: dict) -> dict:
        sol: dict = {"intent": "topology"}

        # Euler characteristic
        vef = parsed.get("vef", {})
        if "V" in vef and "E" in vef and "F" in vef:
            chi = vef["V"] - vef["E"] + vef["F"]
            sol.update({"euler_characteristic": chi,
                        "result": chi,
                        "latex": f"\\chi = V - E + F = {chi}"})
            sol["surface_type"] = {
                2: "sphere (genus 0)",
                0: "torus (genus 1)",
            }.get(chi, f"surface with χ={chi}")

        # Named surfaces
        surface = parsed.get("surface")
        if surface:
            known = {
                "torus":            {"chi": 0,  "genus": 1, "orientable": True},
                "sphere":           {"chi": 2,  "genus": 0, "orientable": True},
                "klein bottle":     {"chi": 0,  "genus": None, "orientable": False},
                "projective plane": {"chi": 1,  "genus": None, "orientable": False},
                "möbius":           {"chi": 0,  "genus": None, "orientable": False, "boundary": True},
            }
            for key, props in known.items():
                if key in surface:
                    sol.update(props)
                    sol["result"] = props
                    sol["surface"] = surface
                    break
            else:
                g_m = re.search(r'genus[\s-](\d+)', surface)
                if g_m:
                    g = int(g_m.group(1))
                    sol.update({"genus": g, "chi": 2 - 2*g,
                                "result": {"genus": g, "chi": 2 - 2*g},
                                "orientable": True})

        if "result" not in sol:
            sol["result"] = "Provide V, E, F counts or a surface name."
        return sol

    def explain(self, solution: dict) -> str:
        lines = ["**Topology**"]
        if "euler_characteristic" in solution:
            chi = solution["euler_characteristic"]
            lines += [
                f"  Euler characteristic χ = V − E + F = {chi}",
                f"  Surface classification: {solution.get('surface_type', '?')}",
            ]
        if "genus" in solution:
            lines.append(f"  Genus g = {solution['genus']}  →  χ = 2 − 2g = {solution.get('chi','?')}")
        if "orientable" in solution:
            lines.append(f"  Orientable: {solution['orientable']}")
        if len(lines) == 1:
            lines.append(f"  {solution.get('result','?')}")
        return "\n".join(lines)


class ProjectiveGeometryExpert(GeometryExpert):
    DOMAIN = "projective_geometry"
    DESCRIPTION = "Homogeneous coordinates, cross-ratio, projective transformations, duality."

    def solve(self, parsed: dict) -> dict:
        sol = super().solve(parsed)
        # Cross-ratio calculation if 4 points provided
        coords = parsed.get("coords", [])
        if len(coords) >= 4:
            # (AB, CD) = (AC/BC) / (AD/BD) along a projective line
            def _d(p, q):
                return math.sqrt(sum((a-b)**2 for a, b in zip(p, q)))
            A, B, C, D = coords[:4]
            try:
                cr = (_d(A, C) / _d(B, C)) / (_d(A, D) / _d(B, D))
                sol.update({"cross_ratio": cr,
                            "result": cr,
                            "latex": f"(AB;CD) = {cr:.6g}"})
            except ZeroDivisionError:
                sol["error"] = "Division by zero in cross-ratio (coincident points?)"
        return sol
