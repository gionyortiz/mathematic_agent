"""Mission Design Mathematics expert module."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, RELATED, notes_for


@dataclass(frozen=True)
class MissionDesignMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MissionDesignMathematicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]


class MissionDesignMathematicsExpert(ExpertModule):
    name = "mission_design_mathematics"
    description = "Expert for mission-design calculations: delta-v budgets, launch windows, C3/v_inf, transfer timing, and patched-conic planning metrics."

    G0 = 9.80665

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define mission design mathematics",
            "delta v budget burns 1200 800 300 margin 150",
            "mass ratio delta_v 9400 isp 450",
            "propellant fraction delta_v 9400 isp 450",
            "c3 from v_inf 3.2",
            "launch window period1 365.25 period2 687",
            "hohmann time r1 7000000 r2 42164000 mu 3.986004418e14",
            "plane change delta_i 10 v 7800",
            "sphere of influence a 149600000000 m_planet 5.972e24 m_sun 1.989e30",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "mission design",
            "delta v budget",
            "mass ratio",
            "propellant fraction",
            "c3",
            "v_inf",
            "launch window",
            "synodic",
            "hohmann",
            "phase angle",
            "plane change",
            "escape excess",
            "sphere of influence",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "mission_design_mathematics"})

        if self._mentions(q, "delta v budget", "delta-v budget"):
            burns = self._extract_list_between_labels(q, "burns", "margin")
            margin = self._extract_optional_number_after(q, ("margin",), default=0.0)
            return self._mk("delta_v_budget", raw, {"burns": burns, "margin": margin})

        if self._mentions(q, "propellant fraction"):
            return self._mk(
                "propellant_fraction",
                raw,
                {
                    "delta_v": self._extract_positive_number_after(q, ("delta_v", "delta-v")),
                    "isp": self._extract_positive_number_after(q, ("isp",)),
                },
            )

        if self._mentions(q, "mass ratio"):
            return self._mk(
                "mass_ratio",
                raw,
                {
                    "delta_v": self._extract_positive_number_after(q, ("delta_v", "delta-v")),
                    "isp": self._extract_positive_number_after(q, ("isp",)),
                },
            )

        if self._mentions(q, "c3 from v_inf", "c3 from vinf"):
            return self._mk("c3_from_vinf", raw, {"v_inf": self._extract_nonnegative_number_after(q, ("v_inf", "vinf"))})

        if self._mentions(q, "v_inf from c3", "vinf from c3"):
            return self._mk("vinf_from_c3", raw, {"c3": self._extract_nonnegative_number_after(q, ("c3",))})

        if self._mentions(q, "launch window", "synodic"):
            return self._mk(
                "launch_window_synodic",
                raw,
                {
                    "period1": self._extract_positive_number_after(q, ("period1", "p1")),
                    "period2": self._extract_positive_number_after(q, ("period2", "p2")),
                },
            )

        if self._mentions(q, "hohmann transfer delta v", "hohmann delta v", "hohmann delta-v"):
            return self._mk(
                "hohmann_transfer_delta_v",
                raw,
                {
                    "r1": self._extract_positive_number_after(q, ("r1",)),
                    "r2": self._extract_positive_number_after(q, ("r2",)),
                    "mu": self._extract_positive_number_after(q, ("mu",)),
                },
            )

        if self._mentions(q, "hohmann time", "hohmann transfer time"):
            return self._mk(
                "hohmann_transfer_time",
                raw,
                {
                    "r1": self._extract_positive_number_after(q, ("r1",)),
                    "r2": self._extract_positive_number_after(q, ("r2",)),
                    "mu": self._extract_positive_number_after(q, ("mu",)),
                },
            )

        if self._mentions(q, "phase angle"):
            return self._mk(
                "phase_angle_hohmann",
                raw,
                {
                    "transfer_time": self._extract_positive_number_after(q, ("transfer_time", "t_transfer")),
                    "period_target": self._extract_positive_number_after(q, ("period_target", "target_period")),
                },
            )

        if self._mentions(q, "plane change"):
            return self._mk(
                "plane_change_delta_v",
                raw,
                {
                    "delta_i_deg": self._extract_nonnegative_number_after(q, ("delta_i", "inclination_change", "angle")),
                    "v": self._extract_nonnegative_number_after(q, ("v", "speed")),
                },
            )

        if self._mentions(q, "escape excess", "v_inf from departure", "vinf from departure"):
            return self._mk(
                "escape_excess_speed",
                raw,
                {
                    "departure_speed": self._extract_nonnegative_number_after(q, ("departure_speed", "v_depart")),
                    "escape_speed": self._extract_nonnegative_number_after(q, ("escape_speed", "v_escape")),
                },
            )

        if self._mentions(q, "departure speed") and self._mentions(q, "v_inf", "vinf"):
            return self._mk(
                "departure_speed_from_vinf",
                raw,
                {
                    "v_inf": self._extract_nonnegative_number_after(q, ("v_inf", "vinf")),
                    "escape_speed": self._extract_nonnegative_number_after(q, ("escape_speed", "v_escape")),
                },
            )

        if self._mentions(q, "sphere of influence", "soi"):
            return self._mk(
                "sphere_of_influence",
                raw,
                {
                    "a": self._extract_positive_number_after(q, ("a", "semi_major_axis")),
                    "m_planet": self._extract_positive_number_after(q, ("m_planet", "planet_mass")),
                    "m_sun": self._extract_positive_number_after(q, ("m_sun", "sun_mass", "central_mass")),
                },
            )

        return self._mk("unknown", raw, {})

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "delta_v_budget": self._solve_delta_v_budget,
            "mass_ratio": self._solve_mass_ratio,
            "propellant_fraction": self._solve_propellant_fraction,
            "c3_from_vinf": self._solve_c3_from_vinf,
            "vinf_from_c3": self._solve_vinf_from_c3,
            "launch_window_synodic": self._solve_launch_window_synodic,
            "hohmann_transfer_time": self._solve_hohmann_transfer_time,
            "hohmann_transfer_delta_v": self._solve_hohmann_transfer_delta_v,
            "phase_angle_hohmann": self._solve_phase_angle_hohmann,
            "plane_change_delta_v": self._solve_plane_change_delta_v,
            "escape_excess_speed": self._solve_escape_excess_speed,
            "departure_speed_from_vinf": self._solve_departure_speed_from_vinf,
            "sphere_of_influence": self._solve_sphere_of_influence,
        }

        if p.kind not in handlers:
            return self._answer("unknown", "Could not classify mission-design problem", {"error": "Unknown problem kind"}), [Step("Unrecognized mission-design query", p.raw_query)]

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MissionDesignMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            exp_value = expected["value"]
            if key not in answer.result:
                return False, 0.0
            actual = answer.result[key]
            if isinstance(exp_value, (int, float)) and isinstance(actual, (int, float)):
                ok = math.isclose(float(actual), float(exp_value), rel_tol=1e-8, abs_tol=1e-8)
            else:
                ok = actual == exp_value
            return ok, 0.95 if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        p = self._coerce(problem)
        if not isinstance(answer, MissionDesignMathematicsAnswer):
            return f"Mission-design answer: {answer}"
        step_text = "\n".join(f"- {s.description}: {s.expression}" if s.expression else f"- {s.description}" for s in steps)
        notes_text = "\n".join(f"- {n}" for n in notes_for(p.kind))
        return f"{KNOWLEDGE.get(p.kind, KNOWLEDGE['mission_design_mathematics'])}\n\nSteps:\n{step_text}\n\nNotes:\n{notes_text}\n\nResult: {answer.conclusion}"

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        keys = RELATED.get(p.kind, ["mission_design_mathematics"])
        return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

    def _solve_definition(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        topic = p.data.get("topic", "mission_design_mathematics")
        return self._answer("definition", "Retrieved mission-design definition", {"topic": topic}), [Step("Definition lookup", topic)]

    def _solve_delta_v_budget(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        burns = p.data.get("burns", [])
        margin = p.data.get("margin", 0.0)
        total = sum(burns) + margin
        return self._answer("delta_v_budget", "Computed total mission delta-v budget", {"total_delta_v": total}), [Step("Sum burns and margin", f"sum(burns)+margin={total}")]

    def _solve_mass_ratio(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        delta_v = p.data["delta_v"]
        isp = p.data["isp"]
        mr = math.exp(delta_v / (isp * self.G0))
        return self._answer("mass_ratio", "Computed mass ratio from rocket equation", {"mass_ratio": mr}), [Step("Apply Tsiolkovsky equation", "m0/mf = exp(delta_v/(Isp*g0))")]

    def _solve_propellant_fraction(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        delta_v = p.data["delta_v"]
        isp = p.data["isp"]
        mr = math.exp(delta_v / (isp * self.G0))
        frac = 1.0 - 1.0 / mr
        return self._answer("propellant_fraction", "Computed propellant fraction", {"propellant_fraction": frac}), [Step("Convert mass ratio to fraction", "1 - 1/mr")]

    def _solve_c3_from_vinf(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        v_inf = p.data["v_inf"]
        c3 = v_inf * v_inf
        return self._answer("c3_from_vinf", "Computed C3 from v_inf", {"c3": c3}), [Step("Square hyperbolic excess speed", f"C3={c3}")]

    def _solve_vinf_from_c3(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        c3 = p.data["c3"]
        v_inf = math.sqrt(c3)
        return self._answer("vinf_from_c3", "Computed v_inf from C3", {"v_inf": v_inf}), [Step("Take positive square root", f"v_inf={v_inf}")]

    def _solve_launch_window_synodic(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        t1 = p.data["period1"]
        t2 = p.data["period2"]
        synodic = 1.0 / abs((1.0 / t1) - (1.0 / t2))
        return self._answer("launch_window_synodic", "Computed synodic launch window period", {"synodic_period": synodic}), [Step("Use synodic formula", "1/|1/T1 - 1/T2|")]

    def _solve_hohmann_transfer_time(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        r1 = p.data["r1"]
        r2 = p.data["r2"]
        mu = p.data["mu"]
        a_t = 0.5 * (r1 + r2)
        t = math.pi * math.sqrt((a_t ** 3) / mu)
        return self._answer("hohmann_transfer_time", "Computed Hohmann transfer time", {"transfer_time": t}), [Step("Half transfer ellipse period", f"t={t}")]

    def _solve_hohmann_transfer_delta_v(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        r1 = p.data["r1"]
        r2 = p.data["r2"]
        mu = p.data["mu"]
        a_t = 0.5 * (r1 + r2)
        v1 = math.sqrt(mu / r1)
        v2 = math.sqrt(mu / r2)
        vt1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a_t))
        vt2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a_t))
        dv1 = abs(vt1 - v1)
        dv2 = abs(v2 - vt2)
        total = dv1 + dv2
        return self._answer(
            "hohmann_transfer_delta_v",
            "Computed Hohmann transfer delta-v",
            {"delta_v1": dv1, "delta_v2": dv2, "total_delta_v": total},
        ), [Step("Apply two-impulse Hohmann equations", f"dv_total={total}")]

    def _solve_phase_angle_hohmann(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        t = p.data["transfer_time"]
        pt = p.data["period_target"]
        phase = 180.0 - 360.0 * (t / pt)
        phase_norm = (phase + 360.0) % 360.0
        return self._answer("phase_angle_hohmann", "Computed approximate phase angle", {"phase_angle_deg": phase_norm}), [Step("Use simple phase estimate", f"phase={phase_norm} deg")]

    def _solve_plane_change_delta_v(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        v = p.data["v"]
        di = math.radians(p.data["delta_i_deg"])
        dv = 2.0 * v * math.sin(0.5 * di)
        return self._answer("plane_change_delta_v", "Computed impulsive plane-change delta-v", {"delta_v": dv}), [Step("Use 2*v*sin(di/2)", f"delta_v={dv}")]

    def _solve_escape_excess_speed(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        vd = p.data["departure_speed"]
        ve = p.data["escape_speed"]
        if vd < ve:
            return self._answer("escape_excess_speed", "Departure speed is below escape speed", {"error": "departure_speed must be >= escape_speed"}), [Step("Invalid hyperbolic state", f"{vd} < {ve}")]
        v_inf = math.sqrt(vd * vd - ve * ve)
        return self._answer("escape_excess_speed", "Computed hyperbolic excess speed", {"v_inf": v_inf}), [Step("Use v_inf^2 = v_depart^2 - v_escape^2", f"v_inf={v_inf}")]

    def _solve_departure_speed_from_vinf(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        v_inf = p.data["v_inf"]
        ve = p.data["escape_speed"]
        vd = math.sqrt(v_inf * v_inf + ve * ve)
        return self._answer("departure_speed_from_vinf", "Computed departure speed from v_inf and escape speed", {"departure_speed": vd}), [Step("Use v_depart^2 = v_inf^2 + v_escape^2", f"v_depart={vd}")]

    def _solve_sphere_of_influence(self, p: MissionDesignMathematicsProblem) -> tuple[Any, list[Step]]:
        a = p.data["a"]
        mp = p.data["m_planet"]
        ms = p.data["m_sun"]
        r_soi = a * ((mp / ms) ** (2.0 / 5.0))
        return self._answer("sphere_of_influence", "Computed patched-conics sphere of influence radius", {"r_soi": r_soi}), [Step("Use r_soi = a*(m_p/m_s)^(2/5)", f"r_soi={r_soi}")]

    def _expected_value(self, p: MissionDesignMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            return {"key": "topic", "value": "mission_design_mathematics"}

        if p.kind == "delta_v_budget":
            burns = d.get("burns", [])
            margin = d.get("margin", 0.0)
            return {"key": "total_delta_v", "value": sum(burns) + margin}

        if p.kind == "mass_ratio":
            return {"key": "mass_ratio", "value": math.exp(d["delta_v"] / (d["isp"] * self.G0))}

        if p.kind == "propellant_fraction":
            mr = math.exp(d["delta_v"] / (d["isp"] * self.G0))
            return {"key": "propellant_fraction", "value": 1.0 - 1.0 / mr}

        if p.kind == "c3_from_vinf":
            return {"key": "c3", "value": d["v_inf"] * d["v_inf"]}

        if p.kind == "vinf_from_c3":
            return {"key": "v_inf", "value": math.sqrt(d["c3"])}

        if p.kind == "launch_window_synodic":
            val = 1.0 / abs((1.0 / d["period1"]) - (1.0 / d["period2"]))
            return {"key": "synodic_period", "value": val}

        if p.kind == "hohmann_transfer_time":
            a_t = 0.5 * (d["r1"] + d["r2"])
            return {"key": "transfer_time", "value": math.pi * math.sqrt((a_t ** 3) / d["mu"])}

        if p.kind == "hohmann_transfer_delta_v":
            r1, r2, mu = d["r1"], d["r2"], d["mu"]
            a_t = 0.5 * (r1 + r2)
            v1 = math.sqrt(mu / r1)
            v2 = math.sqrt(mu / r2)
            vt1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a_t))
            vt2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a_t))
            total = abs(vt1 - v1) + abs(v2 - vt2)
            return {"key": "total_delta_v", "value": total}

        if p.kind == "phase_angle_hohmann":
            phase = 180.0 - 360.0 * (d["transfer_time"] / d["period_target"])
            return {"key": "phase_angle_deg", "value": (phase + 360.0) % 360.0}

        if p.kind == "plane_change_delta_v":
            di = math.radians(d["delta_i_deg"])
            return {"key": "delta_v", "value": 2.0 * d["v"] * math.sin(0.5 * di)}

        if p.kind == "escape_excess_speed" and d["departure_speed"] >= d["escape_speed"]:
            return {"key": "v_inf", "value": math.sqrt(d["departure_speed"] ** 2 - d["escape_speed"] ** 2)}

        if p.kind == "departure_speed_from_vinf":
            return {"key": "departure_speed", "value": math.sqrt(d["v_inf"] ** 2 + d["escape_speed"] ** 2)}

        if p.kind == "sphere_of_influence":
            return {"key": "r_soi", "value": d["a"] * ((d["m_planet"] / d["m_sun"]) ** (2.0 / 5.0))}

        raise ValueError("Not enough information for verification")

    def _coerce(self, problem: dict[str, Any]) -> MissionDesignMathematicsProblem:
        if isinstance(problem, MissionDesignMathematicsProblem):
            return problem
        return MissionDesignMathematicsProblem(
            kind=problem.get("kind", ""),
            raw_query=problem.get("raw_query", problem.get("raw", "")),
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return {"kind": kind, "raw_query": raw_query, "data": data}

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_optional_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float | None:
        try:
            return MissionDesignMathematicsExpert._extract_number_after(query, anchors, default)
        except Exception:
            return default

    @staticmethod
    def _extract_positive_number_after(query: str, anchors: tuple[str, ...]) -> float:
        value = MissionDesignMathematicsExpert._extract_number_after(query, anchors)
        if value <= 0:
            raise ValueError(f"Expected positive number after {anchors}, got {value}")
        return value

    @staticmethod
    def _extract_nonnegative_number_after(query: str, anchors: tuple[str, ...]) -> float:
        value = MissionDesignMathematicsExpert._extract_number_after(query, anchors)
        if value < 0:
            raise ValueError(f"Expected nonnegative number after {anchors}, got {value}")
        return value

    @staticmethod
    def _extract_list_between_labels(query: str, start_label: str, end_label: str) -> list[float]:
        m = re.search(
            rf"\b{re.escape(start_label)}\b\s*(.*?)\s*(?=\b{re.escape(end_label)}\b|$)",
            query,
            flags=re.IGNORECASE,
        )
        if not m:
            return []
        vals = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", m.group(1), flags=re.IGNORECASE)
        return [float(v) for v in vals]

    @staticmethod
    def _answer(topic: str, conclusion: str, result: dict[str, Any]) -> MissionDesignMathematicsAnswer:
        return MissionDesignMathematicsAnswer(topic=topic, conclusion=conclusion, result=result)
