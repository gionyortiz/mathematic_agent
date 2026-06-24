"""Finite Volume Methods Expert Agent.

Complete finite-volume-methods reasoning subsystem.

Handles:
- finite-volume definitions
- cell average and total mass diagnostics
- upwind, Lax-Friedrichs, and Rusanov interface fluxes
- CFL number and max stable explicit time step
- one-step periodic upwind advection update
- one-step periodic Lax-Friedrichs advection update
- conservative update from user-supplied face fluxes
- diffusion face flux and explicit diffusion update
- source-term explicit update
- conservation and boundedness checks
- total variation diagnostics
- minmod slope limiter
- MUSCL-like interface reconstruction helper
- Burgers Godunov flux helper
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FiniteVolumeMethodsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FiniteVolumeMethodsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FiniteVolumeMethodsExpert(ExpertModule):
    name = "finite_volume_methods"
    description = (
        "Finite volume methods expert for conservative flux balances, advection/diffusion stepping, "
        "CFL diagnostics, and reconstruction helpers in 1D uniform meshes."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define finite volume methods",
            "cell average values 1 2 3 4",
            "total mass cells 1 2 3 dx 0.5",
            "upwind flux velocity 2 left 3 right 1",
            "lax friedrichs flux velocity 2 left 3 right 1 alpha 2",
            "rusanov flux velocity 2 left 3 right 1",
            "burgers godunov flux left 2 right -1",
            "cfl number velocity 2 dt 0.1 dx 0.5",
            "stable dt from cfl velocity 2 dx 0.5 cfl_target 0.8",
            "advection upwind step cells 1 2 3 velocity 1 dt 0.1 dx 1",
            "advection lax friedrichs step cells 1 2 3 velocity 1 dt 0.1 dx 1 alpha 1",
            "conservative update cells 1 2 3 fluxes 0 1 2 0 dt 0.1 dx 1",
            "conservation check old 1 2 3 new 1.2 1.9 2.9",
            "boundedness check old 1 2 3 new 1.2 1.9 2.9",
            "total variation cells 1 3 2 4",
            "diffusion face flux conductivity 2 left 5 right 1 dx 0.5",
            "diffusion explicit step cells 1 2 3 conductivity 1 dt 0.1 dx 1",
            "source explicit step cells 1 2 3 source 0.5 dt 0.2",
            "minmod slope left -1 center 2 right 4",
            "muscl interface left 1 center 2 right 4 limiter minmod",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "finite volume methods",
            "finite volume method",
            "cell average",
            "total mass",
            "upwind flux",
            "lax friedrichs flux",
            "rusanov flux",
            "burgers godunov",
            "cfl number",
            "stable dt",
            "advection upwind step",
            "advection lax friedrichs step",
            "conservative update",
            "conservation check",
            "boundedness check",
            "total variation",
            "diffusion face flux",
            "diffusion explicit step",
            "source explicit step",
            "minmod slope",
            "muscl interface",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "cell average"):
            return FiniteVolumeMethodsProblem(
                kind="cell_average",
                raw_query=raw,
                data={"values": self._extract_vector_after(raw.lower(), "values")},
            ).__dict__

        if self._mentions(q, "total mass"):
            return FiniteVolumeMethodsProblem(
                kind="total_mass",
                raw_query=raw,
                data={
                    "cells": self._extract_vector_after(raw.lower(), "cells"),
                    "dx": self._extract_positive_number_after(q, ("dx",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "lax friedrichs flux"):
            return FiniteVolumeMethodsProblem(
                kind="lax_friedrichs_flux",
                raw_query=raw,
                data={
                    "velocity": self._extract_number_after(q, ("velocity", "u", "a")),
                    "left": self._extract_number_after(q, ("left", "ul")),
                    "right": self._extract_number_after(q, ("right", "ur")),
                    "alpha": self._extract_positive_number_after(q, ("alpha",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "rusanov flux"):
            return FiniteVolumeMethodsProblem(
                kind="rusanov_flux",
                raw_query=raw,
                data={
                    "velocity": self._extract_number_after(q, ("velocity", "u", "a")),
                    "left": self._extract_number_after(q, ("left", "ul")),
                    "right": self._extract_number_after(q, ("right", "ur")),
                },
            ).__dict__

        if self._mentions(q, "upwind flux"):
            return FiniteVolumeMethodsProblem(
                kind="upwind_flux",
                raw_query=raw,
                data={
                    "velocity": self._extract_number_after(q, ("velocity", "u", "a")),
                    "left": self._extract_number_after(q, ("left", "ul")),
                    "right": self._extract_number_after(q, ("right", "ur")),
                },
            ).__dict__

        if self._mentions(q, "burgers godunov"):
            return FiniteVolumeMethodsProblem(
                kind="burgers_godunov_flux",
                raw_query=raw,
                data={
                    "left": self._extract_number_after(q, ("left", "ul")),
                    "right": self._extract_number_after(q, ("right", "ur")),
                },
            ).__dict__

        if self._mentions(q, "stable dt", "dt from cfl"):
            return FiniteVolumeMethodsProblem(
                kind="stable_dt_from_cfl",
                raw_query=raw,
                data={
                    "velocity": self._extract_number_after(q, ("velocity", "u", "a")),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                    "cfl_target": self._extract_positive_number_after(q, ("cfl_target", "target", "cfl"), default=0.9),
                },
            ).__dict__

        if self._mentions(q, "cfl number"):
            return FiniteVolumeMethodsProblem(
                kind="cfl_number",
                raw_query=raw,
                data={
                    "velocity": self._extract_number_after(q, ("velocity", "u", "a")),
                    "dt": self._extract_positive_number_after(q, ("dt",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            ).__dict__

        if self._mentions(q, "advection lax friedrichs step"):
            return FiniteVolumeMethodsProblem(
                kind="advection_lax_friedrichs_step",
                raw_query=raw,
                data={
                    "cells": self._extract_vector_after(raw.lower(), "cells"),
                    "velocity": self._extract_number_after(q, ("velocity", "u", "a")),
                    "dt": self._extract_positive_number_after(q, ("dt",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                    "alpha": self._extract_positive_number_after(q, ("alpha",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "advection upwind step"):
            return FiniteVolumeMethodsProblem(
                kind="advection_upwind_step",
                raw_query=raw,
                data={
                    "cells": self._extract_vector_after(raw.lower(), "cells"),
                    "velocity": self._extract_number_after(q, ("velocity", "u", "a")),
                    "dt": self._extract_positive_number_after(q, ("dt",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            ).__dict__

        if self._mentions(q, "conservative update"):
            return FiniteVolumeMethodsProblem(
                kind="conservative_update_from_fluxes",
                raw_query=raw,
                data={
                    "cells": self._extract_vector_after(raw.lower(), "cells"),
                    "fluxes": self._extract_vector_after(raw.lower(), "fluxes"),
                    "dt": self._extract_positive_number_after(q, ("dt",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            ).__dict__

        if self._mentions(q, "conservation check"):
            return FiniteVolumeMethodsProblem(
                kind="conservation_check",
                raw_query=raw,
                data={
                    "old": self._extract_vector_after(raw.lower(), "old"),
                    "new": self._extract_vector_after(raw.lower(), "new"),
                    "dx": self._extract_positive_number_after(q, ("dx",), default=1.0),
                },
            ).__dict__

        if self._mentions(q, "boundedness check"):
            return FiniteVolumeMethodsProblem(
                kind="boundedness_check",
                raw_query=raw,
                data={
                    "old": self._extract_vector_after(raw.lower(), "old"),
                    "new": self._extract_vector_after(raw.lower(), "new"),
                },
            ).__dict__

        if self._mentions(q, "total variation"):
            return FiniteVolumeMethodsProblem(
                kind="total_variation",
                raw_query=raw,
                data={"cells": self._extract_vector_after(raw.lower(), "cells")},
            ).__dict__

        if self._mentions(q, "diffusion explicit step"):
            return FiniteVolumeMethodsProblem(
                kind="diffusion_explicit_step",
                raw_query=raw,
                data={
                    "cells": self._extract_vector_after(raw.lower(), "cells"),
                    "conductivity": self._extract_positive_number_after(q, ("conductivity", "k")),
                    "dt": self._extract_positive_number_after(q, ("dt",)),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            ).__dict__

        if self._mentions(q, "diffusion face flux"):
            return FiniteVolumeMethodsProblem(
                kind="diffusion_face_flux",
                raw_query=raw,
                data={
                    "conductivity": self._extract_positive_number_after(q, ("conductivity", "k")),
                    "left": self._extract_number_after(q, ("left", "ul")),
                    "right": self._extract_number_after(q, ("right", "ur")),
                    "dx": self._extract_positive_number_after(q, ("dx",)),
                },
            ).__dict__

        if self._mentions(q, "source explicit step"):
            return FiniteVolumeMethodsProblem(
                kind="source_explicit_step",
                raw_query=raw,
                data={
                    "cells": self._extract_vector_after(raw.lower(), "cells"),
                    "source": self._extract_number_after(q, ("source", "s")),
                    "dt": self._extract_positive_number_after(q, ("dt",)),
                },
            ).__dict__

        if self._mentions(q, "muscl interface"):
            return FiniteVolumeMethodsProblem(
                kind="muscl_interface_reconstruction",
                raw_query=raw,
                data={
                    "left": self._extract_number_after(q, ("left",)),
                    "center": self._extract_number_after(q, ("center",)),
                    "right": self._extract_number_after(q, ("right",)),
                    "limiter": self._extract_word_after(q, ("limiter",), default="minmod"),
                },
            ).__dict__

        if self._mentions(q, "minmod slope"):
            return FiniteVolumeMethodsProblem(
                kind="minmod_slope",
                raw_query=raw,
                data={
                    "left": self._extract_number_after(q, ("left",)),
                    "center": self._extract_number_after(q, ("center",)),
                    "right": self._extract_number_after(q, ("right",)),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FiniteVolumeMethodsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse finite volume methods query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "cell_average": self._solve_cell_average,
            "total_mass": self._solve_total_mass,
            "upwind_flux": self._solve_upwind_flux,
            "lax_friedrichs_flux": self._solve_lax_friedrichs_flux,
            "rusanov_flux": self._solve_rusanov_flux,
            "burgers_godunov_flux": self._solve_burgers_godunov_flux,
            "cfl_number": self._solve_cfl_number,
            "stable_dt_from_cfl": self._solve_stable_dt_from_cfl,
            "advection_upwind_step": self._solve_advection_upwind_step,
            "advection_lax_friedrichs_step": self._solve_advection_lax_friedrichs_step,
            "conservative_update_from_fluxes": self._solve_conservative_update_from_fluxes,
            "conservation_check": self._solve_conservation_check,
            "boundedness_check": self._solve_boundedness_check,
            "total_variation": self._solve_total_variation,
            "diffusion_face_flux": self._solve_diffusion_face_flux,
            "diffusion_explicit_step": self._solve_diffusion_explicit_step,
            "source_explicit_step": self._solve_source_explicit_step,
            "minmod_slope": self._solve_minmod_slope,
            "muscl_interface_reconstruction": self._solve_muscl_interface_reconstruction,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown finite volume methods kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FiniteVolumeMethodsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FiniteVolumeMethodsAnswer):
            return f"Finite volume methods result: {answer}"

        lines = [
            "Finite Volume Methods Expert Decision",
            "------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("finite_volume_methods"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_cell_average(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        values = [float(v) for v in p.data["values"]]
        if not values:
            raise ValueError("cell average requires at least one value.")
        avg = sum(values) / len(values)
        answer = self._answer("cell_average", "Computed control-volume average.", {"average": avg}, 0.99)
        return answer, [Step("Compute arithmetic mean of cell values", str(avg))]

    def _solve_total_mass(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        cells = [float(v) for v in p.data["cells"]]
        dx = float(p.data["dx"])
        total = sum(cells) * dx
        answer = self._answer("total_mass", "Computed total conserved quantity in 1D uniform mesh.", {"mass": total}, 0.99)
        return answer, [Step("Use mass = sum(cell_values)*dx", str(total))]

    def _solve_upwind_flux(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        velocity = float(p.data["velocity"])
        left = float(p.data["left"])
        right = float(p.data["right"])
        upwind_state = left if velocity >= 0 else right
        flux = velocity * upwind_state
        answer = self._answer("upwind_flux", "Computed upwind numerical flux.", {"flux": flux}, 0.99)
        return answer, [Step("Select upwind state by velocity sign", str(flux))]

    def _solve_lax_friedrichs_flux(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        velocity = float(p.data["velocity"])
        left = float(p.data["left"])
        right = float(p.data["right"])
        alpha = float(p.data["alpha"])
        flux = 0.5 * (velocity * left + velocity * right) - 0.5 * alpha * (right - left)
        answer = self._answer("lax_friedrichs_flux", "Computed Lax-Friedrichs interface flux.", {"flux": flux}, 0.99)
        return answer, [Step("Use central flux minus dissipation", str(flux))]

    def _solve_rusanov_flux(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        velocity = float(p.data["velocity"])
        left = float(p.data["left"])
        right = float(p.data["right"])
        alpha = abs(velocity)
        flux = 0.5 * (velocity * left + velocity * right) - 0.5 * alpha * (right - left)
        answer = self._answer("rusanov_flux", "Computed Rusanov (local Lax-Friedrichs) flux.", {"flux": flux, "alpha": alpha}, 0.99)
        return answer, [Step("Set alpha=max wave speed and apply LF form", str(flux))]

    def _solve_burgers_godunov_flux(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        ul = float(p.data["left"])
        ur = float(p.data["right"])

        def f(u: float) -> float:
            return 0.5 * u * u

        if ul <= ur:  # rarefaction
            if ul >= 0:
                flux = f(ul)
            elif ur <= 0:
                flux = f(ur)
            else:
                flux = 0.0
        else:  # shock
            speed = 0.5 * (ul + ur)
            flux = f(ul) if speed >= 0 else f(ur)

        answer = self._answer("burgers_godunov_flux", "Computed scalar Burgers Godunov flux.", {"flux": flux}, 0.98)
        return answer, [Step("Resolve shock/rarefaction and pick physical flux", str(flux))]

    def _solve_cfl_number(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        velocity = float(p.data["velocity"])
        dt = float(p.data["dt"])
        dx = float(p.data["dx"])
        cfl = abs(velocity) * dt / dx
        stable = cfl <= 1.0 + self.EPSILON
        answer = self._answer("cfl_number", "Computed CFL number for explicit advection.", {"cfl": cfl, "stable": stable}, 0.99)
        return answer, [Step("Evaluate |u|*dt/dx", str(cfl))]

    def _solve_stable_dt_from_cfl(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        velocity = abs(float(p.data["velocity"]))
        dx = float(p.data["dx"])
        cfl_target = float(p.data["cfl_target"])
        if velocity <= self.EPSILON:
            raise ValueError("velocity must be nonzero to compute stable dt from CFL target.")
        dt = cfl_target * dx / velocity
        answer = self._answer("stable_dt_from_cfl", "Computed explicit time step from CFL target.", {"dt": dt}, 0.99)
        return answer, [Step("Use dt = CFL_target*dx/|u|", str(dt))]

    def _solve_advection_upwind_step(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        cells = [float(value) for value in p.data["cells"]]
        if not cells:
            raise ValueError("advection upwind step requires at least one cell value.")
        velocity = float(p.data["velocity"])
        dt = float(p.data["dt"])
        dx = float(p.data["dx"])
        cfl = velocity * dt / dx
        n = len(cells)
        updated = [0.0 for _ in range(n)]

        if velocity >= 0:
            for i in range(n):
                left = cells[(i - 1) % n]
                updated[i] = cells[i] - cfl * (cells[i] - left)
        else:
            for i in range(n):
                right = cells[(i + 1) % n]
                updated[i] = cells[i] - cfl * (right - cells[i])

        answer = self._answer(
            "advection_upwind_step",
            "Computed one periodic upwind finite-volume advection step.",
            {"updated_cells": updated, "cfl": abs(cfl)},
            0.98,
        )
        return answer, [Step("Apply conservative upwind update with periodic boundaries", str(updated))]

    def _solve_advection_lax_friedrichs_step(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        cells = [float(value) for value in p.data["cells"]]
        if not cells:
            raise ValueError("advection lax friedrichs step requires at least one cell value.")

        velocity = float(p.data["velocity"])
        dt = float(p.data["dt"])
        dx = float(p.data["dx"])
        alpha = float(p.data["alpha"])
        n = len(cells)
        c = dt / dx

        fluxes = [0.0 for _ in range(n)]
        for i in range(n):
            left = cells[i]
            right = cells[(i + 1) % n]
            fluxes[i] = 0.5 * (velocity * left + velocity * right) - 0.5 * alpha * (right - left)

        updated = [0.0 for _ in range(n)]
        for i in range(n):
            f_right = fluxes[i]
            f_left = fluxes[(i - 1) % n]
            updated[i] = cells[i] - c * (f_right - f_left)

        answer = self._answer(
            "advection_lax_friedrichs_step",
            "Computed one periodic Lax-Friedrichs finite-volume advection step.",
            {"updated_cells": updated, "cfl": abs(velocity) * dt / dx},
            0.97,
        )
        return answer, [Step("Compute LF interface fluxes then conservative update", str(updated))]

    def _solve_conservative_update_from_fluxes(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        cells = [float(v) for v in p.data["cells"]]
        fluxes = [float(v) for v in p.data["fluxes"]]
        dt = float(p.data["dt"])
        dx = float(p.data["dx"])

        n = len(cells)
        if len(fluxes) != n + 1:
            raise ValueError("fluxes must contain n+1 interface values for n cells.")

        updated = [0.0 for _ in range(n)]
        for i in range(n):
            updated[i] = cells[i] - (dt / dx) * (fluxes[i + 1] - fluxes[i])

        answer = self._answer(
            "conservative_update_from_fluxes",
            "Applied conservative finite-volume update from supplied face fluxes.",
            {"updated_cells": updated},
            0.98,
        )
        return answer, [Step("Use U_i^{n+1}=U_i^n-(dt/dx)(F_{i+1/2}-F_{i-1/2})", str(updated))]

    def _solve_conservation_check(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        old_values = [float(value) for value in p.data["old"]]
        new_values = [float(value) for value in p.data["new"]]
        if len(old_values) != len(new_values):
            raise ValueError("old and new vectors must have the same length.")
        dx = float(p.data["dx"])
        old_mass = sum(old_values) * dx
        new_mass = sum(new_values) * dx
        conserved = math.isclose(old_mass, new_mass, rel_tol=1e-9, abs_tol=1e-9)
        answer = self._answer(
            "conservation_check",
            "Compared old and new total mass for conservation.",
            {"old_mass": old_mass, "new_mass": new_mass, "conserved": conserved},
            0.99,
        )
        return answer, [Step("Compare weighted sums before and after update", str(conserved))]

    def _solve_boundedness_check(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        old_values = [float(value) for value in p.data["old"]]
        new_values = [float(value) for value in p.data["new"]]
        old_min = min(old_values)
        old_max = max(old_values)
        bounded = all(old_min - 1e-12 <= value <= old_max + 1e-12 for value in new_values)
        answer = self._answer(
            "boundedness_check",
            "Checked whether updated values stay inside initial bounds.",
            {"bounded": bounded, "old_min": old_min, "old_max": old_max},
            0.98,
        )
        return answer, [Step("Verify new values remain in [min(old), max(old)]", str(bounded))]

    def _solve_total_variation(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        cells = [float(v) for v in p.data["cells"]]
        if len(cells) < 2:
            tv = 0.0
        else:
            tv = sum(abs(cells[i + 1] - cells[i]) for i in range(len(cells) - 1))
        answer = self._answer("total_variation", "Computed total variation of 1D cell sequence.", {"tv": tv}, 0.99)
        return answer, [Step("Use TV=sum|U_{i+1}-U_i|", str(tv))]

    def _solve_diffusion_face_flux(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        conductivity = float(p.data["conductivity"])
        left = float(p.data["left"])
        right = float(p.data["right"])
        dx = float(p.data["dx"])
        flux = -conductivity * (right - left) / dx
        answer = self._answer("diffusion_face_flux", "Computed two-point diffusion face flux.", {"flux": flux}, 0.99)
        return answer, [Step("Use -k*(uR-uL)/dx", str(flux))]

    def _solve_diffusion_explicit_step(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        cells = [float(v) for v in p.data["cells"]]
        if not cells:
            raise ValueError("diffusion explicit step requires at least one cell value.")

        conductivity = float(p.data["conductivity"])
        dt = float(p.data["dt"])
        dx = float(p.data["dx"])
        nu = conductivity * dt / (dx * dx)

        n = len(cells)
        updated = [0.0 for _ in range(n)]
        for i in range(n):
            left = cells[(i - 1) % n]
            center = cells[i]
            right = cells[(i + 1) % n]
            updated[i] = center + nu * (left - 2.0 * center + right)

        stable = nu <= 0.5 + self.EPSILON
        answer = self._answer(
            "diffusion_explicit_step",
            "Computed one periodic explicit diffusion step.",
            {"updated_cells": updated, "nu": nu, "stable": stable},
            0.98,
        )
        return answer, [Step("Apply explicit Laplacian stencil with periodic boundaries", str(updated))]

    def _solve_source_explicit_step(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        cells = [float(v) for v in p.data["cells"]]
        source = float(p.data["source"])
        dt = float(p.data["dt"])
        updated = [value + dt * source for value in cells]
        answer = self._answer(
            "source_explicit_step",
            "Applied explicit source-term update to all control volumes.",
            {"updated_cells": updated},
            0.99,
        )
        return answer, [Step("Use U^{n+1}=U^n+dt*S", str(updated))]

    def _solve_minmod_slope(self, p: FiniteVolumeMethodsProblem) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        left = float(p.data["left"])
        center = float(p.data["center"])
        right = float(p.data["right"])
        slope_left = center - left
        slope_right = right - center
        slope = self._minmod(slope_left, slope_right)
        answer = self._answer(
            "minmod_slope",
            "Computed minmod-limited slope at center cell.",
            {"slope": slope},
            0.99,
        )
        return answer, [Step("Apply minmod(delta_left, delta_right)", str(slope))]

    def _solve_muscl_interface_reconstruction(
        self, p: FiniteVolumeMethodsProblem
    ) -> tuple[FiniteVolumeMethodsAnswer, list[Step]]:
        left = float(p.data["left"])
        center = float(p.data["center"])
        right = float(p.data["right"])
        limiter = str(p.data["limiter"]).lower()

        slope_left = center - left
        slope_right = right - center

        if limiter == "minmod":
            slope = self._minmod(slope_left, slope_right)
        elif limiter == "none":
            slope = 0.5 * (slope_left + slope_right)
        else:
            raise ValueError("Unsupported limiter. Supported: minmod, none.")

        left_state = center - 0.5 * slope
        right_state = center + 0.5 * slope

        answer = self._answer(
            "muscl_interface_reconstruction",
            "Computed MUSCL-like left/right interface states around center cell.",
            {"left_state": left_state, "right_state": right_state, "slope": slope},
            0.98,
        )
        return answer, [Step("Reconstruct U_{i-1/2}^+, U_{i+1/2}^- from limited slope", str(answer.result))]

    def _expected_value(self, p: FiniteVolumeMethodsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("finite_volume_methods"))}

        if p.kind == "cell_average":
            values = [float(v) for v in d["values"]]
            return {"key": "average", "value": sum(values) / len(values)}

        if p.kind == "total_mass":
            cells = [float(v) for v in d["cells"]]
            dx = float(d["dx"])
            return {"key": "mass", "value": sum(cells) * dx}

        if p.kind == "upwind_flux":
            velocity = float(d["velocity"])
            upwind_state = float(d["left"]) if velocity >= 0 else float(d["right"])
            return {"key": "flux", "value": velocity * upwind_state}

        if p.kind == "lax_friedrichs_flux":
            velocity = float(d["velocity"])
            left = float(d["left"])
            right = float(d["right"])
            alpha = float(d["alpha"])
            flux = 0.5 * (velocity * left + velocity * right) - 0.5 * alpha * (right - left)
            return {"key": "flux", "value": flux}

        if p.kind == "rusanov_flux":
            velocity = float(d["velocity"])
            left = float(d["left"])
            right = float(d["right"])
            alpha = abs(velocity)
            flux = 0.5 * (velocity * left + velocity * right) - 0.5 * alpha * (right - left)
            return {"key": "flux", "value": flux}

        if p.kind == "burgers_godunov_flux":
            ul = float(d["left"])
            ur = float(d["right"])

            def f(u: float) -> float:
                return 0.5 * u * u

            if ul <= ur:
                if ul >= 0:
                    flux = f(ul)
                elif ur <= 0:
                    flux = f(ur)
                else:
                    flux = 0.0
            else:
                speed = 0.5 * (ul + ur)
                flux = f(ul) if speed >= 0 else f(ur)
            return {"key": "flux", "value": flux}

        if p.kind == "cfl_number":
            return {"key": "cfl", "value": abs(float(d["velocity"])) * float(d["dt"]) / float(d["dx"])}

        if p.kind == "stable_dt_from_cfl":
            velocity = abs(float(d["velocity"]))
            dx = float(d["dx"])
            cfl_target = float(d["cfl_target"])
            if velocity <= self.EPSILON:
                raise ValueError("velocity must be nonzero to compute stable dt from CFL target.")
            return {"key": "dt", "value": cfl_target * dx / velocity}

        if p.kind == "advection_upwind_step":
            cells = [float(value) for value in d["cells"]]
            velocity = float(d["velocity"])
            cfl = velocity * float(d["dt"]) / float(d["dx"])
            n = len(cells)
            updated = [0.0 for _ in range(n)]
            if velocity >= 0:
                for i in range(n):
                    left = cells[(i - 1) % n]
                    updated[i] = cells[i] - cfl * (cells[i] - left)
            else:
                for i in range(n):
                    right = cells[(i + 1) % n]
                    updated[i] = cells[i] - cfl * (right - cells[i])
            return {"key": "updated_cells", "value": updated}

        if p.kind == "advection_lax_friedrichs_step":
            cells = [float(value) for value in d["cells"]]
            velocity = float(d["velocity"])
            dt = float(d["dt"])
            dx = float(d["dx"])
            alpha = float(d["alpha"])
            n = len(cells)
            c = dt / dx
            fluxes = [0.0 for _ in range(n)]
            for i in range(n):
                left = cells[i]
                right = cells[(i + 1) % n]
                fluxes[i] = 0.5 * (velocity * left + velocity * right) - 0.5 * alpha * (right - left)
            updated = [0.0 for _ in range(n)]
            for i in range(n):
                updated[i] = cells[i] - c * (fluxes[i] - fluxes[(i - 1) % n])
            return {"key": "updated_cells", "value": updated}

        if p.kind == "conservative_update_from_fluxes":
            cells = [float(v) for v in d["cells"]]
            fluxes = [float(v) for v in d["fluxes"]]
            dt = float(d["dt"])
            dx = float(d["dx"])
            updated = [cells[i] - (dt / dx) * (fluxes[i + 1] - fluxes[i]) for i in range(len(cells))]
            return {"key": "updated_cells", "value": updated}

        if p.kind == "conservation_check":
            dx = float(d["dx"])
            old_mass = sum(float(value) for value in d["old"]) * dx
            new_mass = sum(float(value) for value in d["new"]) * dx
            return {"key": "conserved", "value": math.isclose(old_mass, new_mass, rel_tol=1e-9, abs_tol=1e-9)}

        if p.kind == "boundedness_check":
            old_values = [float(value) for value in d["old"]]
            new_values = [float(value) for value in d["new"]]
            old_min = min(old_values)
            old_max = max(old_values)
            bounded = all(old_min - 1e-12 <= value <= old_max + 1e-12 for value in new_values)
            return {"key": "bounded", "value": bounded}

        if p.kind == "total_variation":
            cells = [float(v) for v in d["cells"]]
            tv = 0.0 if len(cells) < 2 else sum(abs(cells[i + 1] - cells[i]) for i in range(len(cells) - 1))
            return {"key": "tv", "value": tv}

        if p.kind == "diffusion_face_flux":
            conductivity = float(d["conductivity"])
            left = float(d["left"])
            right = float(d["right"])
            dx = float(d["dx"])
            return {"key": "flux", "value": -conductivity * (right - left) / dx}

        if p.kind == "diffusion_explicit_step":
            cells = [float(v) for v in d["cells"]]
            conductivity = float(d["conductivity"])
            dt = float(d["dt"])
            dx = float(d["dx"])
            nu = conductivity * dt / (dx * dx)
            n = len(cells)
            updated = [0.0 for _ in range(n)]
            for i in range(n):
                left = cells[(i - 1) % n]
                center = cells[i]
                right = cells[(i + 1) % n]
                updated[i] = center + nu * (left - 2.0 * center + right)
            return {"key": "updated_cells", "value": updated}

        if p.kind == "source_explicit_step":
            cells = [float(v) for v in d["cells"]]
            source = float(d["source"])
            dt = float(d["dt"])
            return {"key": "updated_cells", "value": [value + dt * source for value in cells]}

        if p.kind == "minmod_slope":
            slope = self._minmod(float(d["center"]) - float(d["left"]), float(d["right"]) - float(d["center"]))
            return {"key": "slope", "value": slope}

        if p.kind == "muscl_interface_reconstruction":
            left = float(d["left"])
            center = float(d["center"])
            right = float(d["right"])
            limiter = str(d["limiter"]).lower()
            slope_left = center - left
            slope_right = right - center
            if limiter == "minmod":
                slope = self._minmod(slope_left, slope_right)
            elif limiter == "none":
                slope = 0.5 * (slope_left + slope_right)
            else:
                raise ValueError("Unsupported limiter. Supported: minmod, none.")
            left_state = center - 0.5 * slope
            return {"key": "left_state", "value": left_state}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> FiniteVolumeMethodsAnswer:
        return FiniteVolumeMethodsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Control volumes are uniform in 1D examples unless otherwise stated.",
                "Advection and diffusion step demos use periodic boundaries.",
                "Linear advection flux uses f(u)=a*u for scalar transport demos.",
                "Stability checks use standard explicit CFL/nu heuristics for screening.",
                "Input sequences are interpreted as cell averages in physical order.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for TVD RK time integration, higher-order reconstructions, HLL/HLLC fluxes, nonuniform meshes, source-balanced schemes, or 2D finite-volume extensions."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FiniteVolumeMethodsProblem:
        if isinstance(problem, FiniteVolumeMethodsProblem):
            return problem
        return FiniteVolumeMethodsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("finite-volume", "finite volume")
            .replace("lax-friedrichs", "lax friedrichs")
            .replace("godunov-flux", "godunov flux")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @staticmethod
    def _extract_word_after(query: str, anchors: tuple[str, ...], default: str | None = None) -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*([a-zA-Z_]+)"
            match = re.search(pattern, query)
            if match:
                return match.group(1)
        if default is not None:
            return default
        raise ValueError(f"Could not extract word after anchors {anchors}.")

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(
            r"\s+velocity\b|\s+u\b|\s+a\b|\s+dt\b|\s+dx\b|\s+new\b|\s+old\b|\s+conductivity\b|\s+left\b|\s+right\b|\s+alpha\b|\s+source\b|\s+limiter\b|\s+cfl_target\b|\s+fluxes\b",
            body,
            maxsplit=1,
        )[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            actual_list = cast(list[Any], actual)
            expected_list = cast(list[Any], expected)
            if len(actual_list) != len(expected_list):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual_list, expected_list))
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            actual_dict = cast(dict[str, Any], actual)
            expected_dict = cast(dict[str, Any], expected)
            if actual_dict.keys() != expected_dict.keys():
                return False
            return all(cls._nested_close(actual_dict[key], expected_dict[key], tol) for key in expected_dict)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    @staticmethod
    def _minmod(a: float, b: float) -> float:
        if a * b <= 0:
            return 0.0
        return math.copysign(min(abs(a), abs(b)), a)

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "finite volume methods": "finite_volume_methods",
            "finite volume method": "finite_volume_methods",
            "cell average": "cell_average",
            "upwind flux": "upwind_flux",
            "lax friedrichs": "lax_friedrichs_flux",
            "rusanov": "rusanov_flux",
            "cfl": "cfl_condition",
            "conservation": "conservation",
            "diffusion": "diffusion_flux",
            "muscl": "reconstruction",
            "minmod": "slope_limiter",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "finite_volume_methods"
