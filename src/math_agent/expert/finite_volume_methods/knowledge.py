"""Knowledge base for the Finite Volume Methods expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "finite_volume_methods": (
        "Finite volume methods evolve cell-averaged conserved quantities by balancing fluxes through control-volume faces."
    ),
    "cell_average": "A cell average is the mean value of a quantity over a control volume.",
    "total_mass": "Total mass in a 1D uniform grid is sum(U_i)*dx and should be conserved in closed systems.",
    "upwind_flux": "For linear advection, upwind flux uses the upwind state determined by the velocity sign.",
    "lax_friedrichs_flux": "Lax-Friedrichs flux adds numerical dissipation: F=0.5(fL+fR)-0.5*alpha*(UR-UL).",
    "rusanov_flux": "Rusanov flux is local Lax-Friedrichs with alpha from local wave speed bounds.",
    "godunov_flux": "Godunov flux solves a local Riemann problem and uses its physically admissible flux.",
    "cfl_condition": "For explicit 1D advection with upwind flux, stability typically requires CFL = |u| dt/dx <= 1.",
    "stable_timestep": "Given target CFL, stable explicit time step estimate is dt = CFL_target*dx/|u|.",
    "conservation": "A conservative finite volume update preserves total mass up to boundary fluxes and roundoff.",
    "boundedness": "A bounded scheme keeps updated values within admissible physical bounds under suitable conditions.",
    "total_variation": "Total variation TV=sum|U_{i+1}-U_i| helps diagnose oscillations in numerical solutions.",
    "diffusion_flux": "A two-point diffusion flux in 1D is -k (u_R - u_L)/dx across a face.",
    "diffusion_step": "Explicit diffusion step uses U_i^{n+1}=U_i^n+nu(U_{i-1}-2U_i+U_{i+1}), nu=k dt/dx^2.",
    "source_step": "Explicit source update adds dt*S(U,x,t) to the cell average over one step.",
    "reconstruction": "MUSCL reconstruction builds left/right interface states from limited cell slopes.",
    "slope_limiter": "Slope limiters (e.g., minmod) suppress spurious oscillations near sharp gradients.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["finite_volume_methods"],
    "cell_average": ["cell_average"],
    "total_mass": ["total_mass", "conservation"],
    "upwind_flux": ["upwind_flux"],
    "lax_friedrichs_flux": ["lax_friedrichs_flux"],
    "rusanov_flux": ["rusanov_flux"],
    "burgers_godunov_flux": ["godunov_flux"],
    "cfl_number": ["cfl_condition"],
    "stable_dt_from_cfl": ["stable_timestep", "cfl_condition"],
    "advection_upwind_step": ["upwind_flux", "conservation"],
    "advection_lax_friedrichs_step": ["lax_friedrichs_flux", "conservation"],
    "conservative_update_from_fluxes": ["conservation"],
    "conservation_check": ["conservation"],
    "boundedness_check": ["boundedness"],
    "total_variation": ["total_variation"],
    "diffusion_face_flux": ["diffusion_flux"],
    "diffusion_explicit_step": ["diffusion_step", "diffusion_flux"],
    "source_explicit_step": ["source_step"],
    "minmod_slope": ["slope_limiter", "reconstruction"],
    "muscl_interface_reconstruction": ["reconstruction", "slope_limiter"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "finite_volume_methods"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]