"""Knowledge base for the Fluid Dynamics Mathematics expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "fluid_dynamics_mathematics": (
        "Fluid dynamics mathematics studies conservation of mass, momentum, and energy in moving fluids."
    ),
    "reynolds_number": "Reynolds number is Re = rho * v * L / mu and classifies flow regimes.",
    "kinematic_viscosity": "Kinematic viscosity is nu = mu/rho and measures momentum diffusion per unit density.",
    "mach_number": "Mach number M = v/a compares flow speed to local speed of sound.",
    "froude_number": "Froude number Fr = v/sqrt(gL) compares inertia to gravity-wave effects.",
    "euler_number": "Euler number Eu = DeltaP/(rho v^2) compares pressure forces to inertial forces.",
    "weber_number": "Weber number We = rho v^2 L / sigma compares inertia to surface tension.",
    "capillary_number": "Capillary number Ca = mu v / sigma compares viscous forces to surface tension.",
    "strouhal_number": "Strouhal number St = f L / v characterizes unsteady oscillation relative to convection.",
    "dynamic_pressure": "Dynamic pressure is q = 0.5 * rho * v^2.",
    "stagnation_pressure": "For incompressible flow, stagnation pressure is p0 = p + 0.5*rho*v^2.",
    "continuity": "For incompressible steady flow, A1*v1 = A2*v2.",
    "volumetric_flow_rate": "Volumetric flow rate is Q = A*v for average velocity over cross-sectional area.",
    "mass_flow_rate": "Mass flow rate is m_dot = rho*Q.",
    "bernoulli_pressure_drop": "Ignoring losses and elevation change, P1 - P2 = 0.5*rho*(v2^2 - v1^2).",
    "bernoulli_with_elevation": "Including elevation, P1-P2 = 0.5*rho*(v2^2-v1^2) + rho*g*(z2-z1) when losses are neglected.",
    "hydrostatic_pressure": "Hydrostatic pressure increment is Delta P = rho * g * h.",
    "laminar_pipe_drop": "For fully developed laminar pipe flow, Delta P = 32*mu*L*v / D^2.",
    "hydraulic_diameter": "Hydraulic diameter is Dh = 4A/P_wet, extending internal-flow scaling to non-circular ducts.",
    "friction_factor_laminar": "In laminar internal flow, Darcy friction factor is f = 64/Re.",
    "darcy_weisbach": "Darcy-Weisbach pressure loss: DeltaP = f*(L/D)*(rho*v^2/2).",
    "wall_shear_stress": "Wall shear can be estimated by tau_w = f*rho*v^2/8 (Darcy f convention).",
    "head_loss": "Head loss and pressure drop relate by h_f = DeltaP/(rho*g).",
    "newtonian_shear_stress": "Newtonian constitutive law: tau = mu*(du/dy).",
    "couette_shear_rate": "For simple Couette flow, shear rate magnitude is approximately U/h.",
    "pump_power": "Hydraulic pump power is P_hyd = rho*g*Q*H and shaft power is P_hyd/eta.",
    "buoyant_force": "Archimedes force is F_b = rho*g*V_displaced.",
    "stokes_terminal_velocity": "For creeping flow around a sphere, v_t = (2/9)r^2(rho_p-rho_f)g/mu.",
    "compressibility_pressure_change": "Linear bulk-modulus estimate: DeltaP = K*(DeltaRho/Rho0).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["fluid_dynamics_mathematics"],
    "reynolds_number": ["reynolds_number"],
    "kinematic_viscosity": ["kinematic_viscosity"],
    "mach_number": ["mach_number"],
    "froude_number": ["froude_number"],
    "euler_number": ["euler_number"],
    "weber_number": ["weber_number"],
    "capillary_number": ["capillary_number"],
    "strouhal_number": ["strouhal_number"],
    "dynamic_pressure": ["dynamic_pressure"],
    "stagnation_pressure": ["stagnation_pressure"],
    "continuity_velocity": ["continuity"],
    "continuity_area": ["continuity"],
    "volumetric_flow_rate": ["volumetric_flow_rate"],
    "volumetric_flow_rate_pipe": ["volumetric_flow_rate"],
    "mass_flow_rate": ["mass_flow_rate"],
    "bernoulli_pressure_drop": ["bernoulli_pressure_drop"],
    "bernoulli_pressure_drop_with_elevation": ["bernoulli_with_elevation"],
    "hydrostatic_pressure": ["hydrostatic_pressure"],
    "laminar_pipe_pressure_drop": ["laminar_pipe_drop"],
    "hydraulic_diameter": ["hydraulic_diameter"],
    "friction_factor_laminar": ["friction_factor_laminar"],
    "darcy_weisbach_pressure_drop": ["darcy_weisbach"],
    "wall_shear_stress": ["wall_shear_stress"],
    "head_loss_from_pressure_drop": ["head_loss"],
    "pressure_drop_from_head_loss": ["head_loss"],
    "newtonian_shear_stress": ["newtonian_shear_stress"],
    "couette_shear_rate": ["couette_shear_rate"],
    "pump_power": ["pump_power"],
    "buoyant_force": ["buoyant_force"],
    "stokes_terminal_velocity": ["stokes_terminal_velocity"],
    "compressibility_pressure_change": ["compressibility_pressure_change"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "fluid_dynamics_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]