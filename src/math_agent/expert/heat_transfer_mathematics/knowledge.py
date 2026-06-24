"""Knowledge base for the Heat Transfer Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "heat_transfer_mathematics": (
        "Heat transfer mathematics studies thermal energy transport by conduction, convection, radiation, "
        "thermal storage, and transient response using governing formulas and dimensionless groups."
    ),
    "heat_transfer": "Heat transfer is the movement of thermal energy due to temperature differences.",
    "conduction": "Conduction is heat transfer through a material. For 1D steady conduction, q=kADeltaT/L.",
    "convection": "Convection is heat transfer between a surface and moving fluid. Newton cooling gives q=hADeltaT.",
    "radiation": "Gray-body radiation to large surroundings uses q=epsilon*sigma*A*(Ts^4-Tsur^4).",
    "thermal_resistance": "Thermal resistance relates heat rate and temperature difference by q=DeltaT/R.",
    "conduction_resistance": "Plane-wall conduction resistance is R=L/(kA).",
    "convection_resistance": "Convection resistance is R=1/(hA).",
    "sensible_heat": "Sensible heat is Q=m*cp*DeltaT.",
    "latent_heat": "Latent heat is Q=mL for phase change near constant temperature.",
    "heat_flux": "Heat flux is heat rate per unit area, q''=q/A.",
    "thermal_diffusivity": "Thermal diffusivity is alpha=k/(rho*cp).",
    "biot_number": "Biot number is Bi=hLc/k. Lumped-capacitance is typically valid when Bi<0.1.",
    "fourier_number": "Fourier number is Fo=alpha*t/L^2.",
    "lumped_capacitance": "Lumped transient model: T=T_inf+(T0-T_inf)exp(-hAt/(mcp)).",
    "thermal_time_constant": "Lumped thermal time constant is tau=mcp/(hA).",
    "lmtd": "Log-mean temperature difference: LMTD=(DT1-DT2)/ln(DT1/DT2).",
    "heat_exchanger": "Heat exchanger duty in LMTD form is q=U*A*LMTD.",
    "overall_heat_transfer": "Overall heat transfer coefficient follows U=1/(R_total*A) when R_total is in K/W.",
    "fin_analysis": "Straight-fin parameter m=sqrt(hP/(kAc)); insulated-tip efficiency eta=tanh(mL)/(mL).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["heat_transfer_mathematics", "heat_transfer"],
    "conduction_heat_rate": ["conduction"],
    "conduction_resistance": ["conduction_resistance", "thermal_resistance"],
    "convection_heat_rate": ["convection"],
    "convection_resistance": ["convection_resistance", "thermal_resistance"],
    "radiation_heat_rate": ["radiation"],
    "linearized_radiation_coefficient": ["radiation"],
    "sensible_heat": ["sensible_heat"],
    "latent_heat": ["latent_heat"],
    "heat_flux": ["heat_flux"],
    "thermal_diffusivity": ["thermal_diffusivity"],
    "biot_number": ["biot_number", "lumped_capacitance"],
    "fourier_number": ["fourier_number"],
    "lumped_temperature": ["lumped_capacitance", "thermal_time_constant"],
    "thermal_time_constant": ["thermal_time_constant", "lumped_capacitance"],
    "thermal_resistance_series": ["thermal_resistance"],
    "thermal_resistance_parallel": ["thermal_resistance"],
    "heat_rate_from_resistance": ["thermal_resistance"],
    "overall_heat_transfer_coefficient": ["overall_heat_transfer", "thermal_resistance"],
    "wall_temperature_drop": ["thermal_resistance"],
    "log_mean_temperature_difference": ["lmtd", "heat_exchanger"],
    "heat_exchanger_heat_rate": ["heat_exchanger", "lmtd"],
    "fin_parameter": ["fin_analysis"],
    "straight_fin_efficiency": ["fin_analysis"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "heat_transfer_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
