"""Knowledge base for the Mathematical Economics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "mathematical_economics": "Mathematical economics applies optimization, equilibrium analysis, and dynamic systems to economic models.",
    "cobb_douglas_output": "Cobb-Douglas production: Y = A*K^alpha*L^(1-alpha).",
    "price_elasticity_midpoint": "Midpoint elasticity: E = ((Q2-Q1)/((Q1+Q2)/2)) / ((P2-P1)/((P1+P2)/2)).",
    "consumer_surplus_linear": "For linear demand P(Q)=a-bQ at market price p*, consumer surplus is 0.5*(a-p*)*Q* with Q*=(a-p*)/b.",
    "cournot_duopoly_quantity": "Symmetric Cournot with inverse demand P=a-bQ and constant marginal cost c gives q*=(a-c)/(3b).",
    "fisher_real_rate": "Fisher equation (exact): 1+r_real = (1+r_nominal)/(1+inflation).",
    "present_value_annuity": "Present value of level annuity: PV = payment*(1-(1+r)^(-n))/r for r != 0.",
    "crra_utility": "CRRA utility: u(c)=c^(1-gamma)/(1-gamma) for gamma != 1 and c>0.",
    "solow_steady_state": "Cobb-Douglas Solow steady state (no growth): k* = (s/delta)^(1/(1-alpha)) with 0<alpha<1.",
    "gdp_deflator_inflation": "Deflator inflation rate from period 0 to 1: pi = (D1-D0)/D0.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["mathematical_economics"],
    "cobb_douglas_output": ["cobb_douglas_output"],
    "price_elasticity_midpoint": ["price_elasticity_midpoint"],
    "consumer_surplus_linear": ["consumer_surplus_linear"],
    "cournot_duopoly_quantity": ["cournot_duopoly_quantity"],
    "fisher_real_rate": ["fisher_real_rate"],
    "present_value_annuity": ["present_value_annuity"],
    "crra_utility": ["crra_utility"],
    "solow_steady_state": ["solow_steady_state"],
    "gdp_deflator_inflation": ["gdp_deflator_inflation"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "mathematical_economics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
