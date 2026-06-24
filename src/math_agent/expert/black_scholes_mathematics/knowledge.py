"""Knowledge base for the Black-Scholes Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "black_scholes_mathematics": (
        "Black-Scholes mathematics models the theoretical value of European options using "
        "spot price, strike price, risk-free rate, volatility, and time to expiration."
    ),
    "black_scholes_model": (
        "The Black-Scholes model assumes lognormal underlying price dynamics, constant volatility, "
        "constant risk-free rate, no arbitrage, and European exercise."
    ),
    "option_pricing": (
        "Option pricing estimates the fair mathematical value of an option contract under a model."
    ),
    "european_call": (
        "A European call gives the right, but not obligation, to buy the underlying at strike K at expiration."
    ),
    "european_put": (
        "A European put gives the right, but not obligation, to sell the underlying at strike K at expiration."
    ),
    "d1_d2": (
        "In Black-Scholes, d1 and d2 standardize the distance between spot and strike under volatility and time."
    ),
    "option_greeks": (
        "Option Greeks measure sensitivity of option price to inputs such as spot, volatility, time, and rates."
    ),
    "delta": ("Delta measures sensitivity of option value to the underlying price."),
    "gamma": ("Gamma measures sensitivity of Delta to the underlying price."),
    "vega": ("Vega measures sensitivity of option value to volatility."),
    "theta": ("Theta measures sensitivity of option value to time decay."),
    "rho": ("Rho measures sensitivity of option value to the risk-free interest rate."),
    "put_call_parity": ("European put-call parity states C - P = S - K e^(-rT)."),
    "implied_volatility": (
        "Implied volatility is the volatility input that makes a model price match the market price."
    ),
    "intrinsic_value": (
        "Intrinsic value is the immediate exercise value: max(S-K,0) for calls and max(K-S,0) for puts."
    ),
    "time_value": ("Time value is option price minus intrinsic value."),
    "moneyness": ("Moneyness compares spot price to strike price, commonly S/K."),
    "risk_neutral_probability": (
        "In Black-Scholes, N(d2) is commonly interpreted as a risk-neutral probability component for calls."
    ),
    "break_even": (
        "At expiration, call break-even is strike plus premium; put break-even is strike minus premium."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["black_scholes_mathematics", "black_scholes_model", "option_pricing"],
    "d1_d2": ["d1_d2", "black_scholes_model"],
    "call_price": ["european_call", "black_scholes_model"],
    "put_price": ["european_put", "black_scholes_model"],
    "call_delta": ["delta", "option_greeks"],
    "put_delta": ["delta", "option_greeks"],
    "gamma": ["gamma", "option_greeks"],
    "vega": ["vega", "option_greeks"],
    "call_theta": ["theta", "option_greeks"],
    "put_theta": ["theta", "option_greeks"],
    "call_rho": ["rho", "option_greeks"],
    "put_rho": ["rho", "option_greeks"],
    "put_call_parity_check": ["put_call_parity"],
    "implied_volatility": ["implied_volatility", "option_pricing"],
    "intrinsic_value": ["intrinsic_value", "time_value"],
    "time_value": ["time_value", "intrinsic_value"],
    "moneyness": ["moneyness"],
    "break_even": ["break_even"],
    "risk_neutral_probability": ["risk_neutral_probability", "d1_d2"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "black_scholes_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
