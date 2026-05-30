"""Streamlit dashboard for the Mathematical Intelligence System.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import streamlit as st

from math_agent import MathAgent
from math_agent.viz import plots

st.set_page_config(page_title="Mathematical Intelligence System", page_icon="🚀", layout="wide")

agent = MathAgent()

st.title("🚀 Mathematical Intelligence System")
st.caption("From arithmetic to orbital mechanics — inspired by Katherine Johnson.")

tab_solve, tab_calc, tab_orbit, tab_rsa = st.tabs(
    ["🧠 NL Solver", "∫ Calculus", "🛰️ Orbit Lab", "🔐 RSA"]
)

with tab_solve:
    st.subheader("Natural-language solver")
    mode = st.selectbox("Personality mode", ["engineer", "navigator", "cryptographer", "analyst", "tutor"])
    query = st.text_input("Ask a math question", "derivative of sin(x), then integrate x^2")
    if st.button("Solve", key="solve"):
        agent.set_mode(mode)
        st.success(agent.solve(query))
        st.json(agent.plan(query))

with tab_calc:
    st.subheader("Symbolic calculus")
    expr = st.text_input("Expression", "x**3 + 2*x", key="calc_expr")
    col1, col2 = st.columns(2)
    if col1.button("Differentiate"):
        col1.code(agent.calculus.derivative(expr))
    if col2.button("Integrate"):
        col2.code(agent.calculus.integral(expr))

with tab_orbit:
    st.subheader("Verlet orbit propagation")
    altitude_km = st.slider("Orbit altitude (km)", 200, 36000, 400, step=100)
    steps = st.slider("Steps", 100, 5000, 1200, step=100)
    dt = st.slider("Timestep (s)", 1, 60, 10)
    if st.button("Propagate orbit"):
        state = agent.propagator.circular_orbit(altitude_km * 1000, dt=float(dt), steps=steps)
        col_a, col_b = st.columns(2)
        col_a.pyplot(plots.plot_orbit(state, agent.propagator.radius, f"Orbit @ {altitude_km} km"))
        col_b.pyplot(plots.plot_energy_drift(state))
        st.json(state.as_dict())

with tab_rsa:
    st.subheader("Textbook RSA (educational)")
    text = st.text_input("Message", "Hi", key="rsa_text")
    bits = st.select_slider("Prime bits", options=[64, 128, 256, 512], value=256)
    if st.button("Encrypt + decrypt round-trip"):
        keys = agent.rsa.generate_keys(bits=bits)
        cipher = agent.rsa.encrypt_text(text, keys.public)
        recovered = agent.rsa.decrypt_text(cipher, keys.private)
        st.write("**Public key (e, n):**", keys.public)
        st.write("**Cipher:**", cipher)
        st.write("**Recovered:**", recovered)
        st.warning("Textbook RSA — for production use OAEP padding (cryptography / PyCryptodome).")
