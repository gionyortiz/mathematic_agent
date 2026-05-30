# 🚀 Mathematical Intelligence System

[![CI](https://github.com/gionyortiz/mathematic_agent/actions/workflows/ci.yml/badge.svg?branch=phase1%2Finit)](https://github.com/gionyortiz/mathematic_agent/actions/workflows/ci.yml)

A full-spectrum mathematical agent — from arithmetic to orbital mechanics — inspired by
the work of Katherine Johnson. Exposed as a **Python library**, a **CLI**, and a **REST API**.

## Architecture

| Tier | Modules |
|------|---------|
| Core | `arithmetic`, `algebra`, `linear_algebra`, `number_theory`, `combinatorics` |
| Spatial | `geometry`, `analytic_geometry`, `topology` |
| Dynamics | `calculus`, `differential_equations`, `numerical_methods` (Euler, RK4, Verlet) |
| Data | `probability`, `statistics` |
| Applied | `orbital_mechanics`, `orbit_propagator` (Verlet), `nbody` (N-body simulator), `rsa` |
| Integration | router + multi-intent classifier (NL → module), personality modes, unified `MathAgent` facade |

```
src/math_agent/
├── core/         # arithmetic, algebra, linear algebra, number theory, combinatorics
├── spatial/      # geometry, analytic geometry, topology
├── dynamics/     # calculus, differential equations, numerical methods
├── data/         # probability, statistics
├── applied/      # orbital mechanics, RSA
├── integration/  # agent brain, router, personality
├── cli.py        # command-line interface
└── api.py        # FastAPI REST server
```

## Install

```powershell
pip install -e .
```

## Use as a library

```python
from math_agent import MathAgent

agent = MathAgent()
agent.calculus.derivative("sin(x)")            # 'cos(x)'
agent.orbital.orbital_velocity(6.771e6)        # ~7672 m/s (LEO)
agent.orbital.hohmann_transfer(6.771e6, 4.216e7)  # GEO transfer burns
agent.rsa.generate_keys(bits=256)
agent.solve("integral of x^2")                 # natural-language routing
```

## Use the CLI

```powershell
math-agent solve "derivative of sin(x)"
math-agent derivative "x**3 + 2*x"
math-agent orbit velocity 6771000
math-agent orbit hohmann 6771000 42160000
math-agent rsa demo "Hi" --bits 256
```

## Use the REST API

```powershell
uvicorn math_agent.api:app --reload
# then open http://127.0.0.1:8000/docs
```

## Test

```powershell
pytest -q
```

## Note on RSA

The RSA module is an **educational** textbook implementation (no OAEP padding).
For production security, use a vetted library such as `cryptography`.
