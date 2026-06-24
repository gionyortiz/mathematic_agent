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
| Applied | `orbital_mechanics`, `orbit_propagator` (Verlet), `nbody` (N-body simulator), `rsa`, `monte_carlo` |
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
agent.monte_carlo.estimate_pi(samples=100000, seed=42)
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

## Monte Carlo API examples

```powershell
curl -X POST http://127.0.0.1:8000/monte-carlo/pi -H "Content-Type: application/json" -d '{"samples":200000,"seed":42}'
curl -X POST http://127.0.0.1:8000/monte-carlo/integral -H "Content-Type: application/json" -d '{"expression":"x**2","a":0,"b":1,"samples":150000,"seed":7}'
curl -X POST http://127.0.0.1:8000/monte-carlo/random-walk -H "Content-Type: application/json" -d '{"steps":200,"trials":10000,"seed":99}'
curl -X POST http://127.0.0.1:8000/monte-carlo/integral-antithetic -H "Content-Type: application/json" -d '{"expression":"exp(x)","a":0,"b":1,"pairs":80000,"seed":13}'
curl -X POST http://127.0.0.1:8000/monte-carlo/random-walk-2d -H "Content-Type: application/json" -d '{"steps":300,"trials":10000,"sample_paths":20,"seed":11}'
curl -X POST http://127.0.0.1:8000/monte-carlo/brownian-1d -H "Content-Type: application/json" -d '{"horizon":1.0,"steps":500,"paths":5000,"sample_paths":30,"seed":5}'
curl -X POST http://127.0.0.1:8000/monte-carlo/option-price -H "Content-Type: application/json" -d '{"s0":100,"strike":100,"maturity":1,"rate":0.05,"sigma":0.2,"paths":200000,"option_type":"call","antithetic":true,"seed":42}'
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
