# NXQ Quick Start

Get NXQ running in 10 minutes.

## Prerequisites

- Python 3.13+
- Git
- pip (included with Python)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/[your-org]/nxq.git
cd nxq
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# On macOS / Linux:
source .venv/bin/activate

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1

# On Windows (Command Prompt):
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify installation

```bash
python -m pytest tests/test_nxq_simulation_contract.py -q
```

Expected output:

```
2 passed in 0.XX s
```

## Your First Scenario

### Run the demo

```bash
python examples/nxq_basic_scenario/run_demo.py
```

## Expected Visual Result

After running the demo or opening the local NXQ lab, you should see a deterministic readiness result similar to this:

![NXQ Mission Validator Blocked Result](assets/nxq_mission_validator_blocked_result.png)

A typical blocked result includes:

- readiness status
- blocking factors
- limiting factors
- fault flags
- governance-ready evidence

This will:

1. Load a sample engineering scenario
2. Run the deterministic NXQ engine
3. Execute a Monte Carlo uncertainty analysis
4. Rank parameter sensitivity
5. Map safe/blocked regions
6. Generate a governance report

### Output

You'll see something like:

```
NXQ Scenario Evaluation
======================
Scenario: basic_blocked

Deterministic Result:
  Decision: BLOCKED
  Primary blockers: discharge_safety, coupling_uniformity
  Power margin: 1.5e10 W
  Thermal margin: 2.0e9 W
  Stress margin: 35.0

Monte Carlo (1000 trials):
  Success probability: 0.0
  Confidence interval: (0.0, 0.02)
  Top failure modes:
    - discharge_safety: 65% of failures
    - coupling_uniformity: 25% of failures
    - pulse_repeat_rate_limit: 10% of failures

Sensitivity Ranking:
  1. coil_current (impact: 0.58)
  2. reactor_power (impact: 0.32)
  3. cooling_capacity (impact: 0.10)

Safe Region:
  coil_current: [500, 2000]
  reactor_power: [30e9, 45e9]
  cooling_capacity: [15e9, 25e9]
```

## Using NXQ as a Library

### Import and create a scenario

```python
from math_agent.nxq import NXQScenario, evaluate_nxq_scenario

# Define a scenario
scenario = NXQScenario(
    threshold_profile="mission",
    overrides={
        "coil_current": 1000.0,
        "reactor_power": 40e9,
        "cooling_capacity": 20e9,
        "thermal_peak_limit": 16e9,
        "thermal_efficiency": 0.95,
        "max_coil_temperature": 110.0,
    }
)

# Evaluate deterministically
result = evaluate_nxq_scenario(scenario)

print(f"Decision: {result.readiness_state}")
print(f"Pass/Fail: {result.pass_fail}")
print(f"Faults: {result.fault_flags}")
```

### Run Monte Carlo analysis

```python
from math_agent.nxq import (
    NXQMonteCarloConfig,
    DistributionSpec,
    run_nxq_monte_carlo,
)

config = NXQMonteCarloConfig(
    base_scenario=scenario,
    distributions={
        "coil_current": DistributionSpec(kind="uniform", low=500.0, high=2000.0),
        "reactor_power": DistributionSpec(kind="uniform", low=30e9, high=50e9),
    },
    trials=1000,
    seed=42,
)

mc_result = run_nxq_monte_carlo(config)

print(f"Success probability: {mc_result.success_probability:.2%}")
print(f"Confidence interval: {mc_result.confidence_interval}")
```

### Analyze sensitivity

```python
from math_agent.nxq import analyze_nxq_sensitivity

report = analyze_nxq_sensitivity(
    scenario,
    sweep_ranges={
        "coil_current": (500.0, 2000.0, 5),
        "reactor_power": (30e9, 50e9, 5),
    }
)

print("Top drivers:")
for driver in report.ranked_drivers[:3]:
    print(f"  {driver[0]}: {driver[1]:.3f}")
```

## Test Coverage

Run the full NXQ test suite:

```bash
python -m pytest tests/test_nxq_*.py -v
```

Expected output:

```
tests/test_nxq_simulation_contract.py ........ PASSED
tests/test_nxq_monte_carlo.py ............... PASSED
tests/test_nxq_reproducibility.py ........... PASSED
tests/test_nxq_uncertainty.py ............... PASSED
tests/test_nxq_golden_scenarios.py .......... PASSED
tests/test_nxq_run_ledger.py ............... PASSED
tests/test_nxq_sensitivity.py .............. PASSED
tests/test_nxq_uncertainty_budget.py ........ PASSED
tests/test_nxq_envelope.py ................. PASSED
tests/test_nxq_phase_c.py .................. PASSED
tests/test_nxq_blocker_sweep.py ............ PASSED

24 passed in 1.83s
```

## Next Steps

- Read [Architecture](architecture.md) to understand NXQ design
- Explore [Examples](../examples/) for real-world scenarios
- Check [API Reference](api.md) for detailed function docs
- See [Interpreting Results](interpret_results.md) to understand output

## Troubleshooting

### `ModuleNotFoundError: No module named 'math_agent'`

Ensure you've installed the package and activated the virtual environment:

```bash
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e .
```

### Tests are failing

Check your Python version:

```bash
python --version
```

NXQ requires Python 3.13+.

### Demo script does not run

Verify the examples directory exists:

```bash
ls examples/nxq_basic_scenario/
```

If missing, clone the repository again.

## Support

- Read the [documentation](../)
- Open a [GitHub issue](https://github.com/[your-org]/nxq/issues)
- Start a [discussion](https://github.com/[your-org]/nxq/discussions)
- For paid support, see [Pricing](../edition_matrix.md)

---

Ready to go deeper? See [Architecture](architecture.md) next.
