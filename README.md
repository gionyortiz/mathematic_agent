# NXQ

**Deterministic-first engineering simulation and decision-support stack.**

NXQ helps engineering teams make safer simulation decisions with reproducible scenario evaluation, uncertainty quantification, sensitivity analysis, and governance-ready evidence.

## Who It Is For

NXQ is for:
- Simulation engineers
- Robotics and aerospace teams
- Engineering consultants
- Research laboratories
- University engineering groups
- Verification and validation teams

Teams that need reproducible decisions, uncertainty quantification, and audit-ready evidence before exposing models to production systems.

## Why NXQ

Most simulation workflows produce numbers. NXQ produces decisions with evidence.

### What you get

```
Input scenario
↓
Deterministic decision (READY / LIMITED / BLOCKED)
↓
Monte Carlo uncertainty analysis
↓
Sensitivity ranking (which parameters matter most)
↓
Safe / marginal / blocked envelope mapping
↓
Run ledger (audit trail)
↓
Governance report (evidence for review)
```

### Key capabilities

- **Deterministic primary logic**: Reproducible scenario decisions with clear fault detection
- **Monte Carlo uncertainty layer**: Quantify how much parameter variation affects outcomes
- **Sensitivity ranking**: Identify which parameters drive the biggest decisions
- **Uncertainty budget**: Decompose variability by source
- **Envelope mapping**: Find safe and blocked parameter regions
- **Golden scenarios**: Regression protection with expected bounds
- **Run ledger**: Complete audit trail with stable hashing
- **V&V and credibility artifacts**: Governance-ready evidence

## Current Status

NXQ Phase A+B+C baseline is frozen.

```
24/24 tests passing
0 skipped
0 xfailed
Deterministic engine: PRIMARY
Monte Carlo: SECONDARY uncertainty layer
API/dashboard/cloud: HELD
Local-only: ACTIVE
```

See [benchmarking/md/NXQ_PHASE_ABC_BASELINE_FROZEN.md](benchmarking/md/NXQ_PHASE_ABC_BASELINE_FROZEN.md) for technical baseline details.

## Quick Start

### Install

```bash
git clone https://github.com/[your-org]/nxq.git
cd nxq
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run tests

```bash
python -m pytest tests/test_nxq_simulation_contract.py -q
```

### Run example scenario

```bash
python examples/nxq_basic_scenario/run_demo.py
```

## NXQ Demo Preview

NXQ includes a local lab interface for deterministic engineering scenario evaluation.

![NXQ Mission Readiness Validator](docs/nxq/assets/nxq_mission_validator_blocked_result.png)

The demo produces:

- deterministic readiness classification
- blocking-factor evidence
- fault-flag evidence
- uncertainty and sensitivity analysis
- report export path

See the full walkthrough: [docs/nxq/demo_walkthrough.md](docs/nxq/demo_walkthrough.md)

## Example Output

Input scenario:
```json
{
  "threshold_profile": "mission",
  "overrides": {
    "coil_current": 1000.0,
    "reactor_power": 40000000000.0,
    "cooling_capacity": 20000000000.0
  }
}
```

Output:
```
Decision: BLOCKED
Primary blocker: discharge_safety
Secondary blockers: coupling_uniformity, pulse_repeat_rate_limit

Uncertainty (1000 trials):
  Success probability: 0.0
  Confidence interval: (0.0, 0.02)

Top sensitivity drivers:
  1. coil_current (impact: 0.58)
  2. reactor_power (impact: 0.32)
  3. cooling_capacity (impact: 0.10)

Safe region candidate:
  coil_current: [500, 2000]
  reactor_power: [30e9, 45e9]
  cooling_capacity: [15e9, 25e9]

Governance evidence:
  - Deterministic contract: v1
  - Run ledger: recorded
  - V&V status: PASS
  - Telemetry: logged
```

## Architecture

```
Scenario Definition
  ├── threshold_profile (testbed / conservative / aggressive / mission)
  └── parameter overrides

Deterministic Engine
  ├── power assessment
  ├── thermal assessment
  ├── structural assessment
  ├── discharge safety
  ├── coupling uniformity
  └── pulse repeat rate

Decision State
  ├── READY (all constraints pass)
  ├── LIMITED (some limits active)
  └── BLOCKED (critical blockers present)

Monte Carlo Layer
  ├── parameter sampling
  ├── repeated deterministic runs
  ├── success probability
  └── failure mode frequency

Sensitivity Analysis
  ├── single parameter sweep
  ├── readiness score range
  ├── pass/fail flip frequency
  └── impact ranking

Envelope Finder
  ├── safe region mapping
  ├── marginal region mapping
  ├── blocked region mapping
  └── boundary constraint ranking

Run Ledger
  ├── stable hash
  ├── input/output provenance
  ├── timestamp
  └── reproducibility tracking

Governance Report
  ├── schema export
  ├── telemetry snapshot
  ├── governance decision
  └── evidence summary
```

## Documentation

**Getting Started:**
- [Quick Start](docs/nxq/quickstart.md) — Install and run your first scenario (10 minutes)
- [Commercial Positioning](docs/nxq/commercial_positioning.md) — What NXQ does and why it matters
- [Architecture](docs/nxq/architecture.md) — Technical design and module overview
- [Interpreting Results](docs/nxq/interpret_results.md) — How to read NXQ output

**For Sales & Pilots:**
- [Edition Matrix](docs/nxq/edition_matrix.md) — Feature comparison and pricing
- [Pilot Offer](docs/nxq/pilot_offer.md) — 30-day validation pilot
- [Discovery Call Script](docs/nxq/discovery_call_script.md) — Sales conversation template
- [Outreach Sequence](docs/nxq/outreach_sequence.md) — Email templates and lead follow-up
- [Lead Scoring Rubric](docs/nxq/lead_scoring_rubric.md) — Prospect qualification framework

**Master Plan:**
- [Commercialization Roadmap](benchmarking/md/NXQ_COMMERCIALIZATION_ROADMAP.md) — 30-day sprint plan (packaging → pilots)
- [Phase A+B+C Baseline](benchmarking/md/NXQ_PHASE_ABC_BASELINE_FROZEN.md) — Technical freeze documentation

**Project Info:**
- [Roadmap](ROADMAP.md) — Features and timeline
- [Changelog](CHANGELOG.md) — Release history
- [Contributing](CONTRIBUTING.md) — Development guidelines

## Editions

| Edition | Price | Best for | Includes |
|---|---:|---|---|
| Community | Free | Individual users, students, evaluators | Deterministic engine, examples, tests, docs |
| Pro | $49–$99/month | Individual engineers, researchers | Advanced reports, templates, priority support |
| Team | $299+/month | Small engineering teams | Shared libraries, governance templates, onboarding |
| Enterprise | Custom | Companies, labs | Private support, custom integration, SLA |

See [Edition Matrix](docs/nxq/edition_matrix.md) for details and [Pilot Offer](docs/nxq/pilot_offer.md) for getting started.

## License

NXQ Community Edition is released under the [MIT License](LICENSE).

Commercial licenses available. See [LICENSE](LICENSE) for terms.

## Contributing

We welcome contributions. See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release history.

## Support

- **GitHub Issues**: [Report bugs or request features](https://github.com/[your-org]/nxq/issues)
- **Discussions**: [Ask questions](https://github.com/[your-org]/nxq/discussions)
- **Pro/Team customers**: Priority email support

## Citation

If NXQ helps your research or project, please cite:

```bibtex
@software{nxq2026,
  title = {NXQ: Deterministic-First Engineering Simulation and Decision Support},
  author = {Your Name},
  year = {2026},
  url = {https://github.com/[your-org]/nxq}
}
```

---

**Ready to try NXQ?** Start with [Quick Start](docs/nxq/quickstart.md) or [run the demo](examples/nxq_basic_scenario).

**Interested in a pilot?** See [Pilot Offer](docs/nxq/pilot_offer.md) or book a discovery call via [Calendly](https://calendly.com/[your-calendly-link]).

**Questions?** Open an [issue](https://github.com/[your-org]/nxq/issues) or start a [discussion](https://github.com/[your-org]/nxq/discussions).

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
