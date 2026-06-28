# NXQ — Commercial Positioning

## Problem

Engineering teams need simulation decisions, not simulation numbers.

Most simulation workflows:
1. Run scenario → get data
2. Manually assess risk → guess
3. Present to review → questioned
4. Re-run with "just one more analysis" → time lost

**Pain:** Uncertainty handling, reproducibility, proof, rework cycles.

## Solution

NXQ combines deterministic decision logic with uncertainty quantification and governance-ready evidence.

```
Input scenario
  ↓
Deterministic decision (READY / LIMITED / BLOCKED)
  ↓
Monte Carlo uncertainty quantification
  ↓
Sensitivity ranking (which parameters matter)
  ↓
Safe/blocked envelope mapping
  ↓
Governance-ready evidence
```

**Result:** Faster decisions, lower rework, defensible outcomes.

## Who it's for

- Simulation engineers
- Robotics and aerospace teams
- Engineering consultants
- Research laboratories
- Verification and validation teams

Teams that need **reproducible scenario decisions** with **evidence** before exposing models to production systems.

## Why NXQ wins

### Core strength: Deterministic-first

Decision comes first. Uncertainty wraps around it.

Unlike "run Monte Carlo and pick the median," NXQ:
- Makes primary decision with clear logic
- Quantifies uncertainty in that decision
- Ranks which parameters matter
- Maps safe and blocked regions

### Built for evidence

Every output includes:
- Version strings (auditable)
- Run ledger (reproducible)
- Governance reports (compliant)
- Telemetry (observable)

Not an afterthought. Built in from the start.

### Local-only by design

- No cloud wiring
- No SaaS dependencies
- No vendor lock-in
- Runs on your machine, your data

You own everything.

## What Prospects Can See Immediately

NXQ is not just a code library. It produces a visible decision workflow.

![NXQ System Overview](assets/nxq_system_overview.png)

A user can:

1. open the local NXQ lab,
2. select Mission Readiness Validator,
3. run analysis,
4. receive a deterministic READY / LIMITED / BLOCKED decision,
5. inspect blocking factors,
6. inspect fault flags,
7. review uncertainty and sensitivity output,
8. export a governance-ready report.

Example blocked result:

![NXQ Blocking Factors](assets/nxq_blocking_factors.png)

This is the commercial proof point: NXQ turns simulation data into decision evidence.

## What you get

### Layer 1: Deterministic decision

```
READY    All constraints pass
LIMITED  Some constraints active (marginal)
BLOCKED  Critical constraints violated (stop)
```

With margins and fault flags for every scenario.

### Layer 2: Monte Carlo uncertainty

Success probability: 0–1 range with 95% confidence interval.

Failure mode frequency ranking (what breaks first).

### Layer 3: Sensitivity analysis

Which parameters drive decisions? Ranked by impact.

Safe/blocked region mapping for parameter space.

### Layer 4: Governance

Schema export (what are the exact contracts).

Telemetry snapshot (audit trail).

Governance report (decision gate).

## Editions

| | Community | Pro | Team | Enterprise |
|---|---|---|---|---|
| Price | Free | $49–99/mo | $299+/mo | Custom |
| For | Evaluators | Individual engineers | Small teams | Organizations |
| Deterministic | ✓ | ✓ | ✓ | ✓ |
| Monte Carlo | ✓ | ✓ | ✓ | ✓ |
| Sensitivity | ✓ | ✓ | ✓ | ✓ |
| Advanced reporting | — | ✓ | ✓ | ✓ |
| Templates | — | ✓ | ✓ | ✓ |
| Shared library | — | — | ✓ | ✓ |
| Priority support | — | ✓ | ✓ | ✓ |

See [Edition Matrix](edition_matrix.md) for full comparison.

## 30-Day Pilot

Not sure NXQ is right?

**Try a 30-day pilot:**

- Solo: $500 (1 workflow)
- Team: $1,500 (3 workflows, 5 seats)
- Enterprise: Custom

Includes onboarding, 2–3 real scenarios, weekly updates, final report with adoption recommendation.

See [Pilot Offer](pilot_offer.md) for details.

## Next steps

1. **Start free:** Download Community Edition
2. **Run first scenario:** `python examples/nxq_basic_scenario/run_demo.py`
3. **Read docs:** [Quick Start](../nxq/quickstart.md) → [Architecture](../nxq/architecture.md) → [Interpret Results](../nxq/interpret_results.md)
4. **Try a pilot:** If you want professional support, book a 30-day pilot
5. **Scale:** Upgrade to Pro/Team as your usage grows

---

**Questions?** Open an issue or start a discussion on GitHub.
