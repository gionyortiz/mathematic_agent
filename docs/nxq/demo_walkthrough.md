# NXQ Demo Walkthrough

## Scenario
A high-risk engineering simulation is evaluated for mission readiness using the local NXQ dashboard.

## Visual Proof

The NXQ local lab produces a complete mission-readiness decision flow.

### System Overview

![NXQ System Overview](assets/nxq_system_overview.png)

### Mission Readiness Validator

![Mission Validator Input](assets/nxq_mission_validator_input.png)

### Deterministic BLOCKED Result

![Mission Validator Blocked Result](assets/nxq_mission_validator_blocked_result.png)

### Blocking Factors

![NXQ Blocking Factors](assets/nxq_blocking_factors.png)

### Fault Flags

![NXQ Fault Flags](assets/nxq_fault_flags.png)

### Sensitivity Output

![NXQ Sensitivity Output](assets/nxq_sensitivity_output.png)

### Export Report

![NXQ Export Report](assets/nxq_export_report.png)

## Step 1: Open NXQ Lab
Open the local Streamlit interface and navigate to the NXQ Magnetic Warp Drive Lab tab.

## Step 2: Select Mission Readiness Validator
Set Analysis type to Mission Readiness Validator.

## Step 3: Analyze
Click Analyze to run deterministic readiness classification.

## Result
Readiness: BLOCKED

Blocking factors:
- power_margin
- discharge_safety
- coupling_uniformity
- pulse_repeat_rate_limit

Limiting factors:
- cooldown_capacity

Fault flags:
- thermal_limit_exceeded
- power_limit_exceeded
- any_fault

## Interpretation
NXQ does not only output raw numbers. It identifies why a scenario is blocked, separates blocking versus limiting constraints, and emits governance-ready evidence for review.

## Commercial value
This reduces ambiguity, rework loops, and unsupported simulation decisions by producing a deterministic decision with explainable constraints.

## Proof assets
- assets/nxq_system_overview.png
- assets/nxq_mission_validator_input.png
- assets/nxq_mission_validator_blocked_result.png
- assets/nxq_blocking_factors.png
- assets/nxq_fault_flags.png
- assets/nxq_sensitivity_output.png
- assets/nxq_export_report.png
