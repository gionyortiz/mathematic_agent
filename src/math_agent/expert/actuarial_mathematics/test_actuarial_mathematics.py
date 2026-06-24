"""Focused tests for the Actuarial Mathematics expert package.

These tests live inside the expert folder to match the requested package
structure while validating the full parse/solve/verify/explain pipeline.
"""

from __future__ import annotations

import math

from math_agent.expert import ActuarialMathematicsExpert


def test_present_and_future_value() -> None:
    expert = ActuarialMathematicsExpert()

    pv = expert.run("present value of 1000 after 5 years at 4%")
    assert pv.ok
    assert pv.verified
    assert math.isclose(pv.answer.result["present_value"], 1000 / (1.04**5), rel_tol=1e-9)

    fv = expert.run("future value of 1000 for 5 years at 4%")
    assert fv.ok
    assert fv.verified
    assert math.isclose(fv.answer.result["future_value"], 1000 * (1.04**5), rel_tol=1e-9)


def test_annuities_and_perpetuity() -> None:
    expert = ActuarialMathematicsExpert()

    ann_immediate = expert.run("annuity immediate payment 500 for 10 years at 3%")
    assert ann_immediate.ok
    assert ann_immediate.verified

    ann_due = expert.run("annuity due payment 500 for 10 years at 3%")
    assert ann_due.ok
    assert ann_due.verified

    perp = expert.run("perpetuity payment 100 at 5%")
    assert perp.ok
    assert perp.verified
    assert math.isclose(perp.answer.result["present_value"], 2000.0, rel_tol=1e-9)


def test_survival_mortality_and_expectancy() -> None:
    expert = ActuarialMathematicsExpert()

    survival = expert.run("survival probability q 0.01 for 5 years")
    assert survival.ok
    assert survival.verified

    mortality = expert.run("mortality probability q 0.01 for 5 years")
    assert mortality.ok
    assert mortality.verified

    expectancy = expert.run("life expectancy q 0.01")
    assert expectancy.ok
    assert expectancy.verified
    assert math.isclose(expectancy.answer.result["life_expectancy_periods"], 100.0, rel_tol=1e-9)


def test_premiums_reserve_and_loss_ratio() -> None:
    expert = ActuarialMathematicsExpert()

    life_premium = expert.run("life insurance premium benefit 100000 q 0.002 i 0.04")
    assert life_premium.ok
    assert life_premium.verified

    pure_premium = expert.run("pure premium expected claim 50000 frequency 0.02")
    assert pure_premium.ok
    assert pure_premium.verified

    loaded_premium = expert.run("loaded premium pure premium 200 loading 25%")
    assert loaded_premium.ok
    assert loaded_premium.verified

    reserve = expert.run("reserve benefit 100000 premium 1200 after 3 years at 4% q 0.01")
    assert reserve.ok
    assert reserve.verified

    loss_ratio = expert.run("loss ratio claims 800000 premiums 1000000")
    assert loss_ratio.ok
    assert loss_ratio.verified
    assert math.isclose(loss_ratio.answer.result["loss_ratio"], 0.8, rel_tol=1e-9)


def test_interest_conversion_pair() -> None:
    expert = ActuarialMathematicsExpert()

    force = expert.run("force of interest for effective rate 5%")
    assert force.ok
    assert force.verified

    effective = expert.run("effective interest from force 0.048790164")
    assert effective.ok
    assert effective.verified
    assert math.isclose(effective.answer.result["effective_interest"], 0.05, rel_tol=1e-6)
