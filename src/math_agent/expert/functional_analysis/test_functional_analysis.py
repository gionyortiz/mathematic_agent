from __future__ import annotations

from math import isclose

import pytest

from .expert import FunctionalAnalysisExpert


@pytest.fixture()
def expert() -> FunctionalAnalysisExpert:
    return FunctionalAnalysisExpert()


def test_definitions(expert: FunctionalAnalysisExpert) -> None:
    result = expert.run("define functional analysis")
    assert result.ok
    assert result.answer.result["definition"]

    result = expert.run("hilbert space definition")
    assert result.ok
    assert "complete" in result.answer.result["definition"].lower()


def test_lp_and_sup_norms(expert: FunctionalAnalysisExpert) -> None:
    lp = expert.run("lp norm p 2 vector 3 4")
    assert lp.ok
    assert isclose(lp.answer.result["norm"], 5.0)

    sup_norm = expert.run("sup norm vector 1 -2 3")
    assert sup_norm.ok
    assert sup_norm.answer.result["norm"] == 3


def test_inner_product_and_projection(expert: FunctionalAnalysisExpert) -> None:
    inner = expert.run("inner product x 1 2 y 3 4")
    assert inner.ok
    assert inner.answer.result["value"] == 11

    orthogonal = expert.run("orthogonality check x 1 0 y 0 2")
    assert orthogonal.ok
    assert orthogonal.answer.result["orthogonal"] is True

    projection = expert.run("projection onto basis 1 0 vector 3 4")
    assert projection.ok
    assert projection.answer.result["projection"] == [3.0, 0.0]


def test_operator_matrix_properties(expert: FunctionalAnalysisExpert) -> None:
    bounded = expert.run("bounded operator norm matrix 1 2 3 4")
    assert bounded.ok
    assert bounded.answer.result["norm"] == 7

    adjoint = expert.run("adjoint matrix 1 2 3 4")
    assert adjoint.ok
    assert adjoint.answer.result["adjoint"] == [[1.0, 3.0], [2.0, 4.0]]

    self_adjoint = expert.run("self adjoint check matrix 1 2 2 1")
    assert self_adjoint.ok
    assert self_adjoint.answer.result["self_adjoint"] is True

    unitary = expert.run("unitary check matrix 0 1 -1 0")
    assert unitary.ok
    assert unitary.answer.result["unitary"] is True


def test_spectral_and_resolvent_diagnostics(expert: FunctionalAnalysisExpert) -> None:
    spectral = expert.run("spectral radius eigenvalues 1 -2 3")
    assert spectral.ok
    assert spectral.answer.result["radius"] == 3

    resolvent = expert.run("resolvent norm lambda 2 spectrum 0 1 4")
    assert resolvent.ok
    assert isclose(resolvent.answer.result["norm"], 1.0)


def test_sequence_and_contraction_behaviour(expert: FunctionalAnalysisExpert) -> None:
    cauchy = expert.run("cauchy sequence values 0 0.5 0.75 0.875")
    assert cauchy.ok
    assert cauchy.answer.result["cauchy"] is True

    strong = expert.run("strong convergence sequence 1 1.5 1.75 limit 2")
    assert strong.ok
    assert strong.answer.result["strong"] is True

    weak = expert.run("weak convergence sequence 1 1 1 limit 1")
    assert weak.ok
    assert weak.answer.result["weak"] is True

    contraction = expert.run("contraction mapping a 0.5 b 1 x0 0 iterations 4")
    assert contraction.ok
    assert isclose(contraction.answer.result["fixed_point"], 2.0)


def test_classical_theorems_and_indices(expert: FunctionalAnalysisExpert) -> None:
    parseval = expert.run("parseval identity coefficients 1 2 3 signal_norm 4")
    assert parseval.ok
    assert parseval.answer.result["consistent"] is True

    bessel = expert.run("bessel inequality coefficients 1 1 signal_norm 2")
    assert bessel.ok
    assert bessel.answer.result["ok"] is True

    hahn_banach = expert.run("hahn banach extension norm 3 bound 5")
    assert hahn_banach.ok
    assert hahn_banach.answer.result["extendable"] is True

    riesz = expert.run("riesz representation coefficients 1 2 3")
    assert riesz.ok
    assert riesz.answer.result["representer"] == [1.0, 2.0, 3.0]

    fredholm = expert.run("fredholm index kernel_dim 2 cokernel_dim 1")
    assert fredholm.ok
    assert fredholm.answer.result["index"] == 1

    integral = expert.run("integral operator kernel norm 2 hilbert_schmidt 3")
    assert integral.ok
    assert integral.answer.result["compact"] is True


def test_relevant_knowledge_and_explanation(expert: FunctionalAnalysisExpert) -> None:
    result = expert.run("hilbert space definition")
    explanation = result.explanation
    assert "Functional Analysis Expert Decision" in explanation
    assert "Hilbert" in explanation or "Hilbert".lower() in explanation.lower()

    knowledge = result.knowledge
    assert knowledge
    assert any("Hilbert" in item or "functional analysis" in item.lower() for item in knowledge)
