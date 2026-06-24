"""Tests for ExtremalCombinatoricsExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ExtremalCombinatoricsExpert


@pytest.fixture()
def expert() -> ExtremalCombinatoricsExpert:
    return ExtremalCombinatoricsExpert()


def test_define_extremal_combinatorics(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("define extremal combinatorics")
    assert result.ok
    assert "definition" in result.answer.result


def test_mantel_max_edges(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("mantel max edges n 10")
    assert result.ok
    assert result.answer.result["max_edges"] == 25


def test_turan_max_edges(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("turan max edges n 8 r 4")
    assert result.ok
    assert result.answer.result["max_edges"] == 21


def test_erdos_ko_rado_bound(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("erdos ko rado bound n 8 k 3")
    assert result.ok
    assert result.answer.result["max_size"] == math.comb(7, 2)


def test_sperner_bound(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("sperner bound n 6")
    assert result.ok
    assert result.answer.result["max_antichain"] == math.comb(6, 3)


def test_kst_bipartite_upper_bound(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("kst bipartite upper bound n 100 s 2 t 3")
    assert result.ok
    expected = ((3 - 1) ** (1 / 2)) * (100 ** (2 - 1 / 2)) + (2 - 1) * 100
    assert math.isclose(result.answer.result["upper_bound"], expected)


def test_edge_density(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("edge density n 10 edges 15")
    assert result.ok
    assert math.isclose(result.answer.result["density"], 15 / math.comb(10, 2))


def test_average_degree(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("average degree n 10 edges 15")
    assert result.ok
    assert math.isclose(result.answer.result["average_degree"], 3.0)


def test_caro_wei_lower_bound(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("caro wei lower bound degrees 2 2 2 2")
    assert result.ok
    assert math.isclose(result.answer.result["lower_bound"], 4 / 3)


def test_complete_graph_edges(expert: ExtremalCombinatoricsExpert) -> None:
    result = expert.run("complete graph edges n 7")
    assert result.ok
    assert result.answer.result["edges"] == math.comb(7, 2)