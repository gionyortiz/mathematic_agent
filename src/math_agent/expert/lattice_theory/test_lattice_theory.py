from math_agent.expert.lattice_theory.expert import LatticeTheoryExpert


def test_definition():
    expert = LatticeTheoryExpert()
    result = expert.run("define lattice theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_subset_check():
    expert = LatticeTheoryExpert()
    result = expert.run("subset check a 1 2 b 1 2 3")
    assert result.ok
    assert result.answer.result["subset"] is True


def test_meet():
    expert = LatticeTheoryExpert()
    result = expert.run("meet a 1 2 3 b 2 3 4")
    assert result.ok
    assert result.answer.result["set"] == [2, 3]


def test_join():
    expert = LatticeTheoryExpert()
    result = expert.run("join a 1 2 b 2 4")
    assert result.ok
    assert result.answer.result["set"] == [1, 2, 4]


def test_complement():
    expert = LatticeTheoryExpert()
    result = expert.run("complement set 1 3 universe 1 2 3 4")
    assert result.ok
    assert result.answer.result["set"] == [2, 4]


def test_rank_subset():
    expert = LatticeTheoryExpert()
    result = expert.run("rank subset set 1 3 5")
    assert result.ok
    assert result.answer.result["rank"] == 3


def test_boolean_lattice_size():
    expert = LatticeTheoryExpert()
    result = expert.run("boolean lattice size n 4")
    assert result.ok
    assert result.answer.result["size"] == 16


def test_boolean_hasse_edge_count():
    expert = LatticeTheoryExpert()
    result = expert.run("boolean hasse edge count n 4")
    assert result.ok
    assert result.answer.result["edges"] == 32


def test_absorption_check():
    expert = LatticeTheoryExpert()
    result = expert.run("absorption check a 1 2 b 2 3")
    assert result.ok
    assert result.answer.result["holds"] is True


def test_distributive_check():
    expert = LatticeTheoryExpert()
    result = expert.run("distributive check a 1 2 b 2 3 c 2 4")
    assert result.ok
    assert result.answer.result["holds"] is True


def test_modular_check():
    expert = LatticeTheoryExpert()
    result = expert.run("modular check x 1 y 1 2 z 1 2 3")
    assert result.ok
    assert result.answer.result["holds"] is True


def test_chain_height():
    expert = LatticeTheoryExpert()
    result = expert.run("chain height elements 1 2 3 4")
    assert result.ok
    assert result.answer.result["height"] == 4


def test_bounds_check():
    expert = LatticeTheoryExpert()
    result = expert.run("bounds check elements 1 2 3 bottom 1 top 1 2 3")
    assert result.ok
    assert result.answer.result["valid_bounds"] is True


def test_parser_specificity_boolean_hasse_before_generic_words():
    expert = LatticeTheoryExpert()
    parsed = expert.parse("boolean hasse edge count n 4")
    assert parsed["kind"] == "boolean_hasse_edge_count"
