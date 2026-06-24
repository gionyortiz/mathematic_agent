from math_agent.expert import DiscreteMathematicsExpert


def test_define_discrete_mathematics():
    expert = DiscreteMathematicsExpert()
    result = expert.run("define discrete mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_set_union():
    expert = DiscreteMathematicsExpert()
    result = expert.run("set union a 1 2 3 b 3 4 5")
    assert result.ok
    assert result.answer.result["union"] == ["1", "2", "3", "4", "5"]


def test_set_intersection():
    expert = DiscreteMathematicsExpert()
    result = expert.run("set intersection a 1 2 3 b 3 4 5")
    assert result.ok
    assert result.answer.result["intersection"] == ["3"]


def test_set_difference():
    expert = DiscreteMathematicsExpert()
    result = expert.run("set difference a 1 2 3 b 3 4 5")
    assert result.ok
    assert result.answer.result["difference"] == ["1", "2"]


def test_cartesian_product():
    expert = DiscreteMathematicsExpert()
    result = expert.run("cartesian product a 1 2 b x y")
    assert result.ok
    assert result.answer.result["product"] == [["1", "x"], ["1", "y"], ["2", "x"], ["2", "y"]]


def test_power_set_size():
    expert = DiscreteMathematicsExpert()
    result = expert.run("power set size n 5")
    assert result.ok
    assert result.answer.result["size"] == 32


def test_truth_logic():
    expert = DiscreteMathematicsExpert()
    assert expert.run("truth not p true").answer.result["value"] is False
    assert expert.run("truth and p true q false").answer.result["value"] is False
    assert expert.run("truth or p true q false").answer.result["value"] is True
    assert expert.run("truth implies p true q false").answer.result["value"] is False
    assert expert.run("truth biconditional p true q true").answer.result["value"] is True


def test_demorgan():
    expert = DiscreteMathematicsExpert()
    result = expert.run("demorgan law p true q false")
    assert result.ok
    assert result.answer.result["equivalent"] is True


def test_relation_properties():
    expert = DiscreteMathematicsExpert()
    result = expert.run("relation properties pairs 1 1;1 2;2 2 set 1 2")
    assert result.ok
    assert result.answer.result["reflexive"] is True
    assert result.answer.result["antisymmetric"] is True


def test_function_check():
    expert = DiscreteMathematicsExpert()
    result = expert.run("function check pairs 1 a;2 b;3 b domain 1 2 3 codomain a b")
    assert result.ok
    assert result.answer.result["is_function"] is True
    assert result.answer.result["surjective"] is True
    assert result.answer.result["bijective"] is False


def test_permutation_combination():
    expert = DiscreteMathematicsExpert()
    assert expert.run("permutation n 5 r 2").answer.result["value"] == 20
    assert expert.run("combination n 5 r 2").answer.result["value"] == 10


def test_inclusion_exclusion():
    expert = DiscreteMathematicsExpert()
    result = expert.run("inclusion exclusion a 10 b 8 intersection 3")
    assert result.ok
    assert result.answer.result["union_size"] == 15


def test_pigeonhole():
    expert = DiscreteMathematicsExpert()
    result = expert.run("pigeonhole items 10 boxes 3")
    assert result.ok
    assert result.answer.result["minimum_maximum"] == 4


def test_modular_arithmetic():
    expert = DiscreteMathematicsExpert()
    assert expert.run("mod add a 17 b 20 m 7").answer.result["value"] == 2
    assert expert.run("mod multiply a 6 b 8 m 5").answer.result["value"] == 3


def test_gcd_lcm():
    expert = DiscreteMathematicsExpert()
    assert expert.run("gcd a 48 b 18").answer.result["gcd"] == 6
    assert expert.run("lcm a 12 b 18").answer.result["lcm"] == 36


def test_recurrences():
    expert = DiscreteMathematicsExpert()
    assert expert.run("recurrence arithmetic a0 2 d 3 n 5").answer.result["x_n"] == 17
    assert expert.run("recurrence geometric a0 2 r 3 n 4").answer.result["x_n"] == 162


def test_graph_degree():
    expert = DiscreteMathematicsExpert()
    result = expert.run("graph degree edges 1 2;1 3;2 3 vertices 1 2 3")
    assert result.ok
    assert result.answer.result["degree"] == {"1": 2, "2": 2, "3": 2}


def test_tree_edges():
    expert = DiscreteMathematicsExpert()
    result = expert.run("tree edges vertices 10")
    assert result.ok
    assert result.answer.result["edges"] == 9


def test_adjacency_matrix():
    expert = DiscreteMathematicsExpert()
    result = expert.run("adjacency matrix edges 1 2;2 3 vertices 1 2 3")
    assert result.ok
    assert result.answer.result["matrix"] == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]


def test_path_length():
    expert = DiscreteMathematicsExpert()
    result = expert.run("path length path 1 2 3 4")
    assert result.ok
    assert result.answer.result["length"] == 3
