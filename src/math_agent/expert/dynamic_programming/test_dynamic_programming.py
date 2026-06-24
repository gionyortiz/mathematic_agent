from math_agent.expert import DynamicProgrammingExpert


def test_define_dynamic_programming():
    expert = DynamicProgrammingExpert()
    result = expert.run("define dynamic programming")
    assert result.ok
    assert "definition" in result.answer.result


def test_fibonacci_dp():
    expert = DynamicProgrammingExpert()
    result = expert.run("fibonacci dp n 10")
    assert result.ok
    assert result.answer.result["value"] == 55


def test_climbing_stairs():
    expert = DynamicProgrammingExpert()
    result = expert.run("climbing stairs n 5")
    assert result.ok
    assert result.answer.result["ways"] == 8


def test_grid_paths():
    expert = DynamicProgrammingExpert()
    result = expert.run("grid paths rows 3 cols 4")
    assert result.ok
    assert result.answer.result["paths"] == 10


def test_minimum_path_sum():
    expert = DynamicProgrammingExpert()
    result = expert.run("minimum path sum grid 1 3 1;1 5 1;4 2 1")
    assert result.ok
    assert result.answer.result["min_sum"] == 7


def test_knapsack():
    expert = DynamicProgrammingExpert()
    result = expert.run("knapsack weights 2 3 4 values 3 4 5 capacity 5")
    assert result.ok
    assert result.answer.result["max_value"] == 7


def test_coin_change_ways():
    expert = DynamicProgrammingExpert()
    result = expert.run("coin change ways coins 1 2 5 amount 5")
    assert result.ok
    assert result.answer.result["ways"] == 4


def test_coin_change_min():
    expert = DynamicProgrammingExpert()
    result = expert.run("coin change min coins 1 2 5 amount 11")
    assert result.ok
    assert result.answer.result["min_coins"] == 3


def test_lcs():
    expert = DynamicProgrammingExpert()
    result = expert.run("lcs a abcde b ace")
    assert result.ok
    assert result.answer.result["length"] == 3


def test_edit_distance():
    expert = DynamicProgrammingExpert()
    result = expert.run("edit distance a kitten b sitting")
    assert result.ok
    assert result.answer.result["distance"] == 3


def test_rod_cutting():
    expert = DynamicProgrammingExpert()
    result = expert.run("rod cutting prices 1 5 8 9 length 4")
    assert result.ok
    assert result.answer.result["max_revenue"] == 10


def test_subset_sum():
    expert = DynamicProgrammingExpert()
    result = expert.run("subset sum nums 3 34 4 12 5 2 target 9")
    assert result.ok
    assert result.answer.result["reachable"] is True


def test_max_subarray():
    expert = DynamicProgrammingExpert()
    result = expert.run("max subarray nums -2 1 -3 4 -1 2 1 -5 4")
    assert result.ok
    assert result.answer.result["max_sum"] == 6


def test_house_robber():
    expert = DynamicProgrammingExpert()
    result = expert.run("house robber nums 2 7 9 3 1")
    assert result.ok
    assert result.answer.result["max_value"] == 12


def test_fibonacci_table():
    expert = DynamicProgrammingExpert()
    result = expert.run("dp table fibonacci n 6")
    assert result.ok
    assert result.answer.result["table"] == [0, 1, 1, 2, 3, 5, 8]


def test_dp_complexity():
    expert = DynamicProgrammingExpert()
    result = expert.run("dp complexity states 100 transition 5")
    assert result.ok
    assert result.answer.result["operations"] == 500
