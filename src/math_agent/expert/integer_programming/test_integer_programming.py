import math

from math_agent.expert.integer_programming.expert import IntegerProgrammingExpert


def test_define_integer_programming():
    expert = IntegerProgrammingExpert()
    result = expert.run("define integer programming")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_branch_and_bound():
    expert = IntegerProgrammingExpert()
    result = expert.run("define branch and bound")
    assert result.ok
    assert "definition" in result.answer.result


def test_objective_value():
    expert = IntegerProgrammingExpert()
    result = expert.run("objective value coefficients 3 2 variables 4 5")
    assert result.ok
    assert result.answer.result["value"] == 22  # 3*4 + 2*5


def test_integer_check_true():
    expert = IntegerProgrammingExpert()
    result = expert.run("integer check values 1 2 3")
    assert result.ok
    assert result.answer.result["integer_feasible"] is True


def test_binary_check_true():
    expert = IntegerProgrammingExpert()
    result = expert.run("binary check values 1 0 1")
    assert result.ok
    assert result.answer.result["binary_feasible"] is True


def test_binary_check_false():
    expert = IntegerProgrammingExpert()
    result = expert.run("binary check values 1 2 0")
    assert result.ok
    assert result.answer.result["binary_feasible"] is False


def test_nonnegative_integer_check():
    expert = IntegerProgrammingExpert()
    result = expert.run("nonnegative integer check values 0 2 3")
    assert result.ok
    assert result.answer.result["nonnegative_integer_feasible"] is True


def test_constraint_activity():
    expert = IntegerProgrammingExpert()
    result = expert.run("constraint activity coefficients 2 3 variables 4 5")
    assert result.ok
    assert result.answer.result["activity"] == 23  # 2*4 + 3*5


def test_linear_constraint_check_feasible():
    expert = IntegerProgrammingExpert()
    result = expert.run("linear constraint check coefficients 2 3 variables 4 5 sense <= rhs 100")
    assert result.ok
    assert result.answer.result["feasible"] is True
    assert result.answer.result["activity"] == 23
    assert result.answer.result["slack"] == 77  # 100 - 23


def test_linear_constraint_check_infeasible():
    expert = IntegerProgrammingExpert()
    result = expert.run("linear constraint check coefficients 2 3 variables 4 5 sense <= rhs 20")
    assert result.ok
    assert result.answer.result["feasible"] is False
    assert result.answer.result["slack"] == -3  # 20 - 23


def test_constraint_slack():
    expert = IntegerProgrammingExpert()
    result = expert.run("constraint slack activity 23 sense <= rhs 100")
    assert result.ok
    assert result.answer.result["slack"] == 77
    assert result.answer.result["feasible"] is True


def test_feasibility_check():
    expert = IntegerProgrammingExpert()
    result = expert.run("feasibility check matrix 2 3;1 4 variables 4 5 senses <= <= rhs 100 50")
    assert result.ok
    assert result.answer.result["feasible"] is True
    assert result.answer.result["activities"] == [23.0, 24.0]


def test_binary_optimize():
    expert = IntegerProgrammingExpert()
    result = expert.run(
        "binary optimize coefficients 3 2 matrix 2 3;1 4 senses <= <= rhs 100 50 optimization_sense maximize"
    )
    assert result.ok
    assert result.answer.result["best_value"] == 5
    assert result.answer.result["best_solution"] == [1, 1]


def test_knapsack_feasibility_true():
    expert = IntegerProgrammingExpert()
    result = expert.run("knapsack feasibility weights 2 3 4 selected 1 0 1 capacity 7")
    assert result.ok
    assert result.answer.result["feasible"] is True
    assert result.answer.result["weight"] == 6


def test_knapsack_bruteforce():
    expert = IntegerProgrammingExpert()
    result = expert.run("knapsack brute force weights 2 3 4 values 3 4 5 capacity 7")
    assert result.ok
    # (0,1,1): w=7<=7, v=4+5=9 is optimal
    assert result.answer.result["best_value"] == 9
    assert result.answer.result["selected"] == [0, 1, 1]


def test_set_cover_feasibility():
    expert = IntegerProgrammingExpert()
    result = expert.run("set cover feasibility matrix 1 0;0 1 selected 1 1")
    assert result.ok
    assert result.answer.result["feasible"] is True
    assert result.answer.result["covered"] == [True, True]


def test_assignment_cost():
    expert = IntegerProgrammingExpert()
    result = expert.run("assignment cost matrix 0 1;1 0 assignment 0 1")
    assert result.ok
    # matrix[0][0] + matrix[1][1] = 0 + 0 = 0
    assert result.answer.result["cost"] == 0


def test_assignment_bruteforce():
    expert = IntegerProgrammingExpert()
    result = expert.run("assignment brute force cost 0 2;3 0")
    assert result.ok
    assert result.answer.result["best_cost"] == 0
    assert result.answer.result["best_assignment"] == [0, 1]


def test_tsp_tour_cost():
    expert = IntegerProgrammingExpert()
    result = expert.run("tsp tour cost matrix 0 1 2;1 0 3;2 3 0 tour 0 1 2 0")
    assert result.ok
    # 0->1: 1, 1->2: 3, 2->0: 2 → total 6
    assert result.answer.result["cost"] == 6
    assert result.answer.result["closed"] is True


def test_integrality_gap():
    expert = IntegerProgrammingExpert()
    result = expert.run("integrality gap integer_objective 10 relaxation_objective 12 sense maximize")
    assert result.ok
    assert result.answer.result["absolute_gap"] == 2
    assert math.isclose(result.answer.result["relative_gap"], 0.2)


def test_branch_prune_true():
    expert = IntegerProgrammingExpert()
    result = expert.run("branch prune bound 8 incumbent 10 sense maximize")
    assert result.ok
    assert result.answer.result["prune"] is True


def test_branch_prune_false():
    expert = IntegerProgrammingExpert()
    result = expert.run("branch prune bound 12 incumbent 10 sense maximize")
    assert result.ok
    assert result.answer.result["prune"] is False


def test_branch_variable_selection():
    expert = IntegerProgrammingExpert()
    result = expert.run("branch variable values 1.5 2.0 0.7")
    assert result.ok
    # fractionalities: [0.5, 0.0, 0.3] → most fractional at index 0
    assert result.answer.result["selected_index"] == 0
    assert result.answer.result["selected_value"] == 1.5
    assert math.isclose(result.answer.result["fractionality"], 0.5)


def test_determinant():
    expert = IntegerProgrammingExpert()
    result = expert.run("determinant matrix 1 2;3 4")
    assert result.ok
    assert math.isclose(result.answer.result["determinant"], -2.0)  # 1*4 - 2*3 = -2


def test_unimodular_check_true():
    expert = IntegerProgrammingExpert()
    result = expert.run("unimodular check matrix 1 1;0 1")
    assert result.ok
    assert result.answer.result["unimodular"] is True  # det = 1


def test_total_unimodular_check_identity():
    expert = IntegerProgrammingExpert()
    result = expert.run("total unimodular check matrix 1 0;0 1")
    assert result.ok
    assert result.answer.result["total_unimodular"] is True
