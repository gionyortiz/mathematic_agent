from math_agent.expert import DiophantineEquationsExpert


def test_define_diophantine_equations() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("define diophantine equations")
    assert result.ok
    assert "definition" in result.answer.result


def test_bezout() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("bezout a 30 b 18")
    assert result.ok
    assert result.answer.result["gcd"] == 6
    assert 30 * result.answer.result["x"] + 18 * result.answer.result["y"] == 6


def test_linear_solvable() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("linear solvable a 6 b 9 c 30")
    assert result.ok
    assert result.answer.result["solvable"] is True


def test_linear_particular_solution() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("linear solve a 6 b 9 c 30")
    assert result.ok
    x = result.answer.result["x"]
    y = result.answer.result["y"]
    assert 6 * x + 9 * y == 30


def test_linear_general_solution() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("linear general a 6 b 9 c 30")
    assert result.ok
    assert result.answer.result["gcd"] == 3
    assert "general" in result.answer.result


def test_modular_solve() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("modular solve a 14 b 30 modulus 100")
    assert result.ok
    assert result.answer.result["solutions"] == [45, 95]


def test_congruence_solvable() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("congruence solvable a 14 b 30 modulus 100")
    assert result.ok
    assert result.answer.result["solvable"] is True


def test_pythagorean_check() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("pythagorean check a 3 b 4 c 5")
    assert result.ok
    assert result.answer.result["is_triple"] is True
    assert result.answer.result["primitive"] is True


def test_pythagorean_generate() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("pythagorean generate m 2 n 1")
    assert result.ok
    assert result.answer.result["a"] == 3
    assert result.answer.result["b"] == 4
    assert result.answer.result["c"] == 5


def test_pell_check() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("pell check x 3 y 2 d 2 n 1")
    assert result.ok
    assert result.answer.result["satisfies"] is True


def test_pell_fundamental() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("pell fundamental d 2 limit 20")
    assert result.ok
    assert result.answer.result["solution"] == {"x": 3, "y": 2}


def test_bruteforce_linear_search() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("bruteforce equation a 2 b 3 c 12 bound 10")
    assert result.ok
    assert result.answer.result["count"] > 0


def test_nonnegative_solutions() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("nonnegative solutions a 2 b 3 c 12 bound 20")
    assert result.ok
    assert {"x": 0, "y": 4} in result.answer.result["solutions"]
    assert {"x": 6, "y": 0} in result.answer.result["solutions"]


def test_frobenius_two() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("frobenius two a 4 b 7")
    assert result.ok
    assert result.answer.result["frobenius_number"] == 17


def test_divisibility_check() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("divisibility check a 6 b 9 c 30")
    assert result.ok
    assert result.answer.result["gcd_divides_c"] is True


def test_integer_point_on_line() -> None:
    expert = DiophantineEquationsExpert()
    result = expert.run("integer point on line a 2 b 3 c 7 x 2 y 1")
    assert result.ok
    assert result.answer.result["satisfies"] is True
