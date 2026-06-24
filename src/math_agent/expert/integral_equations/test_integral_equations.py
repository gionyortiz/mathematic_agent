import math

from math_agent.expert.integral_equations.expert import IntegralEquationsExpert


def test_define_integral_equations():
    expert = IntegralEquationsExpert()
    result = expert.run("define integral equations")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_fredholm_equation():
    expert = IntegralEquationsExpert()
    result = expert.run("define fredholm equation")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_volterra_equation():
    expert = IntegralEquationsExpert()
    result = expert.run("define volterra equation")
    assert result.ok
    assert "definition" in result.answer.result


def test_classify_equation():
    expert = IntegralEquationsExpert()
    result = expert.run("classify equation type fredholm kind second")
    assert result.ok
    assert result.answer.result["equation_type"] == "fredholm"
    assert result.answer.result["kind"] == "second"
    assert result.answer.result["variable_limit"] is False
    assert result.answer.result["unknown_outside_integral"] is True


def test_quadrature_integral():
    expert = IntegralEquationsExpert()
    result = expert.run("quadrature integral values 1 2 3 weights 0.2 0.3 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["integral"], 2.3)


def test_operator_apply():
    expert = IntegralEquationsExpert()
    result = expert.run("operator apply kernel 1 0;0 1 weights 0.5 0.5 function 2 4")
    assert result.ok
    assert result.answer.result["values"] == [1.0, 2.0]


def test_fredholm_first_kind_residual():
    expert = IntegralEquationsExpert()
    result = expert.run("fredholm first kind residual kernel 1 0;0 1 weights 1 1 u 2 4 g 2 4")
    assert result.ok
    assert result.answer.result["residual"] == [0.0, 0.0]
    assert result.answer.result["residual_norm"] == 0


def test_fredholm_second_kind_residual():
    expert = IntegralEquationsExpert()
    result = expert.run("fredholm second kind residual kernel 1 0;0 1 weights 1 1 u 2 4 f 1 2 lambda 0.5")
    assert result.ok
    assert result.answer.result["residual"] == [0.0, 0.0]
    assert result.answer.result["residual_norm"] == 0


def test_fredholm_second_kind_solve():
    expert = IntegralEquationsExpert()
    result = expert.run("fredholm second kind solve kernel 1 0;0 1 weights 1 1 f 1 2 lambda 0.5")
    assert result.ok
    assert result.answer.result["solution"] == [2.0, 4.0]
    assert result.answer.result["linear_residual_norm"] == 0


def test_volterra_triangle_check():
    expert = IntegralEquationsExpert()
    result = expert.run("volterra triangle check kernel 0 0 0;1 0 0;1 1 0")
    assert result.ok
    assert result.answer.result["lower_triangular"] is True
    assert result.answer.result["strictly_lower_triangular"] is True


def test_volterra_forward_solve():
    expert = IntegralEquationsExpert()
    result = expert.run("volterra euler solve kernel 0 0 0;1 0 0;1 1 0 weights 1 1 1 f 1 1 1 lambda 1")
    assert result.ok
    assert result.answer.result["solution"] == [1.0, 2.0, 4.0]


def test_neumann_convergence():
    expert = IntegralEquationsExpert()
    result = expert.run("neumann convergence lambda 0.1 operator_norm_bound 5")
    assert result.ok
    assert result.answer.result["converges_by_bound"] is True
    assert result.answer.result["contraction_factor_bound"] == 0.5


def test_neumann_error_bound():
    expert = IntegralEquationsExpert()
    result = expert.run("neumann error bound lambda 0.1 operator_norm_bound 5 initial_norm 2 terms 3")
    assert result.ok
    assert result.answer.result["converges_by_bound"] is True
    assert math.isclose(result.answer.result["tail_bound"], 0.25)


def test_successive_approximation_first():
    expert = IntegralEquationsExpert()
    result = expert.run("successive approximation kernel 1 0;0 1 weights 1 1 f 1 2 lambda 0.5")
    assert result.ok
    assert result.answer.result["operator_on_f"] == [1.0, 2.0]
    assert result.answer.result["approximation"] == [1.5, 3.0]


def test_collocation_matrix_second_kind():
    expert = IntegralEquationsExpert()
    result = expert.run("collocation matrix kernel 1 0;0 1 weights 1 1 lambda 0.5")
    assert result.ok
    assert result.answer.result["matrix"] == [[0.5, 0.0], [0.0, 0.5]]


def test_fredholm_determinant_discrete():
    expert = IntegralEquationsExpert()
    result = expert.run("fredholm determinant kernel 1 0;0 1 weights 1 1 lambda 0.5")
    assert result.ok
    assert result.answer.result["determinant"] == 0.25
    assert result.answer.result["singular"] is False


def test_hilbert_schmidt_norm():
    expert = IntegralEquationsExpert()
    result = expert.run("hilbert schmidt norm matrix 1 2;3 4 dx 0.5 dt 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["norm"], math.sqrt(7.5))


def test_kernel_symmetry():
    expert = IntegralEquationsExpert()
    result = expert.run("kernel symmetry matrix 1 2;2 3")
    assert result.ok
    assert result.answer.result["symmetric"] is True


def test_degenerate_kernel_rank():
    expert = IntegralEquationsExpert()
    result = expert.run("degenerate kernel rank matrix 1 2;2 4")
    assert result.ok
    assert result.answer.result["rank"] == 1
    assert result.answer.result["degenerate_sample"] is True


def test_fredholm_alternative_scalar():
    expert = IntegralEquationsExpert()
    result = expert.run("fredholm alternative scalar lambda 2 eigenvalue 0.5")
    assert result.ok
    assert result.answer.result["lambda_times_eigenvalue"] == 1
    assert result.answer.result["resonant"] is True
    assert result.answer.result["unique_solution_expected"] is False
