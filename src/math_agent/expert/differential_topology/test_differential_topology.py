from math_agent.expert import DifferentialTopologyExpert


def test_define_differential_topology() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("define differential topology")
    assert result.ok
    assert "definition" in result.answer.result


def test_manifold_dimension() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("manifold dimension coordinates 3 constraints 1")
    assert result.ok
    assert result.answer.result["dimension"] == 2


def test_level_set_dimension() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("level set dimension ambient 3 rank 1")
    assert result.ok
    assert result.answer.result["dimension"] == 2


def test_jacobian_map() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("jacobian map functions x^2+y, x-y variables x y")
    assert result.ok
    assert result.answer.result["jacobian"] == [["2*x", "1"], ["1", "-1"]]


def test_jacobian_rank() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("jacobian rank functions x^2+y, x-y variables x y point 1 2")
    assert result.ok
    assert result.answer.result["rank"] == 2


def test_immersion_check() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("immersion check domain 1 target 2 rank 1")
    assert result.ok
    assert result.answer.result["is_immersion"] is True


def test_submersion_check() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("submersion check domain 3 target 2 rank 2")
    assert result.ok
    assert result.answer.result["is_submersion"] is True


def test_local_diffeomorphism() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("local diffeomorphism check dimension 2 determinant -3")
    assert result.ok
    assert result.answer.result["is_local_diffeomorphism"] is True


def test_regular_value() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("regular value check target_dim 1 rank 1")
    assert result.ok
    assert result.answer.result["is_regular"] is True


def test_implicit_function_dimension() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("implicit function dimension variables 3 equations 1 rank 1")
    assert result.ok
    assert result.answer.result["dimension"] == 2
    assert result.answer.result["full_rank_condition"] is True


def test_preimage_dimension() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("preimage dimension manifold_dim 4 target_dim 2 rank 2")
    assert result.ok
    assert result.answer.result["dimension"] == 2


def test_transversality_dimension() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("transversality dimension dim_a 2 dim_b 2 ambient 3")
    assert result.ok
    assert result.answer.result["expected_dimension"] == 1


def test_orientation_determinant() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("orientation determinant -2")
    assert result.ok
    assert result.answer.result["orientation"] == "orientation-reversing"


def test_tangent_vector_curve() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("tangent vector curve x t^2 y t^3 at 2")
    assert result.ok
    assert result.answer.result["point"] == [4.0, 8.0]
    assert result.answer.result["tangent"] == [4.0, 12.0]


def test_vector_field_value() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("vector field value p x^2 q x*y point 2 3")
    assert result.ok
    assert result.answer.result["value"] == [4.0, 6.0]


def test_lie_bracket() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("lie bracket p1 x q1 y p2 y q2 x variables x y")
    assert result.ok
    assert "bracket" in result.answer.result


def test_pullback_one_form() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("pullback one form form dx map x u^2 y v variables u v")
    assert result.ok
    assert result.answer.result["components"] == ["2*u", "0"]


def test_degree_circle_map() -> None:
    expert = DifferentialTopologyExpert()
    result = expert.run("degree circle map k 3")
    assert result.ok
    assert result.answer.result["degree"] == 3
    assert result.answer.result["orientation"] == "preserving"
