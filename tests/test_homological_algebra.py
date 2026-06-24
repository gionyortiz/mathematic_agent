from src.math_agent.expert.homological_algebra.expert import HomologicalAlgebraExpert


def test_define_homological_algebra():
    expert = HomologicalAlgebraExpert()
    result = expert.run("define homological algebra")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_chain_complex():
    expert = HomologicalAlgebraExpert()
    result = expert.run("define chain complex")
    assert result.ok
    assert "definition" in result.answer.result


def test_matrix_rank():
    expert = HomologicalAlgebraExpert()
    result = expert.run("matrix rank matrix 1 2;3 4")
    assert result.ok
    assert result.answer.result["rank"] == 2


def test_kernel_dimension():
    expert = HomologicalAlgebraExpert()
    result = expert.run("kernel dimension matrix 1 0;0 0")
    assert result.ok
    assert result.answer.result["kernel_dimension"] == 1
    assert result.answer.result["rank"] == 1


def test_image_dimension():
    expert = HomologicalAlgebraExpert()
    result = expert.run("image dimension matrix 1 0;0 0")
    assert result.ok
    assert result.answer.result["image_dimension"] == 1


def test_rank_nullity():
    expert = HomologicalAlgebraExpert()
    result = expert.run("rank nullity matrix 1 0;0 0")
    assert result.ok
    assert result.answer.result["rank"] == 1
    assert result.answer.result["nullity"] == 1
    assert result.answer.result["rank_plus_nullity"] == 2


def test_chain_complex_check():
    expert = HomologicalAlgebraExpert()
    result = expert.run("chain complex check boundary_n 1 0;0 0 boundary_next 0;1")
    assert result.ok
    assert result.answer.result["is_chain_complex"] is True
    assert result.answer.result["composition"] == [[0.0], [0.0]]


def test_boundary_square_zero():
    expert = HomologicalAlgebraExpert()
    result = expert.run("boundary square zero d_current 1 0;0 0 d_next 0;1")
    assert result.ok
    assert result.answer.result["square_zero"] is True


def test_homology_dimension():
    expert = HomologicalAlgebraExpert()
    result = expert.run("homology dimension boundary_n 1 0;0 0 boundary_next 0;0")
    assert result.ok
    assert result.answer.result["valid_chain_complex"] is True
    assert result.answer.result["kernel_dimension"] == 1
    assert result.answer.result["homology_dimension"] == 1


def test_betti_numbers():
    expert = HomologicalAlgebraExpert()
    result = expert.run("betti numbers chain_dimensions 3 3 1 boundary_ranks 0 2 1 0")
    assert result.ok
    assert result.answer.result["betti"] == [1, 0, 0]


def test_euler_characteristic():
    expert = HomologicalAlgebraExpert()
    result = expert.run("euler characteristic chain_dimensions 3 3 1")
    assert result.ok
    assert result.answer.result["euler_characteristic"] == 1


def test_exactness_check():
    expert = HomologicalAlgebraExpert()
    result = expert.run("exactness check left 0;1 right 1 0;0 0")
    assert result.ok
    assert result.answer.result["composition_zero"] is True
    assert result.answer.result["rank_left_image"] == 1
    assert result.answer.result["kernel_right_dimension"] == 1
    assert result.answer.result["exact"] is True


def test_short_exact_dimension():
    expert = HomologicalAlgebraExpert()
    result = expert.run("short exact dimension dim_a 2 dim_b 5 dim_c 3")
    assert result.ok
    assert result.answer.result["valid"] is True
    assert result.answer.result["expected_dim_b"] == 5


def test_chain_map_check():
    expert = HomologicalAlgebraExpert()
    result = expert.run(
        "chain map check d_source 1 0;0 0 d_target 1 0;0 0 f_domain 1 0;0 1 f_codomain 1 0;0 1"
    )
    assert result.ok
    assert result.answer.result["commutes"] is True


def test_quotient_dimension():
    expert = HomologicalAlgebraExpert()
    result = expert.run("quotient dimension dim_v 5 dim_subspace 2")
    assert result.ok
    assert result.answer.result["dimension"] == 3


def test_direct_sum_dimension():
    expert = HomologicalAlgebraExpert()
    result = expert.run("direct sum dimension dims 2 3 4")
    assert result.ok
    assert result.answer.result["dimension"] == 9


def test_tensor_product_dimension():
    expert = HomologicalAlgebraExpert()
    result = expert.run("tensor product dimension dim_a 3 dim_b 4")
    assert result.ok
    assert result.answer.result["dimension"] == 12


def test_hom_dimension():
    expert = HomologicalAlgebraExpert()
    result = expert.run("hom dimension domain 3 codomain 4")
    assert result.ok
    assert result.answer.result["dimension"] == 12


def test_hom_cyclic_order():
    expert = HomologicalAlgebraExpert()
    result = expert.run("hom cyclic m 6 n 10")
    assert result.ok
    assert result.answer.result["order"] == 2
    assert result.answer.result["isomorphic_to"] == "Z/2Z"


def test_tor_cyclic_order():
    expert = HomologicalAlgebraExpert()
    result = expert.run("tor cyclic m 6 n 10")
    assert result.ok
    assert result.answer.result["order"] == 2
    assert result.answer.result["isomorphic_to"] == "Z/2Z"


def test_ext_cyclic_order():
    expert = HomologicalAlgebraExpert()
    result = expert.run("ext cyclic m 6 n 10")
    assert result.ok
    assert result.answer.result["order"] == 2
    assert result.answer.result["isomorphic_to"] == "Z/2Z"


def test_graph_homology():
    expert = HomologicalAlgebraExpert()
    result = expert.run("graph homology vertices 4 edges 4 components 1")
    assert result.ok
    assert result.answer.result["beta0"] == 1
    assert result.answer.result["beta1"] == 1
    assert result.answer.result["euler_characteristic"] == 0
