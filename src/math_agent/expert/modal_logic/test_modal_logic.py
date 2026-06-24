from math_agent.expert.modal_logic.expert import ModalLogicExpert


def test_definition_modal_logic():
    result = ModalLogicExpert().run("define modal logic")
    assert result.ok
    assert "definition" in result.answer.result


def test_definition_kripke_model():
    result = ModalLogicExpert().run("define kripke model")
    assert result.ok
    assert "triple" in result.answer.result["definition"].lower()


def test_frame_properties_identity():
    result = ModalLogicExpert().run("frame properties relation 1 0;0 1")
    assert result.ok
    assert result.answer.result["reflexive"] is True
    assert result.answer.result["serial"] is True
    assert result.answer.result["symmetric"] is True
    assert result.answer.result["transitive"] is True
    assert result.answer.result["euclidean"] is True
    assert result.answer.result["equivalence"] is True


def test_frame_properties_order_frame():
    result = ModalLogicExpert().run("frame properties relation 1 1;0 1")
    assert result.ok
    assert result.answer.result["reflexive"] is True
    assert result.answer.result["transitive"] is True
    assert result.answer.result["symmetric"] is False
    assert result.answer.result["euclidean"] is False


def test_direct_frame_property_check():
    result = ModalLogicExpert().run("transitive check relation 1 1;0 1")
    assert result.ok
    assert result.answer.result == {"property": "transitive", "holds": True}


def test_axiom_correspondence_t():
    result = ModalLogicExpert().run("axiom correspondence axiom t relation 1 1;0 1")
    assert result.ok
    assert result.answer.result["required_property"] == "reflexive"
    assert result.answer.result["valid_on_frame"] is True


def test_axiom_correspondence_b_false():
    result = ModalLogicExpert().run("axiom correspondence axiom b relation 1 1;0 1")
    assert result.ok
    assert result.answer.result["required_property"] == "symmetric"
    assert result.answer.result["valid_on_frame"] is False


def test_system_axioms_s4():
    result = ModalLogicExpert().run("system axioms system s4")
    assert result.ok
    assert result.answer.result["axioms"] == ["k", "d", "t", "4"]
    assert result.answer.result["required_frame_properties"] == ["reflexive", "transitive"]


def test_system_inclusion():
    expert = ModalLogicExpert()
    assert expert.run("system inclusion from s5 to s4").answer.result["includes"] is True
    assert expert.run("system inclusion from s4 to s5").answer.result["includes"] is False
    assert expert.run("system inclusion from t to d").answer.result["includes"] is True


def test_frame_system_check_s4():
    result = ModalLogicExpert().run("frame system check system s4 relation 1 1;0 1")
    assert result.ok
    assert result.answer.result["validates_system"] is True
    assert result.answer.result["missing_properties"] == []


def test_frame_system_check_s5_false():
    result = ModalLogicExpert().run("frame system check system s5 relation 1 1;0 1")
    assert result.ok
    assert result.answer.result["validates_system"] is False
    assert "euclidean" in result.answer.result["missing_properties"]


def test_duality_diamond():
    result = ModalLogicExpert().run(
        "duality check lhs diamond (p and q) rhs not box not (p and q)"
    )
    assert result.ok
    assert result.answer.result["duality_holds"] is True


def test_duality_box():
    result = ModalLogicExpert().run(
        "duality check lhs box p rhs not diamond not p"
    )
    assert result.ok
    assert result.answer.result["duality_holds"] is True


def test_modal_depth():
    result = ModalLogicExpert().run("modal depth formula box (p and diamond box q)")
    assert result.ok
    assert result.answer.result["depth"] == 3


def test_formula_atoms():
    result = ModalLogicExpert().run("formula atoms formula box (p implies diamond q) and r")
    assert result.ok
    assert result.answer.result["atoms"] == ["p", "q", "r"]


def test_model_evaluate_box():
    result = ModalLogicExpert().run(
        "model evaluate formula box p world 0 relation 0 1;0 1 valuation p:0,1"
    )
    assert result.ok
    assert result.answer.result["value"] is True


def test_model_evaluate_vacuous_box():
    result = ModalLogicExpert().run(
        "model evaluate formula box p world 1 relation 0 1;0 0 valuation p:0,0"
    )
    assert result.ok
    assert result.answer.result["value"] is True


def test_truth_set_diamond():
    result = ModalLogicExpert().run(
        "truth set formula diamond p relation 0 1;0 0 valuation p:0,1"
    )
    assert result.ok
    assert result.answer.result["worlds"] == [0]


def test_model_valid_tautology():
    result = ModalLogicExpert().run(
        "model valid formula p or not p relation 1 0;0 1 valuation p:1,0"
    )
    assert result.ok
    assert result.answer.result["valid"] is True
    assert result.answer.result["counterexample_worlds"] == []


def test_model_satisfiable():
    result = ModalLogicExpert().run(
        "model satisfiable formula p and diamond q relation 0 1;0 0 valuation p:1,0; q:0,1"
    )
    assert result.ok
    assert result.answer.result["satisfiable"] is True
    assert result.answer.result["witness_worlds"] == [0]


def test_model_counterexample():
    result = ModalLogicExpert().run(
        "model counterexample formula box p relation 0 1;0 0 valuation p:0,0"
    )
    assert result.ok
    assert result.answer.result["has_counterexample"] is True
    assert result.answer.result["counterexample_worlds"] == [0]


def test_model_equivalence_duality():
    result = ModalLogicExpert().run(
        "model equivalence lhs diamond p rhs not box not p relation 0 1;0 0 valuation p:0,1"
    )
    assert result.ok
    assert result.answer.result["equivalent"] is True
    assert result.answer.result["lhs_truth_set"] == [0]


def test_successors():
    result = ModalLogicExpert().run("successors world 0 relation 0 1 1;0 0 0;0 0 0")
    assert result.ok
    assert result.answer.result["successors"] == [1, 2]


def test_generated_submodel():
    result = ModalLogicExpert().run(
        "generated submodel start 0 relation 0 1 0;0 0 1;0 0 0"
    )
    assert result.ok
    assert result.answer.result["worlds"] == [0, 1, 2]
    assert result.answer.result["relation"] == [[0, 1, 0], [0, 0, 1], [0, 0, 0]]


def test_reflexive_closure():
    result = ModalLogicExpert().run("reflexive closure relation 0 1;0 0")
    assert result.ok
    assert result.answer.result["relation"] == [[1, 1], [0, 1]]


def test_transitive_closure():
    result = ModalLogicExpert().run(
        "transitive closure relation 0 1 0;0 0 1;0 0 0"
    )
    assert result.ok
    assert result.answer.result["relation"] == [[0, 1, 1], [0, 0, 1], [0, 0, 0]]


def test_bisimulation_positive():
    result = ModalLogicExpert().run(
        "bisimulation check relation1 0 1;0 0 valuation1 p:0,1 world1 0 "
        "relation2 0 1;0 0 valuation2 p:0,1 world2 0"
    )
    assert result.ok
    assert result.answer.result["bisimilar"] is True
    assert [0, 0] in result.answer.result["bisimulation_pairs"]


def test_bisimulation_negative_atom_mismatch():
    result = ModalLogicExpert().run(
        "bisimulation check relation1 0 1;0 0 valuation1 p:0,1 world1 0 "
        "relation2 0 1;0 0 valuation2 p:1,1 world2 0"
    )
    assert result.ok
    assert result.answer.result["bisimilar"] is False


def test_necessitation():
    expert = ModalLogicExpert()
    assert expert.run("necessitation check theorem true").answer.result["applies"] is True
    assert expert.run("necessitation check theorem false").answer.result["applies"] is False


def test_unicode_formula_support():
    result = ModalLogicExpert().run(
        "model evaluate formula □(p → ◇q) world 0 relation 0 1;0 0 valuation p:0,1; q:0,0"
    )
    assert result.ok
    assert result.answer.result["value"] is False


def test_set_style_valuation_support():
    result = ModalLogicExpert().run(
        "truth set formula p relation 1 0 0;0 1 0;0 0 1 valuation p:{0,2}"
    )
    assert result.ok
    assert result.answer.result["worlds"] == [0, 2]


def test_backward_compatible_kripke_structure_commands():
    expert = ModalLogicExpert()
    frame = expert.run("kripke frame")
    model = expert.run("kripke model")
    assert frame.ok and model.ok
    assert frame.answer.result["form"] == "(W, R)"
    assert model.answer.result["form"] == "(W, R, V)"


def test_backward_compatible_axiom_checks():
    expert = ModalLogicExpert()
    assert expert.run("axiom k check").answer.result["valid"] is True
    assert expert.run("axiom t check reflexive true").answer.result["valid"] is True
    assert expert.run("axiom 4 check transitive false").answer.result["valid"] is False
    assert expert.run("axiom 5 check euclidean true").answer.result["valid"] is True
