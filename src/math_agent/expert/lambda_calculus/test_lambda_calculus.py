from math_agent.expert.lambda_calculus.expert import LambdaCalculusExpert


def test_definition():
    expert = LambdaCalculusExpert()
    result = expert.run("define lambda calculus")
    assert result.ok
    assert "definition" in result.answer.result


def test_free_variables():
    expert = LambdaCalculusExpert()
    result = expert.run("free variables term λx.(x y)")
    assert result.ok
    assert result.answer.result["variables"] == ["y"]


def test_bound_variables():
    expert = LambdaCalculusExpert()
    result = expert.run("bound variables term λx.(x y)")
    assert result.ok
    assert result.answer.result["variables"] == ["x"]


def test_is_abstraction():
    expert = LambdaCalculusExpert()
    result = expert.run("is abstraction term λx.x")
    assert result.ok
    assert result.answer.result["is_abstraction"] is True


def test_is_application():
    expert = LambdaCalculusExpert()
    result = expert.run("is application term (f x)")
    assert result.ok
    assert result.answer.result["is_application"] is True


def test_alpha_convert():
    expert = LambdaCalculusExpert()
    result = expert.run("alpha convert term λx.(x y) old x new z")
    assert result.ok
    assert result.answer.result["term"] == "λz.(z y)"


def test_beta_reduce_once():
    expert = LambdaCalculusExpert()
    result = expert.run("beta reduce term ((λx.x) y)")
    assert result.ok
    assert result.answer.result["term"] == "y"
    assert result.answer.result["changed"] is True


def test_beta_normal_form():
    expert = LambdaCalculusExpert()
    result = expert.run("beta normal form term ((λx.x) y)")
    assert result.ok
    assert result.answer.result["term"] == "y"


def test_eta_reduce():
    expert = LambdaCalculusExpert()
    result = expert.run("eta reduce term λx.(f x)")
    assert result.ok
    assert result.answer.result["term"] == "f"
    assert result.answer.result["changed"] is True


def test_combinator_I():
    expert = LambdaCalculusExpert()
    result = expert.run("combinator check name I term λa.a")
    assert result.ok
    assert result.answer.result["matches"] is True


def test_combinator_K_false():
    expert = LambdaCalculusExpert()
    result = expert.run("combinator check name K term λx.x")
    assert result.ok
    assert result.answer.result["matches"] is False


def test_church_numeral_2():
    expert = LambdaCalculusExpert()
    result = expert.run("church numeral integer 2")
    assert result.ok
    assert result.answer.result["term"] == "λf.λx.(f (f x))"


def test_church_successor_2():
    expert = LambdaCalculusExpert()
    result = expert.run("church successor integer 2")
    assert result.ok
    assert result.answer.result["integer"] == 3
    assert result.answer.result["term"] == "λf.λx.(f (f (f x)))"


def test_parser_specificity_beta_normal_before_beta_reduce():
    expert = LambdaCalculusExpert()
    parsed = expert.parse("beta normal form term ((λx.x) y)")
    assert parsed["kind"] == "beta_normal_form"
