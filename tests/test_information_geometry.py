import math

from math_agent.expert.information_geometry.expert import InformationGeometryExpert


def test_define_information_geometry():
    expert = InformationGeometryExpert()
    result = expert.run("define information geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_fisher_information():
    expert = InformationGeometryExpert()
    result = expert.run("define fisher information")
    assert result.ok
    assert "definition" in result.answer.result


def test_probability_normalize():
    expert = InformationGeometryExpert()
    result = expert.run("probability normalize values 2 3 5")
    assert result.ok
    assert result.answer.result["probs"] == [0.2, 0.3, 0.5]


def test_simplex_check():
    expert = InformationGeometryExpert()
    result = expert.run("simplex check probs 0.2 0.3 0.5")
    assert result.ok
    assert result.answer.result["valid"] is True
    assert result.answer.result["nonnegative"] is True


def test_entropy():
    expert = InformationGeometryExpert()
    result = expert.run("entropy probs 0.5 0.5 base 2")
    assert result.ok
    assert result.answer.result["entropy"] == 1


def test_cross_entropy():
    expert = InformationGeometryExpert()
    result = expert.run("cross entropy p 0.5 0.5 q 0.25 0.75 base 2")
    assert result.ok
    expected = -0.5 * math.log2(0.25) - 0.5 * math.log2(0.75)
    assert math.isclose(result.answer.result["cross_entropy"], expected)


def test_kl_divergence():
    expert = InformationGeometryExpert()
    result = expert.run("kl divergence p 0.5 0.5 q 0.25 0.75 base 2")
    assert result.ok
    expected = 0.5 * math.log2(0.5 / 0.25) + 0.5 * math.log2(0.5 / 0.75)
    assert math.isclose(result.answer.result["kl"], expected)


def test_js_divergence():
    expert = InformationGeometryExpert()
    result = expert.run("js divergence p 0.5 0.5 q 0.25 0.75 base 2")
    assert result.ok
    assert result.answer.result["js"] >= 0


def test_hellinger_distance():
    expert = InformationGeometryExpert()
    result = expert.run("hellinger distance p 0.5 0.5 q 0.25 0.75")
    assert result.ok
    expected = math.sqrt(0.5 * ((math.sqrt(0.5) - math.sqrt(0.25)) ** 2 + (math.sqrt(0.5) - math.sqrt(0.75)) ** 2))
    assert math.isclose(result.answer.result["hellinger"], expected)


def test_total_variation():
    expert = InformationGeometryExpert()
    result = expert.run("total variation p 0.5 0.5 q 0.25 0.75")
    assert result.ok
    assert result.answer.result["total_variation"] == 0.25


def test_fisher_information_bernoulli():
    expert = InformationGeometryExpert()
    result = expert.run("fisher bernoulli p 0.5 n 10")
    assert result.ok
    assert result.answer.result["information"] == 40


def test_fisher_information_normal_mean():
    expert = InformationGeometryExpert()
    result = expert.run("fisher normal mean sigma 2 n 25")
    assert result.ok
    assert result.answer.result["information"] == 6.25


def test_fisher_information_poisson():
    expert = InformationGeometryExpert()
    result = expert.run("fisher poisson lambda 4 n 10")
    assert result.ok
    assert result.answer.result["information"] == 2.5


def test_crlb_from_fisher():
    expert = InformationGeometryExpert()
    result = expert.run("crlb fisher information 25")
    assert result.ok
    assert result.answer.result["crlb"] == 0.04


def test_bernoulli_natural_parameter():
    expert = InformationGeometryExpert()
    result = expert.run("bernoulli natural p 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["eta"], math.log(4))


def test_bernoulli_mean_from_natural():
    expert = InformationGeometryExpert()
    result = expert.run("bernoulli mean eta 1.38629436112")
    assert result.ok
    assert math.isclose(result.answer.result["p"], 0.8, rel_tol=1e-8)


def test_bernoulli_log_partition():
    expert = InformationGeometryExpert()
    result = expert.run("bernoulli log partition eta 0")
    assert result.ok
    assert math.isclose(result.answer.result["log_partition"], math.log(2))
    assert result.answer.result["mean"] == 0.5
    assert result.answer.result["variance"] == 0.25


def test_softmax():
    expert = InformationGeometryExpert()
    result = expert.run("softmax logits 1 2 3")
    assert result.ok
    assert math.isclose(sum(result.answer.result["probs"]), 1.0)
    assert result.answer.result["probs"][2] > result.answer.result["probs"][1] > result.answer.result["probs"][0]


def test_logsumexp():
    expert = InformationGeometryExpert()
    result = expert.run("logsumexp values 1 2 3")
    assert result.ok
    expected = math.log(math.exp(1) + math.exp(2) + math.exp(3))
    assert math.isclose(result.answer.result["logsumexp"], expected)


def test_categorical_fisher_diagonal():
    expert = InformationGeometryExpert()
    result = expert.run("categorical fisher diagonal probs 0.2 0.3 0.5")
    assert result.ok
    assert result.answer.result["diagonal"] == [5.0, 3.3333333333333335, 2.0]


def test_fisher_rao_categorical():
    expert = InformationGeometryExpert()
    result = expert.run("fisher rao categorical p 0.5 0.5 q 0.25 0.75")
    assert result.ok
    affinity = math.sqrt(0.5 * 0.25) + math.sqrt(0.5 * 0.75)
    assert math.isclose(result.answer.result["distance"], 2 * math.acos(affinity))


def test_fisher_rao_bernoulli():
    expert = InformationGeometryExpert()
    result = expert.run("fisher rao bernoulli p 0.5 q 0.25")
    assert result.ok
    affinity = math.sqrt(0.5 * 0.25) + math.sqrt(0.5 * 0.75)
    assert math.isclose(result.answer.result["distance"], 2 * math.acos(affinity))


def test_normal_kl_divergence():
    expert = InformationGeometryExpert()
    result = expert.run("normal kl mu1 0 sigma1 1 mu2 1 sigma2 2")
    assert result.ok
    expected = math.log(2 / 1) + (1**2 + (0 - 1) ** 2) / (2 * 2**2) - 0.5
    assert math.isclose(result.answer.result["kl"], expected)


def test_mixture_geodesic():
    expert = InformationGeometryExpert()
    result = expert.run("mixture geodesic p 0.2 0.8 q 0.6 0.4 t 0.5")
    assert result.ok
    assert result.answer.result["probs"] == [0.4, 0.6000000000000001]


def test_exponential_geodesic():
    expert = InformationGeometryExpert()
    result = expert.run("exponential geodesic p 0.2 0.8 q 0.6 0.4 t 0.5")
    assert result.ok
    assert math.isclose(sum(result.answer.result["probs"]), 1.0)
    assert all(v > 0 for v in result.answer.result["probs"])


def test_quadratic_bregman():
    expert = InformationGeometryExpert()
    result = expert.run("quadratic bregman x 1 2 y 3 4")
    assert result.ok
    assert result.answer.result["divergence"] == 4
