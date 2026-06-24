import math

from src.math_agent.expert.information_theory.expert import InformationTheoryExpert


def test_define_information_theory():
    expert = InformationTheoryExpert()
    result = expert.run("define information theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_entropy():
    expert = InformationTheoryExpert()
    result = expert.run("define entropy")
    assert result.ok
    assert "definition" in result.answer.result


def test_probability_normalize():
    expert = InformationTheoryExpert()
    result = expert.run("probability normalize values 2 3 5")
    assert result.ok
    assert result.answer.result["probs"] == [0.2, 0.3, 0.5]


def test_simplex_check():
    expert = InformationTheoryExpert()
    result = expert.run("simplex check probs 0.2 0.3 0.5")
    assert result.ok
    assert result.answer.result["valid"] is True


def test_self_information():
    expert = InformationTheoryExpert()
    result = expert.run("self information probability 0.25 base 2")
    assert result.ok
    assert result.answer.result["information"] == 2


def test_entropy():
    expert = InformationTheoryExpert()
    result = expert.run("entropy probs 0.5 0.5 base 2")
    assert result.ok
    assert result.answer.result["entropy"] == 1


def test_binary_entropy():
    expert = InformationTheoryExpert()
    result = expert.run("binary entropy p 0.5 base 2")
    assert result.ok
    assert result.answer.result["entropy"] == 1


def test_joint_entropy():
    expert = InformationTheoryExpert()
    result = expert.run("joint entropy joint 0.25 0.25;0.25 0.25 base 2")
    assert result.ok
    assert result.answer.result["joint_entropy"] == 2


def test_conditional_entropy_from_joint():
    expert = InformationTheoryExpert()
    result = expert.run("conditional entropy joint 0.25 0.25;0.25 0.25 base 2")
    assert result.ok
    assert result.answer.result["conditional_entropy"] == 1


def test_conditional_entropy_from_entropies():
    expert = InformationTheoryExpert()
    result = expert.run("conditional entropy from entropies hxy 4 hx 2")
    assert result.ok
    assert result.answer.result["conditional_entropy"] == 2


def test_mutual_information_from_joint_independent():
    expert = InformationTheoryExpert()
    result = expert.run("mutual information joint 0.25 0.25;0.25 0.25 base 2")
    assert result.ok
    assert math.isclose(result.answer.result["mutual_information"], 0.0)


def test_mutual_information_from_entropies():
    expert = InformationTheoryExpert()
    result = expert.run("mutual information entropy hx 2 hy 3 hxy 4")
    assert result.ok
    assert result.answer.result["mutual_information"] == 1


def test_variation_of_information():
    expert = InformationTheoryExpert()
    result = expert.run("variation information joint 0.25 0.25;0.25 0.25 base 2")
    assert result.ok
    assert result.answer.result["variation_of_information"] == 2


def test_cross_entropy():
    expert = InformationTheoryExpert()
    result = expert.run("cross entropy p 0.5 0.5 q 0.25 0.75 base 2")
    assert result.ok
    expected = -0.5 * math.log2(0.25) - 0.5 * math.log2(0.75)
    assert math.isclose(result.answer.result["cross_entropy"], expected)


def test_kl_divergence():
    expert = InformationTheoryExpert()
    result = expert.run("kl divergence p 0.5 0.5 q 0.25 0.75 base 2")
    assert result.ok
    expected = 0.5 * math.log2(0.5 / 0.25) + 0.5 * math.log2(0.5 / 0.75)
    assert math.isclose(result.answer.result["kl"], expected)


def test_js_divergence():
    expert = InformationTheoryExpert()
    result = expert.run("js divergence p 0.5 0.5 q 0.25 0.75 base 2")
    assert result.ok
    assert result.answer.result["js"] >= 0


def test_hellinger_distance():
    expert = InformationTheoryExpert()
    result = expert.run("hellinger distance p 0.5 0.5 q 0.25 0.75")
    assert result.ok
    expected = math.sqrt(0.5 * ((math.sqrt(0.5) - math.sqrt(0.25)) ** 2 + (math.sqrt(0.5) - math.sqrt(0.75)) ** 2))
    assert math.isclose(result.answer.result["hellinger"], expected)


def test_total_variation():
    expert = InformationTheoryExpert()
    result = expert.run("total variation p 0.5 0.5 q 0.25 0.75")
    assert result.ok
    assert result.answer.result["total_variation"] == 0.25


def test_perplexity():
    expert = InformationTheoryExpert()
    result = expert.run("perplexity entropy 2 base 2")
    assert result.ok
    assert result.answer.result["perplexity"] == 4


def test_source_average_length():
    expert = InformationTheoryExpert()
    result = expert.run("source average length probs 0.5 0.25 0.25 lengths 1 2 2 base 2")
    assert result.ok
    assert result.answer.result["average_length"] == 1.5
    assert result.answer.result["entropy"] == 1.5
    assert result.answer.result["efficiency"] == 1


def test_kraft_inequality():
    expert = InformationTheoryExpert()
    result = expert.run("kraft inequality lengths 1 2 2 alphabet 2")
    assert result.ok
    assert result.answer.result["kraft_sum"] == 1
    assert result.answer.result["valid_prefix_lengths"] is True


def test_redundancy():
    expert = InformationTheoryExpert()
    result = expert.run("redundancy entropy 1 max_entropy 2")
    assert result.ok
    assert result.answer.result["redundancy"] == 1
    assert result.answer.result["relative_redundancy"] == 0.5


def test_code_rate():
    expert = InformationTheoryExpert()
    result = expert.run("code rate bits 100 symbols 50")
    assert result.ok
    assert result.answer.result["rate"] == 2


def test_compression_ratio():
    expert = InformationTheoryExpert()
    result = expert.run("compression ratio original 1000 compressed 250")
    assert result.ok
    assert result.answer.result["compression_ratio"] == 4
    assert result.answer.result["compressed_fraction"] == 0.25


def test_binary_symmetric_channel_capacity():
    expert = InformationTheoryExpert()
    result = expert.run("channel capacity bsc error_probability 0.1 base 2")
    assert result.ok
    hb = -(0.1 * math.log2(0.1) + 0.9 * math.log2(0.9))
    assert math.isclose(result.answer.result["capacity"], 1 - hb)


def test_binary_erasure_channel_capacity():
    expert = InformationTheoryExpert()
    result = expert.run("channel capacity bec erasure_probability 0.1")
    assert result.ok
    assert result.answer.result["capacity"] == 0.9


def test_shannon_hartley_capacity():
    expert = InformationTheoryExpert()
    result = expert.run("shannon capacity bandwidth 3000 snr 10")
    assert result.ok
    assert math.isclose(result.answer.result["capacity_bits_per_second"], 3000 * math.log2(11))


def test_gaussian_channel_capacity():
    expert = InformationTheoryExpert()
    result = expert.run("gaussian channel capacity power 10 noise 1")
    assert result.ok
    assert math.isclose(result.answer.result["capacity_bits_per_use"], 0.5 * math.log2(11))


def test_normal_differential_entropy():
    expert = InformationTheoryExpert()
    result = expert.run("normal differential entropy variance 4 base 2")
    assert result.ok
    expected = 0.5 * math.log2(2 * math.pi * math.e * 4)
    assert math.isclose(result.answer.result["differential_entropy"], expected)


def test_iid_sequence_entropy():
    expert = InformationTheoryExpert()
    result = expert.run("iid entropy symbol_entropy 2 length 10")
    assert result.ok
    assert result.answer.result["entropy"] == 20


def test_typical_set_size():
    expert = InformationTheoryExpert()
    result = expert.run("typical set size entropy_rate 2 length 10 base 2")
    assert result.ok
    assert result.answer.result["size"] == 2 ** 20
    assert result.answer.result["exponent"] == 20
