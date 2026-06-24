"""Focused tests for the bioinformatics mathematics expert package."""

from __future__ import annotations

import math

from math_agent.expert.bioinformatics_mathematics.expert import BioinformaticsMathematicsExpert


def test_gc_content() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("gc content sequence ACGTACGTGG")
    assert result.ok
    assert math.isclose(result.answer.result["gc_content"], 0.6)


def test_at_content() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("at content sequence ACGTACGTGG")
    assert result.ok
    assert math.isclose(result.answer.result["at_content"], 0.4)


def test_reverse_complement() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("reverse complement sequence ACGTACGT")
    assert result.ok
    assert result.answer.result["reverse_complement"] == "ACGTACGT"


def test_transcription() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("transcribe dna ATGGCC")
    assert result.ok
    assert result.answer.result["rna"] == "AUGGCC"


def test_translation() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("translate rna AUGGCCUAA")
    assert result.ok
    assert result.answer.result["protein"] == "MA*"


def test_kmer_count() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("kmer count sequence ACGTACGT k 2")
    assert result.ok
    assert result.answer.result["counts"]["AC"] == 2


def test_hamming_distance() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("hamming distance sequence ACGT and AGGT")
    assert result.ok
    assert result.answer.result["hamming_distance"] == 1


def test_edit_distance() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("edit distance sequence GATTACA and GCATGCU")
    assert result.ok
    assert result.answer.result["edit_distance"] == 4


def test_sequence_identity() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("sequence identity sequence ACGT and ACGA")
    assert result.ok
    assert math.isclose(result.answer.result["identity"], 0.75)


def test_alignment_score() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("alignment score seq1 ACGT seq2 ACGA match 2 mismatch -1 gap -2")
    assert result.ok
    assert result.answer.result["score"] == 5


def test_mutation_probability() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("mutation probability length 100 mutation rate 0.001 mutations 0")
    assert result.ok
    expected = (1 - 0.001) ** 100
    assert math.isclose(result.answer.result["probability"], expected)


def test_hardy_weinberg() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("hardy weinberg p 0.7 q 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["genotype_frequencies"]["AA"], 0.49)


def test_allele_frequency() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("allele frequency aa 40 ab 40 bb 20")
    assert result.ok
    assert math.isclose(result.answer.result["A_frequency"], 0.6)


def test_entropy() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("entropy sequence ACGTACGT")
    assert result.ok
    assert math.isclose(result.answer.result["entropy"], 2.0)


def test_log_odds() -> None:
    expert = BioinformaticsMathematicsExpert()
    result = expert.run("log odds observed 0.8 expected 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["log2_odds"], 2.0)
