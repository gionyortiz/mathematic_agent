"""Tests for FormalLanguageTheoryExpert."""

from __future__ import annotations

import pytest

from math_agent.expert import FormalLanguageTheoryExpert


@pytest.fixture()
def expert() -> FormalLanguageTheoryExpert:
    return FormalLanguageTheoryExpert()


def test_define_formal_language_theory(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("define formal language theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_alphabet_size(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("alphabet size symbols a b c")
    assert result.ok
    assert result.answer.result["alphabet_size"] == 3


def test_word_membership_true(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("word membership word abca symbols a b c")
    assert result.ok
    assert result.answer.result["in_language"] is True


def test_word_membership_false(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("word membership word abda symbols a b c")
    assert result.ok
    assert result.answer.result["in_language"] is False


def test_language_size_exact_length(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("language size exact length alphabet_size 3 length 4")
    assert result.ok
    assert result.answer.result["count"] == 81


def test_language_size_upto_length(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("language size upto length alphabet_size 2 max_length 3")
    assert result.ok
    assert result.answer.result["count"] == 15


def test_kleene_star_prefix_count_alias(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("kleene star prefix count alphabet_size 2 max_length 3")
    assert result.ok
    assert result.answer.result["count"] == 15


def test_concatenation_length(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("concatenation length length1 3 length2 5")
    assert result.ok
    assert result.answer.result["length"] == 8


def test_shortest_concatenation_length(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("shortest concatenation length min1 2 min2 4")
    assert result.ok
    assert result.answer.result["min_length"] == 6


def test_dfa_transition_count(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("dfa transition count states 4 alphabet_size 2")
    assert result.ok
    assert result.answer.result["transitions"] == 8


def test_nfa_max_transition_count(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("nfa max transition count states 4 alphabet_size 2")
    assert result.ok
    assert result.answer.result["max_transitions"] == 32


def test_dfa_complement_accepting_count(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("dfa complement accepting count states 6 accepting 2")
    assert result.ok
    assert result.answer.result["accepting_complement"] == 4


def test_dfa_product_state_count(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("dfa product state count states1 3 states2 4")
    assert result.ok
    assert result.answer.result["states"] == 12


def test_grammar_production_count(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("grammar production count productions S->aA S->b B->a")
    assert result.ok
    assert result.answer.result["count"] == 3


def test_right_linear_grammar_check_true(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("right linear grammar check productions S->aA A->bB B->a")
    assert result.ok
    assert result.answer.result["is_right_linear"] is True


def test_right_linear_grammar_check_false(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("right linear grammar check productions S->Aa A->b")
    assert result.ok
    assert result.answer.result["is_right_linear"] is False


def test_pumping_lemma_threshold_regular(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("pumping lemma threshold regular dfa_states 5")
    assert result.ok
    assert result.answer.result["pumping_length"] == 5


def test_regex_union_size_bound(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("regex union size bound size1 8 size2 5")
    assert result.ok
    assert result.answer.result["size_bound"] == 14


def test_regex_concat_size_bound(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("regex concat size bound size1 8 size2 5")
    assert result.ok
    assert result.answer.result["size_bound"] == 13


def test_homomorphism_image_length(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("homomorphism image length word aaabbb map_a_len 2 map_b_len 1")
    assert result.ok
    assert result.answer.result["length"] == 9


def test_palindrome_membership_true(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("palindrome membership word abba symbols a b")
    assert result.ok
    assert result.answer.result["in_language"] is True


def test_palindrome_membership_false(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("palindrome membership word abca symbols a b c")
    assert result.ok
    assert result.answer.result["in_language"] is False


def test_substring_membership(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("substring membership word abca substring bc")
    assert result.ok
    assert result.answer.result["present"] is True


def test_cnf_helper_bound(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("cnf helper bound productions 8")
    assert result.ok
    assert result.answer.result["helper_nonterminal_bound"] == 7


def test_full_binary_parse_tree_nodes(expert: FormalLanguageTheoryExpert) -> None:
    result = expert.run("full binary parse tree leaves 7")
    assert result.ok
    assert result.answer.result["internal_nodes"] == 6
    assert result.answer.result["total_nodes"] == 13
