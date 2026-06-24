"""Bioinformatics Mathematics Expert Agent.

Complete bioinformatics-mathematics reasoning subsystem.

Handles:
- DNA/RNA sequence validation
- GC content
- AT content
- nucleotide counts
- reverse complement
- transcription DNA -> RNA
- translation basics
- k-mer counting
- Hamming distance
- edit distance
- sequence identity
- alignment score
- motif probability
- binomial mutation probability
- Hardy-Weinberg equilibrium
- allele frequency
- genotype frequency
- log-odds score
- entropy of sequence composition
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class BioinformaticsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class BioinformaticsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class BioinformaticsMathematicsExpert(ExpertModule):
    name = "bioinformatics_mathematics"
    description = (
        "Bioinformatics mathematics expert for DNA/RNA/protein sequence math, "
        "GC content, k-mers, reverse complements, Hamming/edit distance, "
        "alignment scoring, motif probability, mutation probability, entropy, "
        "and population-genetics basics."
    )

    DNA_ALPHABET = set("ACGT")
    RNA_ALPHABET = set("ACGU")
    PROTEIN_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")

    DNA_COMPLEMENT = str.maketrans("ACGT", "TGCA")
    RNA_COMPLEMENT = str.maketrans("ACGU", "UGCA")

    CODON_TABLE: dict[str, str] = {
        "UUU": "F",
        "UUC": "F",
        "UUA": "L",
        "UUG": "L",
        "UCU": "S",
        "UCC": "S",
        "UCA": "S",
        "UCG": "S",
        "UAU": "Y",
        "UAC": "Y",
        "UAA": "*",
        "UAG": "*",
        "UGU": "C",
        "UGC": "C",
        "UGA": "*",
        "UGG": "W",
        "CUU": "L",
        "CUC": "L",
        "CUA": "L",
        "CUG": "L",
        "CCU": "P",
        "CCC": "P",
        "CCA": "P",
        "CCG": "P",
        "CAU": "H",
        "CAC": "H",
        "CAA": "Q",
        "CAG": "Q",
        "CGU": "R",
        "CGC": "R",
        "CGA": "R",
        "CGG": "R",
        "AUU": "I",
        "AUC": "I",
        "AUA": "I",
        "AUG": "M",
        "ACU": "T",
        "ACC": "T",
        "ACA": "T",
        "ACG": "T",
        "AAU": "N",
        "AAC": "N",
        "AAA": "K",
        "AAG": "K",
        "AGU": "S",
        "AGC": "S",
        "AGA": "R",
        "AGG": "R",
        "GUU": "V",
        "GUC": "V",
        "GUA": "V",
        "GUG": "V",
        "GCU": "A",
        "GCC": "A",
        "GCA": "A",
        "GCG": "A",
        "GAU": "D",
        "GAC": "D",
        "GAA": "E",
        "GAG": "E",
        "GGU": "G",
        "GGC": "G",
        "GGA": "G",
        "GGG": "G",
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "gc content sequence ACGTACGTGG",
            "at content sequence ACGTACGTGG",
            "nucleotide counts sequence ACGTACGTGG",
            "reverse complement sequence ACGTACGT",
            "transcribe dna ATGGCC",
            "translate rna AUGGCCUAA",
            "kmer count sequence ACGTACGT k 2",
            "hamming distance sequence ACGT and AGGT",
            "edit distance sequence GATTACA and GCATGCU",
            "sequence identity sequence ACGT and ACGA",
            "alignment score seq1 ACGT seq2 ACGA match 2 mismatch -1 gap -2",
            "motif probability motif ACG probabilities A 0.25 C 0.25 G 0.25 T 0.25",
            "mutation probability length 100 mutation rate 0.001 mutations 0",
            "hardy weinberg p 0.7 q 0.3",
            "allele frequency aa 40 ab 40 bb 20",
            "entropy sequence ACGTACGT",
            "log odds observed 0.8 expected 0.2",
            "define bioinformatics mathematics",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "bioinformatics",
            "bioinformatics mathematics",
            "dna",
            "rna",
            "protein",
            "sequence",
            "gc content",
            "at content",
            "nucleotide",
            "reverse complement",
            "transcribe",
            "translate",
            "codon",
            "kmer",
            "k-mer",
            "hamming distance",
            "edit distance",
            "sequence identity",
            "alignment score",
            "motif probability",
            "mutation probability",
            "hardy weinberg",
            "allele frequency",
            "genotype frequency",
            "entropy sequence",
            "log odds",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return BioinformaticsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "gc content"):
            return BioinformaticsProblem(
                kind="gc_content",
                raw_query=raw,
                data={"sequence": self._extract_sequence_after(q, ("sequence", "dna", "rna"))},
            ).__dict__

        if self._mentions(q, "at content"):
            return BioinformaticsProblem(
                kind="at_content",
                raw_query=raw,
                data={"sequence": self._extract_sequence_after(q, ("sequence", "dna"))},
            ).__dict__

        if self._mentions(q, "nucleotide counts"):
            return BioinformaticsProblem(
                kind="nucleotide_counts",
                raw_query=raw,
                data={"sequence": self._extract_sequence_after(q, ("sequence", "dna", "rna"))},
            ).__dict__

        if self._mentions(q, "reverse complement"):
            return BioinformaticsProblem(
                kind="reverse_complement",
                raw_query=raw,
                data={"sequence": self._extract_sequence_after(q, ("sequence", "dna", "rna"))},
            ).__dict__

        if self._mentions(q, "transcribe"):
            return BioinformaticsProblem(
                kind="transcription",
                raw_query=raw,
                data={"sequence": self._extract_sequence_after(q, ("dna", "sequence", "transcribe"))},
            ).__dict__

        if self._mentions(q, "translate"):
            return BioinformaticsProblem(
                kind="translation",
                raw_query=raw,
                data={"sequence": self._extract_sequence_after(q, ("rna", "sequence", "translate"))},
            ).__dict__

        if self._mentions(q, "kmer count", "k-mer count"):
            return BioinformaticsProblem(
                kind="kmer_count",
                raw_query=raw,
                data={
                    "sequence": self._extract_sequence_after(q, ("sequence", "dna", "rna")),
                    "k": int(self._extract_number_after(q, ("k",))),
                },
            ).__dict__

        if self._mentions(q, "hamming distance"):
            seq1, seq2 = self._extract_two_sequences(q)
            return BioinformaticsProblem(
                kind="hamming_distance",
                raw_query=raw,
                data={"seq1": seq1, "seq2": seq2},
            ).__dict__

        if self._mentions(q, "edit distance"):
            seq1, seq2 = self._extract_two_sequences(q)
            return BioinformaticsProblem(
                kind="edit_distance",
                raw_query=raw,
                data={"seq1": seq1, "seq2": seq2},
            ).__dict__

        if self._mentions(q, "sequence identity"):
            seq1, seq2 = self._extract_two_sequences(q)
            return BioinformaticsProblem(
                kind="sequence_identity",
                raw_query=raw,
                data={"seq1": seq1, "seq2": seq2},
            ).__dict__

        if self._mentions(q, "alignment score"):
            return BioinformaticsProblem(
                kind="alignment_score_simple",
                raw_query=raw,
                data={
                    "seq1": self._extract_sequence_after(q, ("seq1", "sequence1")),
                    "seq2": self._extract_sequence_after(q, ("seq2", "sequence2")),
                    "match": self._extract_number_after(q, ("match",), default=1.0),
                    "mismatch": self._extract_number_after(q, ("mismatch",), default=-1.0),
                    "gap": self._extract_number_after(q, ("gap",), default=-2.0),
                },
            ).__dict__

        if self._mentions(q, "motif probability"):
            return BioinformaticsProblem(
                kind="motif_probability",
                raw_query=raw,
                data={
                    "motif": self._extract_sequence_after(q, ("motif",)),
                    "probabilities": self._extract_base_probabilities(q),
                },
            ).__dict__

        if self._mentions(q, "mutation probability"):
            return BioinformaticsProblem(
                kind="binomial_mutation_probability",
                raw_query=raw,
                data={
                    "length": int(self._extract_number_after(q, ("length", "n"))),
                    "mutation_rate": self._extract_probability_after(q, ("mutation rate", "rate", "p")),
                    "mutations": int(self._extract_number_after(q, ("mutations", "k"))),
                },
            ).__dict__

        if self._mentions(q, "hardy weinberg"):
            return BioinformaticsProblem(
                kind="hardy_weinberg",
                raw_query=raw,
                data={
                    "p": self._extract_probability_after(q, ("p",)),
                    "q": self._extract_probability_after(q, ("q",)),
                },
            ).__dict__

        if self._mentions(q, "allele frequency"):
            return BioinformaticsProblem(
                kind="allele_frequency_from_genotypes",
                raw_query=raw,
                data={
                    "aa": self._extract_number_after(q, ("aa",)),
                    "ab": self._extract_number_after(q, ("ab",)),
                    "bb": self._extract_number_after(q, ("bb",)),
                },
            ).__dict__

        if self._mentions(q, "entropy sequence"):
            return BioinformaticsProblem(
                kind="sequence_entropy",
                raw_query=raw,
                data={"sequence": self._extract_sequence_after(q, ("sequence",))},
            ).__dict__

        if self._mentions(q, "log odds"):
            return BioinformaticsProblem(
                kind="log_odds",
                raw_query=raw,
                data={
                    "observed": self._extract_probability_after(q, ("observed", "obs")),
                    "expected": self._extract_probability_after(q, ("expected", "exp")),
                },
            ).__dict__

        raise ValueError("Could not parse bioinformatics mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "gc_content": self._solve_gc_content,
            "at_content": self._solve_at_content,
            "nucleotide_counts": self._solve_nucleotide_counts,
            "reverse_complement": self._solve_reverse_complement,
            "transcription": self._solve_transcription,
            "translation": self._solve_translation,
            "kmer_count": self._solve_kmer_count,
            "hamming_distance": self._solve_hamming_distance,
            "edit_distance": self._solve_edit_distance,
            "sequence_identity": self._solve_sequence_identity,
            "alignment_score_simple": self._solve_alignment_score,
            "motif_probability": self._solve_motif_probability,
            "binomial_mutation_probability": self._solve_mutation_probability,
            "hardy_weinberg": self._solve_hardy_weinberg,
            "allele_frequency_from_genotypes": self._solve_allele_frequency,
            "sequence_entropy": self._solve_sequence_entropy,
            "log_odds": self._solve_log_odds,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown bioinformatics mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, BioinformaticsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, BioinformaticsAnswer):
            return f"Bioinformatics mathematics result: {answer}"

        lines = [
            "Bioinformatics Mathematics Expert Decision",
            "-----------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("bioinformatics_mathematics"))

        answer = BioinformaticsAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual bioinformatics mathematics query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for GC content, sequence distance, k-mers, alignment score, or mutation probability."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_gc_content(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq = self._clean_sequence(p.data["sequence"])
        self._validate_dna_or_rna(seq)
        gc_count = seq.count("G") + seq.count("C")
        gc_content = gc_count / len(seq)

        answer = self._answer(
            "gc_content",
            "Computed GC content as fraction of G and C bases.",
            {"sequence": seq, "gc_count": gc_count, "gc_content": gc_content, "percentage": gc_content * 100},
            0.99,
        )
        return answer, [Step("Count G and C bases", f"{gc_count}/{len(seq)} = {gc_content}")]

    def _solve_at_content(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq = self._clean_sequence(p.data["sequence"])
        self._validate_dna(seq)
        at_count = seq.count("A") + seq.count("T")
        at_content = at_count / len(seq)

        answer = self._answer(
            "at_content",
            "Computed AT content as fraction of A and T bases.",
            {"sequence": seq, "at_count": at_count, "at_content": at_content, "percentage": at_content * 100},
            0.99,
        )
        return answer, [Step("Count A and T bases", f"{at_count}/{len(seq)} = {at_content}")]

    def _solve_nucleotide_counts(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq = self._clean_sequence(p.data["sequence"])
        self._validate_dna_or_rna(seq)
        counts = dict(Counter(seq))

        answer = self._answer(
            "nucleotide_counts",
            "Counted nucleotide symbols.",
            {"sequence": seq, "counts": counts, "length": len(seq)},
            0.99,
        )
        return answer, [Step("Count bases", str(counts))]

    def _solve_reverse_complement(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq = self._clean_sequence(p.data["sequence"])

        if "U" in seq:
            self._validate_rna(seq)
            reverse_complement = seq.translate(self.RNA_COMPLEMENT)[::-1]
        else:
            self._validate_dna(seq)
            reverse_complement = seq.translate(self.DNA_COMPLEMENT)[::-1]

        answer = self._answer(
            "reverse_complement",
            "Computed reverse complement.",
            {"sequence": seq, "reverse_complement": reverse_complement},
            0.99,
        )
        return answer, [Step("Complement then reverse", reverse_complement)]

    def _solve_transcription(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        dna = self._clean_sequence(p.data["sequence"])
        self._validate_dna(dna)
        rna = dna.replace("T", "U")

        answer = self._answer(
            "transcription",
            "Transcribed DNA to RNA by replacing T with U.",
            {"dna": dna, "rna": rna},
            0.99,
        )
        return answer, [Step("Replace thymine with uracil", rna)]

    def _solve_translation(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        rna = self._clean_sequence(p.data["sequence"]).replace("T", "U")
        self._validate_rna(rna)

        codons = [rna[i : i + 3] for i in range(0, len(rna) - len(rna) % 3, 3)]
        protein = "".join(self.CODON_TABLE.get(codon, "?") for codon in codons)

        answer = self._answer(
            "translation",
            "Translated RNA codons to amino acid symbols.",
            {"rna": rna, "codons": codons, "protein": protein},
            0.97,
        )
        return answer, [Step("Map codons to amino acids", protein)]

    def _solve_kmer_count(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq = self._clean_sequence(p.data["sequence"])
        self._validate_dna_or_rna(seq)
        k = int(p.data["k"])
        if k <= 0 or k > len(seq):
            raise ValueError("k must be positive and no larger than sequence length.")

        kmers = [seq[i : i + k] for i in range(len(seq) - k + 1)]
        counts = dict(Counter(kmers))

        answer = self._answer(
            "kmer_count",
            "Counted all k-mers in the sequence.",
            {"sequence": seq, "k": k, "counts": counts, "total_kmers": len(kmers)},
            0.99,
        )
        return answer, [Step("Slide k-length window across sequence", str(counts))]

    def _solve_hamming_distance(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq1 = self._clean_sequence(p.data["seq1"])
        seq2 = self._clean_sequence(p.data["seq2"])
        if len(seq1) != len(seq2):
            raise ValueError("Hamming distance requires equal-length sequences.")

        distance = sum(a != b for a, b in zip(seq1, seq2))

        answer = self._answer(
            "hamming_distance",
            "Computed Hamming distance between equal-length sequences.",
            {"seq1": seq1, "seq2": seq2, "hamming_distance": distance},
            0.99,
        )
        return answer, [Step("Count mismatched positions", str(distance))]

    def _solve_edit_distance(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq1 = self._clean_sequence(p.data["seq1"])
        seq2 = self._clean_sequence(p.data["seq2"])
        distance = self._edit_distance(seq1, seq2)

        answer = self._answer(
            "edit_distance",
            "Computed Levenshtein edit distance.",
            {"seq1": seq1, "seq2": seq2, "edit_distance": distance},
            0.99,
        )
        return answer, [Step("Dynamic programming edit distance", str(distance))]

    def _solve_sequence_identity(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq1 = self._clean_sequence(p.data["seq1"])
        seq2 = self._clean_sequence(p.data["seq2"])
        if len(seq1) != len(seq2):
            raise ValueError("Simple sequence identity requires equal-length sequences.")

        matches = sum(a == b for a, b in zip(seq1, seq2))
        identity = matches / len(seq1)

        answer = self._answer(
            "sequence_identity",
            "Computed sequence identity across aligned equal-length sequences.",
            {"seq1": seq1, "seq2": seq2, "matches": matches, "identity": identity, "percentage": identity * 100},
            0.99,
        )
        return answer, [Step("Count matching aligned positions", f"{matches}/{len(seq1)}={identity}")]

    def _solve_alignment_score(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq1 = self._clean_sequence(p.data["seq1"])
        seq2 = self._clean_sequence(p.data["seq2"])
        match_score = p.data["match"]
        mismatch_score = p.data["mismatch"]
        gap_score = p.data["gap"]

        score = self._simple_alignment_score(seq1, seq2, match_score, mismatch_score, gap_score)

        answer = self._answer(
            "alignment_score",
            "Computed simple aligned-position score.",
            {"seq1": seq1, "seq2": seq2, "score": score},
            0.96,
        )
        return answer, [Step("Score matches/mismatches/gaps", str(score))]

    def _solve_motif_probability(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        motif = self._clean_sequence(p.data["motif"])
        probs = p.data["probabilities"]

        probability = 1.0
        for base in motif:
            probability *= probs[base]

        answer = self._answer(
            "motif_probability",
            "Computed motif probability under independent base model.",
            {"motif": motif, "probability": probability, "base_probabilities": probs},
            0.98,
        )
        return answer, [Step("Multiply base probabilities", str(probability))]

    def _solve_mutation_probability(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        n = int(p.data["length"])
        rate = self._probability(p.data["mutation_rate"], "mutation rate")
        k = int(p.data["mutations"])

        if k < 0 or k > n:
            raise ValueError("mutations must satisfy 0 <= k <= length.")

        probability = math.comb(n, k) * (rate**k) * ((1 - rate) ** (n - k))

        answer = self._answer(
            "mutation_probability",
            "Computed binomial probability of exactly k mutations.",
            {"length": n, "mutation_rate": rate, "mutations": k, "probability": probability},
            0.99,
        )
        return answer, [Step("Apply binomial mutation model", str(probability))]

    def _solve_hardy_weinberg(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        p_freq = self._probability(p.data["p"], "p")
        q_freq = self._probability(p.data["q"], "q")

        if not self._close(p_freq + q_freq, 1.0):
            raise ValueError("Hardy-Weinberg p and q should sum to 1.")

        result = {
            "AA": p_freq**2,
            "Aa": 2 * p_freq * q_freq,
            "aa": q_freq**2,
        }

        answer = self._answer(
            "hardy_weinberg",
            "Computed Hardy-Weinberg genotype frequencies.",
            {"p": p_freq, "q": q_freq, "genotype_frequencies": result},
            0.99,
        )
        return answer, [Step("Apply p^2, 2pq, q^2", str(result))]

    def _solve_allele_frequency(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        aa = p.data["aa"]
        ab = p.data["ab"]
        bb = p.data["bb"]
        total = aa + ab + bb
        if total <= 0:
            raise ValueError("Total genotype count must be positive.")

        a_freq = (2 * aa + ab) / (2 * total)
        b_freq = (2 * bb + ab) / (2 * total)

        answer = self._answer(
            "allele_frequency",
            "Computed allele frequencies from genotype counts.",
            {"A_frequency": a_freq, "B_frequency": b_freq, "total_individuals": total},
            0.99,
        )
        return answer, [Step("Count alleles from genotypes", f"A={a_freq}, B={b_freq}")]

    def _solve_sequence_entropy(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        seq = self._clean_sequence(p.data["sequence"])
        counts = Counter(seq)
        total = len(seq)
        entropy = -sum((count / total) * math.log2(count / total) for count in counts.values())

        answer = self._answer(
            "sequence_entropy",
            "Computed Shannon entropy of sequence composition.",
            {"sequence": seq, "entropy": entropy, "counts": dict(counts), "unit": "bits"},
            0.98,
        )
        return answer, [Step("Compute -sum p log2 p", str(entropy))]

    def _solve_log_odds(self, p: BioinformaticsProblem) -> tuple[BioinformaticsAnswer, list[Step]]:
        observed = self._positive(p.data["observed"], "observed")
        expected = self._positive(p.data["expected"], "expected")
        log_odds = math.log2(observed / expected)

        answer = self._answer(
            "log_odds",
            "Computed base-2 log-odds score.",
            {"observed": observed, "expected": expected, "log2_odds": log_odds},
            0.99,
        )
        return answer, [Step("Compute log2(observed/expected)", str(log_odds))]

    def _expected_value(self, p: BioinformaticsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "gc_content":
            seq = self._clean_sequence(d["sequence"])
            return {"key": "gc_content", "value": (seq.count("G") + seq.count("C")) / len(seq)}

        if p.kind == "at_content":
            seq = self._clean_sequence(d["sequence"])
            return {"key": "at_content", "value": (seq.count("A") + seq.count("T")) / len(seq)}

        if p.kind == "reverse_complement":
            seq = self._clean_sequence(d["sequence"])
            if "U" in seq:
                return {"key": "reverse_complement", "value": seq.translate(self.RNA_COMPLEMENT)[::-1]}
            return {"key": "reverse_complement", "value": seq.translate(self.DNA_COMPLEMENT)[::-1]}

        if p.kind == "transcription":
            seq = self._clean_sequence(d["sequence"])
            return {"key": "rna", "value": seq.replace("T", "U")}

        if p.kind == "hamming_distance":
            seq1 = self._clean_sequence(d["seq1"])
            seq2 = self._clean_sequence(d["seq2"])
            return {"key": "hamming_distance", "value": sum(a != b for a, b in zip(seq1, seq2))}

        if p.kind == "edit_distance":
            return {
                "key": "edit_distance",
                "value": self._edit_distance(self._clean_sequence(d["seq1"]), self._clean_sequence(d["seq2"])),
            }

        if p.kind == "sequence_identity":
            seq1 = self._clean_sequence(d["seq1"])
            seq2 = self._clean_sequence(d["seq2"])
            return {"key": "identity", "value": sum(a == b for a, b in zip(seq1, seq2)) / len(seq1)}

        if p.kind == "binomial_mutation_probability":
            n = int(d["length"])
            k = int(d["mutations"])
            rate = d["mutation_rate"]
            return {"key": "probability", "value": math.comb(n, k) * rate**k * (1 - rate) ** (n - k)}

        if p.kind == "log_odds":
            return {"key": "log2_odds", "value": math.log2(d["observed"] / d["expected"]) }

        if p.kind == "sequence_entropy":
            seq = self._clean_sequence(d["sequence"])
            counts = Counter(seq)
            total = len(seq)
            return {"key": "entropy", "value": -sum((count / total) * math.log2(count / total) for count in counts.values())}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> BioinformaticsAnswer:
        return BioinformaticsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Sequences are treated as uppercase biological strings.",
                "Probabilistic models assume independence unless otherwise stated.",
                "Alignment scoring here is a simple aligned-position model unless dynamic programming is requested.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for alignment DP, motif scanning, codon statistics, or population-genetics testing."],
        )

    def _coerce(self, problem: dict[str, Any]) -> BioinformaticsProblem:
        if isinstance(problem, BioinformaticsProblem):
            return problem
        return BioinformaticsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _clean_sequence(sequence: str) -> str:
        cleaned = re.sub(r"[^A-Za-z]", "", sequence).upper()
        if not cleaned:
            raise ValueError("Sequence cannot be empty.")
        return cleaned

    @classmethod
    def _validate_dna(cls, sequence: str) -> None:
        invalid = set(sequence) - cls.DNA_ALPHABET
        if invalid:
            raise ValueError(f"Invalid DNA symbols: {sorted(invalid)}")

    @classmethod
    def _validate_rna(cls, sequence: str) -> None:
        invalid = set(sequence) - cls.RNA_ALPHABET
        if invalid:
            raise ValueError(f"Invalid RNA symbols: {sorted(invalid)}")

    @classmethod
    def _validate_dna_or_rna(cls, sequence: str) -> None:
        if "U" in sequence:
            cls._validate_rna(sequence)
        else:
            cls._validate_dna(sequence)

    @staticmethod
    def _edit_distance(seq1: str, seq2: str) -> int:
        rows = len(seq1) + 1
        cols = len(seq2) + 1
        dp = [[0] * cols for _ in range(rows)]

        for i in range(rows):
            dp[i][0] = i
        for j in range(cols):
            dp[0][j] = j

        for i in range(1, rows):
            for j in range(1, cols):
                cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost,
                )

        return dp[-1][-1]

    @staticmethod
    def _simple_alignment_score(seq1: str, seq2: str, match_score: float, mismatch_score: float, gap_score: float) -> float:
        max_len = max(len(seq1), len(seq2))
        score = 0.0

        for i in range(max_len):
            a = seq1[i] if i < len(seq1) else "-"
            b = seq2[i] if i < len(seq2) else "-"

            if a == "-" or b == "-":
                score += gap_score
            elif a == b:
                score += match_score
            else:
                score += mismatch_score

        return score

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("k-mer", "kmer").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100
        return cls._probability(value, anchors[0])

    @staticmethod
    def _extract_sequence_after(query: str, anchors: tuple[str, ...]) -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s+([acgtuACGTU]+)"
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                return match.group(1).upper()

        raise ValueError(f"Could not extract biological sequence after anchors {anchors}.")

    @classmethod
    def _extract_two_sequences(cls, query: str) -> tuple[str, str]:
        matches = re.findall(r"\b([acgtuACGTU]{2,})\b", query)
        if len(matches) < 2:
            raise ValueError("Expected two biological sequences.")
        return matches[0].upper(), matches[1].upper()

    @staticmethod
    def _extract_base_probabilities(query: str) -> dict[str, float]:
        probs = {}
        for base in ("A", "C", "G", "T", "U"):
            match = re.search(rf"\b{base.lower()}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)", query)
            if match:
                probs[base] = float(match.group(1))

        if "U" not in probs:
            required = {"A", "C", "G", "T"}
        else:
            required = {"A", "C", "G", "U"}

        missing = required - set(probs)
        if missing:
            raise ValueError(f"Missing base probabilities for: {sorted(missing)}")

        total = sum(probs[base] for base in required)
        if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Base probabilities must sum to 1.")

        return {base: probs[base] for base in required}

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "bioinformatics mathematics": "bioinformatics_mathematics",
            "bioinformatics": "bioinformatics_mathematics",
            "gc content": "gc_content",
            "kmer": "kmer_analysis",
            "alignment": "sequence_alignment",
            "edit distance": "edit_distance",
            "hamming distance": "hamming_distance",
            "motif": "motif_probability",
            "hardy weinberg": "hardy_weinberg",
            "allele frequency": "allele_frequency",
            "entropy": "sequence_entropy",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "bioinformatics_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
