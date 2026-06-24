"""Knowledge base for the Bioinformatics Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "bioinformatics_mathematics": (
        "Bioinformatics mathematics applies probability, statistics, combinatorics, "
        "string algorithms, and optimization to biological sequence and genomic data."
    ),
    "dna_sequence": (
        "A DNA sequence is represented by bases A, C, G, and T."
    ),
    "rna_sequence": (
        "An RNA sequence is represented by bases A, C, G, and U."
    ),
    "protein_sequence": (
        "A protein sequence is represented by amino acid symbols."
    ),
    "gc_content": (
        "GC content is the fraction of bases in a DNA/RNA sequence that are G or C."
    ),
    "at_content": (
        "AT content is the fraction of DNA bases that are A or T."
    ),
    "reverse_complement": (
        "The reverse complement reverses a sequence and replaces each base with its complement."
    ),
    "transcription": (
        "Transcription converts DNA to RNA by replacing thymine T with uracil U."
    ),
    "translation": (
        "Translation maps RNA codons into amino acid symbols using the genetic code."
    ),
    "kmer_analysis": (
        "A k-mer is a substring of length k. K-mer counts summarize sequence composition."
    ),
    "hamming_distance": (
        "Hamming distance counts mismatched positions between equal-length strings."
    ),
    "edit_distance": (
        "Edit distance counts the minimum number of insertions, deletions, and substitutions needed to transform one sequence into another."
    ),
    "sequence_identity": (
        "Sequence identity is the fraction of aligned positions that match."
    ),
    "sequence_alignment": (
        "Sequence alignment compares biological sequences using match, mismatch, and gap scoring."
    ),
    "motif_probability": (
        "Motif probability under an independent base model is the product of the probabilities of each base in the motif."
    ),
    "mutation_probability": (
        "A simple mutation model can use the binomial distribution for exactly k mutations across n sites."
    ),
    "hardy_weinberg": (
        "Hardy-Weinberg equilibrium gives genotype frequencies p^2, 2pq, and q^2 from allele frequencies p and q."
    ),
    "allele_frequency": (
        "Allele frequency can be computed from genotype counts by counting allele copies."
    ),
    "sequence_entropy": (
        "Sequence entropy measures composition uncertainty using Shannon entropy."
    ),
    "log_odds": (
        "A log-odds score compares observed probability to expected probability using log(observed/expected)."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["bioinformatics_mathematics", "dna_sequence", "sequence_alignment"],
    "gc_content": ["gc_content", "dna_sequence"],
    "at_content": ["at_content", "dna_sequence"],
    "nucleotide_counts": ["dna_sequence", "rna_sequence"],
    "reverse_complement": ["reverse_complement", "dna_sequence"],
    "transcription": ["transcription", "dna_sequence", "rna_sequence"],
    "translation": ["translation", "rna_sequence", "protein_sequence"],
    "kmer_count": ["kmer_analysis"],
    "hamming_distance": ["hamming_distance"],
    "edit_distance": ["edit_distance"],
    "sequence_identity": ["sequence_identity", "sequence_alignment"],
    "alignment_score_simple": ["sequence_alignment"],
    "motif_probability": ["motif_probability"],
    "binomial_mutation_probability": ["mutation_probability"],
    "hardy_weinberg": ["hardy_weinberg", "allele_frequency"],
    "allele_frequency_from_genotypes": ["allele_frequency", "hardy_weinberg"],
    "sequence_entropy": ["sequence_entropy"],
    "log_odds": ["log_odds"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "bioinformatics_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
