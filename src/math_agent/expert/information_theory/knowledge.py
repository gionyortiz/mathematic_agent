"""Knowledge base for the Information Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "information_theory": (
        "Information theory studies quantification, storage, compression, transmission, and inference of information "
        "using concepts such as entropy, mutual information, coding, and channel capacity."
    ),
    "self_information": (
        "Self-information, or surprisal, is I(x)=-log P(x). Less probable events carry more information."
    ),
    "entropy": (
        "Shannon entropy H(X)=-sum p(x)log p(x) measures average uncertainty of a random variable."
    ),
    "binary_entropy": (
        "Binary entropy is H_b(p)=-p log p-(1-p)log(1-p)."
    ),
    "joint_entropy": (
        "Joint entropy H(X,Y) measures uncertainty in a pair of random variables."
    ),
    "conditional_entropy": (
        "Conditional entropy H(Y|X)=H(X,Y)-H(X) measures remaining uncertainty in Y after observing X."
    ),
    "mutual_information": (
        "Mutual information I(X;Y)=H(X)+H(Y)-H(X,Y) measures information shared between variables."
    ),
    "variation_of_information": (
        "Variation of information is H(X|Y)+H(Y|X), a distance-like quantity between random variables or partitions."
    ),
    "cross_entropy": (
        "Cross-entropy H(p,q)=-sum p_i log q_i measures coding cost under model q for data from p."
    ),
    "kullback_leibler_divergence": (
        "KL divergence D_KL(p||q)=sum p_i log(p_i/q_i) measures directional discrepancy from q to p."
    ),
    "jensen_shannon_divergence": (
        "Jensen-Shannon divergence symmetrizes KL divergence using the midpoint distribution."
    ),
    "hellinger_distance": (
        "Hellinger distance compares distributions using square-root probability coordinates."
    ),
    "total_variation_distance": (
        "Total variation distance is half the L1 distance between probability distributions."
    ),
    "perplexity": (
        "Perplexity is base^entropy and measures effective branching factor or average uncertainty."
    ),
    "source_coding": (
        "Source coding represents source symbols with codewords, ideally approaching entropy as average length."
    ),
    "kraft_inequality": (
        "Kraft inequality says prefix-code lengths over alphabet size D must satisfy sum D^{-l_i} <= 1."
    ),
    "redundancy": (
        "Redundancy quantifies excess coding or representational uncertainty above entropy lower bounds."
    ),
    "code_rate": (
        "Code rate is the number of bits per source symbol under a coding scheme."
    ),
    "compression_ratio": (
        "Compression ratio compares original size to compressed size."
    ),
    "channel_capacity": (
        "Channel capacity is the maximum reliable communication rate under a channel model."
    ),
    "binary_symmetric_channel": (
        "A binary symmetric channel flips each transmitted bit independently with probability p."
    ),
    "binary_erasure_channel": (
        "A binary erasure channel erases each transmitted bit independently with probability epsilon."
    ),
    "shannon_hartley_theorem": (
        "Shannon-Hartley gives C=B log2(1+SNR) for an additive white Gaussian noise channel in bandwidth B."
    ),
    "gaussian_channel": (
        "Gaussian channel capacity for scalar real use is 0.5 log2(1+P/N) bits per channel use."
    ),
    "differential_entropy": (
        "Differential entropy extends entropy to continuous distributions, such as h(N)=0.5 log(2*pi*e*sigma^2)."
    ),
    "iid_entropy": (
        "For IID variables, sequence entropy scales linearly: H(X^n)=nH(X)."
    ),
    "typical_set": (
        "Typical sets collect high-probability sequences with size roughly base^(nH)."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["information_theory", "entropy", "channel_capacity"],
    "probability_normalize": ["information_theory"],
    "simplex_check": ["information_theory"],
    "self_information": ["self_information"],
    "entropy": ["entropy"],
    "binary_entropy": ["binary_entropy", "entropy"],
    "joint_entropy": ["joint_entropy"],
    "conditional_entropy_from_joint": ["conditional_entropy", "joint_entropy"],
    "conditional_entropy_from_entropies": ["conditional_entropy"],
    "mutual_information_from_joint": ["mutual_information", "joint_entropy"],
    "mutual_information_from_entropies": ["mutual_information"],
    "variation_of_information": ["variation_of_information", "mutual_information"],
    "cross_entropy": ["cross_entropy"],
    "kl_divergence": ["kullback_leibler_divergence"],
    "jensen_shannon_divergence": ["jensen_shannon_divergence"],
    "hellinger_distance": ["hellinger_distance"],
    "total_variation_distance": ["total_variation_distance"],
    "perplexity": ["perplexity", "entropy"],
    "source_average_length": ["source_coding", "entropy"],
    "kraft_inequality": ["kraft_inequality", "source_coding"],
    "redundancy": ["redundancy", "entropy"],
    "code_rate": ["code_rate", "source_coding"],
    "compression_ratio": ["compression_ratio", "source_coding"],
    "binary_symmetric_channel_capacity": ["binary_symmetric_channel", "channel_capacity"],
    "binary_erasure_channel_capacity": ["binary_erasure_channel", "channel_capacity"],
    "shannon_hartley_capacity": ["shannon_hartley_theorem", "channel_capacity"],
    "gaussian_channel_capacity": ["gaussian_channel", "channel_capacity"],
    "normal_differential_entropy": ["differential_entropy"],
    "iid_sequence_entropy": ["iid_entropy"],
    "typical_set_size": ["typical_set", "iid_entropy"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "information_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
