"""Knowledge base for the Cryptography Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "cryptography": (
        "Cryptography protects information using mathematical methods for confidentiality, integrity, "
        "authentication, key exchange, and digital signatures."
    ),
    "confidentiality": (
        "Confidentiality means unauthorized parties cannot read protected information."
    ),
    "integrity": (
        "Integrity means unauthorized modification can be detected."
    ),
    "authentication": (
        "Authentication verifies identity or message origin."
    ),
    "nonrepudiation": (
        "Nonrepudiation provides evidence that a signer or sender cannot reasonably deny an action later."
    ),
    "symmetric_encryption": (
        "Symmetric encryption uses the same secret key for encryption and decryption."
    ),
    "asymmetric_encryption": (
        "Asymmetric encryption uses a public key and private key pair."
    ),
    "digital_signature": (
        "A digital signature uses a private key to sign and a public key to verify authenticity and integrity."
    ),
    "hash_function": (
        "A cryptographic hash maps data to a fixed-size digest and should resist preimage, second-preimage, and collision attacks."
    ),
    "hmac": (
        "HMAC combines a secret key with a hash function to authenticate messages."
    ),
    "caesar_cipher": (
        "The Caesar cipher shifts letters by a fixed amount. It is historically important but not secure."
    ),
    "vigenere_cipher": (
        "The Vigenere cipher uses a repeating key to apply multiple Caesar shifts. It is not secure by modern standards."
    ),
    "xor_cipher": (
        "An XOR cipher combines plaintext bytes with key bytes using XOR. Reusing short keys is insecure."
    ),
    "one_time_pad": (
        "A one-time pad can provide perfect secrecy only if the key is truly random, as long as the message, used once, and kept secret."
    ),
    "rsa": (
        "RSA is a public-key cryptosystem based on modular exponentiation and the difficulty of factoring large semiprimes."
    ),
    "diffie_hellman": (
        "Diffie-Hellman key exchange lets two parties establish a shared secret over an insecure channel using modular exponentiation."
    ),
    "modular_inverse": (
        "A modular inverse of a modulo m is x such that ax congruent to 1 mod m. It exists iff gcd(a,m)=1."
    ),
    "entropy": (
        "Entropy measures uncertainty. For uniform random strings, entropy is length*log2(alphabet size)."
    ),
    "brute_force": (
        "Brute force tries every key. Keyspace size grows as alphabet_size^length."
    ),
    "password_hashing": (
        "Password hashing should use slow, salted password KDFs such as Argon2id, bcrypt, scrypt, or PBKDF2."
    ),
    "authenticated_encryption": (
        "Authenticated encryption protects confidentiality and integrity together, such as AES-GCM or ChaCha20-Poly1305."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["cryptography", "confidentiality", "integrity", "authentication"],
    "caesar_encrypt": ["caesar_cipher"],
    "caesar_decrypt": ["caesar_cipher"],
    "vigenere_encrypt": ["vigenere_cipher"],
    "vigenere_decrypt": ["vigenere_cipher"],
    "xor_encrypt": ["xor_cipher"],
    "xor_decrypt": ["xor_cipher"],
    "hash_digest": ["hash_function"],
    "hmac_digest": ["hmac", "hash_function"],
    "mod_inverse": ["modular_inverse"],
    "rsa_key_math": ["rsa", "modular_inverse"],
    "rsa_encrypt": ["rsa"],
    "rsa_decrypt": ["rsa"],
    "diffie_hellman_shared_secret": ["diffie_hellman"],
    "entropy_bits": ["entropy"],
    "bruteforce_keyspace": ["brute_force", "entropy"],
    "security_property": ["confidentiality", "integrity", "authentication", "nonrepudiation"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "cryptography"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
