"""RSA cryptography built on the number theory module.

Educational implementation: demonstrates key generation, modular exponentiation,
and integer encrypt/decrypt. Not hardened for production (no OAEP padding); use a
vetted library such as `cryptography` for real-world security.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ..core.number_theory import NumberTheory


@dataclass
class RSAKeyPair:
    public: tuple[int, int]   # (e, n)
    private: tuple[int, int]  # (d, n)


class RSA:
    """Textbook RSA: key generation, encryption, decryption."""

    def __init__(self) -> None:
        self._nt = NumberTheory()

    def generate_keys(self, bits: int = 512, e: int = 65537) -> RSAKeyPair:
        """Generate an RSA key pair with primes of roughly `bits` bits each."""
        if bits < 8:
            raise ValueError("Use at least 8 bits per prime for a meaningful demo.")
        p = self._nt.random_prime(bits)
        q = self._nt.random_prime(bits)
        while q == p:
            q = self._nt.random_prime(bits)
        n = p * q
        phi = (p - 1) * (q - 1)
        if self._nt.gcd(e, phi) != 1:
            # Fall back to a small coprime exponent.
            e = 3
            while self._nt.gcd(e, phi) != 1:
                e += 2
        d = self._nt.mod_inverse(e, phi)
        return RSAKeyPair(public=(e, n), private=(d, n))

    def encrypt(self, message: int, public_key: tuple[int, int]) -> int:
        e, n = public_key
        if message < 0 or message >= n:
            raise ValueError("Message integer must satisfy 0 <= m < n.")
        return pow(message, e, n)

    def decrypt(self, ciphertext: int, private_key: tuple[int, int]) -> int:
        d, n = private_key
        return pow(ciphertext, d, n)

    def encrypt_text(self, text: str, public_key: tuple[int, int]) -> List[int]:
        """Encrypt a string character-by-character (demo only)."""
        return [self.encrypt(ord(ch), public_key) for ch in text]

    def decrypt_text(self, ciphertext: List[int], private_key: tuple[int, int]) -> str:
        return "".join(chr(self.decrypt(c, private_key)) for c in ciphertext)
