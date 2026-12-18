"""MinHash signatures and an LSH index, implemented from scratch.

Text -> word 3-shingles -> 128 min-hash values -> LSH bands.

* Shingles: lower-cased alphanumeric tokens; digit runs can be masked to "0" so that
  cosmetic numbers (dates, patch versions) do not hide a near-duplicate. Masking only
  affects *similarity*; every reuse decision built on top re-checks the exact values.
* Hash family: each shingle is hashed once to 64 bits with BLAKE2b (a standard library
  hash), then permuted by 128 multiply-shift functions h_i(x) = (a_i * x + b_i) mod 2^64,
  with odd random a_i drawn from a fixed seed. The signature keeps the minimum of each.
* LSH: the 128 values are cut into `bands` bands of `rows` rows; two items become
  candidates when any band matches exactly. The default 32 x 4 has its S-curve midpoint
  near (1/32)^(1/4) ~ 0.42.
"""

import hashlib
import re

import numpy as np

NUM_PERM = 128
SHINGLE_K = 3
SEED = 580

_TOKEN = re.compile(r"[a-z0-9]+")
_DIGITS = re.compile(r"\d+")
_MAX = np.iinfo(np.uint64).max


def tokens(text, mask_numbers=True):
    """Lower-case alphanumeric tokens, with digit runs optionally masked to '0'."""
    words = _TOKEN.findall(str(text).lower())
    return [_DIGITS.sub("0", w) for w in words] if mask_numbers else words


def shingles(text, k=SHINGLE_K, mask_numbers=True):
    """The set of word k-shingles of ``text`` (a short text is one shingle of itself)."""
    words = tokens(text, mask_numbers)
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    """Exact Jaccard similarity of two sets (for testing the estimator)."""
    if not a and not b:
        return 1.0
    return len(a & b) / float(len(a | b))


class MinHasher:
    """128 multiply-shift hash functions over 64-bit BLAKE2b shingle hashes."""

    def __init__(self, num_perm=NUM_PERM, seed=SEED):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        # Odd multipliers make x -> a*x mod 2^64 a bijection, i.e. a true permutation.
        self.a = rng.integers(1, 2 ** 63, size=num_perm, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        self.b = rng.integers(0, 2 ** 63, size=num_perm, dtype=np.uint64)

    @staticmethod
    def base_hash(shingle):
        return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "little")

    def signature(self, shingle_set):
        """The MinHash signature (uint64 array of length num_perm) of a set of shingles."""
        if not shingle_set:
            return np.full(self.num_perm, _MAX, dtype=np.uint64)
        x = np.fromiter((self.base_hash(s) for s in shingle_set), dtype=np.uint64,
                        count=len(shingle_set))
        # (len(x), num_perm) matrix of permuted hashes; uint64 arithmetic wraps mod 2^64.
        with np.errstate(over="ignore"):
            permuted = x[:, None] * self.a[None, :] + self.b[None, :]
        return permuted.min(axis=0)

    def signature_of_text(self, text, mask_numbers=True):
        return self.signature(shingles(text, mask_numbers=mask_numbers))


def estimate_jaccard(sig_a, sig_b):
    """Fraction of agreeing signature slots: an unbiased estimate of J(A, B)."""
    return float(np.count_nonzero(sig_a == sig_b)) / len(sig_a)


class LSHIndex:
    """Banded LSH over MinHash signatures, with exact-estimate re-ranking of candidates."""

    def __init__(self, num_perm=NUM_PERM, bands=32, seed=SEED, mask_numbers=True):
        if num_perm % bands:
            raise ValueError("bands must divide num_perm")
        self.hasher = MinHasher(num_perm, seed)
        self.bands, self.rows = bands, num_perm // bands
        self.mask_numbers = mask_numbers
        self.buckets = [dict() for _ in range(bands)]
        self.signatures = {}

    def _band_keys(self, sig):
        r = self.rows
        return [sig[i * r:(i + 1) * r].tobytes() for i in range(self.bands)]

    def signature(self, text):
        return self.hasher.signature_of_text(text, self.mask_numbers)

    def add(self, key, text=None, sig=None):
        """Index ``key`` by its text (or a precomputed signature); returns the signature."""
        sig = self.signature(text) if sig is None else sig
        self.signatures[key] = sig
        for band, bkey in zip(self.buckets, self._band_keys(sig)):
            band.setdefault(bkey, []).append(key)
        return sig

    def candidates(self, sig):
        """Keys that share at least one band with ``sig`` (LSH retrieval, no scoring)."""
        found = []
        seen = set()
        for band, bkey in zip(self.buckets, self._band_keys(sig)):
            for key in band.get(bkey, ()):
                if key not in seen:
                    seen.add(key)
                    found.append(key)
        return found

    def query(self, text=None, sig=None, min_similarity=0.0):
        """[(key, estimated Jaccard)] of LSH candidates, most similar first."""
        sig = self.signature(text) if sig is None else sig
        scored = [(key, estimate_jaccard(sig, self.signatures[key])) for key in self.candidates(sig)]
        scored = [item for item in scored if item[1] >= min_similarity]
        scored.sort(key=lambda item: -item[1])
        return scored

    def __len__(self):
        return len(self.signatures)
