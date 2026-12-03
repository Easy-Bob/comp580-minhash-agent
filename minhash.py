"""MinHash signatures over 3-word shingles, plus banded LSH for candidate search.

    mh = MinHash()                      # 128 hash functions, fixed seed
    sig = mh.signature("some text ...")
    index = LSHIndex(bands=32, rows=4)
    index.add("T-1", sig)
    index.query(sig)                    # [(key, estimated Jaccard), ...], best first

Only the 64-bit base hash of a shingle comes from a library (hashlib.blake2b);
the permutation family, the minimums, the estimate and the banding are ours.
"""
import hashlib
import random
import re
import unicodedata
from collections import defaultdict

import numpy as np

NUM_PERM = 128
SHINGLE_SIZE = 3
SEED = 580

# Universal hashing h(x) = (a*x + b) mod P with P = 2^31 - 1. The base hash is
# reduced below P first, so a*x + b < 2^62 and never overflows uint64.
_P = np.uint64((1 << 31) - 1)
EMPTY = int(_P)  # signature value for an empty shingle set; real values are < P

# A token is a run of word characters, optionally joined by . - : / so that
# identifiers such as E-1042, v2.3.1, 10.0.0.1 and src/app.py stay whole,
# while trailing sentence punctuation ("done.") is dropped.
_TOKEN = re.compile(r"\w+(?:[.\-:/]\w+)*")


def tokenize(text):
    """Lowercased, NFKC-normalized tokens of `text`."""
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


def shingles(text, k=SHINGLE_SIZE):
    """Set of k-word shingles. A text shorter than k words is one shingle."""
    toks = tokenize(text)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def _base_hash(shingle):
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % int(_P)


class MinHash:
    """A fixed family of `num_perm` hash functions; the seed makes runs reproducible."""

    def __init__(self, num_perm=NUM_PERM, seed=SEED):
        rng = random.Random(seed)
        p = int(_P)
        self.num_perm = num_perm
        self.a = np.array([rng.randrange(1, p) for _ in range(num_perm)], dtype=np.uint64)
        self.b = np.array([rng.randrange(0, p) for _ in range(num_perm)], dtype=np.uint64)

    def signature_of(self, shingle_set):
        """Signature of an explicit set of shingles (strings)."""
        if not shingle_set:
            return np.full(self.num_perm, EMPTY, dtype=np.uint64)
        x = np.fromiter((_base_hash(s) for s in shingle_set), dtype=np.uint64)
        # rows = shingles, columns = hash functions; keep the column minimums
        hashed = (np.outer(x, self.a) + self.b) % _P
        return hashed.min(axis=0)

    def signature(self, text):
        return self.signature_of(shingles(text))


def jaccard_est(sig_a, sig_b):
    """Fraction of matching components, an unbiased estimate of Jaccard similarity."""
    return float(np.mean(sig_a == sig_b))


def exact_jaccard(set_a, set_b):
    """Exact |A ∩ B| / |A ∪ B|, for tests and analysis only."""
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


class LSHIndex:
    """Banded LSH: two signatures become candidates if any band of `rows`
    components matches exactly. P(candidate) = 1 - (1 - J^rows)^bands, so the
    default 32 x 4 starts catching pairs around J = (1/32)^(1/4) ~ 0.42.
    Candidates are re-scored with the full signature, so a threshold applied to
    the scores is exact with respect to the MinHash estimate."""

    def __init__(self, bands=32, rows=4):
        self.bands, self.rows = bands, rows
        self.buckets = [defaultdict(list) for _ in range(bands)]
        self.sigs = {}

    def _band_keys(self, sig):
        if len(sig) < self.bands * self.rows:
            raise ValueError(f"signature of length {len(sig)} < {self.bands} x {self.rows}")
        r = self.rows
        return [sig[i * r:(i + 1) * r].tobytes() for i in range(self.bands)]

    def add(self, key, sig):
        if key in self.sigs:
            raise KeyError(f"duplicate key {key!r}")
        self.sigs[key] = sig
        for band, bkey in zip(self.buckets, self._band_keys(sig)):
            band[bkey].append(key)

    def candidates(self, sig):
        """Keys sharing at least one band with `sig` (unscored)."""
        found = set()
        for band, bkey in zip(self.buckets, self._band_keys(sig)):
            found.update(band.get(bkey, ()))
        return found

    def query(self, sig, threshold=0.0, top_k=None):
        """[(key, estimated Jaccard)] for candidates scoring >= threshold, best first.
        Ties break on key so results are deterministic."""
        scored = [(k, jaccard_est(sig, self.sigs[k])) for k in self.candidates(sig)]
        scored = [(k, j) for k, j in scored if j >= threshold]
        scored.sort(key=lambda kj: (-kj[1], str(kj[0])))
        return scored[:top_k] if top_k else scored

    def __len__(self):
        return len(self.sigs)
