import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import minhash as M  # noqa: E402


def pair_with_jaccard(j, n=400, rng=random):
    """Two shingle sets with exact Jaccard j: |common| / (|common| + 2*|only|) = j."""
    common = int(round(n * j))
    only = (n - common) // 2
    tag = rng.random()
    c = {f"c{i}-{tag}" for i in range(common)}
    a = c | {f"a{i}-{tag}" for i in range(only)}
    b = c | {f"b{i}-{tag}" for i in range(only)}
    return a, b


class TestTokens(unittest.TestCase):
    def test_identifiers_stay_whole(self):
        self.assertEqual(M.tokenize("Error E-1042 on v2.3.1 at 10.0.0.1, see src/app.py."),
                         ["error", "e-1042", "on", "v2.3.1", "at", "10.0.0.1", "see", "src/app.py"])

    def test_shingles(self):
        self.assertEqual(M.shingles("a b c d"), {"a b c", "b c d"})
        self.assertEqual(M.shingles("hi there"), {"hi there"})
        self.assertEqual(M.shingles("  "), set())


class TestMinHash(unittest.TestCase):
    def setUp(self):
        self.mh = M.MinHash()

    def test_deterministic(self):
        t = "the quick brown fox jumps over the lazy dog"
        self.assertTrue((M.MinHash().signature(t) == self.mh.signature(t)).all())
        self.assertEqual(len(self.mh.signature(t)), 128)

    def test_identical_and_disjoint(self):
        s = self.mh.signature("payment fails on login with error E-1042")
        self.assertEqual(M.jaccard_est(s, s), 1.0)
        d = self.mh.signature("completely unrelated words appear here instead")
        self.assertLess(M.jaccard_est(s, d), 0.1)

    def test_empty(self):
        e = self.mh.signature("")
        self.assertEqual(M.jaccard_est(e, self.mh.signature("some real text here")), 0.0)

    def test_estimate_tracks_exact(self):
        rng = random.Random(0)
        errs = []
        for j in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            for _ in range(5):
                a, b = pair_with_jaccard(j, rng=rng)
                est = M.jaccard_est(self.mh.signature_of(a), self.mh.signature_of(b))
                errs.append(abs(est - M.exact_jaccard(a, b)))
        self.assertLess(sum(errs) / len(errs), 0.05)


class TestLSH(unittest.TestCase):
    def test_s_curve(self):
        mh, rng = M.MinHash(), random.Random(1)
        bands, rows, trials = 32, 4, 150
        for j in [0.2, 0.4, 0.6]:
            hits = 0
            for _ in range(trials):
                a, b = pair_with_jaccard(j, rng=rng)
                idx = M.LSHIndex(bands, rows)
                idx.add("a", mh.signature_of(a))
                hits += "a" in idx.candidates(mh.signature_of(b))
            theory = 1 - (1 - j ** rows) ** bands
            self.assertAlmostEqual(hits / trials, theory, delta=0.12, msg=f"J={j}")

    def test_query_ranks_and_thresholds(self):
        mh = M.MinHash()
        base = "printer driver crashes when spooling large pdf files on windows eleven"
        idx = M.LSHIndex()
        idx.add("same", mh.signature(base))
        idx.add("close", mh.signature(base + " after the latest update"))
        idx.add("far", mh.signature("database replication lag grows during nightly backups"))
        res = idx.query(mh.signature(base))
        self.assertEqual([k for k, _ in res][:2], ["same", "close"])
        self.assertNotIn("far", [k for k, _ in res])
        self.assertEqual([k for k, _ in idx.query(mh.signature(base), threshold=0.99)], ["same"])
        with self.assertRaises(KeyError):
            idx.add("same", mh.signature(base))


if __name__ == "__main__":
    unittest.main()
