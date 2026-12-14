"""Unit tests (stdlib unittest).  Run:  .venv/bin/python -m unittest -v"""
import itertools
import math
import os
import unittest

import numpy as np

from amhpos.extensions import SecondOrderPlus
from amhpos.hmm import HMM, UNK
from amhpos.preprocess import PROC
from amhpos.tokenizer import normalise, split_sentences, tokenise
from amhpos.viterbi import viterbi
from amhpos.viterbi_demo import hand_viterbi

TOY = [[("a", "X"), ("b", "Y"), ("c", "Z")],
       [("b", "Y"), ("a", "X")],
       [("a", "X"), ("a", "X"), ("c", "Z")]]


class TestTokeniser(unittest.TestCase):
    def test_punctuation_split(self):
        self.assertEqual(tokenise("አስታውቀዋል።"), ["አስታውቀዋል", "።"])
        self.assertEqual(tokenise("ሰላም፣ ጤና"), ["ሰላም", "፣", "ጤና"])

    def test_hyphen_slash_dot_kept(self):
        self.assertEqual(tokenise("ስነ- 251/93 6.8"), ["ስነ-", "251/93", "6.8"])

    def test_double_wordsep_is_full_stop(self):
        self.assertEqual(tokenise("ላከች፡፡ ቀጠለ"), ["ላከች", "።", "ቀጠለ"])

    def test_homophones_and_c1(self):
        self.assertEqual(normalise("ሐሙስ ዓመት ኣመት"), "ሀሙስ አመት አመት")
        self.assertEqual(normalise("\u0093x\u0094"), '"x"')

    def test_sentence_split(self):
        self.assertEqual(split_sentences(["a", "።", "b", "!", "c"]), [["a", "።"], ["b", "!"], ["c"]])


class TestEstimation(unittest.TestCase):
    def setUp(self):
        self.h = HMM(alpha=0.5, k=0, unk="single").fit(TOY)

    def test_counts_never_cross_sentences(self):
        i = self.h.t2i
        # sentence 1 ends in Z and sentence 2 starts with Y: Z -> Y must never be counted
        self.assertEqual(self.h.c_trans[i["Z"], i["Y"]], 0)
        self.assertEqual(self.h.c_trans.sum(), sum(len(s) - 1 for s in TOY))
        self.assertEqual(self.h.c_init.sum(), len(TOY))

    def test_mle_formulas(self):
        h, a, T, i = self.h, 0.5, 3, self.h.t2i
        # pi(X) = (C(start X) + a) / (N + a|T|) = (2 + .5) / (3 + 1.5)
        self.assertAlmostEqual(h.pi[i["X"]], 2.5 / 4.5)
        # A(X -> Y) = (C(X,Y) + a) / (C(X,.) + a|T|); X has successors Y, X, Z -> C(X,.) = 3
        self.assertAlmostEqual(h.A[i["X"], i["Y"]], (1 + a) / (3 + a * T))
        # B(X, a) = (C(X,a) + a) / (C(X) + a(|V|+1)), |V| = 3 known words + <UNK> column
        self.assertAlmostEqual(h.B[i["X"], h.w2i["a"]], (4 + a) / (4 + a * 4))

    def test_distributions_sum_to_one(self):
        self.assertAlmostEqual(self.h.pi.sum(), 1)
        np.testing.assert_allclose(self.h.A.sum(1), 1)
        np.testing.assert_allclose(self.h.B.sum(1), 1)

    def test_unknown_mapping(self):
        j, unk = self.h.word_index("never-seen")
        self.assertTrue(unk)
        self.assertEqual(self.h.vocab[j], UNK)
        self.assertFalse(self.h.word_index("a")[1])

    def test_rare_words_become_unk(self):
        h = HMM(alpha=0.5, k=2, unk="single").fit(TOY)   # freq <= 2 -> <UNK>
        self.assertNotIn("b", h.w2i)          # b, c occur twice
        self.assertNotIn("c", h.w2i)
        self.assertIn("a", h.w2i)             # a occurs 4 times
        self.assertEqual(h.c_emit[:, h.w2i[UNK]].sum(), 4)

    def test_save_load_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.h.save(d)
            g = HMM.load(d)
        np.testing.assert_allclose(g.A, self.h.A)
        self.assertEqual(g.vocab, self.h.vocab)


class TestViterbi(unittest.TestCase):
    def test_first_order_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            T, n = int(rng.integers(2, 5)), int(rng.integers(1, 5))
            pi = np.log(rng.dirichlet(np.ones(T)))
            A = np.log(rng.dirichlet(np.ones(T), T))
            B = np.log(rng.random((n, T)))
            path, score, _, _ = viterbi(pi, A, B)

            def s(q):
                return pi[q[0]] + B[0, q[0]] + sum(A[q[i - 1], q[i]] + B[i, q[i]] for i in range(1, n))
            best = max(itertools.product(range(T), repeat=n), key=s)
            self.assertEqual(path, list(best))
            self.assertAlmostEqual(score, s(best))

    def test_hand_trace_equals_numpy(self):
        rng = np.random.default_rng(1)
        pi, A, B = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4), 4), rng.random((5, 4))
        V, bp, path = hand_viterbi(pi.tolist(), A.tolist(), B.tolist(), list("abcd"))
        p2, _, V2, bp2 = viterbi(np.log(pi), np.log(A), np.log(B))
        np.testing.assert_allclose(V, V2)
        self.assertEqual(path, p2)

    def test_log_space_avoids_underflow(self):
        n, T = 400, 3
        p, _, _, _ = viterbi(np.log(np.full(T, 1 / T)), np.log(np.full((T, T), 1 / T)),
                             np.log(np.full((n, T), 1e-3)))
        self.assertEqual(len(p), n)
        self.assertEqual(math.prod([1e-3 / T] * n), 0.0)   # raw product underflows

    def test_second_order_matches_brute_force(self):
        rng = np.random.default_rng(2)
        for _ in range(150):
            T, n = int(rng.integers(2, 4)), int(rng.integers(1, 5))
            m = SecondOrderPlus.__new__(SecondOrderPlus)
            m.tags = list(range(T))
            m.log_P3 = np.log(rng.dirichlet(np.ones(T), (T + 1, T + 1)))
            E = np.log(rng.random((n, T)))
            m.emissions = lambda ws, E=E: (E, [False] * len(ws))
            path, _ = m.tag(["w"] * n)

            def s(q):
                tot, a, b = 0.0, T, T
                for i, t in enumerate(q):
                    tot += m.log_P3[a, b, t] + E[i, t]
                    a, b = b, t
                return tot
            self.assertEqual(path, list(max(itertools.product(range(T), repeat=n), key=s)))


@unittest.skipUnless(os.path.exists(os.path.join(PROC, "train.tsv")), "run preprocess first")
class TestSplit(unittest.TestCase):
    def test_articles_do_not_overlap(self):
        docs = {}
        for name in ("train", "val", "test"):
            with open(os.path.join(PROC, f"{name}.tsv"), encoding="utf-8") as f:
                next(f)
                docs[name] = {line.split("\t")[1] for line in f}
        self.assertFalse(docs["train"] & docs["val"])
        self.assertFalse(docs["train"] & docs["test"])
        self.assertFalse(docs["val"] & docs["test"])


if __name__ == "__main__":
    unittest.main()
