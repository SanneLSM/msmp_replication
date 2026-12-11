"""Unit tests for the MSMP+ replication and proposed extensions.

Tests data cleaning, model word extraction, binary product representations,
frequency-based feature selection, min-hashing, LSH, MSM similarity,
clustering and evaluation.

Usage: python -m unittest -v
"""

import unittest
from itertools import combinations

import numpy as np

from cleaning import clean, remove_measured_diagonal
from clustering import cluster_sweep
from data import Product, true_pairs
from experiment import bootstrap_split, prf
from lsh import choose_bands, lsh_candidates, minhash_signatures, next_prime
from representation import binary_vectors, title_model_words, value_model_words
from similarity import brand, qgram_similarity, title_evidence, title_similarity, title_words


class Cleaning(unittest.TestCase):
    def test_units(self):
        self.assertEqual(clean('23 Inch 120-HZ 55" 40 inches 60 Hertz'),
                         "23inch 120hz 55inch 40inch 60hz")

    def test_non_alphanumeric_before_unit_removed(self):
        self.assertEqual(clean('46 - inch (45.9" diag.) 600 / Hz'), "46inch (45.9inch diag.) 600hz")


class Additions(unittest.TestCase):
    def test_remove_measured_diagonal(self):
        for raw, out in [('Philips 29" Class 2812" Diag. LED 720p', 'Philips 29" Class LED 720p'),
                         ('Sharp 70" Class (69.5" Diagonal) 1080p', 'Sharp 70" Class 1080p'),
                         ('LG Class 32" (31.5" Measured Diagonally) 720p', 'LG Class 32" 720p'),
                         ('Samsung 65 Class (64.5 Diagonal size) 1080p', 'Samsung 65 Class 1080p'),
                         ('Sony 65-Inch Class (64.5-Inch diag) 3D', 'Sony 65-Inch Class 3D'),
                         ('Samsung 55" 1080p LED HDTV', 'Samsung 55" 1080p LED HDTV')]:
            self.assertEqual(remove_measured_diagonal(raw), out)

    def test_strict_conflicts_block_pair(self):
        from types import SimpleNamespace
        from similarity import dissimilarities
        f = SimpleNamespace(cosine=np.array([.2, .2, .9]), conflict=np.array([True, False, True]),
                            final=np.array([.5, .5, .5]), kvp={.7: np.array([.8, .8, .8])})
        idx = np.arange(3)
        normal = dissimilarities(f, idx, .7, .6, 0., .5)
        strict = dissimilarities(f, idx, .7, .6, 0., .5, strict_conflicts=True)
        self.assertTrue(np.isfinite(normal).all())
        self.assertTrue(np.isinf(strict[0]))            # conflict: not a duplicate
        self.assertEqual(strict[1], normal[1])          # no conflict: unchanged
        self.assertEqual(strict[2], normal[2])          # cosine > alpha comes first

    def test_infinite_distance_blocks_clustering(self):
        edges = [(0, 1), (1, 2)]
        res = cluster_sweep(edges, np.array([np.inf, .1]), [.5])[0]
        self.assertEqual(res, {(1, 2)})


class Representation(unittest.TestCase):
    def test_title_model_words(self):
        self.assertEqual(title_model_words("lg 55inch 1080p hdtv 55lw6500"),
                         {"55inch", "1080p", "55lw6500"})

    def test_value_model_words_drop_unit(self):
        self.assertEqual(value_model_words("20.8lbs 55 abc123 1.5 x"), {"20.8", "55", "1.5"})

    def test_title_word_found_in_values(self):
        p = [Product("a", "TV 55inch", {"Refresh": "120Hz"}),
             Product("b", "TV 55inch 120Hz", {})]
        cols, n = binary_vectors(p)
        self.assertTrue(cols[1] <= cols[0])          # 120hz of p1 found in p0's values

    def test_frequency_selection(self):
        p = [Product("a", "TV 1080p 55inch", {}), Product("b", "TV 1080p 46inch", {}),
             Product("c", "TV 1080p 32inch", {}), Product("d", "TV 720p 55inch", {})]
        full, n_full = binary_vectors(p)
        sel, n_sel = binary_vectors(p, max_share=0.5)     # 1080p is in 3 of 4 products
        self.assertEqual(n_full - n_sel, 1)
        self.assertEqual([len(c) for c in sel], [1, 1, 1, 2])
        self.assertEqual(binary_vectors(p, max_share=1.0), (full, n_full))

    def test_frequency_selection_scope(self):
        p = [Product("a", "TV 1080p", {"x": "2"}), Product("b", "TV 1080p", {"x": "2"}),
             Product("c", "TV 720p", {"x": "2"}), Product("d", "TV 720p", {"x": "3"})]
        _, n_all = binary_vectors(p)                                  # 1080p, 720p, 2, 3
        self.assertEqual(binary_vectors(p, 0.5, "both")[1], n_all - 1)    # 2 (in 3 of 4)
        self.assertEqual(binary_vectors(p, 0.5, "title")[1], n_all)       # titles: none > 50%
        self.assertEqual(binary_vectors(p, 0.5, "values")[1], n_all - 1)
        self.assertEqual(binary_vectors(p, 0.4, "title")[1], n_all - 2)   # 1080p and 720p

    def test_no_substring_matching(self):
        p = [Product("a", "TV 47inch", {}), Product("b", "TV 7inch", {})]
        cols, _ = binary_vectors(p)
        self.assertFalse(cols[0] & cols[1])          # '7inch' is not in '47inch'


class MinHashLSH(unittest.TestCase):
    def test_prime(self):
        self.assertEqual(next_prime(24), 29)

    def test_slide_example_permutation(self):
        # with b >= 1 and p prime >= rows, h is a permutation of the rows
        rng = np.random.default_rng(0)
        M, p = minhash_signatures([{r} for r in range(7)], 7, 20, rng)
        for i in range(20):
            self.assertEqual(sorted(M[i]), sorted(set(M[i])))

    def test_random_prime_larger_than_rows(self):
        for seed in range(5):
            _, p = minhash_signatures([{0}], 50, 3, np.random.default_rng(seed))
            self.assertGreater(p, 50)
            self.assertEqual(next_prime(p), p)

    def test_minhash_estimates_jaccard(self):
        a, b = set(range(0, 60)), set(range(30, 90))      # Jaccard = 1/3
        M, _ = minhash_signatures([a, b], 100, 2000, np.random.default_rng(1))
        self.assertAlmostEqual((M[:, 0] == M[:, 1]).mean(), 1 / 3, delta=0.04)

    def test_bands(self):
        self.assertEqual(choose_bands(100, 0.8), (10, 10))   # lecture slide 70

    def test_candidates(self):
        M, p = minhash_signatures([{1, 2}, {1, 2}, {5}, set()], 6, 12, np.random.default_rng(2))
        self.assertEqual(lsh_candidates(M, 4, 3, p), {(0, 1)})


class Similarity(unittest.TestCase):
    def test_qgram(self):
        self.assertEqual(qgram_similarity("abc", "abc"), 1.0)
        self.assertLess(qgram_similarity("abc", "abd"), 1.0)
        self.assertEqual(qgram_similarity("abc", "xyz"), 0.0)

    def test_brand(self):
        self.assertEqual(brand(Product("s", "LG 55inch TV", {})), "lg")
        self.assertEqual(brand(Product("s", "55inch TV", {"Brand": "Samsung"})), "samsung")
        self.assertIsNone(brand(Product("s", "55inch TV", {})))

    def test_tmwm_conflict(self):
        _, conflict, _ = title_evidence(title_words("sony 32inch tv"), title_words("sony 40inch tv"))
        self.assertTrue(conflict)                       # Vandic et al. example
        self.assertEqual(title_similarity(np.array(.2), np.array(True), np.array(.9), .6, 0), -1)

    def test_tmwm_cosine_shortcut(self):
        cos, conflict, final = title_evidence(title_words("a b c"), title_words("a b c"))
        self.assertEqual(title_similarity(cos, conflict, final, .6, 0), 1)


class Clustering(unittest.TestCase):
    def test_chaining_and_blocking(self):
        edges = [(0, 1), (1, 2), (2, 3), (1, 3)]
        d = np.array([.1, .2, .3, .35])
        # 0-1 merge; {0,1}+2 blocked (0-2 infinite); 2-3 merge; {0,1}+{2,3} blocked
        self.assertEqual(cluster_sweep(edges, d, [.5])[0], {(0, 1), (2, 3)})
        self.assertEqual(cluster_sweep(edges, d, [.15])[0], {(0, 1)})

    def test_single_linkage_chain(self):
        edges = list(combinations(range(3), 2))
        d = np.array([.1, .9, .2])                    # 0-1 close, 1-2 close, 0-2 far
        self.assertEqual(cluster_sweep(edges, d, [.3])[0], {(0, 1), (0, 2), (1, 2)})

    def test_counts(self):
        edges = [(0, 1), (1, 2)]
        res = cluster_sweep(edges, np.array([.1, .2]), [.15, .5], labels=["x", "x", "y"])
        self.assertEqual(res, [(1, 1), (1, 1)])        # 1-2 blocked: 0-2 infinite


class Evaluation(unittest.TestCase):
    def test_split(self):
        tr, te = bootstrap_split(1000, np.random.default_rng(0))
        self.assertFalse(set(tr) & set(te))
        self.assertEqual(len(tr) + len(te), 1000)
        self.assertAlmostEqual(len(tr) / 1000, 0.632, delta=0.03)

    def test_metrics(self):
        self.assertEqual(prf(1, 1, 2), (1.0, 0.5, 2 / 3))

    def test_truth(self):
        self.assertEqual(true_pairs(["a", "b", "a", "a"]), {(0, 2), (0, 3), (2, 3)})


if __name__ == "__main__":
    unittest.main()
