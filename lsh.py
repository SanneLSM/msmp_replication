"""Min-hashing and Locality-Sensitive Hashing, implemented from scratch
following the pseudo-code of Lecture 4 (slides 37-50).

Min-hashing (slide 38):
    for each row r
        for each hash function h_i: compute h_i(r)
        for each column c with a 1 in row r
            for each hash function h_i
                if h_i(r) < M(i, c): M(i, c) := h_i(r)

The data is given by column (product -> rows), so it is first re-sorted by
row (slide 40), and h_i(r) is computed only once per row.

Hash functions h_{a,b}(x) = (a + b x) mod p (Hartveld et al., Eq. 1), with p
a random prime larger than the number of rows k ("p a random prime number
(p > k)"). With 1 <= b < p, h maps the k row numbers to k different values,
so it simulates a random row permutation.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np


def next_prime(n):
    def is_prime(k):
        if k < 2:
            return False
        if k % 2 == 0:
            return k == 2
        f = 3
        while f * f <= k:
            if k % f == 0:
                return False
            f += 2
        return True
    while not is_prime(n):
        n += 1
    return n


def minhash_signatures(columns, n_rows, n_hashes, rng):
    """Signature matrix M of shape (n_hashes, n_columns).

    Columns without any 1 keep the value p ('infinity'), as on slide 39.
    """
    p = next_prime(int(rng.integers(n_rows + 1, 2 * n_rows + 2)))   # random prime > k
    a = rng.integers(0, p, size=n_hashes, dtype=np.int64)
    b = rng.integers(1, p, size=n_hashes, dtype=np.int64)
    M = np.full((n_hashes, len(columns)), p, dtype=np.int64)

    by_row = defaultdict(list)          # slide 40: sort (column, row) by row
    for c, rows in enumerate(columns):
        for r in rows:
            by_row[r].append(c)

    for r in range(n_rows):
        cols = by_row.get(r)
        if not cols:
            continue
        h = (a + b * r) % p             # h_i(r) for all i, computed once
        M[:, cols] = np.minimum(M[:, cols], h[:, None])
    return M, p


def choose_bands(n, t):
    """b and r with b * r <= n whose threshold (1/b)^(1/r) is closest to t.

    The signature length n is fixed, so b = n // r (Hartveld et al., Eq. 2-3);
    when r does not divide n the last n - b*r rows are not used.
    """
    best = min(range(1, n + 1), key=lambda r: abs((1 / (n // r)) ** (1 / r) - t))
    return n // best, best


def lsh_candidates(M, b, r, empty_value):
    """Candidate pairs: columns hashed to the same bucket in >= 1 band.

    Each band of a column is hashed with Python's dict, i.e. 'same bucket'
    means 'identical in that band' (simplifying assumption, slide 50).
    Products without any model word (all signature values = p) are skipped.
    """
    S = np.ascontiguousarray(M[: b * r].T)   # one row per product
    empty = (S == empty_value).all(axis=1)
    candidates = set()
    for band in range(b):
        buckets = defaultdict(list)
        for c in range(S.shape[0]):
            if not empty[c]:
                buckets[S[c, band * r:(band + 1) * r].tobytes()].append(c)
        for members in buckets.values():
            if len(members) > 1:
                candidates.update(combinations(members, 2))
    return candidates
