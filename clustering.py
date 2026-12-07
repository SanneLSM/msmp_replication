"""Adapted hierarchical single-linkage clustering (MSM, Sect. 3.1).

d(Cn, Ck) = min(d(Ci, Ck), d(Cj, Ck)), but infinite if any pair of products
across the two clusters has an infinite dissimilarity (same shop, different
brand, or not an LSH candidate). Clusters are merged, closest first, until
the smallest finite cluster distance exceeds epsilon.

Processing the finite edges in ascending order and merging two clusters when
none of their cross pairs is infinite gives exactly this clustering
(Kruskal's view of single linkage; a blocked pair of clusters stays blocked
because clusters only grow). Since a larger epsilon only continues the same
sequence of merges, one pass gives the result for every epsilon in a grid
(the caching idea of the MSM paper, Sect. 4.1).
"""
from collections import Counter

import numpy as np


def cluster_sweep(edges, dists, epsilons, labels=None):
    """Run the clustering once and report results for every epsilon.

    edges   : list of (i, j) pairs (all other pairs are infinitely far apart)
    dists   : array of their dissimilarities; np.inf also counts as infinite
    epsilons: ascending thresholds
    labels  : gold labels per product (only used to count true positives)

    Returns a list with, per epsilon, (n_predicted_pairs, n_true_positives)
    if labels are given, otherwise the predicted pair sets.
    """
    finite = {e for e, d in zip(edges, dists) if np.isfinite(d)}
    order = np.argsort(dists, kind="stable")
    owner, members, counts = {}, {}, {}

    def root(x):
        if x not in owner:
            owner[x] = x
            members[x] = [x]
            if labels is not None:
                counts[x] = Counter([labels[x]])
        return owner[x]

    n_pred = n_tp = 0
    results = []
    e = 0
    for eps in epsilons:
        while e < len(order) and dists[order[e]] <= eps:
            i, j = edges[order[e]]
            e += 1
            a, b = root(i), root(j)
            if a == b:
                continue
            if not all((min(x, y), max(x, y)) in finite
                       for x in members[a] for y in members[b]):
                continue                     # infinite cluster distance
            if len(members[a]) < len(members[b]):
                a, b = b, a
            n_pred += len(members[a]) * len(members[b])
            if labels is not None:
                ca, cb = counts[a], counts.pop(b)
                n_tp += sum(cnt * ca[l] for l, cnt in cb.items())
                ca.update(cb)
            for x in members[b]:
                owner[x] = a
            members[a].extend(members.pop(b))
        if labels is not None:
            results.append((n_pred, n_tp))
        else:
            results.append(predicted_pairs(members))
    return results


def predicted_pairs(members):
    return {(min(x, y), max(x, y)) for g in members.values()
            for k, x in enumerate(g) for y in g[k + 1:]}
