"""
Adapted hierarchical single-linkage clustering (Van Bezu et al., 2015,
Sect. 3.1).

Merge the closest clusters until their distance exceeds epsilon,
provided no cross-cluster product pair has infinite dissimilarity.
Evaluate all epsilon values in a single pass.

"""


from collections import Counter

import numpy as np




def cluster_sweep(edges, dists, epsilons, labels=None):
    """Run clustering once for all epsilon thresholds.

    edges: Candidate product pairs.
    dists: Corresponding dissimilarities.
    epsilons: Thresholds in ascending order.
    labels: product model IDs, used for evaluation only.

    Returns predicted pair and true positive counts per epsilon if
    labels are provided, otherwise returns predicted pair sets.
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
