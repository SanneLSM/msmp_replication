"""
Sensitivity analysis of alternative MSM implementation choices.

Evaluates each alternative separately without modifying similarity.py.
Performance is measured by the highest training F1 across the parameter
grid using all product pairs in the training sets of three bootstraps.
No test data is used.

Evaluates three implementation choices:
1. mwPerc: Dice coefficient (default), Jaccard similarity or overlap coefficient.
2. Brand identification: first brand in the title (default) or unknown
   when multiple brands occur.
3. Whether theta exceeds 1 and capping it at 1 affects the results.

Usage: python sensitivity.py
"""

import argparse
import sys
from itertools import product

import numpy as np

import experiment as E
import similarity as S
from clustering import cluster_sweep
from data import load, true_pairs

DATA = sys.argv[1] if len(sys.argv) > 1 else "TVs-all-merged.zip"


def mw_jaccard(x, y):
    both, total = (x & y).bit_count(), x.bit_count() + y.bit_count()
    return both / (total - both) if total - both else 0.0


def mw_overlap(x, y):
    smaller = min(x.bit_count(), y.bit_count())
    return (x & y).bit_count() / smaller if smaller else 0.0


def brand_unique(product):
    for k, v in product.features.items():
        if k.lower() in S._BRAND_KEYS:
            m = S._BRAND_RE.search(v.lower())
            if m:
                return m.group(1)
    found = list(dict.fromkeys(S._BRAND_RE.findall(product.title.lower())))
    return found[0] if len(found) == 1 else None


def best_training_f1(products, labels, grid):
    f1s = []
    for b in range(3):
        train, _ = E.draw(b)
        X, lab = [products[i] for i in train], [labels[i] for i in train]
        n_true = len(true_pairs(lab))
        F = S.PairFeatures(X, grid["gamma"])
        ids, best = np.arange(len(F.pairs)), 0.0
        for g, a, be, m in product(grid["gamma"], grid["alpha"], grid["beta"], grid["mu"]):
            d = S.dissimilarities(F, ids, g, a, be, m)
            for n_pred, tp in cluster_sweep(F.pairs, d, grid["epsilon"], lab):
                best = max(best, 2 * tp / (n_pred + n_true))
        f1s.append(best)
    return f1s


def theta_above_one(products, gammas, samples=20000):
    key_ids, kv = {}, []
    for p in products:
        kv.append([key_ids.setdefault(S.msm_text(k), len(key_ids)) for k in p.features])
    keys = sorted(key_ids, key=key_ids.get)
    K = np.array([[S.qgram_similarity(a, b) for b in keys] for a in keys])
    rng = np.random.default_rng(0)
    count, total = {g: 0 for g in gammas}, 0
    for _ in range(samples):
        i, j = rng.choice(len(products), 2, replace=False)
        if products[i].shop == products[j].shop or not kv[i] or not kv[j]:
            continue
        total += 1
        M = K[np.ix_(kv[i], kv[j])]
        for g in gammas:
            count[g] += (M > g).sum() > min(len(kv[i]), len(kv[j]))
    return {g: c / total for g, c in count.items()}


def main():
    products, labels = load(DATA)
    E.STATE.update(products=products, labels=labels, args=argparse.Namespace(seed=2026))
    grid = E.GRIDS["reduced"]
    used = (S._mw_perc, S.brand)
    variants = [("used: mwPerc 2|X&Y|/(|X|+|Y|), first brand", used),
                ("mwPerc = Jaccard", (mw_jaccard, S.brand)),
                ("mwPerc = overlap coefficient", (mw_overlap, S.brand)),
                ("brand unknown if several in title", (S._mw_perc, brand_unique))]
    for name, (mw, br) in variants:
        S._mw_perc, S.brand = mw, br
        f1s = best_training_f1(products, labels, grid)
        print(f"{name:45} training F1 {[round(x, 3) for x in f1s]}  mean {np.mean(f1s):.3f}",
              flush=True)
    S._mw_perc, S.brand = used
    shares = theta_above_one(products, grid["gamma"])
    print("share of cross-shop pairs with theta > 1, per gamma:",
          {g: round(v, 4) for g, v in shares.items()})


if __name__ == "__main__":
    main()
