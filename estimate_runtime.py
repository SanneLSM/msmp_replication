"""Estimate the running time of experiment.py on this computer (about 1 minute).

It times the real code on a small part of the work and extrapolates:
  1. the one-off pair computation (fully for the reduced grid; on a random
     subset of products for the paper grid, scaled by the number of pairs);
  2. one bootstrap: for every distinct LSH setting it times a few grid
     points and multiplies by the number of grid points.

Usage:  python estimate_runtime.py [--bootstraps 10] [--workers N] [--data ...]
"""
import argparse
import os
import time
from itertools import product

import numpy as np

import experiment
from clustering import cluster_sweep
from data import load
from experiment import GRIDS, Subset, bootstrap_split, frange, run_lsh_bootstrap
from similarity import PairFeatures, dissimilarities


def fmt(seconds):
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="TVs-all-merged.zip")
    parser.add_argument("--bootstraps", type=int, default=10)
    parser.add_argument("--lsh-bootstraps", type=int, default=100)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--samples", type=int, default=6,
                        help="grid points timed per LSH setting (more = more precise)")
    args = parser.parse_args()
    products, labels = load(args.data)
    rng = np.random.default_rng(0)

    # 1. One-off pair computation.
    print("Timing the one-off pair computation (reduced grid) ...", flush=True)
    start = time.time()
    features = PairFeatures(products, GRIDS["reduced"]["gamma"])
    pre_reduced = time.time() - start

    print("Timing the one-off pair computation (paper grid, on a subset) ...", flush=True)
    sub = sorted(rng.choice(len(products), 450, replace=False))
    start = time.time()
    small = PairFeatures([products[i] for i in sub], GRIDS["paper"]["gamma"])
    pre_paper = (time.time() - start) * len(features.pairs) / max(1, len(small.pairs))

    # 2. One bootstrap, timing a few grid points per distinct LSH setting.
    print("Timing one bootstrap ...", flush=True)
    experiment.STATE.update(products=products, labels=labels, features=features,
                            args=argparse.Namespace(seed=0, thresholds=frange(.05, 1, .05),
                                                    strict_conflicts=False))
    start = time.time()
    train_idx, _ = bootstrap_split(len(products), rng)
    train = Subset(train_idx, rng)
    setup = (time.time() - start) * 1.6        # train + test subsets (test is ~0.6x)

    settings = {}
    for t in frange(.05, 1, .05) + [None]:
        key, _, edges, ids = train.candidates(t)
        settings[key] = (edges, ids)

    per_sweep = 0.0      # summed over distinct LSH settings: seconds per grid point
    for edges, ids in settings.values():
        if not edges:
            continue
        eps = GRIDS["reduced"]["epsilon"]
        combos = list(product(*(GRIDS["reduced"][p] for p in ("gamma", "alpha", "beta", "mu"))))
        picks = rng.choice(len(combos), min(args.samples, len(combos)), replace=False)
        start = time.time()
        for c in picks:
            d = dissimilarities(features, ids, *combos[c])
            cluster_sweep(edges, d, eps, train.labels)
        per_sweep += (time.time() - start) / len(picks)

    start = time.time()
    run_lsh_bootstrap(0)
    lsh_one = time.time() - start

    workers = max(1, min(args.workers, args.bootstraps))
    rounds = -(-args.bootstraps // workers)          # ceil: bootstraps per worker
    print(f"\nDistinct LSH settings per bootstrap: {len(settings)}; "
          f"{args.bootstraps} bootstraps on {workers} worker(s)\n")
    print(f"{'grid':10} {'grid points':>12} {'one-off':>10} {'per bootstrap':>14} {'total':>10}")
    for name, pre in (("smoke", pre_reduced), ("reduced", pre_reduced), ("paper", pre_paper)):
        g = GRIDS[name]
        n_points = len(g["gamma"]) * len(g["alpha"]) * len(g["beta"]) * len(g["mu"])
        per_boot = setup + n_points * per_sweep
        boots = 1 if name == "smoke" else args.bootstraps
        total = pre + per_boot * (1 if name == "smoke" else rounds)
        print(f"{name:10} {n_points:12d} {fmt(pre):>10} {fmt(per_boot):>14} {fmt(total):>10}"
              + ("   (1 bootstrap, 3 thresholds: less)" if name == "smoke" else ""))
    lsh_total = lsh_one * -(-args.lsh_bootstraps // max(1, min(args.workers, args.lsh_bootstraps)))
    print(f"\nPlus the LSH-only part ({args.lsh_bootstraps} bootstraps): about {fmt(lsh_total)}.")
    print("The one-off step is skipped when its .pkl file is already in the output folder.")
    print("Estimates are approximate (+/- 30%); other programs running at the same time slow it down.")


if __name__ == "__main__":
    main()
