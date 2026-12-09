"""Replication of MSMP+ (Hartveld et al., 2018): LSH pre-selection + MSM.

Per bootstrap:
  1. Draw n products with replacement; the unique drawn products are the
     training set (~63%), the products never drawn are the test set (~37%).
  2. For each set separately: binary vectors (Alg. 1), min-hash signatures
     with n = 50% of the number of rows, LSH with (b, r) for threshold t.
  3. Training set: grid search over (alpha, beta, gamma, mu, epsilon) to
     maximise F1 of MSM on the LSH candidates.
  4. Test set: MSM with the best parameters on the test candidates; report
     PQ, PC, F1* (LSH) and precision, recall, F1 (MSM), and the fraction of
     comparisons (candidates / all possible pairs).
Results are averaged over the bootstraps for every threshold t. The same is
done without LSH (all pairs are candidates), which is the MSM benchmark.

As in MSMP+ (Sect. 4), the LSH measures (PQ, PC, F1*) are also computed on
more bootstraps (default 100) than the MSM part (default 10), because LSH
alone is cheap. Bootstrap b uses the same draw in both runs, so the MSM
bootstraps are the first ones of the LSH bootstraps.

Usage:  python experiment.py                 (10 bootstraps, reduced grid)
        python experiment.py --grid paper    (full published grid, slow)
        python experiment.py --smoke         (quick check, ~20 seconds)
"""
import argparse
import csv
import hashlib
import pickle
import time
from itertools import combinations, product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from clustering import cluster_sweep
from cleaning import remove_measured_diagonal
from data import Product, load, true_pairs
from lsh import choose_bands, lsh_candidates, minhash_signatures
from representation import binary_vectors
from similarity import PairFeatures, dissimilarities


def frange(start, stop, step):
    return [round(x, 4) for x in np.arange(start, stop + step / 2, step)]


GRIDS = {
    # MSM paper, Sect. 4.4: 0 to 1 in steps of 0.1 for every parameter.
    "paper": dict(alpha=frange(0, 1, .1), beta=frange(0, 1, .1), gamma=frange(0, 1, .1),
                  mu=frange(0, 1, .1), epsilon=frange(0, 1, .1)),
    # Narrowed to the region where the MSM paper found every optimum
    # (Table 3 and Sect. 4.4: alpha 0.6-0.7, beta 0, gamma 0.6-0.9,
    # mu 0.3-0.9, epsilon 0.4-0.7). Epsilon is free, so its grid is fine.
    "reduced": dict(alpha=[.5, .6, .7], beta=[0., .1, .2], gamma=[.6, .7, .8, .9],
                    mu=frange(.3, .9, .1), epsilon=frange(.05, .95, .05)),
    "smoke": dict(alpha=[.6], beta=[0.], gamma=[.7], mu=[.6], epsilon=[.3, .5, .7]),
}

# Shared, read-only state for the worker processes (set in main()).
STATE = {}


def _init_worker(state):
    """Runs once in every worker process: copy the shared data into STATE."""
    STATE.update(state)


STRATIFY_TOL = 0.05


def bootstrap_split(n, rng):
    drawn = rng.choice(n, size=n, replace=True)
    train = np.unique(drawn)
    test = np.setdiff1d(np.arange(n), train)
    return train, test


def prf(n_pred, n_tp, n_true):
    p = n_tp / n_pred if n_pred else 0.0
    r = n_tp / n_true if n_true else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


class Subset:
    """One side of a bootstrap (train or test) with its LSH signature."""

    def __init__(self, idx, rng, max_share=None):
        products, labels = STATE["products"], STATE["labels"]
        self.idx = idx                                    # global ids, sorted
        self.labels = [labels[i] for i in idx]
        self.truth = true_pairs(self.labels)              # local pairs
        self.n_possible = len(idx) * (len(idx) - 1) // 2
        columns, n_rows = binary_vectors([products[i] for i in idx], max_share,
                                         getattr(STATE["args"], "feature_scope", "both"))
        self.signature, self.empty = minhash_signatures(columns, n_rows, max(1, n_rows // 2), rng)
        self._cache = {}
        self._lsh_cache = {}

    def lsh(self, t):
        """(b, r) and the LSH candidate pairs for threshold t (None = all pairs)."""
        key = None if t is None else choose_bands(self.signature.shape[0], t)
        if key not in self._lsh_cache:
            if key is None:
                cand = set(combinations(range(len(self.idx)), 2))
            else:
                cand = lsh_candidates(self.signature, *key, self.empty)
            self._lsh_cache[key] = cand
        return key, self._lsh_cache[key]

    def candidates(self, t):
        """LSH candidates plus the pairs MSM scores (for the MSM part)."""
        key, cand = self.lsh(t)
        if key not in self._cache:
            # Pairs MSM actually scores: candidates that are eligible
            # (different shop, no brand conflict); all others are infinite.
            index = STATE["features"].index
            edges, ids = [], []
            for i, j in sorted(cand):
                k = index.get((int(self.idx[i]), int(self.idx[j])))
                if k is not None:
                    edges.append((i, j))
                    ids.append(k)
            self._cache[key] = (key, cand, edges, np.array(ids, dtype=int))
        return self._cache[key]


def tune(subset, t, grid):
    """Best (F1, gamma, alpha, beta, mu, epsilon) on the training subset."""
    features = STATE["features"]
    _, _, edges, ids = subset.candidates(t)
    best = (-1.0,)
    if not edges:
        return (0.0, grid["gamma"][0], grid["alpha"][0], grid["beta"][0],
                grid["mu"][0], grid["epsilon"][0])
    n_true = len(subset.truth)
    for gamma, alpha, beta, mu in product(grid["gamma"], grid["alpha"], grid["beta"], grid["mu"]):
        d = dissimilarities(features, ids, gamma, alpha, beta, mu,
                            STATE["args"].strict_conflicts)
        for eps, (n_pred, n_tp) in zip(grid["epsilon"],
                                       cluster_sweep(edges, d, grid["epsilon"], subset.labels)):
            f1 = prf(n_pred, n_tp, n_true)[2]
            if f1 > best[0]:
                best = (f1, gamma, alpha, beta, mu, eps)
    return best


def lsh_measures(subset, t):
    key, cand = subset.lsh(t)
    n_true = len(subset.truth)
    found = len(cand & subset.truth)
    pq = found / len(cand) if cand else 0.0
    pc = found / n_true if n_true else 0.0
    b, r = key if key else (None, None)
    return dict(bands=b, rows=r,
                actual_threshold=(1 / b) ** (1 / r) if key else None,
                candidate_pairs=len(cand), possible_pairs=subset.n_possible,
                true_pairs=n_true, duplicates_found=found,
                fraction_comparisons=len(cand) / subset.n_possible,
                pair_quality=pq, pair_completeness=pc,
                f1_star=2 * pq * pc / (pq + pc) if pq + pc else 0.0)


def evaluate(subset, t, params):
    features = STATE["features"]
    (_, gamma, alpha, beta, mu, eps) = params
    key, cand, edges, ids = subset.candidates(t)
    n_true = len(subset.truth)
    if edges:
        d = dissimilarities(features, ids, gamma, alpha, beta, mu,
                            STATE["args"].strict_conflicts)
        n_pred, n_tp = cluster_sweep(edges, d, [eps], subset.labels)[0]
    else:
        n_pred = n_tp = 0
    precision, recall, f1 = prf(n_pred, n_tp, n_true)
    out = lsh_measures(subset, t)
    out.update(scored_pairs=len(edges), precision=precision, recall=recall, f1=f1)
    return out


def duplicate_ratio(labels):
    """Share of all pairs in a set that are duplicate pairs."""
    n = len(labels)
    return len(true_pairs(labels)) / (n * (n - 1) / 2) if n > 1 else 0.0


def draw(boot):
    """Bootstrap b: the same draw in the MSM run and in the LSH-only run.

    With --stratify, draws are repeated until the ratio of duplicate pairs to
    all pairs in both the training and the test set is within STRATIFY_TOL
    (relative) of that ratio in the full data set, so that no bootstrap is
    'unlucky' (MSM paper, Sect. 4.1: the ratio of duplicates versus
    non-duplicates of the original data set is maintained).
    """
    args = STATE["args"]
    rng = np.random.default_rng([args.seed, boot, 0])
    n = len(STATE["products"])
    if not getattr(args, "stratify", False):
        return bootstrap_split(n, rng)
    labels = STATE["labels"]
    target = duplicate_ratio(labels)
    while True:
        train, test = bootstrap_split(n, rng)
        ok = all(abs(duplicate_ratio([labels[i] for i in part]) / target - 1) <= STRATIFY_TOL
                 for part in (train, test))
        if ok:
            return train, test


def feature_shares():
    """The cut-offs for frequency selection: [None] = off (MSMP+ representation)."""
    shares = getattr(STATE["args"], "max_feature_share", None)
    return [None] if not shares else list(shares)


def run_lsh_bootstrap(boot):
    """LSH measures only, on the test set of bootstrap b.

    With frequency selection tuned in the MSM part, the cut-off chosen most
    often on the training sets is used (STATE["lsh_share"]).
    """
    args = STATE["args"]
    _, test_idx = draw(boot)
    share = STATE.get("lsh_share", feature_shares()[0])
    test = Subset(test_idx, np.random.default_rng([args.seed, boot, 2]), share)
    return [dict(bootstrap=boot + 1, method="MSMP+", threshold=t, test_size=len(test_idx),
                 max_feature_share=share, **lsh_measures(test, t)) for t in args.thresholds]


def run_bootstrap(boot):
    args = STATE["args"]
    grid = GRIDS[args.grid]
    start = time.time()
    train_idx, test_idx = draw(boot)
    # One representation (and signature) per frequency cut-off; with a single
    # cut-off (or none) this is exactly the earlier setup.
    shares = feature_shares()
    trains = {s: Subset(train_idx, np.random.default_rng([args.seed, boot, 1]), s) for s in shares}
    tests = {s: Subset(test_idx, np.random.default_rng([args.seed, boot, 2]), s) for s in shares}
    # MSM's parameters are tuned per threshold on the training set, for every
    # cut-off. Without LSH (t = None) the representation plays no role.
    tuned, params_of = {}, {}
    for share in shares:
        for t in list(args.thresholds) + ([None] if share == shares[0] else []):
            train_key = (share, trains[share].candidates(t)[0])
            if train_key not in tuned:             # same (b, r) => same tuning
                tuned[train_key] = tune(trains[share], t, grid)
            params_of[share, t] = tuned[train_key]
    # The cut-off is chosen once per bootstrap on the training set: the one with
    # the highest training F1 over all thresholds (ties: earlier in the list).
    best_share = max(shares, key=lambda s: (max(params_of[s, t][0] for t in args.thresholds),
                                            -shares.index(s)))
    rows, by_cutoff = [], []
    for t in list(args.thresholds) + [None]:
        params = params_of[best_share if t is not None else shares[0], t]
        row = dict(bootstrap=boot + 1, method="MSMP+" if t is not None else "MSM (all pairs)",
                   threshold=t, train_size=len(train_idx), test_size=len(test_idx),
                   max_feature_share=best_share if t is not None else None,
                   train_f1=params[0], gamma=params[1], alpha=params[2], beta=params[3],
                   mu=params[4], epsilon=params[5])
        row.update(evaluate(tests[best_share if t is not None else shares[0]], t, params))
        rows.append(row)
    # Sensitivity analysis: test results for every fixed cut-off.
    if len(shares) > 1:
        for share in shares:
            for t in args.thresholds:
                p = params_of[share, t]
                row = dict(bootstrap=boot + 1, method=f"cut-off {share}", threshold=t,
                           max_feature_share=share, train_f1=p[0], gamma=p[1], alpha=p[2],
                           beta=p[3], mu=p[4], epsilon=p[5])
                row.update(evaluate(tests[share], t, p))
                by_cutoff.append(row)
    extra = f" (cut-off chosen: {best_share})" if len(shares) > 1 else ""
    print(f"bootstrap {boot + 1} done in {time.time() - start:.0f}s{extra}", flush=True)
    return rows + by_cutoff


def run_parallel(func, n, workers):
    """func(0), ..., func(n - 1), in parallel if workers > 1."""
    workers = max(1, min(workers, n))
    if workers == 1:
        parts = [func(b) for b in range(n)]
    else:
        # Workers are started as fresh processes ('spawn', the Windows and
        # macOS default) on every system, so all platforms behave the same;
        # _init_worker gives each worker its own copy of the shared data.
        with get_context("spawn").Pool(workers, initializer=_init_worker,
                                       initargs=(dict(STATE),)) as pool:
            parts = pool.map(func, range(n))
    return [r for part in parts for r in part]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


LSH_METRICS = ["fraction_comparisons", "pair_quality", "pair_completeness", "f1_star"]
METRICS = LSH_METRICS + ["precision", "recall", "f1"]


def summarise(rows, metrics=METRICS):
    summary = []
    keys = sorted({(r["method"], r["threshold"] if r["threshold"] is not None else 2.0)
                   for r in rows}, key=lambda k: k[1])
    for method, t in keys:
        sel = [r for r in rows if r["method"] == method and
               (r["threshold"] if r["threshold"] is not None else 2.0) == t]
        out = dict(method=method, threshold=None if t == 2.0 else t, bootstraps=len(sel))
        for m in metrics:
            out[m] = float(np.mean([r[m] for r in sel]))
            out[m + "_sd"] = float(np.std([r[m] for r in sel], ddof=1)) if len(sel) > 1 else 0.0
        summary.append(out)
    return summary


def plot(summary, out, lsh_summary=None):
    """F1 from the MSM bootstraps; PQ, PC and F1* from the LSH bootstraps
    when these were run (more bootstraps, as in MSMP+)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lsh = sorted([s for s in summary if s["method"] == "MSMP+"],
                 key=lambda s: s["fraction_comparisons"])
    msm = [s for s in summary if s["method"] != "MSMP+"]
    lsh_only = sorted(lsh_summary, key=lambda s: s["fraction_comparisons"]) if lsh_summary else lsh
    for key, label in [("pair_quality", "Pair quality"),
                       ("pair_completeness", "Pair completeness"),
                       ("f1_star", "F1*"), ("f1", "F1")]:
        fig, ax = plt.subplots(figsize=(4.5, 3.3))
        curve = lsh if key == "f1" else lsh_only
        if not curve:              # --lsh-only: no F1 graph
            plt.close(fig)
            continue
        ax.plot([s["fraction_comparisons"] for s in curve], [s[key] for s in curve],
                marker="o", markersize=3,
                label=f"{STATE['label']} ({curve[0]['bootstraps']} bootstraps)")
        if key == "f1" and msm:
            ax.scatter([1.0], [msm[0]["f1"]], marker="s", color="black", zorder=3,
                       label="MSM, all pairs")
        ax.set_xlabel("Fraction of comparisons")
        ax.set_ylabel(label)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{key}.pdf")
        fig.savefig(out / f"{key}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="TVs-all-merged.zip")
    parser.add_argument("--output", default="results")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstraps", type=int, default=10)
    # MSMP+ varies t from 0 to 1 in steps of 0.05. t = 0 makes (almost) every
    # pair a candidate, which is the MSM run on all pairs, so it is not
    # repeated as an LSH threshold.
    parser.add_argument("--thresholds", type=float, nargs="+", default=frange(.05, 1, .05))
    parser.add_argument("--grid", choices=GRIDS, default="reduced")
    parser.add_argument("--lsh-bootstraps", type=int, default=100,
                        help="bootstraps for the LSH graphs (PQ, PC, F1*); 0 = use the MSM ones")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="1 bootstrap, 3 thresholds, tiny grid")
    # Additions for curve B (not in the papers; off by default = replication A).
    parser.add_argument("--clean-diagonal", action="store_true",
                        help="addition 1: remove the measured screen diagonal from titles")
    parser.add_argument("--strict-conflicts", action="store_true",
                        help="addition 2: a title model-word conflict means 'not a duplicate'")
    # Extension (curve C).
    parser.add_argument("--max-feature-share", type=float, nargs="+", default=None,
                        help="extension: remove model words occurring in more than this share "
                             "of the products (e.g. 0.2; 1 = keep all). Several values: the "
                             "training set chooses per threshold. Default: off (MSMP+)")
    parser.add_argument("--stratify", action="store_true",
                        help="keep the ratio of duplicate pairs in training and test set within "
                             "5%% of the full data set")
    parser.add_argument("--feature-scope", choices=["both", "title", "values"], default="both",
                        help="ablation: remove frequent model words from titles and values "
                             "(both, default), only title model words, or only value numbers")
    parser.add_argument("--lsh-only", action="store_true",
                        help="skip the MSM part; only the LSH measures (fast screening)")
    parser.add_argument("--allow-few", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.smoke:
        args.bootstraps, args.thresholds, args.grid, args.workers = 1, [.2, .5, .8], "smoke", 1
        args.lsh_bootstraps = 3
    elif args.bootstraps < 5 and not args.allow_few:
        parser.error("the assignment requires at least 5 bootstraps")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    products, labels = load(args.data)
    print(f"{len(products)} products, {len(true_pairs(labels))} duplicate pairs", flush=True)
    print(f"additions: clean-diagonal={args.clean_diagonal}, "
          f"strict-conflicts={args.strict_conflicts}; "
          f"extension: max-feature-share={args.max_feature_share}, "
          f"scope={args.feature_scope}; "
          f"stratify={args.stratify}", flush=True)
    if args.clean_diagonal:
        products = [Product(p.shop, remove_measured_diagonal(p.title), p.features)
                    for p in products]

    # Parameter-free MSM components for all eligible pairs, cached on disk.
    # The file name contains a fingerprint of the code that computes these
    # components, so a cache made by an older version is never reused.
    gammas = sorted(set(GRIDS[args.grid]["gamma"]))
    here = Path(__file__).resolve().parent
    code = b"".join((here / f).read_bytes() for f in ("cleaning.py", "representation.py",
                                                     "similarity.py", "data.py"))
    settings = f"{args.data}|clean_diagonal={args.clean_diagonal}".encode()
    fingerprint = hashlib.sha256(code + settings).hexdigest()[:10]
    cache = out / f"pair_features_{'_'.join(map(str, gammas))}_{fingerprint}.pkl"
    if cache.exists():
        features = pickle.loads(cache.read_bytes())
    else:
        start = time.time()
        print("computing MSM pair components (once) ...", flush=True)
        features = PairFeatures(products, gammas, progress=True)
        cache.write_bytes(pickle.dumps(features))
        print(f"  {len(features.pairs)} eligible pairs in {time.time() - start:.0f}s")

    STATE.update(products=products, labels=labels, features=features, args=args)
    STATE["label"] = ("MSMP+ replication" if not (args.clean_diagonal or args.strict_conflicts
                                                  or args.max_feature_share)
                      else "MSMP+ with additions" if not args.max_feature_share
                      else "frequency selection")
    summary = []
    if not args.lsh_only:
        print(f"MSM part: {args.bootstraps} bootstrap(s) ...", flush=True)
        all_rows = run_parallel(run_bootstrap, args.bootstraps, args.workers)
        rows = [r for r in all_rows if not r["method"].startswith("cut-off")]
        write_csv(out / "bootstrap_results.csv", rows)
        summary = summarise(rows)
        if len(feature_shares()) > 1:
            by_cutoff = [r for r in all_rows if r["method"].startswith("cut-off")]
            write_csv(out / "bootstrap_results_by_cutoff.csv", by_cutoff)
            write_csv(out / "summary_by_cutoff.csv", summarise(by_cutoff))
            # The LSH graphs use the cut-off chosen most often on the training
            # sets (ties: the earlier one in the list).
            picks = [r["max_feature_share"] for r in rows if r["threshold"] is not None]
            STATE["lsh_share"] = max(feature_shares(), key=picks.count)
            print(f"cut-off chosen per bootstrap: "
                  f"{[r['max_feature_share'] for r in rows if r['threshold'] == args.thresholds[0]]}"
                  f"; LSH part uses {STATE['lsh_share']}")
        write_csv(out / "summary.csv", summary)
    elif len(feature_shares()) > 1:
        parser.error("--lsh-only needs a single --max-feature-share value")

    lsh_summary = None
    if args.lsh_bootstraps > 0:
        print(f"LSH part: {args.lsh_bootstraps} bootstrap(s) ...", flush=True)
        start = time.time()
        lsh_rows = run_parallel(run_lsh_bootstrap, args.lsh_bootstraps, args.workers)
        print(f"  done in {time.time() - start:.0f}s")
        write_csv(out / "lsh_bootstrap_results.csv", lsh_rows)
        lsh_summary = summarise(lsh_rows, LSH_METRICS)
        write_csv(out / "lsh_summary.csv", lsh_summary)
    plot(summary, out, lsh_summary)
    if summary:
        print(f"\n{'method':16} {'t':>5} {'FC':>7} {'PQ':>6} {'PC':>6} {'F1*':>6} {'F1':>6}")
    for s in summary:
        t = "-" if s["threshold"] is None else f"{s['threshold']:.2f}"
        print(f"{s['method']:16} {t:>5} {s['fraction_comparisons']:7.4f} {s['pair_quality']:6.3f} "
              f"{s['pair_completeness']:6.3f} {s['f1_star']:6.3f} {s['f1']:6.3f}")
    if lsh_summary:
        print(f"\nLSH measures over {args.lsh_bootstraps} bootstraps")
        print(f"{'t':>5} {'FC':>7} {'PQ':>6} {'PC':>6} {'F1*':>6}")
        for s in lsh_summary:
            print(f"{s['threshold']:5.2f} {s['fraction_comparisons']:7.4f} {s['pair_quality']:6.3f} "
                  f"{s['pair_completeness']:6.3f} {s['f1_star']:6.3f}")


if __name__ == "__main__":
    main()
