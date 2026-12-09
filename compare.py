"""Draw several finished runs in one graph per measure, for the paper.

Usage:
    python compare.py results results_B results_C --labels "A: MSMP+ (replication)" \
        "B: A + additions" "C: B + frequency selection" --output comparison

The axes are linear, as in the MSMP+ paper; --log-x gives a logarithmic x-axis.

PQ, PC and F1* come from each run's lsh_summary.csv (LSH bootstraps), F1 from
summary.csv (MSM bootstraps). The F1 graph also shows MSM on all pairs at
fraction 1. A table with the fraction of comparisons needed to reach a given
pair completeness is printed and saved (comparison/fc_at_pc.csv), and so is
the area under each curve (comparison/area_under_curve.csv).

Area under the curve (AUC): the curves of different methods cover different
ranges of the fraction of comparisons (FC), so the area is computed over the
range all runs share, from 0 to the smallest of the runs' largest FC, with the
trapezoidal rule and the point (0, 0) added (no comparisons: nothing found).
It is reported divided by the width of that range, i.e. as the average height
of the curve; both on the normal FC axis and on a logarithmic one (from the
largest of the runs' smallest positive FC), where small fractions count as much
as large ones. The relative change against the first run is also saved.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def read(path):
    with open(path, encoding="utf8") as f:
        return [{k: (float(v) if v not in ("", "None") and k != "method" else v)
                 for k, v in r.items()} for r in csv.DictReader(f)]


def fc_at_pc(points, target):
    """Smallest fraction of comparisons with PC >= target, interpolated
    linearly in log(FC) between neighbouring operating points; None if the
    target is never reached."""
    pts = sorted((fc, pc) for fc, pc in points if fc > 0)
    best = None
    for (f0, c0), (f1, c1) in zip(pts, pts[1:]):
        if c0 < target <= c1:
            w = (target - c0) / (c1 - c0)
            fc = float(np.exp(np.log(f0) + w * (np.log(f1) - np.log(f0))))
            best = fc if best is None else min(best, fc)
    return best


def area(points, lo, hi, log=False):
    """Average height of the curve between FC = lo and FC = hi (trapezoids)."""
    pts = sorted(points)
    if not log:
        pts = [(0.0, 0.0)] + pts
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    if log:
        keep = xs > 0
        xs, ys = np.log(xs[keep]), ys[keep]
        lo, hi = np.log(lo), np.log(hi)
    grid = np.linspace(lo, hi, 2001)
    vals = np.interp(grid, xs, ys)
    return float(((vals[1:] + vals[:-1]) / 2 * np.diff(grid)).sum() / (hi - lo))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="result folders")
    parser.add_argument("--labels", nargs="+", help="one label per folder")
    parser.add_argument("--output", default="comparison")
    parser.add_argument("--log-x", action="store_true", help="logarithmic x-axis")
    args = parser.parse_args()
    labels = args.labels or args.runs
    if len(labels) != len(args.runs):
        parser.error("give one label per result folder")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for folder, label in zip(args.runs, labels):
        folder = Path(folder)
        if not (folder / "summary.csv").exists() and not (folder / "lsh_summary.csv").exists():
            parser.error(f"no results found in folder '{folder}' (does it exist, and did the "
                         f"run finish?)")
        msm = read(folder / "summary.csv") if (folder / "summary.csv").exists() else []
        lsh = read(folder / "lsh_summary.csv") if (folder / "lsh_summary.csv").exists() else \
            [r for r in msm if r["method"] == "MSMP+"]
        runs.append((label, lsh, msm))

    for key, name in [("pair_quality", "Pair quality"), ("pair_completeness", "Pair completeness"),
                      ("f1_star", "F1*"), ("f1", "F1")]:
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        for i, (label, lsh, msm) in enumerate(runs):
            rows = [r for r in (msm if key == "f1" else lsh) if r["method"] == "MSMP+"]
            rows.sort(key=lambda r: r["fraction_comparisons"])
            line, = ax.plot([r["fraction_comparisons"] for r in rows], [r[key] for r in rows],
                            marker="o", markersize=3, label=label)
            if key == "f1":
                for r in msm:
                    if r["method"] != "MSMP+":
                        # hollow squares of decreasing size: overlapping ones stay visible
                        ax.scatter([1.0], [r["f1"]], marker="s", s=max(12, 70 - 12 * i),
                                   facecolors="none", edgecolors=line.get_color(),
                                   linewidths=1.5, zorder=3)
        ax.set_xlabel("Fraction of comparisons" + (" (log scale)" if args.log_x else ""))
        ax.set_ylabel(name)
        if args.log_x:
            ax.set_xscale("log")
        else:
            ax.set_xlim(0, 1.02)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8)
        if key == "f1":
            ax.text(0.99, 0.02, "squares: MSM on all pairs", transform=ax.transAxes,
                    ha="right", fontsize=7, color="grey")
        fig.tight_layout()
        fig.savefig(out / f"{key}.pdf")
        fig.savefig(out / f"{key}.png", dpi=150)
        plt.close(fig)

    targets = [0.5, 0.6, 0.7, 0.8, 0.9]
    table = []
    print("Fraction of comparisons needed to reach a pair completeness of:")
    print(f"{'':32}" + "".join(f"{'PC=' + str(t):>10}" for t in targets))
    for label, lsh, _ in runs:
        pts = [(r["fraction_comparisons"], r["pair_completeness"]) for r in lsh
               if r["method"] == "MSMP+"]
        vals = [fc_at_pc(pts, t) for t in targets]
        table.append(dict(run=label, **{f"fc_at_pc_{t}": v for t, v in zip(targets, vals)}))
        print(f"{label[:32]:32}" + "".join(f"{v:10.4f}" if v else f"{'-':>10}" for v in vals))
    with open(out / "fc_at_pc.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("(interpolated between measured points; '-' = not reached)")

    # Area under the curves, over the range of FC that all runs cover.
    curves = {}
    for label, lsh, msm in runs:
        for key in ("pair_completeness", "f1_star", "pair_quality", "f1"):
            src = msm if key == "f1" else lsh
            curves[label, key] = [(r["fraction_comparisons"], r[key]) for r in src
                                  if r["method"] == "MSMP+" and r["fraction_comparisons"] > 0]
    both = {label: curves[label, "pair_completeness"] for label, _, _ in runs}
    hi = min(max(x for x, _ in pts) for pts in both.values())
    lo = max(min(x for x, _ in pts) for pts in both.values())
    rows, first = [], None
    print(f"\nArea under the curve (average height), fraction of comparisons up to {hi:.4f}"
          f" (log scale: from {lo:.6f}):")
    print(f"{'':32}{'PC':>8}{'F1*':>8}{'F1':>8}{'PC log':>9}{'F1 log':>9}")
    for label, _, _ in runs:
        row = dict(run=label, fc_max=hi, fc_min_log=lo)
        for key in ("pair_completeness", "f1_star", "f1", "pair_quality"):
            row[f"auc_{key}"] = area(curves[label, key], 0.0, hi) if curves[label, key] else None
        for key in ("pair_completeness", "f1"):
            row[f"auc_log_{key}"] = (area(curves[label, key], lo, hi, log=True)
                                     if curves[label, key] else None)
        first = first or dict(row)
        for k in [k for k in row if k.startswith("auc")]:
            row[f"change_vs_first_{k}"] = (row[k] / first[k] - 1
                                           if first[k] and row[k] is not None else None)
        rows.append(row)
        fmt = lambda v, w, d: f"{v:{w}.{d}f}" if v is not None else f"{'-':>{w}}"
        print(f"{label[:32]:32}{fmt(row['auc_pair_completeness'], 8, 3)}"
              f"{fmt(row['auc_f1_star'], 8, 4)}{fmt(row['auc_f1'], 8, 3)}"
              f"{fmt(row['auc_log_pair_completeness'], 9, 3)}{fmt(row['auc_log_f1'], 9, 3)}")
    with open(out / "area_under_curve.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
