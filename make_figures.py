"""Figures and LaTeX tables for the paper, made directly from the result folders.

Usage:
    python make_figures.py                       # main results with the grid extended to 0.02
    python make_figures.py --C results_C --D results_D --output paper_grid005

Output (folder 'paper' by default):
    figure1.pdf / .png        four panels (F1, PC, PQ, F1*) against the fraction of
                              comparisons, linear axes, methods A-D
    figure1_zoom.pdf / .png   the same, with the x-axis limited to 0-0.25 (still linear)
    figure2.pdf / .png        ablation: pair completeness when frequent features are
                              removed from titles only, values only, or both
    tables.tex                Table 1 (main results), Table 2a (ablation) and
                              Table 2b (cut-off), LaTeX with booktabs
    tables.md                 the same tables in Markdown (e.g. to paste into Word)
    figures.tex               LaTeX code to include the figures, with draft captions

The figure is sized for the LNCS text width (12.2 cm). Colour shows the representation
(blue: MSMP+, orange: frequency selection), line style the additions (solid: without,
dashed: with); every method also has its own marker, so the lines can be told apart in
black and white.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from compare import fc_at_pc

# The four methods form a 2 x 2 design, and the encoding follows it:
#   colour      = representation: blue = MSMP+ (A, B), orange = frequency selection (C, D)
#   line/marker = additions: solid = without (A, D), dashed = with (B, C)
# Two colours that stay distinct for colour-blind readers and in print (checked
# with a palette validator); markers and line styles keep all four lines apart.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
STYLE = {
    "A": dict(color=BLUE, marker="o", linestyle="-"),
    "B": dict(color=BLUE, marker="s", linestyle="--"),
    "C": dict(color=ORANGE, marker="^", linestyle="--"),
    "D": dict(color=ORANGE, marker="D", linestyle="-"),
}
LEGEND_ORDER = "ABDC"   # two legend columns: MSMP+ | frequency selection
NAMES = {
    "A": "A: MSMP+ (replication)",
    "B": "B: A + additions",
    "C": "C: B + frequency selection",
    "D": "D: A + frequency selection",
}


def read(path):
    with open(path, encoding="utf8") as f:
        return [{k: (float(v) if v not in ("", "None") and k != "method" else v)
                 for k, v in r.items()} for r in csv.DictReader(f)]


def curve(rows, key):
    rows = sorted((r for r in rows if r["method"] == "MSMP+"),
                  key=lambda r: r["fraction_comparisons"])
    return [r["fraction_comparisons"] for r in rows], [r[key] for r in rows]


def best(rows):
    return max((r for r in rows if r["method"] == "MSMP+"), key=lambda r: r["f1"])


def all_pairs(rows):
    return next(r for r in rows if r["method"] != "MSMP+")


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
        "lines.markersize": 3.5, "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42,
    })
    return plt


def figure_main(plt, runs, out, name, xmax=None):
    panels = [("f1", "F1"), ("pair_completeness", "Pair completeness"),
              ("pair_quality", "Pair quality"), ("f1_star", "F1*")]
    fig, axes = plt.subplots(2, 2, figsize=(4.8, 4.0))
    for ax, (key, label) in zip(axes.flat, panels):
        for m in LEGEND_ORDER:
            msm, lsh = runs[m]
            x, y = curve(msm if key == "f1" else lsh, key)
            ax.plot(x, y, label=NAMES[m], markerfacecolor="white",
                    markeredgewidth=0.9, **STYLE[m])
            if key == "f1" and xmax is None:
                # MSM on all pairs (no LSH): hollow marker at fraction 1
                ax.plot([1.0], [all_pairs(msm)["f1"]], marker=STYLE[m]["marker"],
                        color=STYLE[m]["color"], markerfacecolor="none",
                        markersize=6, markeredgewidth=1.0, linestyle="none")
        ax.set_xlim(0, xmax if xmax else 1.02)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Fraction of comparisons")
        ax.set_ylabel(label)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def figure_ablation(plt, ablation, out):
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    # "none" is the MSMP+ representation (blue) and "both" is frequency selection
    # (orange), as in figure 1; the two partial variants share a third colour and
    # differ in line style and marker.
    styles = [dict(color=BLUE, marker="o", linestyle="-"),
              dict(color=AQUA, marker="v", linestyle=":"),
              dict(color=AQUA, marker="P", linestyle="-."),
              dict(color=ORANGE, marker="^", linestyle="-")]
    for (label, lsh), st in zip(ablation.items(), styles):
        x, y = curve(lsh, "pair_completeness")
        ax.plot(x, y, label=label, markerfacecolor="white", markeredgewidth=0.9, **st)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Fraction of comparisons")
    ax.set_ylabel("Pair completeness")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "figure2.pdf")
    fig.savefig(out / "figure2.png", dpi=300)
    plt.close(fig)


def pct(x, digits=1):
    return "--" if x is None else f"{100 * x:.{digits}f}\\%"


def tables(runs, ablation, cutoff_rows, out):
    tex, md = [], []

    # Table 1: main results.
    rows = []
    for m, (msm, lsh) in runs.items():
        b = best(msm)
        pts = [(r["fraction_comparisons"], r["pair_completeness"]) for r in lsh
               if r["method"] == "MSMP+"]
        rows.append((NAMES[m], b["f1"], b["f1_sd"], b["fraction_comparisons"],
                     b["pair_completeness"], b["precision"], b["recall"],
                     fc_at_pc(pts, 0.8), all_pairs(msm)["f1"]))
    tex += [r"\begin{table}[t]", r"\centering",
            r"\caption{Results on the test sets (averages over 10 bootstraps; standard "
            r"deviation in brackets) at the LSH threshold with the highest F1. The last two "
            r"columns give the fraction of comparisons needed for a pair completeness of "
            r"0.8 (100 bootstraps) and F1 of MSM on all pairs.}",
            r"\label{tab:results}", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{lcccccccc}", r"\toprule",
            r"Method & F1 & Frac.\ comp. & PC & Prec. & Rec. & Comp.\ PC\,=\,0.8 & F1 all pairs \\",
            r"\midrule"]
    md += ["| Method | F1 | Fraction of comparisons | PC | Precision | Recall | "
           "Comparisons for PC = 0.8 | F1 all pairs |", "|---|---|---|---|---|---|---|---|"]
    for name, f1, sd, fc, pc, p, r, fc80, f1all in rows:
        tex.append(f"{name} & {f1:.3f} ({sd:.3f}) & {pct(fc)} & {pc:.2f} & {p:.2f} & "
                   f"{r:.2f} & {pct(fc80)} & {f1all:.3f} \\\\")
        md.append(f"| {name} | {f1:.3f} ({sd:.3f}) | {pct(fc).replace(chr(92), '')} | "
                  f"{pc:.2f} | {p:.2f} | {r:.2f} | {pct(fc80).replace(chr(92), '')} | "
                  f"{f1all:.3f} |")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    md.append("")

    # Table 2a: ablation (which features frequency selection removes).
    if ablation:
        tex += [r"\begin{table}[t]", r"\centering",
                r"\caption{Ablation: fraction of comparisons needed for a pair completeness "
                r"of 0.8 when frequent features are removed from titles, values or both "
                r"(LSH only, 100 bootstraps).}",
                r"\label{tab:ablation}", r"\begin{tabular}{lc}", r"\toprule",
                r"Frequent features removed from & Comparisons for PC\,=\,0.8 \\", r"\midrule"]
        md += ["| Frequent features removed from | Comparisons for PC = 0.8 |", "|---|---|"]
        for label, lsh in ablation.items():
            pts = [(r["fraction_comparisons"], r["pair_completeness"]) for r in lsh
                   if r["method"] == "MSMP+"]
            v = fc_at_pc(pts, 0.8)
            tex.append(f"{label} & {pct(v)} \\\\")
            md.append(f"| {label} | {pct(v).replace(chr(92), '')} |")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        md.append("")

    # Table 2b: effect of the cut-off (best test F1 per fixed cut-off).
    if cutoff_rows:
        share = lambda r: float(r["method"].split()[-1])      # "cut-off 0.02" -> 0.02
        cuts = sorted({share(r) for r in cutoff_rows}, reverse=True)
        cells = []
        for c in cuts:
            b = max((r for r in cutoff_rows if share(r) == c), key=lambda r: r["f1"])
            cells.append((c, b["f1"], b["fraction_comparisons"]))
        head = " & ".join("1 (none)" if c == 1 else f"{c:g}" for c, _, _ in cells)
        tex += [r"\begin{table}[t]", r"\centering",
                r"\caption{Effect of the frequency cut-off $\tau$ (method C): best F1 on the "
                r"test sets for each fixed cut-off and the fraction of comparisons at which "
                r"it is reached.}",
                r"\label{tab:cutoff}", r"\setlength{\tabcolsep}{4pt}",
                r"\begin{tabular}{l" + "c" * len(cells) + "}", r"\toprule",
                r"Cut-off $\tau$ & " + head + r" \\", r"\midrule",
                "Best F1 & " + " & ".join(f"{f:.3f}" for _, f, _ in cells) + r" \\",
                r"Frac.\ comp. & " + " & ".join(pct(x) for _, _, x in cells) + r" \\",
                r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        md += ["| Cut-off | " + " | ".join("1 (none)" if c == 1 else f"{c:g}"
                                          for c, _, _ in cells) + " |",
               "|---" * (len(cells) + 1) + "|",
               "| Best F1 | " + " | ".join(f"{f:.3f}" for _, f, _ in cells) + " |",
               "| Fraction of comparisons | " + " | ".join(
                   pct(x).replace(chr(92), "") for _, _, x in cells) + " |", ""]

    (out / "tables.tex").write_text(
        "% Requires \\usepackage{booktabs}\n" + "\n".join(tex), encoding="utf8")
    (out / "tables.md").write_text("\n".join(md), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--A", default="results")
    parser.add_argument("--B", default="results_B")
    parser.add_argument("--C", default="results_C2")
    parser.add_argument("--D", default="results_D2")
    parser.add_argument("--ablation", nargs=4, metavar="FOLDER",
                        default=["results_B", "ablation_title", "ablation_values", "ablation_both"],
                        help="none, titles only, values only, both")
    parser.add_argument("--output", default="paper")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    runs = {}
    for m in "ABCD":
        folder = Path(getattr(args, m))
        if not (folder / "summary.csv").exists():
            parser.error(f"no results in folder '{folder}' (method {m})")
        runs[m] = (read(folder / "summary.csv"), read(folder / "lsh_summary.csv"))
    labels = ["none (all features)", "titles only", "values only", "both"]
    ablation = {}
    for label, folder in zip(labels, args.ablation):
        if (Path(folder) / "lsh_summary.csv").exists():
            ablation[label] = read(Path(folder) / "lsh_summary.csv")
    if len(ablation) < 4:
        print("ablation folders not (all) found: figure 2 and table 2a are skipped")
        ablation = {}
    cutoff_file = Path(args.C) / "summary_by_cutoff.csv"
    cutoff_rows = read(cutoff_file) if cutoff_file.exists() else []

    plt = setup_matplotlib()
    figure_main(plt, runs, out, "figure1")
    figure_main(plt, runs, out, "figure1_zoom", xmax=0.25)
    if ablation:
        figure_ablation(plt, ablation, out)
    tables(runs, ablation, cutoff_rows, out)
    (out / "figures.tex").write_text(r"""% Figures for the paper (requires \usepackage{graphicx}).
% Use figure1.pdf for the full x-axis (0-1, as in MSMP+) or figure1_zoom.pdf (0-0.25).
\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figure1_zoom.pdf}
\caption{F1, pair completeness, pair quality and F1* against the fraction of comparisons
(test sets; F1 averaged over 10 bootstraps, the other measures over 100). Each point is one
LSH threshold. Colour shows the representation (blue: MSMP+, orange: frequency selection),
line style the additions (solid: without, dashed: with). With frequency selection, only about
2\% of all pairs share any feature, so these curves end at about 2\% of the comparisons.}
\label{fig:results}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=0.6\textwidth]{figure2.pdf}
\caption{Ablation: pair completeness when frequent features (cut-off 0.02) are removed from
no features, title model words only, value numbers only, or both (LSH only, 100 bootstraps).}
\label{fig:ablation}
\end{figure}
""", encoding="utf8")
    print(f"written to {out}/: " + ", ".join(sorted(p.name for p in out.iterdir())))


if __name__ == "__main__":
    main()
