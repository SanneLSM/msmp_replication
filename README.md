# Frequency-Based Feature Selection for Efficient Product Duplicate Detection

Individual assignment for Text Mining and Recommender Systems, Erasmus University Rotterdam — Sanne Maasman.

## Project overview

This project replicates the Multi-component Similarity Method with Preselection+ (MSMP+) of Hartveld et al. (2018) and investigates whether frequency-based feature selection reduces candidate comparisons while maintaining or improving duplicate detection performance. MSMP+ uses min-hashing and locality-sensitive hashing (LSH) to select candidate pairs, followed by MSM similarity computations and adapted hierarchical single-linkage clustering.

The extension removes model words occurring in more than a proportion of products specified by a frequency threshold, before min-hashing. Two additional modifications are evaluated: measured screen diagonal removal and a stricter title model word conflict rule.

The experiments use 1,624 television descriptions from Amazon, Best Buy, Newegg and TheNerds. Model IDs are used only as duplicate labels for parameter optimisation and evaluation. The default setup uses 100 LSH bootstraps and 10 full duplicate detection bootstraps, with training and out-of-bag test sets.

## Code structure

| File | Purpose |
|---|---|
| `data.py` | Loads product descriptions and constructs ground-truth duplicate pairs. |
| `cleaning.py` | Normalises product descriptions. |
| `representation.py` | Extracts model words, constructs binary representations and applies frequency-based feature selection. |
| `lsh.py` | Implements min-hashing and LSH banding using buckets. |
| `similarity.py` | Implements MSM similarity, title model word comparisons and brand filtering. |
| `clustering.py` | Implements adapted hierarchical single-linkage clustering. |
| `experiment.py` | Runs bootstrap experiments, parameter optimisation and evaluation. |
| `compare.py` | Compares saved experimental results and generates plots and CSV tables. |
| `make_figures.py` | Generates figures and tables for the report. |
| `estimate_runtime.py` | Estimates experiment runtime. |
| `sensitivity.py` | Investigates alternative MSM implementation choices. |
| `test_replication.py` | Contains unit tests. |

## Setup

Install the dependencies and place the assignment dataset `TVs-all-merged.zip` in the repository root. The dataset is not included in this repository. An extracted JSON file can also be supplied using `--data path/to/file.json`.

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py --smoke
```

The smoke test is optional and uses a small experimental setup.

## Reproducing the experiments

Run the following commands from the repository root. The defaults use seed 2026, the reduced MSM parameter grid, 10 full bootstraps, 100 LSH bootstraps and LSH thresholds from 0.05 to 1 in steps of 0.05.

| Method | Configuration | Results folder |
|---|---|---|
| A | Replicated MSMP+ | `results/` |
| B | A + additional modifications | `results_B/` |
| C | A + frequency-based feature selection | `results_D/` |
| D | B + frequency-based feature selection | `results_C/` |

**Naming note:** The historical folder names for C and D are reversed relative to the report. The commands below and `make_figures.py` follow the report's method definitions.

```bash
python experiment.py --output results
python experiment.py --clean-diagonal --strict-conflicts --output results_B
python experiment.py --max-feature-share 1 0.5 0.3 0.2 0.1 0.05 --output results_D
python experiment.py --clean-diagonal --strict-conflicts --max-feature-share 1 0.5 0.3 0.2 0.1 0.05 --output results_C
```

### Extended frequency threshold grid

```bash
python experiment.py --max-feature-share 1 0.5 0.3 0.2 0.1 0.05 0.03 0.02 --output results_D2
python experiment.py --clean-diagonal --strict-conflicts --max-feature-share 1 0.5 0.3 0.2 0.1 0.05 0.03 0.02 --output results_C2
```

### Ablation study

The report compares feature selection on title model words, value model words and both at a frequency threshold of 0.05, using Method B as the no-selection reference.

```bash
python experiment.py --lsh-only --clean-diagonal --max-feature-share 0.05 --feature-scope title --output ablation005_title
python experiment.py --lsh-only --clean-diagonal --max-feature-share 0.05 --feature-scope values --output ablation005_values
python experiment.py --lsh-only --clean-diagonal --max-feature-share 0.05 --feature-scope both --output ablation005_both
```

For other options, run `python experiment.py --help`.

## Results and figures

The saved results can be used without rerunning the experiments or obtaining the dataset. Each full experiment contains `bootstrap_results.csv` and `summary.csv` for duplicate detection, and `lsh_bootstrap_results.csv` and `lsh_summary.csv` for LSH preselection. Frequency selection experiments also contain `summary_by_cutoff.csv` and `bootstrap_results_by_cutoff.csv` for fixed-threshold results.

Regenerate the main and extended-grid comparisons using:

```bash
python compare.py results results_B results_D results_C --labels "A: MSMP+ (replication)" "B: A + additions" "C: A + frequency selection" "D: B + frequency selection" --output comparison
python compare.py results results_B results_D2 results_C2 --labels "A: MSMP+ (replication)" "B: A + additions" "C: A + frequency selection" "D: B + frequency selection" --output comparison_grid002
python make_figures.py
```

- `comparison/` and `comparison_grid002/`: performance plots, `fc_at_pc.csv` (estimated fraction of comparisons at fixed pair completeness levels) and `area_under_curve.csv`.
- `paper/`: report figures and summary tables in Markdown and LaTeX. The generated `figure2` is the zoomed method comparison (Figure 1 in the report), and `figure3` is the ablation study (Figure 2 in the report).
- `results_C2/summary_by_cutoff.csv`: fixed-frequency-threshold results for Method D, including the extended grid used in the appendix.

## References

- Hartveld et al. (2018). *An LSH-Based Model-Words-Driven Product Duplicate Detection Method.*
- Van Dam et al. (2016). *Duplicate Detection in Web Shops Using LSH to Reduce the Number of Computations.*
- Van Bezu et al. (2015). *Multi-component Similarity Method for Web Product Duplicate Detection.*
- Vandic et al. (2012). *Faceted Product Search Powered by the Semantic Web.*
