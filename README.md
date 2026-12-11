# Frequency-Based Feature Selection for Efficient Product Duplicate Detection

Individual assignment for Text Mining and Recommender Systems, Erasmus University Rotterdam — Sanne Maasman.

## Project overview

This project replicates the Multi-component Similarity Method with Preselection+ (MSMP+) of Hartveld et al. (2018) and investigates whether frequency-based feature selection reduces candidate comparisons while maintaining or improving duplicate detection performance. MSMP+ uses min-hashing and locality-sensitive hashing (LSH) to identify candidate duplicate pairs, reducing the number of comparisons required by MSM. Based on the resulting product similarities, adapted hierarchical single-linkage clustering groups product descriptions referring to the same underlying product.

The proposed extension removes model words from the binary product representation prior to min-hashing if their relative frequency exceeds a specified threshold. Two additional modifications are evaluated, namely removing measured screen diagonals from product titles when specified alongside advertised screen sizes, and a stricter rule for conflicting title model words.

The experiments use 1,624 television descriptions from TheNerds, Best Buy, Newegg and Amazon. Model IDs are used only as duplicate labels for parameter optimisation and evaluation. By default, LSH performance is evaluated across 100 bootstraps and duplicate detection performance across 10 bootstraps, with training and out-of-bag test sets.

## Code structure

| File | Purpose |
|---|---|
| `data.py` | Loads product descriptions and identifies actual duplicate pairs based on their model IDs. |
| `cleaning.py` | Normalises product descriptions. |
| `representation.py` | Extracts model words, constructs binary representations and applies frequency-based feature selection. |
| `lsh.py` | Implements min-hashing and bucket-based LSH preselection. |
| `similarity.py` | Implements MSM similarity, title model word comparisons and brand filtering. |
| `clustering.py` | Implements adapted hierarchical single-linkage clustering. |
| `experiment.py` | Runs bootstrap experiments, parameter optimisation and evaluation. |
| `compare.py` | Compares saved experimental results and generates plots and CSV tables. |
| `make_figures.py` | Generates figures and tables for the report. |
| `estimate_runtime.py` | Estimates experiment runtime. |
| `sensitivity.py` | Investigates alternative MSM implementation choices. |
| `test_replication.py` | Contains unit tests. |

## Setup

Install the dependencies and place the assignment dataset `TVs-all-merged.zip` in the repository root. The dataset is not included in this repository. 

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py --smoke --output results_smoke
```

The optional smoke test verifies that the code runs before executing the full experiments.

## Reproducing the experiments

Run the following commands from the repository root. The defaults use seed 2026, the reduced MSM parameter grid, 10 full bootstraps, 100 LSH bootstraps and LSH thresholds from 0.05 to 1 in steps of 0.05.

| Method | Configuration | Results folder |
|---|---|---|
| A | Replicated MSMP+ | `results/` |
| B | A + additional modifications | `results_B/` |
| C | A + frequency-based feature selection | `results_D/` |
| D | B + frequency-based feature selection | `results_C/` |


**Naming note:** Methods C and D correspond to the results folders results_D and results_C, respectively (reversed relative to the paper). The commands below and `make_figures.py` follow the report's method definitions.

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

The ablation study evaluates the individual and combined effects of feature selection on title and value model words on LSH performance, using a frequency threshold of 0.05 and Method B as the reference without feature selection.


```bash
python experiment.py --lsh-only --clean-diagonal --max-feature-share 0.05 --feature-scope title --output ablation005_title
python experiment.py --lsh-only --clean-diagonal --max-feature-share 0.05 --feature-scope values --output ablation005_values
python experiment.py --lsh-only --clean-diagonal --max-feature-share 0.05 --feature-scope both --output ablation005_both
```

To view all available command-line options, run python experiment.py --help.

## Results and figures

The saved results can be used without rerunning the experiments or obtaining the dataset. Experiments evaluating both LSH and duplicate detection performance generate `bootstrap_results.csv` and `summary.csv`. The corresponding LSH-only results are stored in `lsh_bootstrap_results.csv` and `lsh_summary.csv`. The bootstrap results files contain the results of each individual bootstrap, while the summary files report the mean and standard deviation of the evaluation measures across bootstraps for each LSH threshold. Experiments involving frequency-based feature selection additionally generate `summary_by_cutoff.csv` and `bootstrap_results_by_cutoff.csv`, which report results separately for each frequency threshold.

Regenerate the main and extended-grid comparisons using:

```bash
python compare.py results results_B results_D results_C --labels "A: MSMP+ (replication)" "B: A + additions" "C: A + frequency selection" "D: B + frequency selection" --output comparison
python compare.py results results_B results_D2 results_C2 --labels "A: MSMP+ (replication)" "B: A + additions" "C: A + frequency selection" "D: B + frequency selection" --output comparison_grid002
python make_figures.py
```

- `comparison/` and `comparison_grid002/`: performance comparison plots and tables.
- `paper/`: report figures and summary tables. The generated `figure2` and `figure3` correspond to Figures 1 and 2 in the report, respectively.
- `results_C2/summary_by_cutoff.csv`: results for Method D across the extended frequency threshold grid used in the appendix.

## References

- Hartveld et al. (2018). *An LSH-Based Model-Words-Driven Product Duplicate Detection Method.*
- Van Dam et al. (2016). *Duplicate Detection in Web Shops Using LSH to Reduce the Number of Computations.*
- Van Bezu et al. (2015). *Multi-component Similarity Method for Web Product Duplicate Detection.*
- Vandic et al. (2012). *Faceted Product Search Powered by the Semantic Web.*
