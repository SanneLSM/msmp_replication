# Scalable product duplicate detection: MSMP+ replication

This repository replicates **MSMP+** (Hartveld et al., CAiSE 2018) on the TV data set of the
Text Mining and Recommender Systems assignment (1,624 TVs from Amazon, Newegg, Best Buy and
TheNerds; 399 duplicate pairs). MSMP+ selects candidate pairs with Locality-Sensitive Hashing
(LSH) on model-word vectors and then finds the duplicates among the candidates with the
Multi-component Similarity Method (MSM; van Bezu et al., SAC 2015). It is the baseline for the
extension in the paper.

The modelID is used only as the gold standard for evaluation; the method never sees it.
LSH (min-hashing and banding) is implemented from scratch, following the pseudo-code of
Lecture 4.

## How to run

Put `TVs-all-merged.zip` (or the extracted `.json`) in this folder, then:

```
pip install -r requirements.txt
python -m unittest -v                 # 26 unit tests
python experiment.py --smoke          # quick check (about 20 s)
python estimate_runtime.py            # estimate the running time on this computer (~30 s)
python experiment.py                  # 10 MSM + 100 LSH bootstraps, reduced grid (~5-15 min)
python experiment.py --grid paper     # the published 0-1 grid in steps of 0.1 (hours)
```

Curve B (replication plus two additions of our own, see below):

```
python experiment.py --clean-diagonal --strict-conflicts --output results_B
```

Options: `--bootstraps` (MSM part, at least 5; default 10), `--lsh-bootstraps` (LSH graphs;
default 100, 0 = use the MSM bootstraps), `--thresholds` (default 0.05, 0.10, ..., 1.00),
`--workers` (parallel bootstraps), `--seed`, `--data`, `--output`.

Output (in `results/`):
- `bootstrap_results.csv`: MSM part, one row per bootstrap and threshold, with the tuned
  parameters and all measures;
- `summary.csv`: means and standard deviations over the MSM bootstraps;
- `lsh_bootstrap_results.csv`, `lsh_summary.csv`: the same for the LSH measures (pair
  quality, pair completeness, F1*, fraction of comparisons) over the LSH bootstraps;
- `pair_quality`, `pair_completeness`, `f1_star`, `f1` (`.pdf` and `.png`): the four
  graphs against the fraction of comparisons. The first three use the LSH bootstraps, the F1
  graph the MSM bootstraps; it also shows MSM on all pairs (no LSH) at fraction 1, the
  benchmark of the MSMP and MSMP+ papers.

## Result folders

All results in this repository were produced with the commands below (seed 2026, reduced grid,
10 MSM bootstraps, 100 LSH bootstraps). The data set itself is not included.

| Folder | Experiment | Command (options of `experiment.py`) |
|---|---|---|
| `results` | **A**: replication of MSMP+ | (no options) |
| `results_B` | **B**: A + diagonal cleaning + strict conflict rule | `--clean-diagonal --strict-conflicts` |
| `results_D` | **C**: A + frequency selection, cut-off grid up to 0.05 | `--max-feature-share 1 0.5 0.3 0.2 0.1 0.05` |
| `results_C` | **D**: B + frequency selection, cut-off grid up to 0.05 | B + `--max-feature-share 1 0.5 0.3 0.2 0.1 0.05` |
| `results_D2` | **C** with the cut-off grid extended to 0.02 | `--max-feature-share 1 0.5 0.3 0.2 0.1 0.05 0.03 0.02` |
| `results_C2` | **D** with the cut-off grid extended to 0.02 | B + `--max-feature-share 1 0.5 0.3 0.2 0.1 0.05 0.03 0.02` |

Note on names: in the paper, C is A + frequency selection and D is B + frequency selection.
The folders were named before this choice, so `results_D` holds C and `results_C` holds D
(the same for `results_D2` and `results_C2`). `make_figures.py` uses the paper's names.
| `ablation_title`, `ablation_values`, `ablation_both` | ablation, LSH only: frequency selection (cut-off 0.02) on title model words only, value numbers only, or both | `--lsh-only --clean-diagonal --max-feature-share 0.02 --feature-scope title` (or `values`, `both`) |
| `ablation005_title`, `ablation005_values`, `ablation005_both` | the same ablation with cut-off 0.05 (used in the paper) | `--lsh-only --clean-diagonal --max-feature-share 0.05 --feature-scope title` (or `values`, `both`) |

Each result folder contains `summary.csv` (MSM part: averages and standard deviations per
threshold), `bootstrap_results.csv` (every bootstrap, with the tuned parameters),
`lsh_summary.csv` and `lsh_bootstrap_results.csv` (LSH measures over 100 bootstraps) and the
graphs of that run. The C and D folders also contain `summary_by_cutoff.csv` and
`bootstrap_results_by_cutoff.csv`: the test results of every fixed cut-off (sensitivity
analysis). Ablation folders contain only the LSH measures.

Comparison folders, made with `compare.py`:

| Folder | Compares |
|---|---|
| `comparison` | A, B, C, D (cut-off grid up to 0.05) |
| `comparison_grid002` | A, B, C, D (cut-off grid extended to 0.02) |
| `comparison_ablation` | B and the three ablation runs |

Each contains the four graphs against the fraction of comparisons (`f1`, `pair_completeness`,
`pair_quality`, `f1_star`; `.pdf` and `.png`), `fc_at_pc.csv` (fraction of comparisons
needed for a given pair completeness) and `area_under_curve.csv`.

Best F1 per experiment (test sets, average of 10 bootstraps):

| Experiment | Cut-off chosen | Best F1 | Fraction of comparisons |
|---|---|---|---|
| A | - | 0.346 | 5.9% |
| B | - | 0.376 | 20.0% |
| C: A + frequency selection (grid to 0.05) | 0.05 | 0.444 | 4.7% |
| D: B + frequency selection (grid to 0.05) | 0.05 | 0.490 | 4.5% |
| C: A + frequency selection (grid to 0.02) | 0.02 | 0.506 | 2.0% |
| D: B + frequency selection (grid to 0.02) | 0.02 | 0.566 | 1.9% |

The paper reports the grid up to 0.05 as the main result. This grid was fixed before the
results were seen. Lower cut-offs raise F1 further, but the remaining features are then
increasingly model IDs (at 0.02, 26% of duplicate pairs share only model-ID-like features,
against 21% at 0.05), so the grid extended to 0.02 is reported as a sensitivity result only.

Figures and tables for the paper: `python make_figures.py` (folder `paper`; uses
`results`, `results_B`, `results_C`, `results_D` and the `ablation005_` folders; for the grid
extended to 0.02: `python make_figures.py --C results_D2 --D results_C2 --zoom 0.02 --cutoff 0.02
--ablation results_B ablation_title ablation_values ablation_both --output paper_grid002`).

## Code structure

| File | Contents | Source |
|---|---|---|
| `data.py` | load the JSON, separate the modelIDs (labels), gold-standard pairs | assignment |
| `cleaning.py` | unit normalisation of inch and hertz, lower case | MSMP+ Sect. 3.1, Table 1 |
| `representation.py` | title and key-value model words, binary vectors; frequency selection (extension) | MSMP+ Sect. 3.2, Alg. 1 |
| `lsh.py` | min-hash signatures, choice of b and r, banding into buckets | Lecture 4, slides 37-50; MSMP+ Sect. 3.3 |
| `similarity.py` | brand list, q-gram similarity, TMWM, HSM model words, MSM similarity | MSM Alg. 1; Vandic et al. 2012 Alg. 1; de Bakker et al. 2013 |
| `clustering.py` | adapted hierarchical single-linkage clustering | MSM Sect. 3.1 |
| `experiment.py` | bootstraps, grid search, evaluation, CSV files, graphs | assignment; MSMP+ Sect. 4 |
| `estimate_runtime.py` | times a small part of the experiment and extrapolates the total | |
| `compare.py` | graphs and table comparing several finished runs | |
| `make_figures.py` | figures and LaTeX tables for the paper (folder `paper`) | |
| `sensitivity.py` | compares alternatives for unspecified details on training data | |
| `test_replication.py` | unit tests | |

## Method in brief

1. **Cleaning.** Variants of inch and hertz (`"`, `-inch`, ` Inch`, `inches`, `Hz`,
   `-hz`, `hertz`) become `inch` and `hz`; all text is lower-cased; and, as Table 1's third
   step says, all spaces and non-alphanumeric characters between the number and the unit
   are removed (`46 - inch` becomes `46inch`).
2. **Binary vectors (MSMP+ Alg. 1).** Rows are all title model words
   (`[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*`) and all key-value model
   words (`^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$`, with the unit removed, so `20.8lbs` becomes
   `20.8`). A product has a 1 for a title model word that is a model word of its title or of
   its values, and for a value model word that occurs in its values.
3. **Min-hashing.** The signature length is 50% of the number of rows (MSMP+). Hash
   functions h(x) = (a + b x) mod p, with p a random prime larger than the number of rows k
   (MSMP+ Eq. 1: "p a random prime number (p > k)"), simulate permutations. The matrix is read once, row by row (slide 38), and each h_i(r)
   is computed once.
4. **LSH.** For a threshold t, choose r (rows per band) and b = n // r (bands) so that
   (1/b)^(1/r) is closest to t. Each band of each product is put in a bucket; products
   that share a bucket in at least one band are candidate pairs.
5. **MSM.** Distances are infinite for pairs from the same shop, of different brands, or
   that are not candidates. For the rest, distance = 1 - hSim, where hSim combines the
   q-gram similarity of values with matching keys, the share of matching model words in the
   other values, and the TMWM title similarity, exactly as in MSM's Algorithm 1. Adapted
   single linkage merges clusters until the smallest distance exceeds epsilon.
6. **Evaluation.** Each bootstrap draws 1,624 products with replacement. The distinct drawn
   products (about 63%) are the training set; the others (about 37%) are the test set. LSH is
   applied to each set separately. For every t, (alpha, beta, gamma, mu, epsilon) are tuned
   on the training set (maximum F1) and then applied to the test set.
   Measures: pair quality (duplicates among candidates / candidates), pair completeness
   (duplicates among candidates / all duplicates), F1* (their harmonic mean), precision,
   recall and F1 of the final clusters, and the fraction of comparisons (candidates / all
   pairs in the test set).
7. **Number of bootstraps.** As in MSMP+ (Sect. 4), the LSH measures use 100 bootstraps and
   the MSM part 10 (the MSM part needs a grid search per threshold and per bootstrap).
   Bootstrap b is the same draw, with the same test-set signature, in both runs, so the 10
   MSM bootstraps are the first 10 of the 100 LSH bootstraps.

## Parameter grids

- `paper`: 0 to 1 in steps of 0.1 for all five MSM parameters (MSM Sect. 4.4).
- `reduced` (default): alpha in {0.5, 0.6, 0.7}, beta in {0, 0.1, 0.2},
  gamma in {0.6, ..., 0.9}, mu in {0.3, ..., 0.9}, epsilon in {0.05, 0.10, ..., 0.95}.
  This covers every optimum reported in MSM Table 3 and Sect. 4.4 (alpha 0.6-0.7 and
  beta = 0 in all 50 runs, gamma 0.6-0.9, mu 0.3-0.9, epsilon 0.4-0.7), with alpha = 0.5
  added as a margin and epsilon in finer steps.

Epsilon costs almost nothing: one clustering pass gives the result for every epsilon,
because a larger epsilon only continues the same sequence of merges. The parameter-free
parts of the similarity are computed once for every eligible pair (as the MSM paper does),
so the grid search only recombines them.

## Implementation choices

The papers describe the method at the level of pseudo-code. Everything below is either a
deviation required by the assignment or a choice made in this replication where the papers
(MSM, MSMP, MSMP+, HSM, TMWM) and Lecture 4 do not specify the detail. Nothing else is
added: no extra cleaning, features or rules, and the modelID is used only for evaluation.

**Required by the assignment**
- **Train/test split.** MSMP+ reports that each bootstrap contains about 60% of the
  products and seems to evaluate on that sample. This replication follows the assignment:
  the products drawn with replacement (about 63%) train, the out-of-bag products (about
  37%) test.
- **Separate representations for training and test set.** Each set gets its own model-word
  vocabulary, signature (50% of its rows) and LSH, as if the test set were new data.

**Data cleaning (MSMP+ Sect. 3.1)**
- The inch and hertz cleaning is applied to all text the method uses (titles, keys and
  values, in both LSH and MSM). MSMP+ presents cleaning as the first step of the whole
  method but does not say explicitly whether MSM uses the cleaned data.

**Representation and LSH (MSMP+ Sect. 3.2-3.3, Lecture 4)**
- **Model-word containment (MSMP+ Alg. 1).** "mw in title(p)" and "mw in values(p)" are
  read as "mw is one of the model words of the title / values" (no substring matching, so
  `7inch` is not found in `47inch`).
- **Title and value model words are separate rows.** In this data no word occurs in both
  vocabularies, so this is the same as the single set MW of the paper.
- **Random prime.** MSMP+ asks for a random prime p > k (k = number of rows); p is drawn
  as the first prime after a random integer between k + 1 and 2k + 1.
- **Bands.** For threshold t, r is chosen so that (1/b)^(1/r) with b = n // r is closest to
  t; the n - b·r unused rows are ignored. Because n is large (about 2,000 hashes), r can only
  take a few small values at low t, so neighbouring thresholds can give the same (b, r).
- **Buckets** are exact band values (slide 50's assumption that buckets are plentiful).
  Products without any model word (empty column) are not hashed.
- **Thresholds.** MSMP+ varies t from 0 to 1 in steps of 0.05. Here t runs from 0.05 to 1:
  t = 0 makes almost every pair a candidate, which is the MSM run on all pairs that is
  already reported as the benchmark (computing all those pairs band by band would also be
  very slow).

**MSM similarity (MSM Alg. 1, TMWM, HSM)**
- **Brand list.** MSM and MSMP+ use a manual list based on Wikipedia's list of television
  manufacturers, which is not published. This replication uses its own manually compiled
  list of TV manufacturers (`similarity.py`, `BRANDS`), not a copy of that page.
- **Brand detection.** The `Brand` attribute if present, otherwise the first brand of the
  list mentioned in the title. Pairs with an unknown brand are never blocked.
- **TMWM constants.** Weight 0.1 for the title cosine similarity, 0.4 for the model-word
  similarity, and "approximately the same" = normalised Levenshtein distance below 0.5, as
  published for TMWM by Vandic et al. (2012); not confirmed for MSM. Normalised Levenshtein
  distance = edit distance / length of the longer word.
- **TMWM title words.** "and" and "&" are replaced by a space (Vandic et al.); tokens without
  any letter or digit (e.g. a lone `-` or `/`) are dropped (own choice).
- **Splitting a model word.** Numeric part = all digits joined (`54.6inch` -> `546`),
  non-numeric part = all other characters (`.inch`); not defined in the papers.
- **mwPerc.** "Percentage of matching model words" is computed as
  2|X ∩ Y| / (|X| + |Y|), the same "matching tokens / total tokens" definition MSM uses for
  q-grams. Model words in values follow HSM's broad definition (mixed words and plain
  numbers, units kept).
- **theta.** m / minFeatures exactly as in MSM Algorithm 1 (every key pair with
  keySim > gamma counts as a match, so theta can exceed 1). With no key-value pairs,
  theta = 0.
- **q-grams** are padded with q - 1 = 2 dummy characters at each end ("dummy characters at
  the start and end", MSM Sect. 3.2).

**Clustering and tuning**
- **Merging condition.** Clusters merge while their distance is at most epsilon (d <= eps);
  this only matters for exact ties.
- **Grid ties.** If two parameter settings give the same training F1, the first in grid
  order is kept.
- **Reduced grid.** See above; alpha includes 0.5 as a margin below the reported 0.6-0.7,
  and epsilon uses steps of 0.05 instead of 0.1 (cheap, and it can only improve the tuning).

**Evaluation**
- **Duplicates within a shop.** MSM never pairs products of the same shop, but the 12 such
  true pairs still count in recall and pair completeness (gold standard = all pairs with the
  same modelID).
- **Comparisons.** Pair quality, pair completeness and the fraction of comparisons use all
  LSH candidates, including pairs that MSM then sets to infinity (same shop or different
  brand).
- **Seeds.** Seed 2026; bootstrap b uses separate random streams for the draw, the training
  signature and the test signature, so results are reproducible and the LSH-only run uses the
  same draws as the MSM run.

**Computation only (results identical to the direct method)**
- The parameter-free parts of the similarity are computed once for all eligible pairs of the
  full data set. This is not leakage: a pair's similarity depends only on the text of those
  two products, not on labels or other products. The MSM paper caches similarities as well.
- One clustering pass gives the result for every epsilon (a larger epsilon only continues
  the same merges).
- Levenshtein distances use the `rapidfuzz` library; LSH and min-hashing are implemented
  from scratch.

## Additions beyond the papers (curve B, off by default)

Without these switches the code is the replication (curve A). Both additions were found
by error analysis of MSM on the full data set; both are fixed rules without tuned
parameters.

1. `--clean-diagonal`: removes the measured screen diagonal that Best Buy and Newegg add to
   the size class in titles (e.g. `29" Class 2812" Diag.` becomes `29" Class`; 699 of 1,624
   titles). Without it, TMWM reads the two sizes of one TV as a model-word conflict, which
   affects 51% of the duplicate pairs. It is applied to the raw titles, before all other
   steps, so it affects both LSH and MSM. Motivation: MSMP+'s own aim of removing
   inconsistencies between Web shops (Sect. 3.1), and the size-class convention of TV
   advertising (the measured diagonal is a disclosure, not a different product).
2. `--strict-conflicts`: a model-word conflict between two titles (same kind of model word,
   different number, e.g. `32inch` vs `40inch`) makes the pair a non-duplicate (infinite
   distance), as in the original TMWM (Vandic et al. 2012, Alg. 1, line 8). MSM instead
   ignores the title in that case (returns -1). As in TMWM, the cosine check comes first.

## Extension: frequency-based feature selection (curves C and D)

`--max-feature-share` changes the product representation for LSH: model words that occur in
more than the given share of the products are removed before min-hashing (e.g. `0.2` = in more
than 20% of the products; `1` = keep all). Features such as `1080p`, `16:9` or the number `2`
occur in most TVs; they make different products look alike to LSH and fill large buckets,
without helping to tell products apart (the same idea as removing stop words in text mining).
The shares are counted on the products being processed (training or test set) and use no
labels.

- One value fixes the cut-off.
- Several values: the cut-off is chosen once per bootstrap on the training set. For every
  cut-off, MSM's parameters are tuned per threshold as usual; the cut-off with the highest
  training F1 over all thresholds is then used for all thresholds of that bootstrap (ties:
  the earlier value in the list). The LSH graphs (100 bootstraps) use the cut-off chosen most
  often. As a sensitivity analysis, the test results of every fixed cut-off are saved in
  `bootstrap_results_by_cutoff.csv` and `summary_by_cutoff.csv`.

Curve D (on top of curve B; folder `results_C`, see the note on names above):

```
python experiment.py --clean-diagonal --strict-conflicts --max-feature-share 1 0.5 0.3 0.2 0.1 0.05 --output results_C
```

Graphs comparing several runs (and a table of the fraction of comparisons needed for a given
pair completeness):

```
python compare.py results results_B results_C --labels "A: MSMP+ (replication)" "B: A + additions" "D: B + frequency selection" --output comparison
```

Results (seed 2026, reduced grid; F1 over 10 bootstraps, PC over 100): the training sets chose
the cut-off 0.05 in all 10 bootstraps. D reaches F1 = 0.490 at 4.5% of the comparisons
(B: 0.376 at 20%, 0.370 at 6.6%), and needs 2.5% of the comparisons for a pair completeness
of 0.8 (A and B: 13.9%).

`--stratify` keeps the ratio of duplicate pairs to all pairs in both the training and the
test set within 5% of the full data set (bootstrap draws outside that band are redrawn), as in
the MSM paper (Sect. 4.1: "the ratio of duplicates versus non-duplicates of the original data
set is maintained"). Without it, the test sets contain 44-61 duplicate pairs depending on the
draw. Stratification removes this source of luck: it lowers the spread of F1 between
bootstraps, not its expected value.

`compare.py` also reports the area under the curves (pair completeness, F1*, F1), as the
average height of each curve over the range of the fraction of comparisons that all compared
runs cover, on a normal and on a logarithmic axis, and the change relative to the first run
(`area_under_curve.csv`). This summarises a whole curve in one number, which helps when
curves cross.

`--feature-scope title|values|both` (ablation; default `both`) restricts frequency selection to
title model words or to the numbers from the key-value pairs. Removing frequent features from
both is clearly best; removing them from titles only is worse than no selection.

Note on strict cut-offs: the stricter the cut-off, the more LSH relies on rare model words,
which are often (parts of) product codes. With cut-off 0.02, about a quarter of the duplicate
pairs (training set of bootstrap 1) share no remaining feature other than a model-ID-like
word. The method does not treat model IDs specially (they are kept only because they are rare),
but this should be taken into account when interpreting results at strict cut-offs.

`--lsh-only` skips the MSM part and only computes the LSH measures (about a minute); useful to
screen ideas, but final results always come from full runs.

## Sensitivity analysis of unspecified details

`python sensitivity.py` (about 4 minutes) checks three details the papers leave open. It does
not change the replication code: it swaps the alternatives in for its own run only. Each
variant is scored by the best training F1 of MSM on all pairs of the training sets of three
bootstraps (no test data):

| Variant | Training F1 (mean of 3) |
|---|---|
| used: mwPerc = 2|X∩Y|/(|X|+|Y|), first brand in the title | 0.347 |
| mwPerc = Jaccard | 0.325 |
| mwPerc = overlap coefficient | 0.288 |
| brand unknown if the title names several brands | 0.347 |

theta = m / minFeatures never exceeds 1 in this data for gamma in the grid (0.6-0.9), so
capping it at 1 would change nothing. The choices used are the best of these; none of the
alternatives closes the gap to the published results.

## Results and the gap to the published numbers

Seed 2026, reduced grid; F1 averaged over 10 bootstraps, the LSH measures over 100
(test sets; full tables in `results/summary.csv` and `results/lsh_summary.csv`):

| t | Fraction of comparisons | Pair quality | Pair completeness | F1* | F1 |
|---|---|---|---|---|---|
| 0.05 | 0.824 | 0.000 | 1.000 | 0.001 | 0.277 |
| 0.10 | 0.461 | 0.001 | 0.966 | 0.001 | 0.287 |
| 0.20 | 0.183 | 0.001 | 0.848 | 0.003 | 0.322 |
| 0.30 | 0.059 | 0.003 | 0.649 | 0.007 | 0.346 |
| 0.40 | 0.020 | 0.006 | 0.412 | 0.012 | 0.302 |
| 0.50 | 0.007 | 0.011 | 0.241 | 0.020 | 0.217 |
| 0.60 | 0.001 | 0.024 | 0.092 | 0.037 | 0.070 |
| MSM, all pairs | 1.000 | 0.000 | 1.000 | 0.001 | 0.290 |

The LSH part behaves like the published one: about 85% of the duplicates are kept at 18% of
the comparisons, and 65% at 6% (MSMP+ reports 80% at 10%). LSH costs no F1 down to about 2%
of the comparisons; at 6-18% F1 is even higher than with all pairs, because LSH also removes
pairs that MSM would merge wrongly. The standard deviation of F1 between bootstraps is about
0.04-0.05, so the standard error of a 10-bootstrap mean is about 0.015.

The F1 level, however, is clearly lower than published (MSM 0.475 over 50 bootstraps in the
MSM paper and 0.525 over 100 bootstraps in the MSMP paper, which MSMP+ cites; MSMP+ 0.49 at
5% of the comparisons). Two independent implementations of the published description (this
one and an earlier one written separately) both reach about 0.3. Even with parameters tuned directly on the full data set over a wide grid
(alpha, mu 0-1, beta 0-0.8, gamma 0.5-0.9, epsilon 0-1), this MSM reaches at most F1 = 0.38,
so the gap comes from the similarity method as specified, not from LSH, the grid or the
bootstraps. Two causes dominate:

1. **Title cosine shortcut.** About 1,900 non-duplicate pairs (2% of the eligible pairs,
   versus 387 true duplicate pairs) have a title cosine similarity above alpha, so TMWM
   returns 1 and the pair is almost certainly merged.
2. **Model-word conflicts on true duplicates.** 51% of the true duplicate pairs get a TMWM
   conflict, mainly because Best Buy titles also give the measured diagonal
   (e.g. `65" Class 64-1/2" Diag.`, stored as `6412"` in the data) and Newegg titles give it
   in parentheses (`46" Class (45.9" Diag.)`), so `65inch` and `6412inch` look like different
   sizes. A conflict makes MSM ignore the title, and the remaining key-value similarity
   separates duplicates poorly (q-grams of `46inch` and `55inch` already overlap).

The original MSM implementation is not public, so details that close this gap cannot be
verified. These failure cases are discussed in the paper's evaluation section.

## References

- van Bezu, R., et al.: Multi-component similarity method for Web product duplicate detection. SAC 2015.
- van Dam, I., et al.: Duplicate detection in Web shops using LSH to reduce the number of computations. SAC 2016.
- Hartveld, A., et al.: An LSH-based model-words-driven product duplicate detection method. CAiSE 2018.
- de Bakker, M., Frasincar, F., Vandic, D.: A hybrid model words-driven approach for Web product duplicate detection. CAiSE 2013.
- Vandic, D., van Dam, J.-W., Frasincar, F.: Faceted product search powered by the Semantic Web. DSS 2012.
- Leskovec, J., Rajaraman, A., Ullman, J.D.: Mining of Massive Datasets, Ch. 3.
