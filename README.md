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
python -m unittest -v                 # 22 unit tests
python experiment.py --smoke          # quick check (about 20 s)
python estimate_runtime.py            # estimate the running time on this computer (~30 s)
python experiment.py                  # 10 MSM + 100 LSH bootstraps, reduced grid (~5-15 min)
python experiment.py --grid paper     # the published 0-1 grid in steps of 0.1 (hours)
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

## Code structure

| File | Contents | Source |
|---|---|---|
| `data.py` | load the JSON, separate the modelIDs (labels), gold-standard pairs | assignment |
| `cleaning.py` | unit normalisation of inch and hertz, lower case | MSMP+ Sect. 3.1, Table 1 |
| `representation.py` | title and key-value model words, binary vectors | MSMP+ Sect. 3.2, Alg. 1 |
| `lsh.py` | min-hash signatures, choice of b and r, banding into buckets | Lecture 4, slides 37-50; MSMP+ Sect. 3.3 |
| `similarity.py` | brand list, q-gram similarity, TMWM, HSM model words, MSM similarity | MSM Alg. 1; Vandic et al. 2012 Alg. 1; de Bakker et al. 2013 |
| `clustering.py` | adapted hierarchical single-linkage clustering | MSM Sect. 3.1 |
| `experiment.py` | bootstraps, grid search, evaluation, CSV files, graphs | assignment; MSMP+ Sect. 4 |
| `estimate_runtime.py` | times a small part of the experiment and extrapolates the total | |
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
  beta = 0 in all 50 runs, gamma 0.6-0.9, mu 0.3-0.9, epsilon 0.4-0.7).

Epsilon costs almost nothing: one clustering pass gives the result for every epsilon,
because a larger epsilon only continues the same sequence of merges. The parameter-free
parts of the similarity are computed once for every eligible pair (as the MSM paper does),
so the grid search only recombines them.

## Choices where the papers are not specific

- **Brands.** A manual list of TV manufacturers (as in MSM and MSMP+). The brand is taken
  from the `Brand` attribute if present, otherwise the first listed brand in the title.
  Pairs with an unknown brand are not blocked.
- **TMWM internal constants.** Weight 0.1 for the title cosine similarity, 0.4 for the
  model-word similarity, and "approximately the same" = normalised Levenshtein distance
  below 0.5, as published by Vandic et al. (2012). MSM's alpha and beta are the thresholds.
  Title words are split on spaces after replacing "and" and "&"; tokens without letters or
  digits (e.g. `-`, `/`) are dropped.
- **mwPerc.** "Percentage of matching model words" is computed as
  2|X ∩ Y| / (|X| + |Y|), the same "matching tokens / total tokens" definition MSM uses for
  q-grams. Model words in values follow HSM's broad definition (mixed words and plain numbers).
- **theta.** m / minFeatures exactly as in MSM Algorithm 1 (every key pair with
  keySim > gamma counts as a match, so theta can exceed 1).
- **Model-word containment (MSMP+ Alg. 1).** "mw in title(p)" means that mw is one of the
  model words of the title (no substring matching, so `7inch` is not found in `47inch`).
- **Thresholds.** MSMP+ varies t from 0 to 1 in steps of 0.05. Here t runs from 0.05 to 1:
  t = 0 makes almost every pair a candidate, which is the MSM run on all pairs that is
  already reported as the benchmark (computing all those pairs band by band would also be
  very slow).
- **Train/test split.** MSMP+ reports that each bootstrap contains about 60% of the
  products and seems to evaluate on that sample. This replication follows the assignment:
  the products drawn (about 63%) train, the out-of-bag products (about 37%) test.
- **LSH.** Hash buckets are exact band values (slide 50's assumption that buckets are
  plentiful); products without any model word are not hashed; unused rows (n - b·r) are
  ignored. Because n is large (about 2,000 hashes), r can only take a few small values at low
  t, so neighbouring thresholds can give the same (b, r) and the same results.
- **Duplicates within a shop.** MSM never pairs products of the same shop, but the 12 such
  true pairs still count in recall and pair completeness (gold standard = all pairs with the
  same modelID).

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
