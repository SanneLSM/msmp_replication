"""
Constructs binary product representations following MSMP+
(Hartveld et al., 2018).

Extracts title model words using the regular expression of Van Dam
et al. (2016) and value model words by extracting numbers and removing
alphabetic suffixes.

Title model words are matched against both titles and values, while
value model words are matched against values only.

Applies frequency-based feature selection by removing model words
whose relative frequency exceeds the specified threshold.

Returns sparse binary vectors as sets of row indices with a value of 1.
"""

import re

from cleaning import clean

TITLE_MW = re.compile(r"([a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*)")
VALUE_MW = re.compile(r"^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$")
_NUMBER = re.compile(r"\d+(\.\d+)?")


def title_model_words(text):
    return {m.group(0) for m in TITLE_MW.finditer(text)}


def value_model_words(text):
    """Value model words with their non-numeric part removed."""
    return {_NUMBER.match(tok).group(0) for tok in text.split() if VALUE_MW.match(tok)}


def binary_vectors(products, max_share=None, scope="both"):
    """
    Constructs binary product representations (Algorithm 1).

    max_share: Frequency threshold for model word removal.
        None disables feature selection. Relative frequencies are
        computed over the products being processed, without using labels.

    scope: Model words subject to feature selection: "both" (default),
        "title" or "values".

    Returns (columns, n_rows), where columns[p] contains the row
    indices of the model words present in product p.
    """
    titles = [clean(p.title) for p in products]
    values = [[clean(v) for v in p.features.values()] for p in products]

    title_mw = [title_model_words(t) for t in titles]
    # title model words that occur (as model words) in the values of p
    title_mw_in_values = [set().union(*(title_model_words(v) for v in vs)) for vs in values]
    value_mw = [set().union(*(value_model_words(v) for v in vs)) for vs in values]

    # Construct the set MW of all title and value model words.
    vocab_title = set().union(*title_mw)
    vocab_value = set().union(*value_mw)
    rows = {}
    for w in sorted(vocab_title):
        rows[("t", w)] = len(rows)
    for w in sorted(vocab_value):
        rows[("v", w)] = len(rows)

    # Construct sparse binary product representations.
    columns = []
    for tm, tmv, vm in zip(title_mw, title_mw_in_values, value_mw):
        col = {rows[("t", w)] for w in (tm | tmv) if w in vocab_title}
        col |= {rows[("v", w)] for w in vm}
        columns.append(col)
    if max_share is None:
        return columns, len(rows)
    # The first len(vocab_title) rows represent title model words;
    # the remaining rows represent value model words.
    n_title = len(vocab_title)
    eligible = {"both": range(len(rows)), "title": range(n_title),
                "values": range(n_title, len(rows))}[scope]
    return select_frequent(columns, len(rows), max_share, set(eligible))


def select_frequent(columns, n_rows, max_share, eligible=None):
    """Remove rows present in more than max_share of the columns (only rows in
    eligible, if given); renumber the remaining rows."""
    counts = [0] * n_rows
    for col in columns:
        for r in col:
            counts[r] += 1
    limit = max_share * len(columns)
    keep = [r for r in range(n_rows)
            if counts[r] <= limit or (eligible is not None and r not in eligible)]
    new_id = {r: k for k, r in enumerate(keep)}
    return [{new_id[r] for r in col if r in new_id} for col in columns], len(keep)
