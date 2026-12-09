"""Binary product vectors of MSMP+ (Hartveld et al., 2018, Sect. 3.2, Alg. 1).

* Title model words: regular expression of van Dam et al. (2016).
* Key-value model words: decimal numbers with an optional alphabetic suffix;
  the suffix is deleted, so '20.8lbs' and '20.8' both become '20.8'.
* A product gets a 1 for a title model word if that word is a model word of
  its title or of one of its values, and a 1 for a value model word if one
  of its values contains it.

Products are returned as sparse columns (the set of row indices with a 1),
which is the representation the lecture recommends for sparse matrices.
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
    """Algorithm 1. Returns (columns, n_rows): columns[p] = set of row ids.

    max_share (extension, not in MSMP+; None = off): frequency-based feature
    selection. Model words that occur in more than this share of the products
    (e.g. 0.2 = 20%) are removed, because features that almost every TV has
    (1080p, 16:9, '2', ...) make different products look alike without helping
    to tell them apart. The share is counted on the products being processed;
    this uses no labels.

    scope (for the ablation study): which model words frequency selection may
    remove: "both" (default), only "title" model words, or only "values"
    (the numbers from the key-value pairs).
    """
    titles = [clean(p.title) for p in products]
    values = [[clean(v) for v in p.features.values()] for p in products]

    title_mw = [title_model_words(t) for t in titles]
    # title model words that occur (as model words) in the values of p
    title_mw_in_values = [set().union(*(title_model_words(v) for v in vs)) for vs in values]
    value_mw = [set().union(*(value_model_words(v) for v in vs)) for vs in values]

    # Lines 1-9: the set MW of all model words (title and value ones).
    vocab_title = set().union(*title_mw)
    vocab_value = set().union(*value_mw)
    rows = {}
    for w in sorted(vocab_title):
        rows[("t", w)] = len(rows)
    for w in sorted(vocab_value):
        rows[("v", w)] = len(rows)

    # Lines 10-18: b_p[mw] = 1 iff mw_title in title(p) or in values(p),
    # or mw_value in values(p).
    columns = []
    for tm, tmv, vm in zip(title_mw, title_mw_in_values, value_mw):
        col = {rows[("t", w)] for w in (tm | tmv) if w in vocab_title}
        col |= {rows[("v", w)] for w in vm}
        columns.append(col)
    if max_share is None:
        return columns, len(rows)
    # Rows 0 .. len(vocab_title) - 1 are title model words, the rest values.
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
