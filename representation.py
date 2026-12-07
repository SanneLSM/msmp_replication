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


def binary_vectors(products):
    """Algorithm 1. Returns (columns, n_rows): columns[p] = set of row ids."""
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
    return columns, len(rows)
