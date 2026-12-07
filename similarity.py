"""Multi-component Similarity Method (van Bezu et al., 2015, Algorithm 1).

hSim(i, j) combines
  1. avgSim : q-gram (q = 3) similarity of the values of matching keys,
              weighted by the key similarity (keys match if keySim > gamma);
  2. mwPerc : percentage of matching model words in the values of the
              key-value pairs without a key match (HSM, de Bakker et al. 2013);
  3. titleSim: the adapted Title Model Words Method (TMWM, Vandic et al.
              2012), returning 1, a similarity in (beta, 1], or -1.

If titleSim = -1:  theta1 = m / minFeatures, theta2 = 1 - theta1
                   hSim = theta1 * avgSim + theta2 * mwPerc
otherwise:         theta1 = (1 - mu) * m / minFeatures, theta2 = 1 - mu - theta1
                   hSim = theta1 * avgSim + theta2 * mwPerc + mu * titleSim
Dissimilarity = 1 - hSim; infinite for products of the same shop or of
different brands (and, in MSMP+, for pairs that are not LSH candidates).

Because only the parameters change between grid points, all parameter-free
parts are computed once for every eligible pair (MSM paper, Sect. 4.1:
'we calculate the dissimilarities between all possible combinations of
products of the different Web shops'). No labels are used in this step.
"""
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from cleaning import clean
from representation import TITLE_MW

# --------------------------------------------------------------------------
# Brands: manually created list of television manufacturers (MSM, Sect. 3.2;
# MSMP+ ref. [15]: Wikipedia, 'List of television manufacturers').
BRANDS = sorted({
    "acer", "affinity", "aiwa", "akai", "apple", "avue", "azend", "bang & olufsen",
    "blaupunkt", "bose", "coby", "compaq", "contex", "craig", "curtis", "daewoo",
    "dell", "dynex", "element", "elo", "emerson", "epson", "fujitsu", "funai",
    "gateway", "ge", "goldstar", "gpx", "grundig", "haier", "hannspree", "hisense",
    "hitachi", "hp", "hyundai", "insignia", "jvc", "kogan", "lg", "loewe",
    "magnavox", "marantz", "medion", "micromax", "mitsubishi", "naxa", "nec",
    "nokia", "onida", "optoma", "orion", "panasonic", "philco", "philips",
    "pioneer", "polaroid", "proscan", "pyle", "rca", "runco", "saba", "salora",
    "samsung", "sansui", "sanyo", "sceptre", "seiki", "seura", "sharp", "skyworth",
    "sony", "sunbrite", "sunbritetv", "supersonic", "sylvania", "tcl", "telefunken",
    "thomson", "toshiba", "upstar", "venturer", "videocon", "viewsonic", "vizio",
    "westinghouse", "xiaomi", "zenith",
})
_BRAND_RE = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, BRANDS)) + r")(?![a-z0-9])")
_BRAND_KEYS = ("brand", "brand name", "brand name:")


def brand(product):
    """Brand from the 'Brand' attribute if present, else first brand in title."""
    for k, v in product.features.items():
        if k.lower() in _BRAND_KEYS:
            m = _BRAND_RE.search(v.lower())
            if m:
                return m.group(1)
    m = _BRAND_RE.search(product.title.lower())
    return m.group(1) if m else None


# --------------------------------------------------------------------------
# Overlapping q-grams (q = 3), padded with q - 1 dummy characters.
Q = 3


@lru_cache(maxsize=None)
def _qgrams(s):
    padded = "\x02" * (Q - 1) + s + "\x03" * (Q - 1)
    return Counter(padded[i:i + Q] for i in range(len(padded) - Q + 1))


@lru_cache(maxsize=None)
def qgram_similarity(s1, s2):
    """(n1 + n2 - qGramDistance) / (n1 + n2), MSM Sect. 3.2."""
    a, b = _qgrams(s1), _qgrams(s2)
    n1, n2 = sum(a.values()), sum(b.values())
    distance = sum(((a - b) + (b - a)).values())
    return (n1 + n2 - distance) / (n1 + n2)


def msm_text(s):
    """MSM pre-processing: lower case, remove commas, slashes and white space."""
    return re.sub(r"[,/\s]", "", clean(s))


def value_model_words_hsm(value):
    """HSM's broad model words: mixed alphanumeric words and plain numbers."""
    v = clean(value)
    words = {m.group(0) for m in TITLE_MW.finditer(v)}
    words |= {tok for tok in v.split() if re.fullmatch(r"\d+(\.\d+)?", tok)}
    return words


# --------------------------------------------------------------------------
# Title Model Words Method (Vandic et al., 2012, Algorithm 1), adapted by MSM.
# Fixed internal values of TMWM as published in Vandic et al. (2012).
TMWM_COSINE_WEIGHT = 0.10      # beta of Vandic et al. (weight of cosine sim.)
TMWM_MODEL_WORD_WEIGHT = 0.40  # delta of Vandic et al.
APPROX_SAME = 0.50             # normalized Levenshtein distance threshold


def title_words(title):
    """cleanAndSplit: clean, replace 'and' and '&' by a space, split on space."""
    t = re.sub(r"\band\b|&", " ", clean(title))
    return [w for w in t.split() if re.search(r"[a-z0-9]", w)]


def _split_model_word(w):
    return re.sub(r"\D", "", w), re.sub(r"\d", "", w)   # numeric, non-numeric


def avg_lv_sim(X, Y):
    """Eq. 3 of Vandic et al.: length-weighted average Levenshtein similarity."""
    if not X or not Y:
        return 0.0
    sim = cdist(X, Y, scorer=Levenshtein.normalized_similarity)
    weight = np.add.outer([len(x) for x in X], [len(y) for y in Y])
    return float((sim * weight).sum() / weight.sum())


def title_evidence(words_a, words_b):
    """Parameter-free parts of TMWM: (cosine, conflict, finalNameSim)."""
    A, B = set(words_a), set(words_b)
    cosine = len(A & B) / np.sqrt(len(A) * len(B)) if A and B else 0.0
    mw_a = sorted({m.group(0) for w in A for m in TITLE_MW.finditer(w)})
    mw_b = sorted({m.group(0) for w in B for m in TITLE_MW.finditer(w)})
    conflict, compatible = False, []
    for x in mw_a:
        nx, sx = _split_model_word(x)
        for y in mw_b:
            ny, sy = _split_model_word(y)
            if Levenshtein.normalized_distance(sx, sy) < APPROX_SAME:
                if nx != ny:
                    conflict = True          # line 7: same type, other number
                else:
                    compatible.append((x, y))
    final = (TMWM_COSINE_WEIGHT * cosine
             + (1 - TMWM_COSINE_WEIGHT) * avg_lv_sim(sorted(A), sorted(B)))
    if compatible:                           # lines 11-13: avgLvSimMW
        sims = np.array([Levenshtein.normalized_similarity(x, y) for x, y in compatible])
        weights = np.array([len(x) + len(y) for x, y in compatible])
        mw_sim = float((sims * weights).sum() / weights.sum())
        final = TMWM_MODEL_WORD_WEIGHT * mw_sim + (1 - TMWM_MODEL_WORD_WEIGHT) * final
    return cosine, conflict, final


def title_similarity(cosine, conflict, final, alpha, beta):
    """MSM's adapted TMWM, vectorised: 1, final similarity, or -1."""
    out = np.where(final > beta, final, -1.0)
    out = np.where(conflict, -1.0, out)
    return np.where(cosine > alpha, 1.0, out)


# --------------------------------------------------------------------------
class PairFeatures:
    """Parameter-free components of MSM for every eligible pair.

    Attributes (arrays indexed by pair number):
      cosine, conflict, final : TMWM evidence
      kvp[gamma]              : theta*avgSim + (1-theta)*mwPerc for each gamma,
                                i.e. hSim when titleSim = -1. When titleSim is
                                used, hSim = (1-mu)*kvp + mu*titleSim, which is
                                algebraically identical to lines 39-41.
    """

    def __init__(self, products, gammas, progress=False):
        self.gammas = [round(g, 10) for g in gammas]
        shops = [p.shop for p in products]
        brands = [brand(p) for p in products]
        self.brands = brands

        # Eligible pairs: different shop and not different (known) brands.
        pairs = [(i, j) for i in range(len(products)) for j in range(i + 1, len(products))
                 if shops[i] != shops[j]
                 and not (brands[i] and brands[j] and brands[i] != brands[j])]
        self.index = {pair: k for k, pair in enumerate(pairs)}
        self.pairs = pairs

        # Key-value pairs as integer ids of distinct cleaned keys/values.
        key_ids, val_ids = {}, {}
        kv = []
        for p in products:
            kv.append([(key_ids.setdefault(msm_text(k), len(key_ids)),
                        val_ids.setdefault(v, len(val_ids)))
                       for k, v in p.features.items()])
        keys = sorted(key_ids, key=key_ids.get)
        raw_values = sorted(val_ids, key=val_ids.get)
        values = [msm_text(v) for v in raw_values]
        key_sim = np.array([[qgram_similarity(a, b) for b in keys] for a in keys])

        # HSM model words of every value as a bit set (Python int).
        mw_ids = {}
        value_bits = []
        for v in raw_values:
            bits = 0
            for w in value_model_words_hsm(v):
                bits |= 1 << mw_ids.setdefault(w, len(mw_ids))
            value_bits.append(bits)

        words = [title_words(p.title) for p in products]
        n = len(pairs)
        self.cosine = np.zeros(n)
        self.conflict = np.zeros(n, dtype=bool)
        self.final = np.zeros(n)
        self.kvp = {g: np.zeros(n) for g in self.gammas}
        gamma_min = min(self.gammas)

        for k, (i, j) in enumerate(pairs):
            if progress and k % 10000 == 0:
                print(f"  pair features {k}/{n}", flush=True)
            self.cosine[k], self.conflict[k], self.final[k] = title_evidence(words[i], words[j])

            ki = np.array([a for a, _ in kv[i]], dtype=int)
            kj = np.array([a for a, _ in kv[j]], dtype=int)
            vi = [b for _, b in kv[i]]
            vj = [b for _, b in kv[j]]
            min_features = min(len(ki), len(kj))
            if min_features == 0:
                bx = _union([value_bits[b] for b in vi])
                by = _union([value_bits[b] for b in vj])
                mw = _mw_perc(bx, by)
                for g in self.gammas:
                    self.kvp[g][k] = mw
                continue
            K = key_sim[np.ix_(ki, kj)]
            rows, cols = np.nonzero(K > gamma_min)
            ks = K[rows, cols]
            vs = np.array([qgram_similarity(values[vi[r]], values[vj[c]])
                           for r, c in zip(rows, cols)])
            for g in self.gammas:
                sel = ks > g                       # line 18: keySim > gamma
                m = int(sel.sum())                 # number of matches
                w = ks[sel].sum()                  # weight of matches
                avg = (ks[sel] * vs[sel]).sum() / w if w > 0 else 0.0
                matched_i = set(rows[sel].tolist())
                matched_j = set(cols[sel].tolist())
                bx = _union([value_bits[vi[r]] for r in range(len(vi)) if r not in matched_i])
                by = _union([value_bits[vj[c]] for c in range(len(vj)) if c not in matched_j])
                theta = m / min_features
                self.kvp[g][k] = theta * avg + (1 - theta) * _mw_perc(bx, by)


def _union(bit_sets):
    out = 0
    for b in bit_sets:
        out |= b
    return out


def _mw_perc(x, y):
    """Percentage of matching model words: matching words / total words,
    counted as for the q-gram similarity, i.e. 2|X & Y| / (|X| + |Y|)."""
    total = x.bit_count() + y.bit_count()
    return 2 * (x & y).bit_count() / total if total else 0.0


def dissimilarities(features, idx, gamma, alpha, beta, mu, strict_conflicts=False):
    """1 - hSim for the pairs with numbers idx, for one parameter setting.

    strict_conflicts (addition 2, not in MSM; used for curve B): a model-word
    conflict in the titles means 'not the same product', as in the original
    TMWM (Vandic et al. 2012, Alg. 1, line 8), so the distance is infinite.
    As in TMWM, the cosine check comes first: titles with cosine > alpha
    still count as the same product (title similarity 1).
    """
    conflict = features.conflict[idx]
    kvp = features.kvp[gamma][idx]
    t = title_similarity(features.cosine[idx], conflict, features.final[idx], alpha, beta)
    h = np.where(t == -1.0, kvp, (1 - mu) * kvp + mu * t)
    d = 1.0 - h
    if strict_conflicts:
        d = np.where(conflict & (t == -1.0), np.inf, d)
    return d
