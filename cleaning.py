"""Data cleaning of MSMP+ (Hartveld et al., 2018, Sect. 3.1, Table 1).

Three steps: (1) map the different representations of the units inch and
hertz to one form, (2) lower-case everything, (3) remove spaces and
non-alphanumeric characters in front of the unit, e.g. '23 Inch' -> '23inch'.
"""
import re

# Representations from Table 1: 'Inch', 'inches', '"', '-inch', ' inch', 'inch'.
# Step 3 removes "all spaces and non-alphanumeric tokens in front of the
# units", hence [^a-z0-9]* between the number and the unit.
_INCH = re.compile(r'(?<=\d)[^a-z0-9]*(?:inches\b|inch\b|"|”|″)')
# 'Hertz', 'hertz', 'Hz', 'HZ', ' hz', '-hz', 'hz'
_HERTZ = re.compile(r'(?<=\d)[^a-z0-9]*(?:hertz\b|hz\b)')


def clean(text):
    s = str(text).lower()
    s = _INCH.sub("inch", s)
    s = _HERTZ.sub("hz", s)
    return s


# --------------------------------------------------------------------------
# Addition 1 (not in the papers; used for curve B, off by default):
# remove the measured screen diagonal that some shops add to the size class,
# e.g. '29" Class 2812" Diag.' -> '29" Class', '(69.5" Diagonal)' -> ''.
# The phrase is a number, an optional inch mark, optionally 'measured', and
# 'diag' / 'diag.' / 'diagonal' / 'diagonally', optionally followed by 'size',
# optionally in parentheses. It is applied to the raw titles, before clean().
_DIAGONAL = re.compile(
    r"\(?\s*\d+(?:\.\d+)?\s*(?:\"|”|″|'|-?\s*inch(?:es)?)?\s*"
    r"(?:measured\s+)?diag(?:onal(?:ly)?)?\.?(?:\s+size)?\s*\)?",
    re.IGNORECASE)


def remove_measured_diagonal(title):
    return re.sub(r"\s+", " ", _DIAGONAL.sub(" ", title)).strip()
