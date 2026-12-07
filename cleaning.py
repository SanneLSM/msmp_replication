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
