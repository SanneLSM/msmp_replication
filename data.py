"""
Loads the TV product descriptions and identifies actual duplicate
pairs based on matching model IDs.

Model IDs are used exclusively for parameter optimisation and performance evaluation. 
Neither model IDs nor product URLs are used by the duplicate detection method.
"""
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path


@dataclass(frozen=True)
class Product:
    shop: str
    title: str
    features: dict  # key-value pairs (featuresMap)


def load(path):
    """Return (products, model_ids) from TVs-all-merged.zip or .json."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".json"))
            raw = json.loads(z.read(name))
    else:
        raw = json.loads(path.read_text(encoding="utf8"))
    # The JSON maps a modelID to the list of listings with that modelID.
    records = [r for group in raw.values() for r in group]
    products = [Product(r["shop"], r["title"],
                        {str(k): str(v) for k, v in r["featuresMap"].items()})
                for r in records]
    labels = [r["modelID"] for r in records]
    return products, labels


def true_pairs(labels):
    """All unordered index pairs (i, j), i < j, that share a modelID."""
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    return {pair for g in groups.values() for pair in combinations(g, 2)}
