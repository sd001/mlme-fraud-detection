"""Compare incoming numeric features against the saved training distribution."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_pipeline import FEATURES, RESULTS


def counts(values, cuts):
    observed = values.dropna().to_numpy()
    bins = np.searchsorted(cuts, observed, side="right")
    return np.r_[np.bincount(bins, minlength=len(cuts) + 1), values.isna().sum()]


def profile(frame):
    reference = {}
    for feature in FEATURES:
        cuts = np.unique(frame[feature].quantile(np.arange(1, 10) / 10).to_numpy())
        reference[feature] = dict(cuts=cuts.tolist(), counts=counts(frame[feature], cuts).tolist())
    return reference


def compare(reference, frame):
    result = {}
    for feature, base in reference.items():
        a = np.array(base["counts"]) + 0.5
        b = counts(frame[feature], base["cuts"]) + 0.5
        a, b = a / a.sum(), b / b.sum()
        psi = float(np.sum((b - a) * np.log(b / a)))
        result[feature] = {"psi": psi, "alert": psi >= 0.25,
                           "missing_rate": float(frame[feature].isna().mean())}
    return dict(sorted(result.items(), key=lambda item: -item[1]["psi"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", type=Path, help="CSV with the 29 named input features")
    args = parser.parse_args()
    reference = json.loads((RESULTS / "reference.json").read_text())
    window = pd.read_csv(args.window, usecols=FEATURES)
    if window.empty:
        parser.error("Empty monitoring window")
    print(json.dumps(compare(reference, window), indent=2))
