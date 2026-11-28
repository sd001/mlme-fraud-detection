"""Train on day one, choose the model and cutoff on validation, then evaluate on test."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data_pipeline import BUNDLE, DATA, FEATURES, RESULTS, ROOT, SHA256, load, split
from src.evaluate import choose_threshold, metrics, pr_points
from src.monitor import compare, profile


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def train(path):
    parts = split(load(path))
    train_set, val, test = (parts[k] for k in ("train", "validation", "test"))
    candidates = {
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(class_weight={0: 1, 1: 20}, max_iter=500, random_state=41)),
        "Random forest": make_pipeline(SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=64, max_depth=14, min_samples_leaf=2,
                                   class_weight={0: 1, 1: 20}, random_state=41, n_jobs=1)),
    }
    summary = {"dataset_sha256": SHA256, "partitions": {}, "validation": {}, "test": {}}
    for name, part in parts.items():
        summary["partitions"][name] = {"rows": len(part), "fraud": int(part.Class.sum()),
                                      "first": int(part.Time.min()), "last": int(part.Time.max())}
    for name, model in candidates.items():
        model.fit(train_set[FEATURES].to_numpy(), train_set.Class)
        scores = model.predict_proba(val[FEATURES].to_numpy())[:, 1]
        threshold = choose_threshold(val.Class, scores)
        summary["validation"][name] = metrics(val.Class, scores, threshold)
    chosen = max(candidates, key=lambda k: summary["validation"][k]["ap"])
    summary["selected"] = chosen
    artifact = dict(model=candidates[chosen], features=FEATURES, name=chosen,
                    threshold=summary["validation"][chosen]["threshold"], version="ulb-v1")
    RESULTS.mkdir(exist_ok=True)
    curves = {}
    for name, model in candidates.items():
        scores = model.predict_proba(test[FEATURES].to_numpy())[:, 1]
        summary["test"][name] = metrics(test.Class, scores, summary["validation"][name]["threshold"])
        curves[name] = pr_points(test.Class, scores)
    BUNDLE.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=BUNDLE.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        joblib.dump(artifact, temp, compress=3)
        os.replace(temp, BUNDLE)
    finally:
        temp.unlink(missing_ok=True)
    reference = profile(train_set)
    write_json(RESULTS / "reference.json", reference)
    write_json(RESULTS / "test_drift.json", compare(reference, test))
    write_json(RESULTS / "evaluation.json", summary)
    write_json(RESULTS / "pr_curves.json", curves)
    # Stratification here supplies labeled demonstrations only, after all decisions are frozen.
    for label, prefix in [(0, "legitimate"), (1, "fraud")]:
        row = test.loc[test.Class == label, FEATURES].iloc[0].to_dict()
        write_json(ROOT / "examples" / f"{prefix}.json", dict(transaction_id=f"demo-{prefix}", **row))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    with threadpool_limits(limits=1):
        train(parser.parse_args().data)
