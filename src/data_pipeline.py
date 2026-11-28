"""Canonical feature order, verified ingestion, and elapsed-time partitions."""
import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "creditcard.csv"
BUNDLE = ROOT / "artifacts" / "fraud.joblib"
RESULTS = ROOT / "results"
COMPONENTS = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Amount", *COMPONENTS]
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and checksum(path) == SHA256:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with urllib.request.urlopen(URL, timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if checksum(temp) != SHA256:
            raise ValueError("Dataset checksum mismatch")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load(path=DATA):
    if checksum(path) != SHA256:
        raise ValueError("Expected the published ULB creditcard.csv. Run python -m src.data_pipeline")
    return pd.read_csv(path)


def split(frame):
    time = frame["Time"]
    return {"train": frame[time < 86400], "validation": frame[(time >= 86400) & (time < 129600)],
            "test": frame[time >= 129600]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    fetch(parser.parse_args().data)
