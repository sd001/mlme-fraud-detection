"""Strict JSON contract shared by the HTTP handler and its tests."""
import math
import re

from src.data_pipeline import FEATURES

REQUIRED = {"transaction_id", *FEATURES}
ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def parse_transaction(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected one JSON object")
    missing = REQUIRED - payload.keys()
    extra = payload.keys() - REQUIRED
    if missing or extra:
        raise ValueError(f"Missing fields: {sorted(missing)}. Unknown fields: {sorted(extra)}")
    txid = payload["transaction_id"]
    if not isinstance(txid, str) or not ID_PATTERN.fullmatch(txid):
        raise ValueError("Invalid transaction_id")
    values, nulls = [], 0
    for name in FEATURES:
        value = payload[name]
        if value is None and name != "Amount":
            nulls += 1
            values.append(math.nan)
            continue
        low, high = (0, 10_000_000) if name == "Amount" else (-10_000, 10_000)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{name} requires a finite JSON number in [{low}, {high}]")
        values.append(float(value))
    if nulls > 3:
        raise ValueError("At most three PCA components may be null")
    return txid, values
