import json
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from serving.app import create_app
from src.data_pipeline import BUNDLE, COMPONENTS, FEATURES, ROOT, split
from src.evaluate import choose_threshold
from src.monitor import compare, profile


class DecisionTests(unittest.TestCase):
    def test_windows_do_not_share_boundary_seconds(self):
        df = pd.DataFrame({"Time": [129600, 86400, 86400, 0, 129599, 86399]})
        parts = split(df)
        self.assertEqual(sorted(parts["train"].Time), [0, 86399])
        self.assertEqual(sorted(parts["validation"].Time), [86400, 86400, 129599])
        self.assertEqual(list(parts["test"].Time), [129600])

    def test_threshold_ties_respect_budget(self):
        scores = np.array([0.8, 0.8, 0.5, 0.1])
        y = np.array([1, 0, 0, 0])
        self.assertGreater(choose_threshold(y, scores, 0.25), scores.max())
        self.assertEqual(choose_threshold(y, scores, 0.50), 0.8)

    def test_drift_handles_out_of_range_and_null(self):
        ref = pd.DataFrame({f: np.arange(100.0) for f in FEATURES})
        baseline = profile(ref)
        self.assertAlmostEqual(compare(baseline, ref)["Amount"]["psi"], 0)
        ref["Amount"] = [None, *([1e6] * 99)]
        change = compare(baseline, ref)["Amount"]
        self.assertTrue(change["alert"])
        self.assertEqual(change["missing_rate"], 0.01)


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()
        cls.example = json.loads((ROOT / "examples" / "fraud.json").read_text())

    def test_health(self):
        self.assertEqual(self.client.get("/health").json["status"], "ready")

    def test_rest_matches_saved_model(self):
        artifact = joblib.load(BUNDLE)
        for kind in ["legitimate", "fraud"]:
            payload = json.loads((ROOT / "examples" / f"{kind}.json").read_text())
            r = self.client.post("/predict", json=dict(reversed(list(payload.items()))))
            self.assertEqual(r.status_code, 200)
            score = artifact["model"].predict_proba([[payload[f] for f in FEATURES]])[0, 1]
            self.assertAlmostEqual(r.json["score"], score)
            self.assertEqual(r.json["decision"], "review" if score >= artifact["threshold"] else "pass")
            self.assertEqual(r.json["transaction_id"], payload["transaction_id"])

    def test_explicit_nulls(self):
        for n, expected in [(3, 200), (4, 422)]:
            data = self.example | dict.fromkeys(COMPONENTS[:n])
            self.assertEqual(self.client.post("/predict", json=data).status_code, expected)

    def test_bad_fields(self):
        for change in [{"Amount": None}, {"V1": True}, {"Amount": -1}, {"Amount": 1e8},
                       {"V2": float("nan")}, {"V3": float("inf")}, {"V1": "0.9"},
                       {"channel": "new"}, {"Class": 1}, {"transaction_id": ""}]:
            with self.subTest(change=change):
                self.assertEqual(self.client.post("/predict", json=self.example | change).status_code, 422)
        payload = self.example.copy()
        del payload["V1"]
        self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)

    def test_extreme_but_valid(self):
        self.assertEqual(self.client.post("/predict", json=self.example | {"V1": 9999}).status_code, 200)

    def test_malformed_media_and_size(self):
        for raw, mime, code in [("{", "application/json", 400), ("text", "text/plain", 415),
                                (" " * 20000, "application/json", 413)]:
            self.assertEqual(self.client.post("/predict", data=raw, content_type=mime).status_code, code)

    def test_runtime_fallback(self):
        model = self.app.config["MODEL_BUNDLE"]["model"]
        with self.assertLogs("fraud.service", level="ERROR"), patch.object(
                model, "predict_proba", side_effect=RuntimeError("injected")):
            response = self.client.post("/predict", json=self.example)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json["decision"], "review")
        self.assertIsNone(response.json["score"])
        self.assertEqual(response.json["mode"], "fallback")
        self.assertEqual(self.client.post("/predict", json=self.example).status_code, 200)

    def test_missing_artifact(self):
        with self.assertLogs("fraud.service", level="ERROR"):
            client = create_app(ROOT / "tests" / "does-not-exist.joblib").test_client()
        self.assertEqual(client.get("/health").status_code, 503)
        self.assertEqual(client.post("/predict", json=self.example).status_code, 503)
        self.assertEqual(client.post("/predict", json={}).status_code, 422)
