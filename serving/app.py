"""Run the online scorer with python -m serving.app."""
import argparse
import json
import logging
import math
import time
from pathlib import Path

import joblib
from flask import Flask, g, jsonify, request
from waitress import serve
from werkzeug.exceptions import HTTPException

from serving.schemas import parse_transaction
from src.data_pipeline import BUNDLE, FEATURES

log = logging.getLogger("fraud.service")


def create_app(artifact_path=BUNDLE):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    bundle = None
    try:
        candidate = joblib.load(artifact_path)
        if candidate["features"] != FEATURES or not math.isfinite(candidate["threshold"]):
            raise ValueError("Incompatible artifact")
        if not candidate["version"] or not hasattr(candidate["model"], "predict_proba"):
            raise ValueError("Incomplete artifact")
        bundle = candidate
    except Exception:
        log.exception("Model unavailable at startup")
    app.config["MODEL_BUNDLE"] = bundle

    @app.before_request
    def start_timer():
        g.start = time.perf_counter()

    @app.after_request
    def log_outcome(response):
        log.info(json.dumps(dict(path=request.path, status=response.status_code,
                                 mode=g.get("mode"), version=bundle["version"] if bundle else None,
                                 decision=g.get("decision"),
                                 latency_ms=round((time.perf_counter() - g.start) * 1000, 3))))
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.name), error.code

    @app.get("/health")
    def health():
        if bundle is None:
            return jsonify(status="degraded", model_version=None), 503
        return jsonify(status="ready", model_version=bundle["version"])

    @app.post("/predict")
    def predict():
        try:
            txid, values = parse_transaction(request.get_json())
        except ValueError as error:
            return jsonify(error=str(error)), 422
        if bundle is not None:
            try:
                score = float(bundle["model"].predict_proba([values])[0, 1])
                if not 0 <= score <= 1:
                    raise ValueError("Invalid model score")
                decision = "review" if score >= bundle["threshold"] else "pass"
                g.mode, g.decision = "model", decision
                return jsonify(transaction_id=txid, decision=decision, mode="model",
                               score=score, model_version=bundle["version"])
            except Exception:
                log.exception("Scoring failed")
        g.mode, g.decision = "fallback", "review"
        return jsonify(transaction_id=txid, decision="review", mode="fallback",
                       score=None, model_version=bundle["version"] if bundle else None), 503

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--artifact", type=Path, default=BUNDLE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    serve(create_app(args.artifact), host=args.host, port=args.port, threads=4)
