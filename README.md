# Real-time financial transaction fraud detection

A Flask REST service returns a review decision for a card payment. The project includes a fitted scikit-learn pipeline, a chronological evaluation, a loopback HTTP benchmark, and a feature-drift monitor. The model expects the upstream system to provide the same 28 anonymized PCA components as the public ULB dataset.

## Recorded results

Validation selected logistic regression (AP 0.827, compared with 0.804 for the forest). At its frozen threshold of 0.739504, the served model caught 87 of 115 frauds on 92,576 later payments. The review queue contained 131 transactions, including 44 false alerts. The forest later achieved higher test AP (0.785 versus 0.710). Model selection used only the earlier validation window.

On the measured host, 1,000 timed requests at one client had p50 / p95 / p99 of 5.90 / 20.29 / 28.70 ms. At four clients the same percentiles were 25.29 / 84.34 / 112.46 ms. All 11 automated checks passed. See the results directory for the underlying evidence.

## Run the included model

Use Python 3.12. From the extracted project root on Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m serving.app
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\activate` in Command Prompt. The server binds to loopback port 8000, uses four Waitress threads, and loads the included trusted local artifact once. A data download is only necessary to retrain or replay the benchmark.

From another terminal in the project root:

```bash
curl http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' --data-binary @examples/fraud.json
```

Try `examples/legitimate.json` for a second held-out example. Each example filename describes its historical label. Both files omit the target field.

| Contract | Behavior |
|---|---|
| Request | JSON object with `transaction_id` (1–64 ASCII letters, digits, dots, hyphens or underscores), numeric `Amount`, and every named field `V1` through `V28`. |
| Validation | Up to three explicitly null components are imputed. Reject unknown and omitted keys, booleans, strings in numeric fields, non-finite values, amounts outside [0, 10,000,000] and components outside [-10,000, 10,000]. Limit body to 16 KiB. |
| Model response | HTTP 200 with ID, score, model_version, mode=model, and decision=review or pass. Scores are uncalibrated rankings. The comparison is inclusive at the saved cutoff. |
| Invalid input | HTTP 400 for malformed JSON, 413 for oversized body, 415 for unsupported media type, 422 for a schema violation. |
| Fallback | A validated request returns HTTP 503 with review, mode=fallback and score=null if model loading or scoring fails. The caller should enqueue review using the transaction ID and deduplicate retries. The service itself does not persist a queue. |
| Health and logs | GET /health checks whether the bundle loaded. Per-request logs emit route, status, version, mode, decision and application time. Monitor fallback logs for run-time failures after a healthy startup. |

## Reproduce training and evaluation

```bash
source .venv/bin/activate
python -m src.data_pipeline
python -m src.train
python -m unittest discover -s tests -v
```

The fetcher downloads the 144 MiB CSV and verifies SHA-256. For an existing exact copy, use `python -m src.train --data /path/to/creditcard.csv`. Training rebuilds the pipeline, evaluation and drift evidence. Restart the server to load a new bundle. The demonstration release uses the identifier `ulb-v1`; assign a new release identifier when changing the data, code or model in a deployment.

| Stage | Design |
|---|---|
| Source | ULB/Worldline European credit-card payments from September 2013. 284,807 transactions, 492 frauds. The SHA-256 is embedded in src/data_pipeline.py. |
| Split | Elapsed seconds below 86,400 train the models. Seconds from 86,400 to below 129,600 support model and threshold selection. Later transactions constitute the test set. |
| Fit | Train-only median imputation. Logistic baseline also standardizes inputs. Random forest uses 64 trees, maximum depth 14, minimum leaf size 2. Both use class weights 1:20 and seed 41. |
| Choose | Select by validation AP. Independently choose each candidate's threshold on validation by maximizing F2 within a 0.5% review budget. Test scores are computed after selection. |
| Outputs | artifacts/fraud.joblib packages the selected pipeline, threshold, model version and feature order. results/evaluation.json records both models, results/pr_curves.json stores precision envelopes for the report. |

The data producer supplied the PCA features. Their raw inputs and PCA training window are unavailable. Labels are assumed available for the corresponding historical fit and evaluation windows. The short observation horizon limits generalization to later periods.

## Measure HTTP performance

Keep the server running. In a second activated terminal:

```bash
python -m serving.benchmark
```

The benchmark replays 1,000 seeded held-out payloads with replacement at each of two concurrency levels (1 and 4). Each client uses a persistent connection and completes 50 warm-up calls before timing. The script includes network, server processing and response JSON decoding, checks every response, and fails the run on an unhealthy response. Percentiles are calculated from individual requests. Throughput divides completed requests by wall time. Full samples are saved in results/benchmark.json. Use `--data`, `--host`, `--port`, `--requests` or `--out` to change the benchmark. Hardware and competing load affect timings.

## Monitor distributions

The frozen reference in results/reference.json contains training deciles and counts, including a missing bin. Compare a CSV window containing the named features:

```bash
python -m src.monitor path/to/current_window.csv
```

For a reproducible local window after fetching the dataset:

```bash
python -c "from src.data_pipeline import load,split,FEATURES; split(load())['test'][FEATURES].to_csv('data/test_window.csv',index=False)"
python -m src.monitor data/test_window.csv
```

results/test_drift.json contains this held-out comparison. The monitor reports PSI, missing rates, and flags PSI ≥ 0.25. The report specifies proposed window sizes, consecutive-window alert rules, delayed-label checks and response actions. Alert routing and review-queue integration belong to the deployment.

## Regenerate the submission PDF

```bash
python -m pip install -r report/requirements.txt
python report/build.py --student-id YOUR_ID --name "Your Full Name" --repo "https://github.com/YOUR_ACCOUNT/YOUR_PROJECT"
```

The report generator reads the saved metrics, labels the evidence, applies the assignment filename convention, and embeds your public repository URL on the title page and in Section 6. Replace the command arguments with your details. The benchmark records the CPU and runtime for inclusion in the report. The assignment calls for uploading the consolidated PDF to the LMS.

## Sources

- [Credit Card Fraud Detection, ULB Machine Learning Group and Worldline](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [TensorFlow public mirror and dataset attribution](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data)
