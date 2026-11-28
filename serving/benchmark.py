"""Benchmark full HTTP round trips using persistent connections and held-out payloads."""
import argparse
import concurrent.futures
import http.client
import json
import platform
import time
from pathlib import Path

import numpy as np

from src.data_pipeline import DATA, FEATURES, RESULTS, load, split


def worker(host, port, bodies, warmup):
    """Complete warm-up before the caller starts the measured interval."""
    conn = http.client.HTTPConnection(host, port, timeout=10)

    def send(body):
        start = time.perf_counter_ns()
        conn.request("POST", "/predict", body=body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if response.status != 200 or data.get("mode") != "model":
            raise RuntimeError(f"Unhealthy benchmark response: {response.status} {data}")
        return elapsed

    try:
        for i in range(warmup):
            send(bodies[i % len(bodies)])
    except BaseException:
        conn.close()
        raise
    return conn, send


def run(host, port, bodies, concurrency, warmup):
    groups = [bodies[i::concurrency] for i in range(concurrency)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        jobs = [pool.submit(worker, host, port, group, warmup) for group in groups]
        clients = [job.result() for job in jobs]
        try:
            start = time.perf_counter()
            jobs = [pool.submit(lambda fn, group: [fn(body) for body in group], send, group)
                    for (_, send), group in zip(clients, groups)]
            samples = [value for job in jobs for value in job.result()]
            wall = time.perf_counter() - start
        finally:
            for conn, _ in clients:
                conn.close()
    percentiles = np.percentile(samples, [50, 95, 99]).tolist()
    return dict(clients=concurrency, successful=len(samples), warmup_per_client=warmup,
                elapsed_s=wall, requests_per_second=len(samples) / wall,
                p50_ms=percentiles[0], p95_ms=percentiles[1], p99_ms=percentiles[2],
                samples_ms=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=RESULTS / "benchmark.json")
    args = parser.parse_args()
    if args.requests < 4:
        parser.error("Use at least four requests")
    frame = split(load(args.data))["test"].sample(n=args.requests, replace=True, random_state=41)
    bodies = [json.dumps(dict(transaction_id=f"bench-{i}", **row)).encode()
              for i, row in enumerate(frame[FEATURES].to_dict("records"))]
    runs = [run(args.host, args.port, bodies, n, 50) for n in (1, 4)]
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    details = dict(system=platform.system(), architecture=platform.machine(), cpu=cpu,
                   python=platform.python_version(), server="Waitress, 4 threads", runs=runs)
    args.out.write_text(json.dumps(details, indent=2) + "\n")
    for one in runs:
        print({key: value for key, value in one.items() if key != "samples_ms"})
