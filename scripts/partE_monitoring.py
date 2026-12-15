"""Part E, task 4: 200 simulated prediction requests, the metrics they produce and sample log lines.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_monitoring.py

100 orders of data/test.csv (complete rows, random_state=42) are sent through FastAPI's test client,
each to /predict/eta and to /predict/cancel-risk: 200 requests, one after the other. Then 3 invalid
bodies follow, so that the error counter has something to count; one carries a made-up e-mail address,
to show that a refused body does not reach the log either.

Prints the three kinds of metric and 20 log lines for docs/verification_log.md. The lines are appended
to logs/predictions.jsonl (gitignored). Counts and the flagged share are the same in every run; the
latencies are not, so they are printed and kept in the verification log, not in the report. The test
client calls the app directly: the latencies contain no network time.
"""
import json

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import CANCEL_ENDPOINT, LOG_FIELDS, LOG_PATH
from src import cancel_models, features

ORDERS = 100
EMAIL = "made.up@example.com"


def simulated_requests() -> list[tuple[str, dict]]:
    """(endpoint, body) of the 200 valid requests."""
    test = pd.read_csv("data/test.csv").dropna(subset=cancel_models.INPUT_COLUMNS)
    orders = test.sample(ORDERS, random_state=42)[cancel_models.INPUT_COLUMNS].astype({"rider_load": int})
    requests = []
    for body in json.loads(orders.to_json(orient="records")):
        requests.append(("/predict/eta", {name: body[name] for name in features.SERVING_INPUT_COLUMNS}))
        requests.append(("/predict/cancel-risk", body))
    return requests


def log_lines() -> list[str]:
    return LOG_PATH.read_text(encoding="utf-8").splitlines() if LOG_PATH.exists() else []


def main() -> None:
    requests = simulated_requests()
    endpoint, body = requests[0]
    invalid = [{**body, "items": 0}, {**body, "weather": "snow"}, {**body, "customer_email": EMAIL}]
    already_there = len(log_lines())

    with TestClient(app) as client:
        for path, valid_body in requests:
            assert client.post(path, json=valid_body).status_code == 200
        for bad_body in invalid:
            assert client.post(endpoint, json=bad_body).status_code == 422
        metrics = app.state.monitor.snapshot()

    lines = log_lines()[already_there:]
    entries = [json.loads(line) for line in lines]
    assert len(lines) == len(requests) + len(invalid)
    assert all(list(entry) == LOG_FIELDS for entry in entries)
    assert EMAIL not in "".join(lines)
    latencies = [entry["latency_ms"] for entry in entries if entry["status"] == 200]
    assert abs(np.percentile(latencies, 99) - metrics["latency_ms"]["p99"]) < 0.01  # log = metrics

    print("Counters")
    print(f"  total predictions: {metrics['predictions_total']}")
    print(f"  total errors: {metrics['errors_total']}")
    print("Gauge")
    print(f"  flagged share of the last {ORDERS} cancel-risk predictions: "
          f"{metrics['flagged_share_last_100']:.2f}")
    print(f"Latency distribution of {metrics['latency_ms']['count']} predictions (milliseconds)\n")
    table = pd.DataFrame([("all", latencies)] + [
        (path, [e["latency_ms"] for e in entries if e["status"] == 200 and e["endpoint"] == path])
        for path in ("/predict/eta", "/predict/cancel-risk")], columns=["Endpoint", "values"])
    print("| Endpoint | Predictions | P50 | P95 | P99 | Mean | Largest |")
    print("|---|---|---|---|---|---|---|")
    for name, values in table.itertuples(index=False):
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        print(f"| {name} | {len(values)} | {p50:.2f} | {p95:.2f} | {p99:.2f} | {np.mean(values):.2f} "
              f"| {max(values):.2f} |")

    flagged = next(line for line, entry in zip(lines[16:], entries[16:])
                   if entry["endpoint"] == CANCEL_ENDPOINT and entry["prediction"] == 1)
    print("\n20 log lines: the first 16, the next flagged order and the 3 refused requests")
    print("\n".join([*lines[:16], flagged, *lines[-3:]]))
    print(f"\nFINAL: {metrics['predictions_total']} predictions, {metrics['errors_total']} errors, flagged share "
          f"{metrics['flagged_share_last_100']:.2f}; every log line has exactly the {len(LOG_FIELDS)} fields")


if __name__ == "__main__":
    main()
