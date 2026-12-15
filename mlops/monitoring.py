"""Part E task 4: metrics and the structured log of the prediction endpoints.

Three kinds of metric, each a small class:
  Counter              only goes up: total predictions, total errors
  Gauge                a value that can go up and down: the share of the last 100 cancel-risk
                       predictions that were flagged
  LatencyDistribution  many measurements, read through percentiles: milliseconds per prediction

PredictionMonitor holds these metrics and writes one JSON line per request to a prediction endpoint
into logs/predictions.jsonl (gitignored). Each line has exactly the fields of LOG_FIELDS. The monitor
never receives the request body, so no line can contain it, and no customer, restaurant or order id.

app/main.py calls record() from its middleware, which runs in the server's one event-loop thread, so
two requests never update the metrics at the same moment. The metrics live in memory: they start at
zero when the API starts, and each server process has its own.
"""
import json
import logging
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"
LOG_FIELDS = ["timestamp", "endpoint", "model_version", "status", "prediction", "confidence", "latency_ms"]
CANCEL_ENDPOINT = "/predict/cancel-risk"
FLAG_WINDOW = 100         # the gauge looks at this many cancel-risk predictions
LATENCY_WINDOW = 10_000   # the newest latencies kept, so that memory does not grow for ever

logger = logging.getLogger(__name__)


class Counter:
    def __init__(self) -> None:
        self.value = 0

    def increase(self) -> None:
        self.value += 1


class Gauge:
    def __init__(self) -> None:
        self.value: float | None = None  # None until there is something to measure

    def set(self, value: float) -> None:
        self.value = value


class LatencyDistribution:
    def __init__(self, window: int = LATENCY_WINDOW) -> None:
        self.values = deque(maxlen=window)

    def observe(self, milliseconds: float) -> None:
        self.values.append(milliseconds)

    def percentile(self, q: float) -> float | None:
        """The latency that q percent of the requests did not exceed."""
        return float(np.percentile(self.values, q)) if self.values else None

    def mean(self) -> float | None:
        return float(np.mean(self.values)) if self.values else None


class PredictionMonitor:
    def __init__(self, log_path: Path = LOG_PATH) -> None:
        self.log_path = Path(log_path)
        self.predictions_total = Counter()
        self.errors_total = Counter()
        self.flagged_share = Gauge()
        self.latency_ms = LatencyDistribution()
        self._recent_flags = deque(maxlen=FLAG_WINDOW)

    def record(self, endpoint: str, model_version: str, status: int, latency_ms: float,
               prediction: float | int | None = None, confidence: float | None = None) -> None:
        """Count one request to a prediction endpoint and write its log line.

        prediction is the ETA in minutes, or 1 (flagged) or 0 (not flagged) for cancel-risk. It is
        None when the request got no prediction (status 422 or 500): that counts as an error. An
        error's latency goes into the log only: an invalid body is refused in about 1 ms, which would
        make the predictions look faster than they are.
        """
        if prediction is None:
            self.errors_total.increase()
        else:
            self.predictions_total.increase()
            self.latency_ms.observe(latency_ms)
            if endpoint == CANCEL_ENDPOINT:
                self._recent_flags.append(prediction)
                self.flagged_share.set(sum(self._recent_flags) / len(self._recent_flags))
        self._write([datetime.now(timezone.utc).isoformat(timespec="milliseconds"), endpoint, model_version,
                     status, prediction if prediction is None else round(prediction, 2),
                     confidence if confidence is None else round(confidence, 4), round(latency_ms, 2)])

    def _write(self, values: list) -> None:
        line = json.dumps(dict(zip(LOG_FIELDS, values, strict=True)))
        try:
            self.log_path.parent.mkdir(exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as log:
                log.write(line + "\n")
        except OSError as error:  # a full disk must not stop the customer's prediction
            logger.warning("prediction log not written: %s", error)

    def snapshot(self) -> dict:
        """Every metric at this moment."""
        return {"predictions_total": self.predictions_total.value, "errors_total": self.errors_total.value,
                "flagged_share_last_100": self.flagged_share.value,
                "latency_ms": {"count": len(self.latency_ms.values), "mean": self.latency_ms.mean(),
                               **{f"p{q}": self.latency_ms.percentile(q) for q in (50, 95, 99)}}}
