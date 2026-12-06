"""Experiment log of Part B, Stage 1: one row per run, saved as experiments/experiment_log.csv.

Every row carries data_version, the SHA-256 hash of data/train.csv, so each result can be tied
to the exact training file it came from. The three test_* columns stay empty in every row except
the single FINAL row, because the test set is scored only once, for the chosen model.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
           "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def file_sha256(path: str) -> str:
    """SHA-256 hash of a file's bytes, as 64 hexadecimal characters."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExperimentLog:
    """Collects runs in memory; write() saves them all to a CSV file."""

    def __init__(self, train_path: str):
        self.data_version = file_sha256(train_path)
        self.rows = []
        self.pipelines = {}  # run_id -> the run's unfitted pipeline (in memory only, not saved)

    def add(self, model: str, params: dict, cv_rmse_mean: float, cv_rmse_std: float,
            val_rmse: float, notes: str = "", pipeline=None) -> str:
        """Record one run (no test figures). Returns its run_id: R001, R002, ..."""
        run_id = f"R{len(self.rows) + 1:03d}"
        # NumPy numbers (from random search) become plain Python numbers for JSON.
        params = {key: value.item() if isinstance(value, np.generic) else value
                  for key, value in params.items()}
        self.rows.append({
            "run_id": run_id, "model": model, "data_version": self.data_version,
            "params_json": json.dumps(params, sort_keys=True, default=str),
            "cv_rmse_mean": cv_rmse_mean, "cv_rmse_std": cv_rmse_std, "val_rmse": val_rmse,
            "test_rmse": None, "test_mae": None, "test_r2": None, "notes": notes,
        })
        if pipeline is not None:
            self.pipelines[run_id] = pipeline
        return run_id

    def add_final(self, chosen_run_id: str, test_rmse: float, test_mae: float, test_r2: float,
                  notes: str) -> None:
        """The one FINAL row: the chosen run's model, parameters, CV and val figures (val_rmse
        comes from its fit on the 80 percent fit part, before the refit on the whole training
        set), plus the test figures of the refitted model."""
        if any(row["run_id"] == "FINAL" for row in self.rows):
            raise ValueError("the test set is scored once: a FINAL row already exists")
        chosen = next(row for row in self.rows if row["run_id"] == chosen_run_id)
        self.rows.append({**chosen, "run_id": "FINAL", "test_rmse": test_rmse,
                          "test_mae": test_mae, "test_r2": test_r2, "notes": notes})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=COLUMNS)

    def write(self, path: str) -> pd.DataFrame:
        """Save the log; figures are written to 3 decimal places (choices use full precision)."""
        table = self.to_frame()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, float_format="%.3f")
        return table
