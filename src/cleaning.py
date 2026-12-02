"""Cleaning, outlier flagging and imputation of the raw orders file (Part A).

clean_orders() applies the four cleaning steps in the order the brief fixes:
  1. remove exact duplicate rows
  2. standardise strings
  3. correct types
  4. remove impossible values
After each step it records the row count and the number of missing cells, so the audit
report shows exactly where each step acts.
"""
import pandas as pd

RAW_ORDERS_PATH = "data/orders.csv"

# The four columns whose missing cells the cleaning log counts.
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def load_raw_orders(path: str = RAW_ORDERS_PATH) -> pd.DataFrame:
    """Load the raw orders file without letting pandas decide what counts as missing.

    keep_default_na=False stops pandas from turning the text "NA" in weather into a missing
    value while loading. Cleaning step 2 does that on purpose, so the log can show it.
    na_values=[""] still loads genuinely empty cells as missing.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_missing(df: pd.DataFrame) -> int:
    """Total missing cells across the four columns in MISSING_COLS."""
    return int(df[MISSING_COLS].isna().sum().sum())


# ---------- the cleaning steps, one function each ----------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning step 1: drop rows that exactly copy an earlier row, keeping the first."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


# ---------- running the steps in order ----------

def clean_orders(df: pd.DataFrame, log: list | None = None) -> pd.DataFrame:
    """Apply the cleaning steps in order and return the cleaned orders.

    If a list is passed as log, one entry is appended for the raw table and one after each
    step: {"Step": ..., "Rows": ..., "Missing cells": ...}.
    """
    steps = [
        ("1. Remove exact duplicate rows", remove_duplicates),
        # Steps 2 to 4 are added in the next phases.
    ]
    _record(log, "0. Raw file", df)
    for step_name, step in steps:
        df = step(df)
        _record(log, step_name, df)
    return df


def _record(log: list | None, step_name: str, df: pd.DataFrame) -> None:
    if log is not None:
        log.append({"Step": step_name, "Rows": len(df), "Missing cells": count_missing(df)})
