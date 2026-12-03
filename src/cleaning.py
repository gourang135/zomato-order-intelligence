"""Cleaning, outlier flagging and imputation of the raw orders file (Part A).

clean_orders() applies the four cleaning steps in the order the brief fixes:
  1. remove exact duplicate rows
  2. standardise strings
  3. correct types
  4. remove impossible values
After each step it records the row count and the number of missing cells, so the audit
report shows exactly where each step acts.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_ORDERS_PATH = "data/orders.csv"

# The four columns whose missing cells the cleaning log counts.
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

# Columns stored as text in the raw file (step 2 strips stray spaces from all of them).
TEXT_COLS = ["order_ts", "city", "order_value_inr", "weather", "payment_mode"]

# The two shapes order_ts is stored in. Each is parsed with its own explicit format (step 3).
YEAR_FIRST = "%Y-%m-%d %H:%M"  # for example 2026-02-08 15:11
DAY_FIRST = "%d/%m/%Y %H:%M"   # for example 26/03/2026 13:53

# What a clean table must look like (used by check_clean_orders).
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
TS_START = pd.Timestamp("2026-01-01 00:00")
TS_END = pd.Timestamp("2026-04-30 23:59")

# Task 4: the column checked for outliers, and how each column with gaps is filled in.
OUTLIER_COL = "order_value_inr"
MEDIAN_COLS = ["distance_km", "prep_time_min", "rider_load"]  # filled with the training median
MODE_COLS = ["weather"]                                       # filled with the training mode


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


def standardise_city(city: pd.Series) -> pd.Series:
    """Tidy city names: remove stray spaces, fix capitals, use the spelling Bengaluru."""
    city = city.str.strip()
    city = city.str.title()
    city = city.replace("Bangalore", "Bengaluru")
    return city


def standardise_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning step 2: strip stray spaces from every text column, tidy the city names,
    and turn the text "NA" in weather into a real missing value."""
    df = df.copy()
    for col in TEXT_COLS:
        df[col] = df[col].str.strip()
    df["city"] = standardise_city(df["city"])
    df["weather"] = df["weather"].replace("NA", np.nan)
    return df


def parse_order_value(value: pd.Series) -> pd.Series:
    """Turn text such as "INR 1,240" (or plain "1240.0") into the number 1240.0.

    pd.to_numeric raises an error on anything it still cannot read, so a new kind of dirt
    fails loudly instead of quietly becoming a missing value.
    """
    digits = value.str.replace("INR", "", regex=False).str.replace(",", "", regex=False)
    return pd.to_numeric(digits.str.strip()).astype(float)


def parse_order_ts(ts: pd.Series) -> pd.Series:
    """Parse order times stored in two formats, each with its own explicit format string.

    Every string is first sorted into one of the two formats by its shape (a regular
    expression), then each group is parsed with exactly one format. A day can therefore
    never be read as a month. A string in neither shape stays missing (NaT), and the checks
    after cleaning then fail loudly on it.
    """
    is_year_first = ts.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}")
    is_day_first = ts.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}")
    year_first = pd.to_datetime(ts.where(is_year_first), format=YEAR_FIRST)
    day_first = pd.to_datetime(ts.where(is_day_first), format=DAY_FIRST)
    return year_first.fillna(day_first)


def correct_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning step 3: order_value_inr becomes a float and order_ts a datetime."""
    df = df.copy()
    df["order_value_inr"] = parse_order_value(df["order_value_inr"])
    df["order_ts"] = parse_order_ts(df["order_ts"])
    return df


def remove_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning step 4: drop orders with fewer than one item or a distance that is not positive.

    These match the checks after cleaning exactly (items at least 1, distance positive). On
    this file they remove the 25 zero-item orders and the 15 orders with distance -1.
    A *missing* distance is unknown, not impossible, so those rows stay (comparing a missing
    value with 0 gives False); they are filled in after the split. Nothing else in items or
    order_value_inr is touched: the very large baskets are real orders that Part C needs.
    """
    impossible = (df["items"] < 1) | (df["distance_km"] <= 0)
    return df[~impossible].reset_index(drop=True)


# ---------- running the steps in order ----------

def clean_orders(df: pd.DataFrame, log: list | None = None) -> pd.DataFrame:
    """Apply the cleaning steps in order and return the cleaned orders.

    If a list is passed as log, one entry is appended for the raw table and one after each
    step: {"Step": ..., "Rows": ..., "Missing cells": ...}.
    """
    steps = [
        ("1. Remove exact duplicate rows", remove_duplicates),
        ("2. Standardise strings", standardise_strings),
        ("3. Correct types", correct_types),
        ("4. Remove impossible values", remove_impossible_values),
    ]
    log_step(log, "0. Raw file", df)
    for step_name, step in steps:
        df = step(df)
        log_step(log, step_name, df)
    return df


def log_step(log: list | None, step_name: str, df: pd.DataFrame) -> None:
    """Append one row (step name, row count, missing cells) to the cleaning log, if one is kept."""
    if log is not None:
        log.append({"Step": step_name, "Rows": len(df), "Missing cells": count_missing(df)})


# ---------- checks after cleaning ----------

def check_clean_orders(df: pd.DataFrame) -> None:
    """Fail loudly (AssertionError) if the cleaned orders break any rule.

    Each rule is one plain assert statement: if the condition is False, Python stops the
    script and prints the message after the comma.
    """
    # Every order has at least one item.
    assert (df["items"] >= 1).all(), "some orders have fewer than 1 item"

    # Rule 1: there are no duplicate rows.
    assert not df.duplicated().any(), "there are duplicate rows"

    # Rule 2: city has exactly the five values in EXPECTED_CITIES (nothing missing, nothing extra).
    assert set(df["city"].unique()) == EXPECTED_CITIES, "city has values other than the five cities"

    # Rule 3: distance_km is positive wherever it is present (ignore the missing values).
    assert (df["distance_km"].dropna() > 0).all(), "some distances are zero or negative"

    # Rule 4: every order_ts was parsed (no missing dates).
    assert df["order_ts"].notna().all(), "some order times could not be parsed"

    # Rule 5: every order_ts is between TS_START and TS_END, both ends included.
    assert df["order_ts"].between(TS_START, TS_END).all(), "some order times are outside Jan-Apr 2026"

    # Rule 6: order_value_inr is a numeric column.
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"


# ---------- task 4: split, outlier flags and imputation ----------
# Every number below (fences, medians, mode) is learned from the TRAINING set only and then
# applied unchanged to both sets. The test set never influences any of them.

def split_orders(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2):
    """Split into training and test sets, stratified on cancelled.

    Stratifying keeps the cancellation rate (about 6.5 percent) the same in both sets, so the
    rare cancelled orders are not by chance over- or under-represented in the test set.
    """
    train, test = train_test_split(df, test_size=test_size, random_state=seed,
                                   stratify=df["cancelled"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def value_fences(train: pd.DataFrame) -> dict:
    """The interquartile-range (IQR) fences for order_value_inr, from the training set only."""
    q1, q3 = train[OUTLIER_COL].quantile([0.25, 0.75])
    iqr = q3 - q1
    return {"Q1": float(q1), "Q3": float(q3), "IQR": float(iqr),
            "Lower fence": float(q1 - 1.5 * iqr), "Upper fence": float(q3 + 1.5 * iqr)}


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Add is_value_outlier: 1 where order_value_inr lies outside the training-set fences.

    The flagged rows are kept exactly as they are (not removed and not capped): the very
    large baskets are real orders, and Part C needs them for anomaly detection.
    """
    fences = value_fences(train)

    def add_flag(df):
        df = df.copy()
        outside = (df[OUTLIER_COL] < fences["Lower fence"]) | (df[OUTLIER_COL] > fences["Upper fence"])
        df["is_value_outlier"] = outside.astype(int)
        return df

    return add_flag(train), add_flag(test)


def imputation_values(train: pd.DataFrame) -> dict:
    """The fill-in value for each column with gaps, from the training set only:
    the median for the numeric columns and the most common value (mode) for weather."""
    values = {col: float(train[col].median()) for col in MEDIAN_COLS}
    values.update({col: train[col].mode()[0] for col in MODE_COLS})
    return values


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Fill the gaps in both sets with the training-set values, then check none are left."""
    values = imputation_values(train)
    train, test = train.fillna(values), test.fillna(values)
    assert train.isna().sum().sum() == 0, "training set still has missing values"
    assert test.isna().sum().sum() == 0, "test set still has missing values"
    return train, test


# ---------- task 7: data-quality audit of the raw file ----------

def data_quality_table(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per data-quality dimension: the defect found, the rows affected, the fixing step.

    Duplicates are counted in the raw file. Every other defect is counted once per order, on
    the 12,000 unique rows left after step 1. These counts describe the cleaning of the whole
    file (cleaning happens before the split); they are not used to fit anything.
    """
    n_duplicates = int(raw.duplicated().sum())
    df = remove_duplicates(raw)

    # Accuracy: values that cannot be true.
    n_no_items = int((df["items"] < 1).sum())
    n_bad_distance = int((df["distance_km"] <= 0).sum())

    # Completeness: blank numeric cells, and missing weather disguised as the text "NA".
    numeric_gaps = df[MEDIAN_COLS].isna()
    n_gap_rows, n_gap_cells = int(numeric_gaps.any(axis=1).sum()), int(numeric_gaps.sum().sum())
    n_text_na = int((df["weather"].str.strip() == "NA").sum())

    # Consistency: the same information written in different ways.
    ts = df["order_ts"].str.strip()
    n_day_first = int(ts.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}").sum())
    n_city_variants = int((df["city"] != standardise_city(df["city"])).sum())
    n_value_text = int(df["order_value_inr"].str.contains("INR", regex=False).sum())

    # Timeliness: timestamps outside the stated window (which includes any future date).
    # An unparseable date also counts here, because between() is False for a missing value.
    n_outside = int((~parse_order_ts(ts).between(TS_START, TS_END)).sum())

    return pd.DataFrame([
        {"Dimension": "Accuracy",
         "Defect found in this dataset": "Exact duplicate rows (an order recorded twice); "
                                         "orders with 0 items; orders with distance -1 km",
         "Rows affected": f"{n_duplicates:,} duplicates; {n_no_items:,} zero-item; "
                          f"{n_bad_distance:,} negative distance",
         "Fixed by": "Step 1 (remove duplicates); step 4 (remove impossible values)"},
        {"Dimension": "Completeness",
         "Defect found in this dataset": "Blank distance_km, prep_time_min or rider_load; "
                                         "missing weather stored as the text NA",
         "Rows affected": f"{n_gap_rows:,} rows ({n_gap_cells:,} blank cells); "
                          f"{n_text_na:,} rows with weather NA",
         "Fixed by": "Step 2 turns NA into a real missing value; the gaps are then filled by "
                     "training-set imputation (task 4)"},
        {"Dimension": "Consistency",
         "Defect found in this dataset": "order_ts in two formats (day-first and year-first); "
                                         "city in mixed case, with stray spaces or spelled "
                                         "Bangalore; order_value_inr stored as text (INR 1,240)",
         "Rows affected": f"{n_day_first:,} day-first dates; {n_city_variants:,} city variants; "
                          f"{n_value_text:,} values as text",
         "Fixed by": "Step 3 (dates and values); step 2 (city)"},
        {"Dimension": "Timeliness",
         "Defect found in this dataset": "Timestamps outside 2026-01-01 00:00 to "
                                         "2026-04-30 23:59, including any future date",
         "Rows affected": "none found, 0 rows" if n_outside == 0 else f"{n_outside:,}",
         "Fixed by": "No fix needed; confirmed by the checks after cleaning (task 3)"},
    ])
