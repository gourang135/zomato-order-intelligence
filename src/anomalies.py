"""Part C, tasks 3 and 4: flag abnormal baskets and score the flags against the known anomalies.

Three detectors:
- The z-score rule on order_value_inr: flag an order whose value is more than 3 standard deviations
  from the mean.
- The interquartile-range (IQR) rule on order_value_inr: flag an order below Q1 - 1.5 x IQR or above
  Q3 + 1.5 x IQR.
- An isolation forest on five numeric columns (task 3c).

anomaly_truth.csv lists the 120 orders that really are abnormal. It is used only to score the flags,
never to set a rule.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

Z_LIMIT = 3.0       # the brief: absolute z above 3
IQR_FACTOR = 1.5    # the usual IQR rule (Tukey's fences), as in Part A
FOREST_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]  # task 3c


def load_orders(paths: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join the cleaned training and test orders, then fill every missing numeric value with that
    column's median over all the orders.

    Returns the filled orders and a table of what was filled. The median is used because it is not
    pulled up by the giant baskets, as the mean would be.
    """
    orders = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    assert orders["order_id"].is_unique, "an order appears in both files"
    rows = []
    for column in orders.select_dtypes("number").columns:
        missing = int(orders[column].isna().sum())
        if missing:
            median = float(orders[column].median())
            orders[column] = orders[column].fillna(median)
            rows.append({"Column": column, "Missing values": missing, "Filled with (median)": median})
    return orders, pd.DataFrame(rows)


def zscore_flags(values: pd.Series, limit: float = Z_LIMIT, ddof: int = 0) -> tuple[pd.Series, dict]:
    """Flag values whose z-score, (value - mean) / standard deviation, is above limit in absolute size."""
    mean, sd = values.mean(), values.std(ddof=ddof)
    z = (values - mean) / sd
    cut = {"Centre": mean, "Spread": sd, "Lower cut-off": mean - limit * sd, "Upper cut-off": mean + limit * sd}
    return z.abs() > limit, cut


def iqr_flags(values: pd.Series, factor: float = IQR_FACTOR) -> tuple[pd.Series, dict]:
    """Flag values outside the fences Q1 - factor x IQR and Q3 + factor x IQR."""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - factor * iqr, q3 + factor * iqr
    cut = {"Centre": values.median(), "Spread": iqr, "Lower cut-off": low, "Upper cut-off": high}
    return (values < low) | (values > high), cut


def isolation_forest_flags(orders: pd.DataFrame, contamination: float, seed: int) -> tuple[pd.Series, np.ndarray]:
    """Flag orders with an isolation forest on FOREST_FEATURES; also return every order's score.

    The forest grows 100 random trees, each splitting a sample of 256 orders on random features at
    random cut points. An order that is very different from the rest is cut off from the others in
    few splits, so its average path is short. contamination is the share of orders to flag: the
    forest puts its threshold so that this share of orders falls below it. Trees split one feature
    at a time, so the features need no scaling.
    """
    X = orders[FOREST_FEATURES]
    forest = IsolationForest(contamination=contamination, random_state=seed).fit(X)
    flags = pd.Series(forest.predict(X) == -1, index=orders.index)  # predict: -1 abnormal, 1 normal
    scores = forest.decision_function(X)                            # below 0 means flagged
    assert (flags == (scores < 0)).all()
    return flags, scores


def score(flags: pd.Series, truth: pd.Series) -> dict:
    """Flagged count, true positives, precision, recall and F1 of boolean flags against the truth."""
    flagged, true_positives = int(flags.sum()), int((flags & truth).sum())
    precision = true_positives / flagged if flagged else 0.0
    recall = true_positives / int(truth.sum())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # The same three figures from scikit-learn, as a check on the hand calculation.
    assert np.isclose(precision, precision_score(truth, flags, zero_division=0))
    assert np.isclose(recall, recall_score(truth, flags))
    assert np.isclose(f1, f1_score(truth, flags, zero_division=0))
    return {"Flagged": flagged, "True positives": true_positives, "False positives": flagged - true_positives,
            "Precision": precision, "Recall": recall, "F1": f1}
