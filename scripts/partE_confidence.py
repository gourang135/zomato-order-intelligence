"""Part E, task 4: the evidence for decision D21, the confidence value in every log line.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_confidence.py

Writes the generated tables of section 4.1 of reports/partE_serving_and_responsible_ai.md:
- how often the ETA model is right within 5, 10 and 15 minutes, for all orders and by kind of order;
- three ways of giving an ETA prediction a confidence (D21), each compared with what happened;
- two ways of giving a cancellation flag a confidence, compared with how often the flag was right.
Saves option B, the chosen one, as models/eta_confidence.json: the share of each distance band, with
the version of the ETA model it was measured for. Run it again after every retraining of the ETA
model: the API does not start with shares measured for another version.

Every prediction here is out of fold: each training order is scored by a copy of the released
pipeline fitted on the other four folds. The test set is not used. The API refuses an order with a
missing field, so only complete training orders are scored.
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

from app import serving
from src import cancel_models, eta_models, features, reporting

REPORT = "reports/partE_serving_and_responsible_ai.md"
TRAIN_PATH = "data/train.csv"
TOLERANCE = 10       # minutes: an ETA counts as right when it is at most this far off
MARGIN_SHARE = 0.90  # option C: the margin that this share of orders stays within


def eta_errors(eta: serving.ServedModel, train: pd.DataFrame) -> pd.DataFrame:
    """One row per complete training order: its groups, its fold and its absolute error in minutes."""
    inputs = eta_models.model_input(train)
    predicted = cross_val_predict(clone(eta.pipeline), inputs, train[eta.target],
                                  cv=eta_models.CV_FOLDS)
    fold = np.empty(len(train), dtype=int)
    for number, (_, held_out) in enumerate(eta_models.CV_FOLDS.split(train)):
        fold[held_out] = number
    hour = pd.to_datetime(train["order_ts"], format="ISO8601").dt.hour
    orders = pd.DataFrame({
        "Distance": pd.cut(train["distance_km"], features.DISTANCE_BAND_EDGES,
                           labels=features.DISTANCE_BAND_LABELS, right=False),
        "Weather": train["weather"], "City": train["city"],
        "Hour": np.where(hour.between(*features.PEAK_HOURS), "peak (19 to 21)", "other hours"),
        "fold": fold, "error": (train[eta.target] - predicted).abs()})
    return orders[inputs.notna().all(axis=1)]


def accuracy_by_group(orders: pd.DataFrame) -> pd.DataFrame:
    groups = [("all complete orders", orders)]
    for column in ["Distance", "Weather", "Hour", "City"]:
        groups += [(f"{column}: {value}", part) for value, part in orders.groupby(column, observed=True)]
    return pd.DataFrame([{"Training orders": name, "Orders": len(part),
                          "RMSE (min)": f"{np.sqrt((part['error'] ** 2).mean()):.2f}",
                          **{f"Within {m} min": f"{(part['error'] <= m).mean():.1%}" for m in (5, 10, 15)}}
                         for name, part in groups])


def compare_eta_options(orders: pd.DataFrame) -> pd.DataFrame:
    """What each option states per distance band and what happened. The stated values come from the
    other four folds, so no order helps to set its own confidence."""
    stated = orders.assign(right=orders["error"] <= TOLERANCE)
    for number in stated["fold"].unique():
        others, held_out = stated[stated["fold"] != number], stated["fold"] == number
        by_band = others.groupby("Distance", observed=True)
        stated.loc[held_out, "A"] = others["right"].mean()
        stated.loc[held_out, "B"] = stated["Distance"].map(by_band["right"].mean()).astype(float)
        margin = by_band["error"].quantile(MARGIN_SHARE)
        stated.loc[held_out, "C"] = stated["Distance"].map(margin).astype(float)
    return pd.DataFrame([{
        "Distance": band, "Orders": len(part),
        f"Really within {TOLERANCE} min": f"{part['right'].mean():.1%}",
        "A states": f"{part['A'].mean():.1%}", "B states": f"{part['B'].mean():.1%}",
        "C states": f"+/- {part['C'].mean():.1f} min",
        "Really within C's margin": f"{(part['error'] <= part['C']).mean():.1%}",
    } for band, part in stated.groupby("Distance", observed=True)])


def compare_flag_options(cancel: serving.ServedModel, threshold: float, train: pd.DataFrame) -> pd.DataFrame:
    inputs = cancel_models.model_input(train)
    risk = cross_val_predict(clone(cancel.pipeline), inputs, train[cancel.target],
                             cv=cancel_models.CV_FOLDS, method="predict_proba")[:, 1]
    orders = pd.DataFrame({"risk": risk, "flag": risk >= threshold,
                           "cancelled": train[cancel.target] == 1})[inputs.notna().all(axis=1)]
    rows = []
    for flag, label in [(True, "flagged"), (False, "not flagged")]:
        part = orders[orders["flag"] == flag]
        rows.append({"Order is": label, "Orders": len(part),
                     "The flag was right": f"{(part['cancelled'] == flag).mean():.1%}",
                     "Probability that the flag is right (mean)":
                         f"{(part['risk'] if flag else 1 - part['risk']).mean():.1%}",
                     "Larger of p and 1 - p (mean)":
                         f"{np.maximum(part['risk'], 1 - part['risk']).mean():.1%}"})
    return pd.DataFrame(rows)


def save_confidence(eta: serving.ServedModel, orders: pd.DataFrame) -> None:
    """Decision D21, option B: the share of each distance band, for app/serving.py."""
    right = (orders["error"] <= TOLERANCE).groupby(orders["Distance"], observed=True)
    saved = {
        "eta_model": eta.version,
        "meaning": f"share of training orders in the distance band whose ETA was at most {TOLERANCE} "
                   "minutes off",
        "measured_on": "out-of-fold predictions of the complete training orders",
        "tolerance_minutes": TOLERANCE,
        "share_by_distance_band": {band: round(share, 4) for band, share in right.mean().items()},
    }
    path = serving.ROOT / serving.ETA_CONFIDENCE_FILE
    path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    # Loaded one by one: load_models() would refuse a retrained ETA model until this script has run.
    eta = serving.load_model(serving.ETA_FILE, features.TARGET)
    cancel = serving.load_model(serving.CANCEL_FILE, cancel_models.TARGET)
    threshold = serving.load_threshold()["threshold"]
    train = pd.read_csv(TRAIN_PATH)
    orders = eta_errors(eta, train)
    save_confidence(eta, orders)
    tables = {"confidence_eta_groups": accuracy_by_group(orders),
              "confidence_eta_options": compare_eta_options(orders),
              "confidence_flag": compare_flag_options(cancel, threshold, train)}
    for name, table in tables.items():
        print(f"{name}\n{table.to_string(index=False)}\n")
        reporting.write_section(REPORT, name, reporting.to_markdown(table))

    options = tables["confidence_eta_options"]
    bands = ", ".join(f"{row.iloc[0]} {row.iloc[2]}" for _, row in options.iterrows())
    print(f"FINAL: ETA within {TOLERANCE} min for {(orders['error'] <= TOLERANCE).mean():.1%} of "
          f"{len(orders):,} complete training orders (out of fold); by distance: {bands}")


if __name__ == "__main__":
    main()
