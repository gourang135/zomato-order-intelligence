"""Part E task 5: has the incoming data changed compared with the training data?

Run from the repository root:
    PYTHONPATH=. python mlops/drift.py
Writes the two tables of section 5 of reports/partE_serving_and_responsible_ai.md: (a) the test set and
(b) a copy of it that was shifted on purpose, both against the training set.

Compares a data set with the reference, data/train.csv, one input at a time:
- each of six numeric inputs (missing values ignored) with the two-sample Kolmogorov-Smirnov (KS) test
  and the Population Stability Index (PSI);
- weather with the PSI over clear, rain, heavy_rain and missing (a missing value is its own category).

KS statistic: the largest gap between the two cumulative distributions, from 0 (same) to 1. Its p-value
says whether a gap this large could be chance.
PSI: split the values into bins, take the share of the rows in each bin in both data sets, and sum
(actual share - expected share) * ln(actual share / expected share) over the bins. Below 0.1 no drift,
0.1 to 0.2 monitor, above 0.2 significant drift.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import cancel_models, features, reporting

REPORT = "reports/partE_serving_and_responsible_ai.md"
REFERENCE_PATH, CURRENT_PATH = "data/train.csv", "data/test.csv"
NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
BINS = 10            # asked for; a feature with few distinct values gets fewer (see inner_edges)
EMPTY_SHARE = 1e-4   # added to an empty bin, because ln(0) does not exist
MONITOR_FROM, SIGNIFICANT_ABOVE = 0.1, 0.2

# The deliberate shift of comparison (b).
SEED = 42
ADDED_KM = 4
HEAVY_RAIN_SHARE = 0.25


def inner_edges(reference: pd.Series) -> np.ndarray:
    """The edges between the bins: the 10%, 20%, ... 90% quantiles of the reference.

    With few distinct values several quantiles are the same number; each is kept once. The outermost
    two (minimum and maximum) are dropped, so the first and the last bin are open and also take values
    the reference never had. No edge left means a single bin.
    """
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, BINS + 1)))
    return edges[1:-1]


def counts_per_bin(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    """How many values fall into each bin; a value equal to an edge belongs to the bin above it."""
    return np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)


def psi(expected_counts: np.ndarray, actual_counts: np.ndarray) -> float:
    expected, actual = expected_counts / expected_counts.sum(), actual_counts / actual_counts.sum()
    expected = np.where(expected == 0, EMPTY_SHARE, expected)
    actual = np.where(actual == 0, EMPTY_SHARE, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def weather_counts(data: pd.DataFrame) -> np.ndarray:
    weather = data["weather"].fillna("missing")
    unknown = sorted(set(weather) - set(WEATHER_CATEGORIES))
    if unknown:  # dropping them silently would hide exactly the change this module looks for
        raise ValueError(f"weather has values outside {WEATHER_CATEGORIES}: {unknown}")
    return weather.value_counts().reindex(WEATHER_CATEGORIES, fill_value=0).to_numpy()


def drift_flag(value: float) -> str:
    if value > SIGNIFICANT_ABOVE:
        return "significant drift"
    return "monitor" if value >= MONITOR_FROM else "no drift"


def used_by(column: str) -> str:
    """Which model uses the input, read from the column lists of Part B's leakage registers."""
    users = [name for name, columns in [("ETA", features.SERVING_INPUT_COLUMNS),
                                        ("cancel-risk", cancel_models.INPUT_COLUMNS)] if column in columns]
    return " and ".join(users) or "not a model feature"


def drift_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """One row per input: the KS test, the number of bins, the PSI and the flag."""
    rows = []
    for column in NUMERIC_INPUTS:
        expected, actual = reference[column].dropna(), current[column].dropna()
        edges = inner_edges(expected)
        value = psi(counts_per_bin(expected, edges), counts_per_bin(actual, edges))
        ks = ks_2samp(expected, actual)
        rows.append({"Input": column, "Used by": used_by(column), "Reference values": len(expected),
                     "Current values": len(actual), "KS statistic": f"{ks.statistic:.4f}",
                     "KS p-value": f"{ks.pvalue:.4f}" if ks.pvalue >= 0.0001 else "below 0.0001",
                     "Bins": str(len(edges) + 1), "PSI": value, "Flag": drift_flag(value)})
    value = psi(weather_counts(reference), weather_counts(current))
    rows.append({"Input": "weather", "Used by": used_by("weather"), "Reference values": len(reference),
                 "Current values": len(current), "KS statistic": "-", "KS p-value": "-",
                 "Bins": f"{len(WEATHER_CATEGORIES)} categories", "PSI": value, "Flag": drift_flag(value)})
    return pd.DataFrame(rows)


def shifted_copy(current: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """A copy with longer trips and more heavy rain, and the number of orders relabelled.

    Every distance grows by 4 km (a missing one stays missing). Orders of any other weather, missing
    included, are drawn at random and relabelled heavy_rain until it makes up 25 percent of the rows.
    """
    others = current.index[current["weather"] != "heavy_rain"]  # true for a missing value as well
    heavy_rain = len(current) - len(others)
    relabel = round(HEAVY_RAIN_SHARE * len(current)) - heavy_rain
    chosen = np.random.default_rng(SEED).choice(others, size=relabel, replace=False)
    shifted = current.assign(distance_km=current["distance_km"] + ADDED_KM)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted, relabel


def weather_table(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Orders per weather category in each data set, with their share."""
    table = pd.DataFrame({"Weather": WEATHER_CATEGORIES})
    for name, data in datasets.items():
        table[name] = [f"{count:,} ({count / len(data):.1%})" for count in weather_counts(data)]
    return table


def flagged(table: pd.DataFrame) -> str:
    """'distance_km 1.2345 (significant drift), ...' for every input that is not 'no drift'."""
    return ", ".join(f"{row['Input']} {row['PSI']:.4f} ({row['Flag']})" for _, row in table.iterrows()
                     if row["Flag"] != "no drift") or "none"


def main() -> None:
    reference, current = pd.read_csv(REFERENCE_PATH), pd.read_csv(CURRENT_PATH)
    shifted, relabelled = shifted_copy(current)
    unshifted_table, shifted_table = drift_table(reference, current), drift_table(reference, shifted)
    weather = weather_table({"Training set": reference, "Test set": current, "Shifted copy": shifted})

    print(f"(a) {CURRENT_PATH} compared with {REFERENCE_PATH}")
    print(unshifted_table.to_string(index=False))
    print(f"\n(b) the shifted copy: distance_km + {ADDED_KM}, {relabelled} orders relabelled heavy_rain")
    print(shifted_table.to_string(index=False))
    print(f"\n{weather.to_string(index=False)}")
    for name, table in [("drift_test", unshifted_table), ("drift_shifted", shifted_table),
                        ("drift_weather", weather)]:
        reporting.write_section(REPORT, name, reporting.to_markdown(table))
    print(f"\nFINAL: PSI of 0.1 or more: unshifted test set: {flagged(unshifted_table)}; "
          f"shifted copy: {flagged(shifted_table)}")


if __name__ == "__main__":
    main()
