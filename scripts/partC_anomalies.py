"""Part C, tasks 3 and 4: anomaly detection with three methods.

Run from the repository root:
    PYTHONPATH=. python scripts/partC_anomalies.py

Reads the cleaned orders (data/train.csv and data/test.csv, together) and data/anomaly_truth.csv, and
writes the generated tables of sections 3 and 4 of reports/partC_customer_intelligence.md.

There is no training and test split here: the detectors are unsupervised, so every order is used. The
truth file only scores the flags; it never sets a rule.
"""
import numpy as np
import pandas as pd

from src import analysis, anomalies, reporting

SEED = 42
REPORT = "reports/partC_customer_intelligence.md"
ORDER_PATHS = ["data/train.csv", "data/test.csv"]
TRUTH_PATH = "data/anomaly_truth.csv"
VALUE = "order_value_inr"
CONTAMINATION = 0.01  # task 3c: the share of orders the isolation forest flags
CONTAMINATION_SWEEP = [0.005, 0.01, 0.02]  # task 4

np.random.seed(SEED)


def basket_table(orders: pd.DataFrame, truth: pd.Series) -> pd.DataFrame:
    """Items and order value of the known anomalies next to those of the normal orders."""
    rows = []
    for name, group in [("Known anomalies", orders[truth]), ("Normal orders", orders[~truth])]:
        rows.append({"Orders": name, "Count": len(group),
                     "Items (min)": int(group["items"].min()), "Items (max)": int(group["items"].max()),
                     "Order value (min)": group[VALUE].min(), "Order value (median)": group[VALUE].median(),
                     "Order value (max)": group[VALUE].max()})
    return pd.DataFrame(rows)


def zscore_conditions(values: pd.Series, truth: pd.Series) -> pd.DataFrame:
    """The z-score rule's inputs and cut-off on all orders, and on the normal orders alone.

    The second column removes the known anomalies with the truth file, so it is not a detector: it
    shows how far the anomalies themselves move the mean, the standard deviation and the cut-off.
    """
    columns = {}
    for name, v in [("All orders (what the rule sees)", values),
                    ("Normal orders only (anomalies removed with the truth file)", values[~truth])]:
        _, cut = anomalies.zscore_flags(v)
        mean, sd, upper = cut["Centre"], cut["Spread"], cut["Upper cut-off"]
        columns[name] = [f"{v.skew():.3f}", f"{mean:,.2f}", f"{sd:,.2f}", f"{upper:,.2f}",
                         f"{int((values[~truth] > upper).sum())}", f"{int((values[truth] <= upper).sum())}",
                         f"{(values[~truth].max() - mean) / sd:.2f}", f"{(values[truth].min() - mean) / sd:.2f}"]
    measures = ["Skewness", "Mean", "Standard deviation", "Upper cut-off (mean + 3 SD)",
                "Normal orders above the cut-off", "Anomalies at or below the cut-off (missed)",
                "z of the largest normal order", "z of the smallest anomaly"]
    return pd.DataFrame({"Measure": measures, **columns})


def main() -> None:
    orders, filled = anomalies.load_orders(ORDER_PATHS)
    truth_ids = pd.read_csv(TRUTH_PATH)["order_id"]
    assert truth_ids.isin(orders["order_id"]).all(), "a known anomaly is missing from the cleaned orders"
    truth = orders["order_id"].isin(truth_ids)
    print(f"Orders (training and test together): {len(orders):,}; known anomalies: {truth.sum()}")

    print("\nMissing numeric values, filled with the median over all orders:")
    print(filled.to_string(index=False))
    reporting.write_section(REPORT, "anomaly_imputation", reporting.to_markdown(filled, decimals=2))

    baskets = basket_table(orders, truth)
    print("\nKnown anomalies against normal orders:")
    print(baskets.to_string(index=False))
    reporting.write_section(REPORT, "anomaly_baskets", reporting.to_markdown(baskets, decimals=0))

    # --- Task 3 (a) and (b): two rules on order value alone ---
    z_flags, z_cut = anomalies.zscore_flags(orders[VALUE])
    z_flags_sample_sd, _ = anomalies.zscore_flags(orders[VALUE], ddof=1)
    assert (z_flags == z_flags_sample_sd).all(), "the z-score flags depend on the standard deviation's ddof"
    iqr_flags, iqr_cut = anomalies.iqr_flags(orders[VALUE])

    cutoffs = pd.DataFrame([
        {"Method": "(a) z-score, |z| > 3", "Centre": "Mean", "Centre (INR)": z_cut["Centre"],
         "Spread": "Standard deviation", "Spread (INR)": z_cut["Spread"],
         "Lower cut-off": z_cut["Lower cut-off"], "Upper cut-off": z_cut["Upper cut-off"]},
        {"Method": "(b) IQR rule, 1.5 x IQR", "Centre": "Median", "Centre (INR)": iqr_cut["Centre"],
         "Spread": "IQR (Q3 - Q1)", "Spread (INR)": iqr_cut["Spread"],
         "Lower cut-off": iqr_cut["Lower cut-off"], "Upper cut-off": iqr_cut["Upper cut-off"]},
    ])
    print("\nCut-offs on order_value_inr (INR):")
    print(cutoffs.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    reporting.write_section(REPORT, "anomaly_cutoffs", reporting.to_markdown(cutoffs, decimals=2))

    # --- Task 3 (c): isolation forest on five features ---
    forest_flags, forest = anomalies.isolation_forest_flags(orders, CONTAMINATION, SEED)
    forest_scores = forest.decision_function(orders[anomalies.FOREST_FEATURES])

    results = pd.DataFrame([
        {"Method": "(a) z-score on order_value_inr", **anomalies.score(z_flags, truth)},
        {"Method": "(b) IQR rule on order_value_inr", **anomalies.score(iqr_flags, truth)},
        {"Method": f"(c) Isolation forest, contamination {CONTAMINATION}, five features",
         **anomalies.score(forest_flags, truth)},
    ])
    print("\nScored against anomaly_truth.csv:")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    reporting.write_section(REPORT, "anomaly_results", reporting.to_markdown(results, decimals=4))

    # Where the forest goes wrong: the normal orders it flags and the anomalies it misses.
    wrong = (forest_flags != truth).to_numpy()
    mistakes = orders.loc[wrong, ["order_id", *anomalies.FOREST_FEATURES]]
    mistakes.insert(0, "Mistake", np.where(truth[wrong], "Missed anomaly", "Normal order flagged"))
    mistakes["Forest score (below 0 = flagged)"] = forest_scores[wrong]
    mistakes = mistakes.sort_values(["Mistake", "order_id"]).reset_index(drop=True)
    print(f"\nIsolation forest mistakes ({len(mistakes)}):")
    print(mistakes.to_string(index=False) if len(mistakes) else "none")
    table = mistakes.assign(order_id=mistakes["order_id"].astype(str),  # an id, not a number to format
                            **{"Forest score (below 0 = flagged)": mistakes["Forest score (below 0 = flagged)"].map("{:.4f}".format)})
    reporting.write_section(REPORT, "anomaly_forest_mistakes", reporting.to_markdown(table, decimals=2))

    # --- Task 4: the isolation forest at three contamination levels ---
    X = orders[anomalies.FOREST_FEATURES]
    rows = []
    for contamination in CONTAMINATION_SWEEP:
        flags, fitted = anomalies.isolation_forest_flags(orders, contamination, SEED)
        # Same seed, so the same trees: contamination only moves the threshold, never the scores.
        assert np.array_equal(fitted.score_samples(X), forest.score_samples(X))
        rows.append({"Contamination": contamination, "Threshold (raw score)": fitted.offset_,
                     **anomalies.score(flags, truth)})
    sensitivity = pd.DataFrame(rows)
    same_as_task3 = sensitivity.loc[sensitivity["Contamination"] == CONTAMINATION].iloc[0]
    assert same_as_task3["F1"] == results.iloc[2]["F1"], "contamination 0.01 differs from task 3"
    print("\nIsolation forest at three contamination levels:")
    print(sensitivity.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    reporting.write_section(REPORT, "anomaly_sensitivity", reporting.to_markdown(sensitivity, decimals=4))

    # --- Task 4: evidence on the z-score rule's failure conditions ---
    part_a_skew = analysis.skewness_table(pd.read_csv(ORDER_PATHS[0]), cols=(VALUE,))["Skewness"].iloc[0]
    print(f"\nSkewness of {VALUE} in Part A (training set, same function): {part_a_skew:.3f}")
    conditions = zscore_conditions(orders[VALUE], truth)
    print("\nThe z-score rule with and without the known anomalies (order value, INR):")
    print(conditions.to_string(index=False))
    reporting.write_section(REPORT, "zscore_conditions",
                            f"Skewness of `{VALUE}` in Part A (training set, `src/analysis.py`): "
                            f"**{part_a_skew:.3f}**.\n\n" + reporting.to_markdown(conditions))

    print(f"\nFINAL: anomaly detection on {len(orders):,} orders, {truth.sum()} known anomalies; "
          + "; ".join(f"{r['Method'][:3]} F1 {r['F1']:.3f} ({r['Flagged']} flagged)" for _, r in results.iterrows())
          + "; forest F1 at contamination " + ", ".join(f"{r['Contamination']}: {r['F1']:.3f}" for _, r in sensitivity.iterrows())
          + "; deployed: z-score (decision D14)")


if __name__ == "__main__":
    main()
