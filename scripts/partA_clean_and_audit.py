"""Part A: clean, check and split the orders, then run the statistical audit.

Run from the repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Reads data/orders.csv. Writes data/train.csv, data/test.csv, data/train_imputed.csv,
data/test_imputed.csv and the generated tables of reports/partA_data_audit.md.
After the split, every statistic is learned from the training set only.
"""
import numpy as np
import pandas as pd

from src import analysis, cleaning, hypothesis_tests, reporting

SEED = 42
REPORT = "reports/partA_data_audit.md"
TRAIN_PATH, TEST_PATH = "data/train.csv", "data/test.csv"
TRAIN_IMPUTED_PATH, TEST_IMPUTED_PATH = "data/train_imputed.csv", "data/test_imputed.csv"
RESTAURANTS_PATH, CUSTOMERS_PATH = "data/restaurants.csv", "data/customers.csv"

np.random.seed(SEED)


def clean_and_check(log: list) -> pd.DataFrame:
    """Tasks 2 and 3: clean the raw orders step by step, then run the checks after cleaning."""
    orders = cleaning.clean_orders(cleaning.load_raw_orders(), log)
    print(f"Types after step 3: order_value_inr is {orders['order_value_inr'].dtype}, "
          f"order_ts is {orders['order_ts'].dtype}")

    cleaning.check_clean_orders(orders)  # an AssertionError stops the script here
    print("All checks after cleaning passed.")
    print(f"Cleaned row count: {len(orders):,}")
    reporting.write_section(
        REPORT, "checks_after_cleaning",
        f"Result: every check passed. Cleaned row count: **{len(orders):,}**.")
    return orders


def split_flag_impute(orders: pd.DataFrame, log: list):
    """Task 4: split 80/20, flag value outliers, impute.

    Returns the training set before and after imputation (the test set is saved to disk and
    not used again in Part A). Fences, medians and the mode are learned from training only.
    """
    # (1) Split, stratified on cancelled.
    train, test = cleaning.split_orders(orders, seed=SEED)
    cleaning.log_step(log, "Split 80/20: training set", train)
    cleaning.log_step(log, "Split 80/20: test set", test)
    split_table = pd.DataFrame({
        "Set": ["Training", "Test"],
        "Rows": [len(train), len(test)],
        "Share of cleaned orders": [len(train) / len(orders), len(test) / len(orders)],
        "Cancellation rate": [train["cancelled"].mean(), test["cancelled"].mean()],
    })
    print("\nTrain/test split (stratified on cancelled)")
    print(split_table.to_string(index=False))

    # (2) Flag order values outside the training-set IQR fences; keep the rows.
    fences = cleaning.value_fences(train)
    train, test = cleaning.flag_outliers(train, test)
    n_flag_train, n_flag_test = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
    cleaning.log_step(log, f"Flag value outliers: training set ({n_flag_train:,} flagged, kept)", train)
    cleaning.log_step(log, f"Flag value outliers: test set ({n_flag_test:,} flagged, kept)", test)
    fence_table = pd.DataFrame({"Statistic (training set, INR)": list(fences),
                                "Value": list(fences.values())})
    flag_table = pd.DataFrame({
        "Set": ["Training", "Test"],
        "Rows flagged": [n_flag_train, n_flag_test],
        "Share flagged": [n_flag_train / len(train), n_flag_test / len(test)],
    })
    print("\nIQR fences for order_value_inr (training set)")
    print(fence_table.to_string(index=False))
    print(f"Outliers flagged: training {n_flag_train:,}, test {n_flag_test:,} (all rows kept)")

    # train.csv and test.csv are saved now: with the outlier flag, and still with their gaps
    # (the Part B pipelines impute inside cross-validation).
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    # (3) Fill the gaps with training-set medians and the training-set mode.
    known_weather = train["weather"].value_counts(normalize=True)
    weather_note = ("Weather among training orders with a known value: " + ", ".join(
        f"{w} {known_weather[w]:.1%}" for w in analysis.WEATHERS) + ".")
    fill_values = cleaning.imputation_values(train)
    missing_before = {col: (int(train[col].isna().sum()), int(test[col].isna().sum()))
                      for col in fill_values}
    train_imputed, test_imputed = cleaning.impute_train_test(train, test)
    cleaning.log_step(log, "Impute with training medians and mode: training set", train_imputed)
    cleaning.log_step(log, "Impute with training medians and mode: test set", test_imputed)
    impute_table = pd.DataFrame({
        "Column": list(fill_values),
        "Filled with": ["training median"] * len(cleaning.MEDIAN_COLS)
                       + ["training mode"] * len(cleaning.MODE_COLS),
        "Value": [str(v) for v in fill_values.values()],
        "Cells filled (training)": [missing_before[col][0] for col in fill_values],
        "Cells filled (test)": [missing_before[col][1] for col in fill_values],
    })
    print("\nImputation values (training set only)")
    print(impute_table.to_string(index=False))
    print(weather_note)
    print(f"Missing values after imputation: training {int(train_imputed.isna().sum().sum())}, "
          f"test {int(test_imputed.isna().sum().sum())}")

    train_imputed.to_csv(TRAIN_IMPUTED_PATH, index=False)
    test_imputed.to_csv(TEST_IMPUTED_PATH, index=False)
    print(f"Saved {TRAIN_PATH}, {TEST_PATH}, {TRAIN_IMPUTED_PATH}, {TEST_IMPUTED_PATH}")

    reporting.write_section(REPORT, "split", reporting.to_markdown(split_table))
    reporting.write_section(
        REPORT, "outlier_flags",
        reporting.to_markdown(fence_table, decimals=2) + "\n\n" + reporting.to_markdown(flag_table))
    reporting.write_section(REPORT, "imputation",
                            reporting.to_markdown(impute_table) + "\n\n" + weather_note)
    return train, train_imputed


def merge_and_summarise(train_imputed: pd.DataFrame, restaurants: pd.DataFrame,
                        customers: pd.DataFrame):
    """Task 5: join the imputed training orders to restaurants and customers, then summarise."""
    merged = analysis.merge_with_lookups(train_imputed, restaurants, customers)

    merge_table = pd.DataFrame([
        {"Indicator": col,
         "both (matched)": int((merged[col] == "both").sum()),
         "left_only (unmatched)": int((merged[col] == "left_only").sum())}
        for col in ["_merge_restaurant", "_merge_customer"]
    ])
    print("\nMerge check (left joins on the imputed training set)")
    print(merge_table.to_string(index=False))
    print(f"Merged table: {merged.shape[0]:,} rows, {merged.shape[1]} columns; "
          "order city matches customer city in every row")

    summary = analysis.city_weather_summary(merged)
    late = analysis.late_share_by_city(merged)
    late_table = pd.DataFrame({
        "City": analysis.CITIES,
        "Orders": merged["city"].value_counts().reindex(analysis.CITIES).to_numpy(),
        f"Late (> {analysis.LATE_MIN} min), %": late.to_numpy(),
    })
    print("\nMean delivery time, orders and cancellation rate by city and weather (pandas)")
    print(summary.to_string(index=False))
    print(f"\nShare of orders with delivery_time_min above {analysis.LATE_MIN} (pandas)")
    print(late_table.to_string(index=False))

    summary_out = summary.rename(columns={
        "city": "City", "weather": "Weather", "mean_delivery_min": "Mean delivery time (min)",
        "orders": "Orders", "cancellation_rate": "Cancellation rate"})
    reporting.write_section(REPORT, "merge_check", reporting.to_markdown(merge_table))
    reporting.write_section(REPORT, "city_weather_summary", reporting.to_markdown(summary_out))
    reporting.write_section(REPORT, "late_share", reporting.to_markdown(late_table, decimals=2))
    return summary, late


def numpy_cross_check(train_imputed: pd.DataFrame, summary: pd.DataFrame,
                      late: pd.Series) -> None:
    """Task 6: recompute both task 5 tables with NumPy and check they agree within 1e-6."""
    delivery = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    city = train_imputed["city"].to_numpy(dtype=str)
    weather = train_imputed["weather"].to_numpy(dtype=str)

    np_late = analysis.numpy_late_share(delivery, city)
    np_matrix = analysis.numpy_mean_matrix(delivery, city, weather)

    pd_matrix = (summary.pivot(index="city", columns="weather", values="mean_delivery_min")
                 .reindex(index=analysis.CITIES, columns=analysis.WEATHERS).to_numpy())
    diff_late = float(np.abs(np_late - late.to_numpy()).max())
    diff_matrix = float(np.abs(np_matrix - pd_matrix).max())
    assert diff_late <= 1e-6, f"late-share tables disagree by {diff_late}"
    assert diff_matrix <= 1e-6, f"mean-delivery matrices disagree by {diff_matrix}"

    matrix_table = pd.DataFrame(np_matrix, columns=analysis.WEATHERS)
    matrix_table.insert(0, "City", analysis.CITIES)
    print("\n5 x 3 matrix of mean delivery time, city by weather (NumPy)")
    print(matrix_table.round(2).to_string(index=False))
    print(f"NumPy vs pandas, maximum absolute difference: late share {diff_late:.2e}, "
          f"mean-delivery matrix {diff_matrix:.2e} (both within 1e-6)")

    reporting.write_section(
        REPORT, "numpy_check",
        reporting.to_markdown(matrix_table, decimals=2)
        + f"\n\nMaximum absolute difference between NumPy and pandas: per-city late share "
          f"**{diff_late:.2e}**, 5 x 3 mean-delivery matrix **{diff_matrix:.2e}**. "
          "Both are within the 1e-6 tolerance.")


def explore_training_set(train: pd.DataFrame, train_imputed: pd.DataFrame,
                         restaurants: pd.DataFrame, customers: pd.DataFrame) -> None:
    """Task 7: skewness, correlations with delivery time, and the data-quality table.

    Skewness and correlations use the training set only (decision D1: before imputation).
    """
    # (1) Skewness before and after a log transform.
    skew = analysis.skewness_table(train)
    print("\nSkewness (training set)")
    print(skew.to_string(index=False))

    # (2) Correlation of every candidate with delivery time, before and after imputation.
    before = analysis.correlations_with_delivery(
        analysis.add_encoded_columns(analysis.merge_with_lookups(train, restaurants, customers)))
    after = analysis.correlations_with_delivery(
        analysis.add_encoded_columns(analysis.merge_with_lookups(train_imputed, restaurants, customers)))
    corr = before.merge(after[["Candidate", "r"]], on="Candidate",
                        suffixes=(" (before imputation)", " (imputed, for comparison)"))
    top3 = corr[corr["Candidate"].isin(analysis.TOP3_CANDIDATES)].head(3).reset_index(drop=True)
    top3.insert(0, "Rank", [1, 2, 3])
    print("\nTop 3 features most correlated with delivery_time_min (decision D1: order columns "
          "plus weather severity, before imputation)")
    print(top3[["Rank", "Candidate", "r (before imputation)"]].to_string(index=False))
    print("\nAll candidates")
    print(corr.round(3).to_string(index=False))

    # (3) Data-quality dimensions, counted on the raw file.
    quality = cleaning.data_quality_table(cleaning.load_raw_orders())
    print("\nData-quality dimensions")
    print(quality[["Dimension", "Rows affected"]].to_string(index=False))

    reporting.write_section(REPORT, "skewness", reporting.to_markdown(skew, decimals=3))
    reporting.write_section(
        REPORT, "top3_correlations",
        reporting.to_markdown(top3[["Rank", "Candidate", "r (before imputation)",
                                    "r (imputed, for comparison)"]], decimals=3))
    reporting.write_section(REPORT, "all_correlations", reporting.to_markdown(corr, decimals=3))
    reporting.write_section(REPORT, "data_quality", reporting.to_markdown(quality))


def run_hypothesis_tests(train_imputed: pd.DataFrame) -> None:
    """Task 8: the four hypothesis tests on the imputed training set (significance level 0.05)."""
    tests = hypothesis_tests
    normality, both_normal = tests.normality_check(train_imputed, seed=SEED)
    test1 = tests.compare_clear_rain(train_imputed, both_normal)
    test1_alternative = tests.clear_rain_on_samples(train_imputed, seed=SEED)
    test2 = tests.compare_cities(train_imputed, both_normal)
    observed, expected, test3 = tests.payment_vs_cancellation(train_imputed)
    ci = tests.mean_confidence_interval(train_imputed["delivery_time_min"])

    print("\nNormality check: Shapiro-Wilk on 500 random orders per weather group")
    print(normality.to_string(index=False))
    for title, table in [("Test 1: clear vs rain", test1), ("Test 2: five cities", test2),
                         ("Test 3: payment mode vs cancelled", test3),
                         ("Test 4: 95% confidence interval of mean delivery_time_min", ci)]:
        print(f"\n{title}")
        print(table.to_string(index=False))
    print("\n" + test1_alternative)
    print("\nTest 3 observed counts")
    print(observed.to_string(index=False))
    print("Test 3 expected counts if independent")
    print(expected.round(2).to_string(index=False))

    reporting.write_section(REPORT, "normality", reporting.to_markdown(normality))
    reporting.write_section(REPORT, "test1",
                            reporting.to_markdown(test1) + "\n\n" + test1_alternative)
    reporting.write_section(REPORT, "test2", reporting.to_markdown(test2))
    reporting.write_section(REPORT, "test3_observed", reporting.to_markdown(observed))
    reporting.write_section(REPORT, "test3_expected", reporting.to_markdown(expected, decimals=2))
    reporting.write_section(REPORT, "test3_result", reporting.to_markdown(test3))
    reporting.write_section(REPORT, "test4_ci", reporting.to_markdown(ci))


def main() -> None:
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    customers = pd.read_csv(CUSTOMERS_PATH)

    log = []
    orders = clean_and_check(log)                                # tasks 2 and 3
    train, train_imputed = split_flag_impute(orders, log)        # task 4
    summary, late = merge_and_summarise(train_imputed, restaurants, customers)  # task 5
    numpy_cross_check(train_imputed, summary, late)              # task 6
    explore_training_set(train, train_imputed, restaurants, customers)          # task 7
    run_hypothesis_tests(train_imputed)                          # task 8

    log_table = pd.DataFrame(log)
    print("\nCleaning log")
    print(log_table.to_string(index=False))
    reporting.write_section(REPORT, "cleaning_log", reporting.to_markdown(log_table))


if __name__ == "__main__":
    main()
