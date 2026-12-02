"""Part A: clean, check and split the orders, then run the statistical audit.

Run from the repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Reads data/orders.csv. Writes data/train.csv, data/test.csv, data/train_imputed.csv,
data/test_imputed.csv and the generated tables of reports/partA_data_audit.md.
After the split, every statistic is learned from the training set only.
"""
import numpy as np
import pandas as pd

from src import cleaning, reporting

SEED = 42
REPORT = "reports/partA_data_audit.md"
TRAIN_PATH, TEST_PATH = "data/train.csv", "data/test.csv"
TRAIN_IMPUTED_PATH, TEST_IMPUTED_PATH = "data/train_imputed.csv", "data/test_imputed.csv"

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


def split_flag_impute(orders: pd.DataFrame, log: list) -> pd.DataFrame:
    """Task 4: split 80/20, flag value outliers, impute. Returns the imputed training set.

    Fences, medians and the mode are all learned from the training set only.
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
    print(f"Missing values after imputation: training {int(train_imputed.isna().sum().sum())}, "
          f"test {int(test_imputed.isna().sum().sum())}")

    train_imputed.to_csv(TRAIN_IMPUTED_PATH, index=False)
    test_imputed.to_csv(TEST_IMPUTED_PATH, index=False)
    print(f"Saved {TRAIN_PATH}, {TEST_PATH}, {TRAIN_IMPUTED_PATH}, {TEST_IMPUTED_PATH}")

    reporting.write_section(REPORT, "split", reporting.to_markdown(split_table))
    reporting.write_section(
        REPORT, "outlier_flags",
        reporting.to_markdown(fence_table, decimals=2) + "\n\n" + reporting.to_markdown(flag_table))
    reporting.write_section(REPORT, "imputation", reporting.to_markdown(impute_table))
    return train_imputed


def main() -> None:
    log = []
    orders = clean_and_check(log)
    train_imputed = split_flag_impute(orders, log)

    log_table = pd.DataFrame(log)
    print("\nCleaning log")
    print(log_table.to_string(index=False))
    reporting.write_section(REPORT, "cleaning_log", reporting.to_markdown(log_table))


if __name__ == "__main__":
    main()
