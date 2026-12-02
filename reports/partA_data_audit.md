# Part A: Data audit

How the raw orders file was cleaned, checked and split, and what the first statistical tests
show. Everything here is produced by `scripts/partA_clean_and_audit.py`.

> Each table is written by the script between hidden `BEGIN generated` and `END generated`
> markers. To change a number, re-run the script rather than editing the table. Everything
> outside the markers is analysis, written by hand.

## 1. Cleaning log

Row count and missing cells after each cleaning step. "Missing cells" is the total number of
missing values across `distance_km`, `prep_time_min`, `rider_load` and `weather`.

<!-- BEGIN generated:cleaning_log -->
| Step | Rows | Missing cells |
|---|---|---|
| 0. Raw file | 12,400 | 1,245 |
| 1. Remove exact duplicate rows | 12,000 | 1,200 |
| 2. Standardise strings | 12,000 | 1,440 |
| 3. Correct types | 12,000 | 1,440 |
| 4. Remove impossible values | 11,960 | 1,437 |
| Split 80/20: training set | 9,568 | 1,148 |
| Split 80/20: test set | 2,392 | 289 |
| Flag value outliers: training set (124 flagged, kept) | 9,568 | 1,148 |
| Flag value outliers: test set (30 flagged, kept) | 2,392 | 289 |
| Impute with training medians and mode: training set | 9,568 | 0 |
| Impute with training medians and mode: test set | 2,392 | 0 |
<!-- END generated:cleaning_log -->

## 2. Checks after cleaning

`check_clean_orders()` in `src/cleaning.py` runs straight after cleaning. Each rule is a plain
`assert` statement, so any broken rule stops the script with an error instead of producing
files and reports from bad data. The rules:

- every order has at least one item;
- there are no duplicate rows;
- `city` has exactly the five values Bengaluru, Mumbai, Delhi, Hyderabad and Pune;
- `distance_km` is positive wherever it is present;
- every `order_ts` was parsed, and lies between 2026-01-01 00:00 and 2026-04-30 23:59 inclusive;
- `order_value_inr` is numeric.

<!-- BEGIN generated:checks_after_cleaning -->
Result: every check passed. Cleaned row count: **11,960**.
<!-- END generated:checks_after_cleaning -->

## 3. Train/test split, outlier flags and imputation

**Training-set-only rule.** The cleaned orders are split *before* any statistic is computed.
The outlier fences, the medians and the mode below are all learned from the training set and
then applied unchanged to the test set. The test set never influences any number that a model,
a fence or an imputed value depends on, so it stays a fair stand-in for future, unseen orders.

### 3.1 Split

80 percent training and 20 percent test, seed 42, stratified on `cancelled` so the rare
cancelled orders are equally represented in both sets.

<!-- BEGIN generated:split -->
| Set | Rows | Share of cleaned orders | Cancellation rate |
|---|---|---|---|
| Training | 9,568 | 0.8000 | 0.0654 |
| Test | 2,392 | 0.2000 | 0.0656 |
<!-- END generated:split -->

### 3.2 Outlier flags for `order_value_inr`

A value is flagged (`is_value_outlier` = 1) when it lies below Q1 − 1.5 × IQR or above
Q3 + 1.5 × IQR, with Q1, Q3 and IQR computed on the training set. Flagged rows are **kept
unchanged**: they are not removed and not capped, because the very large baskets are real
orders that Part C's anomaly detection needs. `data/train.csv` and `data/test.csv` are saved at
this point, with the flag and still with their missing values (the Part B pipelines impute
inside cross-validation).

<!-- BEGIN generated:outlier_flags -->
| Statistic (training set, INR) | Value |
|---|---|
| Q1 | 404.00 |
| Q3 | 1,066.00 |
| IQR | 662.00 |
| Lower fence | -589.00 |
| Upper fence | 2,059.00 |

| Set | Rows flagged | Share flagged |
|---|---|---|
| Training | 124 | 0.0130 |
| Test | 30 | 0.0125 |
<!-- END generated:outlier_flags -->

### 3.3 Imputation

Missing values are filled with the training-set median (numeric columns) and the training-set
mode (`weather`), then a check confirms that no missing value remains in either set. The results
are saved as `data/train_imputed.csv` and `data/test_imputed.csv`.

<!-- BEGIN generated:imputation -->
| Column | Filled with | Value | Cells filled (training) | Cells filled (test) |
|---|---|---|---|---|
| distance_km | training median | 3.56 | 388 | 91 |
| prep_time_min | training median | 18.2 | 286 | 74 |
| rider_load | training median | 2.0 | 281 | 78 |
| weather | training mode | clear | 193 | 46 |
<!-- END generated:imputation -->

## 4. Delivery time and cancellations by city and weather

_Filled in Phase 5._

## 5. NumPy cross-check

_Filled in Phase 5._

## 6. Exploratory analysis (training set only)

_Filled in Phase 6._

## 7. Data-quality dimensions

_Filled in Phase 6._

## 8. Hypothesis tests

_Filled in Phase 7._
