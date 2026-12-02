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

The imputed training set (`data/train_imputed.csv`) is joined to `restaurants.csv` on
`restaurant_id`, then to `customers.csv` on `customer_id`, both as left joins. The indicator
columns `_merge_restaurant` and `_merge_customer` record whether each order found a match; the
script asserts that none is `left_only`. The customer's own city is compared with the order's
cleaned city (they agree in every row) and then dropped, so no duplicate city column remains.

### 4.1 Merge check

<!-- BEGIN generated:merge_check -->
| Indicator | both (matched) | left_only (unmatched) |
|---|---|---|
| _merge_restaurant | 9,568 | 0 |
| _merge_customer | 9,568 | 0 |
<!-- END generated:merge_check -->

### 4.2 By city and weather

<!-- BEGIN generated:city_weather_summary -->
| City | Weather | Mean delivery time (min) | Orders | Cancellation rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1,332 | 0.0593 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Delhi | clear | 51.3877 | 1,304 | 0.0521 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Hyderabad | clear | 51.4180 | 1,249 | 0.0568 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Mumbai | clear | 51.4955 | 1,502 | 0.0732 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Pune | clear | 51.6214 | 1,372 | 0.0510 |
| Pune | rain | 57.2152 | 428 | 0.0561 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
<!-- END generated:city_weather_summary -->

### 4.3 Share of late deliveries (above 60 minutes) by city

<!-- BEGIN generated:late_share -->
| City | Orders | Late (> 60 min), % |
|---|---|---|
| Bengaluru | 1,892 | 30.29 |
| Delhi | 1,862 | 30.72 |
| Hyderabad | 1,733 | 29.20 |
| Mumbai | 2,119 | 30.11 |
| Pune | 1,962 | 30.02 |
<!-- END generated:late_share -->

## 5. NumPy cross-check

The same two summaries are recomputed from three NumPy arrays (`delivery_time_min`, `city`,
`weather`) of the same imputed training set, using Boolean masks and sums along an axis, with
no loop over rows. The script asserts that both agree with the pandas tables to within 1e-6.

<!-- BEGIN generated:numpy_check -->
| City | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.68 | 57.99 | 65.62 |
| Delhi | 51.39 | 57.21 | 64.71 |
| Hyderabad | 51.42 | 56.65 | 65.84 |
| Mumbai | 51.50 | 58.15 | 64.61 |
| Pune | 51.62 | 57.22 | 67.69 |

Maximum absolute difference between NumPy and pandas: per-city late share **3.55e-15**, 5 x 3 mean-delivery matrix **1.07e-13**. Both are within the 1e-6 tolerance.
<!-- END generated:numpy_check -->

## 6. Exploratory analysis (training set only)

_Filled in Phase 6._

## 7. Data-quality dimensions

_Filled in Phase 6._

## 8. Hypothesis tests

_Filled in Phase 7._
