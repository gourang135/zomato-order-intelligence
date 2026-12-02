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
<!-- END generated:cleaning_log -->

## 2. Checks after cleaning

_Filled in Phase 3._

## 3. Train/test split, outlier flags and imputation

_Filled in Phase 4._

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
