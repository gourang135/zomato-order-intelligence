# Part A: Data audit

How the raw orders file was cleaned, checked and split, and what the first statistical tests
show. Everything here is produced by `scripts/partA_clean_and_audit.py`.

> Each table is written by the script between hidden `BEGIN generated` and `END generated`
> markers. To change a number, re-run the script rather than editing the table. Everything
> outside the markers is analysis, written by hand.

## Summary

The raw file of 12,400 rows becomes 11,960 clean, checked orders - 400 exact duplicates and 40 impossible orders are removed, The clean orders are split 80/20 with the cancellation rate held at about 6.5 percent in both sets with (stratify=df["cancelled"]), and every fence, median and mode is learned from the training set only. Delivery time is driven mainly by distance (r = 0.797), then prep time (0.376) and weather (0.291). Rain adds about 6 minutes to the average delivery (51.52 vs 57.47 min), while the five cities show no evidence of a difference. Cash-on-delivery orders are cancelled at 13.6 percent, against 4.2 to 5.0 percent for the other payment modes.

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

**Analysis**

Each count changes exactly where its step acts.

Step 1: removes the 400 duplicate rows, and 45 missing cells that were only copies.
Step 2: removes no rows, yet the missing count rises by 240, those weather values were already missing, disguised as the text NA, and are now visible. 
Step 3: only changes types, so neither count moves. 
Step 4: removes 40 impossible orders (25 with zero items and 15 with a negative distance), which carried 3 missing cells. 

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

**Analysis** The checks run every time the script runs. If a future
change breaks one of the rules (new data with new dirt, an edit to a cleaning function, a library upgrade that reads dates differently), the script stops at that point, before it writes any data file or report.

## 3. Train/test split, outlier flags and imputation

**Training-set-only rule.** The cleaned orders are split *before* any statistic is computed.
The outlier fences, the medians and the mode below are all learned from the training set and
then applied unchanged to the test set. The test set never influences any number that a model,
a fence or an imputed value depends on, so it stays a fair stand-in for future, unseen orders.

### 3.1 Split

80 percent training and 20 percent test, seed 42, stratified on `cancelled` so the rare
cancelled orders appear at the same rate in both sets.

<!-- BEGIN generated:split -->
| Set | Rows | Share of cleaned orders | Cancellation rate |
|---|---|---|---|
| Training | 9,568 | 0.8000 | 0.0654 |
| Test | 2,392 | 0.2000 | 0.0656 |
<!-- END generated:split -->

**Analysis** The split is exactly 80/20 (9,568 and 2,392 orders), and stratification holds the cancellation rate at 0.0654 in training and 0.0656 in test. Without it, the test set's share of cancellations could drift by chance, which would make Part B's recall, precision and cost-based threshold look better or worse than they really are.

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

**Analysis** The lower fence (−589 INR) is below zero, so no order can fall below it. Order value is strongly right-skewed, and the symmetric IQR rule only does any work on the high side. Every flag therefore marks a large basket above 2,059 INR: 124
training orders (1.30 percent) and 30 test orders (1.25 percent).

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

Weather among training orders with a known value: clear 70.0%, rain 21.9%, heavy_rain 8.1%.
<!-- END generated:imputation -->

**Analysis** Medians are used for the numeric columns because a median
is not dragged by extreme values (distance has a long right tail), and the mode for weather
because a category has no middle value. This has two limitations. First, every gap in a column
receives the same value, which slightly weakens relationships measured on the imputed data. 
Second, 30 percent of orders with known weather are rainy, so roughly 3 in 10 of the 193 training 
orders filled with "clear" were probably not clear.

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

**Analysis** Every order found its restaurant and its customer, and each order's cleaned city matches its customer's city, which independently confirms the city cleaning. Weather drives delivery time far more than city does. In every city, heavy rain adds
about 13 to 16 minutes over clear weather (clear 51.39 to 51.68 min, heavy rain 64.61 to 67.69 min), while within one 
weather type the cities differ by at most about 3 minutes. The share of late deliveries (over 60 minutes) is almost flat across cities, from 29.20 to 30.72 percent. Heavy rain also roughly doubles the cancellation rate, from 5.10 to 7.32 percent in clear weather to 11.76 to 16.43 percent in heavy rain.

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

**Analysis** The NumPy recomputation matches pandas to within 1.07e-13,
which is floating-point rounding and far inside the 1e-6 tolerance. Two independent methods
giving the same numbers is strong evidence that both summaries are computed correctly.

## 6. Exploratory analysis (training set only)

Everything in this section is computed on the training set (`data/train.csv`). The test set is
not used.

### 6.1 Skewness before and after a log transform

Skewness 0 means a symmetric distribution; a positive value means a long tail to the right.
The log transform used is log(1 + x) (`np.log1p`).

<!-- BEGIN generated:skewness -->
| Column | Skewness | Skewness after log(1 + x) |
|---|---|---|
| delivery_time_min | 0.717 | -0.073 |
| order_value_inr | 10.578 | 0.674 |
<!-- END generated:skewness -->

**Analysis** Delivery time is moderately right-skewed (0.717), and the
log transform makes it almost symmetric (−0.073). Order value is extremely right-skewed (10.578)
most orders sit between a few hundred and about a thousand rupees (Q1 404, Q3 1,066), while a
small group of very large baskets reaches tens of thousands. The log brings the skewness down to
0.674 but cannot remove it, because those baskets form a separate group far to the right.

### 6.2 Features most correlated with `delivery_time_min`

Pearson correlation (r) with delivery time. Following decision D1 (`docs/decisions.md`), the
top three are taken from the order's own numeric columns plus weather turned into a severity
score (clear 0, rain 1, heavy rain 2), measured before imputation so that each correlation uses
only real, observed values. The imputed value is shown for comparison.

<!-- BEGIN generated:top3_correlations -->
| Rank | Candidate | r (before imputation) | r (imputed, for comparison) |
|---|---|---|---|
| 1 | distance_km | 0.797 | 0.782 |
| 2 | prep_time_min | 0.376 | 0.370 |
| 3 | weather_severity | 0.291 | 0.288 |
<!-- END generated:top3_correlations -->

For transparency, every candidate considered, including the joined restaurant and customer
columns (group B) and weather and time of day turned into numbers (group C):

<!-- BEGIN generated:all_correlations -->
| Candidate | Group | r (before imputation) | r (imputed, for comparison) |
|---|---|---|---|
| distance_km | A: the order's own column | 0.797 | 0.782 |
| prep_time_min | A: the order's own column | 0.376 | 0.370 |
| avg_prep_min | B: joined restaurant or customer column | 0.331 | 0.331 |
| weather_severity | C: encoded or derived column | 0.291 | 0.288 |
| is_heavy_rain | C: encoded or derived column | 0.239 | 0.237 |
| rider_load | A: the order's own column | 0.194 | 0.191 |
| is_peak_19_21 | C: encoded or derived column | 0.164 | 0.164 |
| is_rain | C: encoded or derived column | 0.129 | 0.128 |
| hour | C: encoded or derived column | 0.080 | 0.080 |
| order_value_inr | A: the order's own column | 0.021 | 0.021 |
| price_tier | B: joined restaurant or customer column | 0.018 | 0.018 |
| items | A: the order's own column | 0.015 | 0.015 |
| late_night_share | B: joined restaurant or customer column | 0.011 | 0.011 |
| rating | B: joined restaurant or customer column | 0.011 | 0.011 |
| promo_share | B: joined restaurant or customer column | -0.011 | -0.011 |
| promo_used | A: the order's own column | -0.010 | -0.010 |
| avg_order_value_inr | B: joined restaurant or customer column | 0.006 | 0.006 |
| monthly_orders | B: joined restaurant or customer column | -0.001 | -0.001 |
<!-- END generated:all_correlations -->

**Analysis** Distance is by far the strongest driver of delivery time (r = 0.797), followed by prep time (0.376) and weather severity (0.291). The restaurant's average prep time (0.331) mostly repeats what the order's own prep time
already says. Imputation weakens the correlations slightly (distance 0.797 to 0.782), which is why the ranking uses the data before imputation.

## 7. Data-quality dimensions

One row per dimension, with the concrete defect found in this dataset, how many rows it affects
and the cleaning step that fixed it. Duplicates are counted in the raw file (12,400 rows); every
other defect is counted once per order on the 12,000 unique rows. These counts describe the
cleaning of the whole file, which happens before the split; they are not used to fit anything.

<!-- BEGIN generated:data_quality -->
| Dimension | Defect found in this dataset | Rows affected | Fixed by |
|---|---|---|---|
| Accuracy | Exact duplicate rows (an order recorded twice); orders with 0 items; orders with distance -1 km | 400 duplicates; 25 zero-item; 15 negative distance | Step 1 (remove duplicates); step 4 (remove impossible values) |
| Completeness | Blank distance_km, prep_time_min or rider_load; missing weather stored as the text NA | 1,165 rows (1,200 blank cells); 240 rows with weather NA | Step 2 turns NA into a real missing value; the gaps are then filled by training-set imputation (task 4) |
| Consistency | order_ts in two formats (day-first and year-first); city in mixed case, with stray spaces or spelled Bangalore; order_value_inr stored as text (INR 1,240) | 2,400 day-first dates; 1,438 city variants; 1,200 values as text | Step 3 (dates and values); step 2 (city) |
| Timeliness | Timestamps outside 2026-01-01 00:00 to 2026-04-30 23:59, including any future date | none found, 0 rows | No fix needed; confirmed by the checks after cleaning (task 3) |
<!-- END generated:data_quality -->

**Analysis** Consistency was the largest problem by rows affected
(2,400 day-first dates, 1,438 city variants and 1,200 values stored as text), 
then completeness (1,165 rows with a blank numeric cell, plus 240 rows with weather NA). Accuracy
defects were fewer but serious, 400 duplicated orders would double-count sales and
cancellations, and 40 orders had impossible values. No timestamp falls outside the stated window.
The city count is 1,438 rather than the 1,800 cells the generator touched, because one of its
variants only changes the spelling of Bengaluru and leaves the other cities as they were.

## 8. Hypothesis tests

All four tests run on the imputed training set (`data/train_imputed.csv`, 9,568 orders) at a
significance level of 0.05. The test set is not used. One caveat applies to every weather
comparison: the 193 training orders whose missing weather was filled with "clear" (section 3.3)
sit in the clear group, although roughly 3 in 10 of them were probably rainy.

### 8.1 Normality check

Shapiro-Wilk test on a random sample of 500 orders (seed 42) from each of the clear and rain
groups. H0: the delivery times follow a normal distribution.

<!-- BEGIN generated:normality -->
| Weather group | Sample size | Shapiro-Wilk W | p-value | Looks normal (p >= 0.05)? |
|---|---|---|---|---|
| clear | 500 | 0.9658 | 2.17e-09 | no |
| rain | 500 | 0.9823 | 9.23e-06 | no |
<!-- END generated:normality -->

### 8.2 Test 1: delivery time in clear vs rain weather

Following decision D2 (`docs/decisions.md`), the two groups are compared on the full training
groups rather than on the two 500-order samples.

<!-- BEGIN generated:test1 -->
| Field | Value |
|---|---|
| H0 | Delivery times in clear and in rain weather come from the same distribution (neither group tends to be slower). |
| H1 | Delivery times in one weather group tend to be longer than in the other. |
| Test used | Mann-Whitney U test (two-sided) |
| Why this test | At least one Shapiro-Wilk sample is not normal (p < 0.05), so the t-test's assumption fails and the rank-based Mann-Whitney U test is used. |
| Orders compared (clear / rain) | 6,759 / 2,053 (full training groups) |
| Mean delivery time, min (clear / rain) | 51.52 / 57.47 |
| Median delivery time, min (clear / rain) | 49.70 / 55.50 |
| Difference in means, min (rain minus clear) | 5.95 |
| Test statistic (U) | 5,216,525.00 |
| p-value | 3.27e-65 |
| Significance level | 0.05 |
| Result | Reject H0 |

Alternative considered in decision D2: on the two 500-order samples only, mean delivery time is 51.50 (clear) vs 58.28 (rain) min, Mann-Whitney U = 89,128, p = 4.00e-15: Reject H0, the same conclusion.
<!-- END generated:test1 -->

**Analysis** Decision: reject H0 at the 0.05 level. In business terms,
deliveries in rain take longer than in clear weather, by about 6 minutes on average (51.52 vs
57.47 min), so the ETA model should account for weather and quote longer arrival times on rainy
days. Because the test uses thousands of orders, even a tiny gap would come out significant, so
the size of the gap matters more than the p-value.

### 8.3 Test 2: delivery time across the five cities

<!-- BEGIN generated:test2 -->
| Field | Value |
|---|---|
| H0 | Delivery times have the same distribution in all five cities. |
| H1 | Delivery times in at least one city tend to differ from the others. |
| Test used | Kruskal-Wallis H test |
| Why this test | The normality check in test 1 argues against ANOVA's normal-shape assumption. |
| Mean delivery time by city, min | Bengaluru 54.11; Delhi 53.73; Hyderabad 53.51; Mumbai 54.00; Pune 54.17 |
| Test statistic (H) | 2.9936 |
| p-value | 0.5589 |
| Significance level | 0.05 |
| Result | Do not reject H0 |
<!-- END generated:test2 -->

**Analysis** Decision: do not reject H0 at the 0.05 level (p =0.5589). In business terms, we found no evidence that delivery times differ between the five cities, the city averages lie within 0.66 minutes of each other (53.51 to 54.17). This does not
prove the cities are identical, but with 9,568 orders any real difference is at most small. On
this evidence the ETA needs no city-specific adjustment, and delivery performance can be compared
across cities on equal terms. A significant result would have meant that at least one city is
systematically slower or faster, calling for a city adjustment in the ETA or an operational
review in that city.

### 8.4 Test 3: payment mode and cancellation

Observed counts:

<!-- BEGIN generated:test3_observed -->
| Payment mode | Not cancelled (0) | Cancelled (1) | Cancellation rate |
|---|---|---|---|
| card | 1,841 | 96 | 0.0496 |
| cod | 1,574 | 247 | 0.1356 |
| upi | 4,653 | 245 | 0.0500 |
| wallet | 874 | 38 | 0.0417 |
<!-- END generated:test3_observed -->

Expected counts if payment mode and cancellation were independent:

<!-- BEGIN generated:test3_expected -->
| Payment mode | Not cancelled (0) | Cancelled (1) |
|---|---|---|
| card | 1,810.27 | 126.73 |
| cod | 1,701.86 | 119.14 |
| upi | 4,577.54 | 320.46 |
| wallet | 852.33 | 59.67 |
<!-- END generated:test3_expected -->

<!-- BEGIN generated:test3_result -->
| Field | Value |
|---|---|
| H0 | Payment mode and cancellation are independent (the cancellation rate is the same for every payment mode). |
| H1 | Payment mode and cancellation are associated. |
| Test used | Chi-square test of independence |
| Smallest expected count | 59.7 (at least 5, so the test is valid) |
| Degrees of freedom | 3 |
| Test statistic (chi-square) | 182.22 |
| p-value | 2.92e-39 |
| Significance level | 0.05 |
| Result | Reject H0 |
<!-- END generated:test3_result -->

**Analysis** Decision: reject H0 at the 0.05 level (p = 2.92e-39). In
business terms, cancellation rates differ by payment mode, cash-on-delivery orders are cancelled
13.6 percent of the time (247 cancelled, against 119 expected if payment mode made no
difference), compared with 4.2 to 5.0 percent for card, UPI and wallet. This association does
not prove that paying in cash causes cancellations, because COD orders may differ in other ways
that also drive cancellation (for example customers who have paid nothing up front and are less
committed, larger baskets, or certain areas). Only a controlled experiment, or a model that holds
those factors fixed, could separate the effect of the payment mode itself.

### 8.5 Test 4: 95 percent confidence interval of mean delivery time

x-bar ± 1.96 × s / √n on all 9,568 training orders.

<!-- BEGIN generated:test4_ci -->
| Field | Value |
|---|---|
| n (orders) | 9,568 |
| Sample mean x-bar, min | 53.9166 |
| Sample standard deviation s, min | 14.5575 |
| Standard error s / sqrt(n), min | 0.1488 |
| Margin 1.96 * s / sqrt(n), min | 0.2917 |
| 95% confidence interval, min | 53.6249 to 54.2083 |
<!-- END generated:test4_ci -->

**Analysis** The 95 percent confidence interval for mean delivery time
is 53.62 to 54.21 minutes. Interpretation: if we repeated this sampling many times, about 95
percent of the intervals built this way would contain the true average delivery time. It says
nothing about where individual orders fall.

**Analysis** A Type 1 error in test 1 would mean concluding that rain
changes delivery time when in reality it does not the ETA would then add time on rainy days for no reason, quoting slower deliveries than needed and possibly putting customers off ordering.

A Type 2 error would mean concluding that rain makes no difference when it really slows
deliveries rainy day ETAs would stay too optimistic, leading to more late orders and unhappy
customers.
