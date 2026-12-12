# Part C: Customer intelligence

Who the customers are (segmentation), which orders look abnormal (anomaly detection) and what to
recommend (collaborative filtering). Sections 1 and 2 are produced by `scripts/partC_segmentation.py`.

> Each table is written by a script between hidden `BEGIN generated` and `END generated` markers. To
> change a number, re-run the script rather than editing the table. Everything outside the markers is
> analysis, written by hand.

## 1. Customer segmentation (task 1)

### 1.1 Data and standardisation

All 1,800 customers in `data/customers.csv`, none with a missing value. There is no training and test
split: segmentation has no target to predict. The four behavioural columns are on very different
scales (order value in hundreds of rupees, the two shares between 0 and 1), so each is standardised
with `StandardScaler`: z = (value − mean) / standard deviation. After that, each column counts equally
in a distance.

<!-- BEGIN generated:scaling -->
| Feature | Mean | Standard deviation | Mean after scaling | SD after scaling |
|---|---|---|---|---|
| monthly_orders | 5.489 | 2.901 | 0.000 | 1.000 |
| avg_order_value_inr | 397.929 | 142.964 | 0.000 | 1.000 |
| promo_share | 0.231 | 0.171 | 0.000 | 1.000 |
| late_night_share | 0.134 | 0.138 | 0.000 | 1.000 |
<!-- END generated:scaling -->

### 1.2 K-Means for K = 2 to 7

`KMeans(n_clusters=K, n_init=10, random_state=42)` on the standardised columns. For each K:

- **WCSS** (within-cluster sum of squares): the squared distance of every customer to the centre of
  its own cluster, summed. Lower means tighter clusters, but it always falls as K grows. The script
  computes it by hand and checks it against scikit-learn's `inertia_`.
- **Dunn index**, computed from its definition over all 1,800 × 1,799 / 2 pairs of customers: the
  smallest distance between two customers in different clusters, divided by the largest distance
  between two customers in the same cluster. Higher is better: clusters far apart and compact.

<!-- BEGIN generated:k_sweep -->
| K | WCSS | WCSS drop from K-1 | Drop (% of WCSS at K-1) | Smallest cluster | Min distance between clusters | Max distance within a cluster | Dunn index |
|---|---|---|---|---|---|---|---|
| 2 | 3,587.0425 |  |  | 842 | 1.0276 | 5.9042 | 0.1740 |
| 3 | 900.6426 | 2,686.3999 | 74.8918 | 338 | 1.0276 | 3.0750 | 0.3342 |
| 4 | 811.7905 | 88.8521 | 9.8654 | 338 | 0.0333 | 3.0750 | 0.0108 |
| 5 | 741.7513 | 70.0392 | 8.6277 | 296 | 0.0333 | 2.4213 | 0.0138 |
| 6 | 702.1487 | 39.6027 | 5.3391 | 235 | 0.0682 | 2.4213 | 0.0282 |
| 7 | 667.2131 | 34.9356 | 4.9755 | 171 | 0.0682 | 2.4213 | 0.0282 |
<!-- END generated:k_sweep -->

### 1.3 Reading the elbow and choosing K

**Decision D13: K = 3** (`docs/decisions.md`). Sections 2 and later use the three-segment model.

**Analysis (draft, to rewrite in your own words)** WCSS always falls as K grows, so the question is how
much each extra cluster buys. Going from two clusters to three removes 74.9% of the WCSS; every cluster
after that removes 10% or less (9.9, 8.6, 5.3 and 5.0%). The curve bends sharply at K = 3: that is the
elbow. The Dunn index agrees. It is highest at K = 3 (0.334, about twice the 0.174 at K = 2). At K = 4 it
falls to 0.011: the closest customers in different clusters are then only 0.033 apart, against 1.028 at
K = 3, so the fourth cluster cuts through an existing group instead of separating a new one. Both
columns point to three segments.

## 2. Segment profiles and dimensionality reduction (task 2)

### 2.1 Segment profiles

The three-segment K-Means model of decision D13. Segments are numbered from the largest to the
smallest. Each mean is on the original scale (orders per month, rupees, shares between 0 and 1); the
means over all 1,800 customers are in section 1.1, for comparison.

<!-- BEGIN generated:profiles -->
| Segment | Business name | Customers | Share of customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Action |
|---|---|---|---|---|---|---|---|---|
| 1 | Occasional budget diners | 842 | 0.468 | 3.063 | 280.618 | 0.101 | 0.054 | Marketing: a free-delivery voucher for a second order within 7 days, to lift ordering above about 3 times a month |
| 2 | Promo-driven regulars | 620 | 0.344 | 9.008 | 421.314 | 0.451 | 0.097 | Marketing: offer a paid monthly membership (free delivery, a small fixed discount) in place of one-off coupons, to keep their frequency while cutting promo spend |
| 3 | Late-night premium spenders | 338 | 0.188 | 5.076 | 647.268 | 0.150 | 0.402 | Operations: put extra riders on the late-night shift and feature premium restaurants that stay open late; no discounts, as they rarely use promos |
<!-- END generated:profiles -->

**Names and actions (draft, to rewrite in your own words)** Each name comes from the columns where a
segment stands furthest from the average customer (5.5 orders a month, INR 398, promo share 0.23,
late-night share 0.13).

- **1. Occasional budget diners**, the largest group (47%): the fewest orders (3.1 a month), the
  smallest baskets (INR 281), and rarely promos or late nights. The opportunity is frequency, so the
  action is a nudge towards a second order.
- **2. Promo-driven regulars** (34%): the most frequent (9.0 orders a month), with 45% of orders on a
  promo, about twice the average. Their orders depend on discounts, so the action keeps them ordering
  while replacing coupons with a cheaper, predictable membership.
- **3. Late-night premium spenders**, the smallest group (19%): the largest baskets (INR 647) and 40% of
  orders late at night, three times the average, with few promos. They pay for convenience, so the
  action is service at night, not discounts.

### 2.2 PCA on the four standardised features

`PCA()` fitted on the same standardised columns as K-Means (all 1,800 customers), keeping all four
components. Each component is a new axis: a weighted mix of the four features, chosen so that the first
carries as much of the customers' spread (variance) as possible, the second as much of the rest, and so
on. The script checks that the ratios sum to 1 within 1e-6.

<!-- BEGIN generated:pca_variance -->
| Component | Explained-variance ratio | Cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |
| Total | 1.0000 |  |

Components needed to keep 95% of the variance: **3**.
<!-- END generated:pca_variance -->

The loadings are the weights of each standardised feature in each component (a customer's coordinate
on a component is the sum of feature × weight, after subtracting the mean).

<!-- BEGIN generated:pca_loadings -->
| Feature | PC1 | PC2 | PC3 | PC4 |
|---|---|---|---|---|
| monthly_orders | 0.551 | -0.417 | 0.722 | -0.041 |
| avg_order_value_inr | 0.551 | 0.427 | -0.133 | 0.705 |
| promo_share | 0.482 | -0.520 | -0.679 | -0.190 |
| late_night_share | 0.402 | 0.611 | 0.008 | -0.682 |
<!-- END generated:pca_loadings -->

The centre of each segment is its K-Means centroid (the mean of its standardised customers; the script
checks this), projected onto the first two components.

<!-- BEGIN generated:pca_centroids -->
| Segment | Business name | Customers | PC1 | PC2 |
|---|---|---|---|---|
| 1 | Occasional budget diners | 842 | -1.5106 | 0.0398 |
| 2 | Promo-driven regulars | 620 | 1.2697 | -1.2700 |
| 3 | Late-night premium spenders | 338 | 1.4340 | 2.2305 |
<!-- END generated:pca_centroids -->

**Analysis (draft, to rewrite in your own words)** PC1 gives every feature a positive weight (0.40 to
0.55), so it measures overall activity: segment 1, below average on everything, sits at −1.51, and the
two other segments at +1.27 and +1.43. PC2 sets basket size and late-night ordering (+0.43, +0.61)
against order frequency and promo use (−0.42, −0.52), so it splits the two active segments: the
late-night premium spenders at +2.23, the promo-driven regulars at −1.27. On this map the three centres
are far apart, which agrees with the clear gaps behind decision D13.

**Limitation of PCA for these data** With only four features, PCA does not reduce much here: we
need three of the four components to keep 95% of the variance, and the two-dimensional map keeps
only 93.9%. Most of the 6.1% that the map loses is in PC3, where monthly orders have a weight
of +0.72 and promo share has −0.68, so a customer who orders often and rarely uses promos may
look close on the map to a customer who orders less often and uses many promos.

## 3. Anomaly detection (task 3)

Sections 3 and 4 are produced by `scripts/partC_anomalies.py`.

### 3.1 Data

The cleaned orders of Part A, training and test sets together. There is no split: the detectors are
unsupervised, so they use every order. `data/anomaly_truth.csv` lists the orders that really are
abnormal; it only scores the flags and never sets a rule. Every missing numeric value is filled with
its column's median over all the orders (order value and items have no gaps).

<!-- BEGIN generated:anomaly_imputation -->
| Column | Missing values | Filled with (median) |
|---|---|---|
| distance_km | 479 | 3.55 |
| prep_time_min | 360 | 18.20 |
| rider_load | 359 | 2.00 |
<!-- END generated:anomaly_imputation -->

The known anomalies against the normal orders (order value in INR):

<!-- BEGIN generated:anomaly_baskets -->
| Orders | Count | Items (min) | Items (max) | Order value (min) | Order value (median) | Order value (max) |
|---|---|---|---|---|---|---|
| Known anomalies | 120 | 25 | 39 | 14,264 | 26,608 | 39,937 |
| Normal orders | 11,840 | 1 | 6 | 60 | 704 | 2,738 |
<!-- END generated:anomaly_baskets -->

### 3.2 Two rules on order value

- **(a) z-score:** z = (value − mean) / standard deviation, over all orders; flag |z| > 3. The script
  uses the population standard deviation and checks that the sample one flags the same orders.
- **(b) IQR rule:** flag a value below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR, where Q1 and Q3 are the
  25th and 75th percentiles and IQR = Q3 − Q1.

<!-- BEGIN generated:anomaly_cutoffs -->
| Method | Centre | Centre (INR) | Spread | Spread (INR) | Lower cut-off | Upper cut-off |
|---|---|---|---|---|---|---|
| (a) z-score, |z| > 3 | Mean | 1,019.23 | Standard deviation | 2,721.37 | -7,144.89 | 9,183.34 |
| (b) IQR rule, 1.5 x IQR | Median | 710.00 | IQR (Q3 - Q1) | 659.00 | -583.50 | 2,052.50 |
<!-- END generated:anomaly_cutoffs -->

### 3.3 Results against `anomaly_truth.csv`

Precision = true positives / flagged (how many flags are right); recall = true positives / 120 (how
many anomalies are caught); F1 = their harmonic mean. The script computes each by hand and checks it
against scikit-learn.

<!-- BEGIN generated:anomaly_results -->
| Method | Flagged | True positives | False positives | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| (a) z-score on order_value_inr | 120 | 120 | 0 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 36 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation forest, contamination 0.01, five features | 120 | 117 | 3 | 0.9750 | 0.9750 | 0.9750 |
<!-- END generated:anomaly_results -->

**(c) Isolation forest.** `IsolationForest(contamination=0.01, random_state=42)` with its other
settings at their defaults (100 trees, each grown on 256 orders drawn at random), on `items`,
`order_value_inr`, `distance_km`, `prep_time_min` and `rider_load`. Each tree splits on a random feature
at a random cut point; an order unlike the rest is cut off in few splits. Contamination 0.01 sets the
threshold so that 1 percent of the orders are flagged. Trees split one feature at a time, so the
features are not scaled.

The forest's mistakes, with the forest's score (the further below 0, the more abnormal):

<!-- BEGIN generated:anomaly_forest_mistakes -->
| Mistake | order_id | items | order_value_inr | distance_km | prep_time_min | rider_load | Forest score (below 0 = flagged) |
|---|---|---|---|---|---|---|---|
| Missed anomaly | 100333 | 26 | 14,790.00 | 3.05 | 17.60 | 1.00 | 0.0085 |
| Missed anomaly | 106607 | 26 | 15,471.00 | 8.17 | 19.40 | 2.00 | 0.0094 |
| Missed anomaly | 110687 | 31 | 14,651.00 | 2.22 | 22.80 | 2.00 | 0.0067 |
| Normal order flagged | 100205 | 1 | 169.00 | 17.69 | 32.00 | 0.00 | -0.0140 |
| Normal order flagged | 101896 | 1 | 212.00 | 15.54 | 31.70 | 0.00 | -0.0008 |
| Normal order flagged | 108013 | 5 | 1,124.00 | 18.00 | 31.80 | 7.00 | -0.0494 |
<!-- END generated:anomaly_forest_mistakes -->

**Analysis (draft, to rewrite in your own words)** The z-score rule is perfect: its cut-off (INR 9,183)
falls in the empty gap between the most expensive normal order (INR 2,738) and the cheapest anomaly
(INR 14,264). The IQR rule also catches all 120, but its cut-off (INR 2,052.5) lies inside the normal
orders' long tail, so it flags 36 normal orders too (precision 0.769). The isolation forest must flag
exactly 1 percent of the orders (120). It spends 3 flags on normal orders that are unusual in their
delivery, not their basket (15.5 to 18 km away with about 32 minutes of preparation; one also has a rider
already carrying 7 orders), so 3 anomalies with scores just above its threshold are left out. A caveat on all
three: these anomalies are easy. Every one has 25 or more items and every normal order has 6 or fewer,
so the single rule "items > 6" would also be perfect. Real abnormal orders are rarely this well
separated.

## 4. Sensitivity and limits (task 4)

### 4.1 The isolation forest at three contamination levels

The same forest (same seed, so the same trees and the same scores; the script checks this) with three
thresholds. Contamination is the share of orders flagged, so it is a guess of how many anomalies there
are: 0.005, 0.01 and 0.02 of 11,960 orders are about 60, 120 and 239.

<!-- BEGIN generated:anomaly_sensitivity -->
| Contamination | Threshold (raw score) | Flagged | True positives | False positives | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 0.0050 | -0.7081 | 60 | 60 | 0 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | -0.6574 | 120 | 117 | 3 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | -0.5842 | 240 | 120 | 120 | 0.5000 | 1.0000 | 0.6667 |
<!-- END generated:anomaly_sensitivity -->

### 4.2 When does the z-score rule fail?

The z-score rule measures distance from the mean in standard deviations. Two conditions break it:

- **Strong skew.** With a long right tail, ordinary large values sit many standard deviations above the
  mean, so a cut-off at 3 SD flags normal orders.
- **Masking.** Many extreme values pull the mean up and inflate the standard deviation. The cut-off
  rises with them, and extreme values can end up below it, unflagged.

The evidence for these data: Part A's skewness, and the rule computed on all orders next to the same
rule computed on the normal orders alone.

<!-- BEGIN generated:zscore_conditions -->
Skewness of `order_value_inr` in Part A (training set, `src/analysis.py`): **10.578**.

| Measure | All orders (what the rule sees) | Normal orders only (anomalies removed with the truth file) |
|---|---|---|
| Skewness | 10.457 | 0.585 |
| Mean | 1,019.23 | 758.64 |
| Standard deviation | 2,721.37 | 432.48 |
| Upper cut-off (mean + 3 SD) | 9,183.34 | 2,056.08 |
| Normal orders above the cut-off | 0 | 34 |
| Anomalies at or below the cut-off (missed) | 0 | 0 |
| z of the largest normal order | 0.63 | 4.58 |
| z of the smallest anomaly | 4.87 | 31.23 |
<!-- END generated:zscore_conditions -->

### 4.3 Which method to deploy

**Decision D14: the z-score rule** (`docs/decisions.md`).

**Deployment and the limits of the z-score rule** I would deploy the z-score rule. It flags all 120
anomalies with no false alarms (F1 1.000), ahead of the isolation forest (0.975) and the IQR rule
(0.870). Unlike the forest, it needs no guess of the anomaly share; with a wrong guess (0.005 or
0.02), the forest drops to F1 0.667. A z-score rule fails on strongly skewed data, where normal
large values pass 3 SD, and under masking, where many extreme values raise the mean and SD until
anomalies fall below the cut-off. Both risks exist here: the skew is 10.578 (Part A), and giant
baskets raise the SD about six times (432 to 2,721). Still, no anomaly is masked, because even the
smallest has z = 4.87.

## 5. Restaurant recommendation: item-based collaborative filtering (task 5)

Section 5 is produced by `scripts/partC_recommender.py`. The ratings come from `data/interactions.csv`,
a separate rating panel: its `user_id` is not the `customer_id` of `customers.csv`.

### 5.1 Sparsity

Sparsity = 1 − ratings / (users × restaurants): the share of the user × restaurant matrix that is empty.

<!-- BEGIN generated:cf_sparsity -->
| Matrix rows counted | Users | Restaurants | Cells | Ratings | Sparsity |
|---|---|---|---|---|---|
| Users who rated at least once | 2,996 | 80 | 239,680 | 19,694 | 0.9178 |
| All 3,000 user ids of the panel | 3,000 | 80 | 240,000 | 19,694 | 0.9179 |
<!-- END generated:cf_sparsity -->

<!-- BEGIN generated:cf_per_user -->
| Ratings per user | Value |
|---|---|
| Minimum | 1 |
| Median | 6 |
| Mean | 6.57 |
| Maximum | 17 |
| Users with 3 or fewer ratings | 296 |
<!-- END generated:cf_per_user -->

### 5.2 Training and test ratings

`train_test_split(test_size=0.2, random_state=42)` on the rows of `interactions.csv`: 20 percent of the
ratings are held out at random. Everything in 5.2 to 5.4 is fitted on the training ratings only.

<!-- BEGIN generated:cf_split -->
| Set | Ratings | Users | Restaurants | Mean rating |
|---|---|---|---|---|
| Training (80%) | 15,755 | 2,991 | 80 | 2.9384 |
| Test (20%) | 3,939 | 2,170 | 80 | 2.9223 |

Test ratings whose user has no training rating: **10**. Test ratings whose restaurant has no training rating: **0**.
<!-- END generated:cf_split -->

### 5.3 User means and item-item similarity

Each user's mean is taken over that user's training ratings. Every training rating is centred on it
(rating − user mean), so a harsh rater's 3 and a generous rater's 5 can both read as "above my usual".
The centred ratings fill a users × restaurants matrix in which an unrated cell counts as 0. The
similarity of two restaurants is the cosine of the angle between their two columns: the dot product
divided by the product of the columns' lengths. It runs from −1 (rated in opposite ways) to +1 (rated in
the same way). The script computes it by hand and checks it against scikit-learn's
`cosine_similarity`.

<!-- BEGIN generated:cf_fitted -->
| Quantity | Value |
|---|---|
| Global training mean rating | 2.9384 |
| Users with a training mean | 2,991 |
| Centred matrix (users x restaurants) | 2,991 x 80 |
| Training ratings that centre to exactly 0 (rating equals the user's mean) | 1,045 |
| Restaurant pairs (off the diagonal) | 6,320 |
| Pairs with positive similarity | 2,204 (34.9%) |
| Similarity: minimum / median / maximum | -0.1081 / -0.0221 / 0.0996 |
| Users who rated both restaurants of a pair: minimum / median / maximum | 2 / 13 / 28 |
<!-- END generated:cf_fitted -->

As an illustration, the restaurants most similar to restaurant 1:

<!-- BEGIN generated:cf_example -->
| Restaurant | Similarity to restaurant 1 |
|---|---|
| 28 | 0.0749 |
| 51 | 0.0650 |
| 17 | 0.0540 |
| 47 | 0.0489 |
| 41 | 0.0452 |
<!-- END generated:cf_example -->

### 5.4 Prediction rule and test RMSE

**The neighbour rule.** To predict user u's rating of restaurant i (`predict` in `src/recommender.py`):

1. If u has no training rating, predict the global training mean.
2. Take the restaurants u rated in the training data whose similarity to i is above 0. Keep the (at
   most) 10 with the highest similarity; equal similarities go to the smaller `restaurant_id`.
3. If none is left, predict u's mean.
4. Otherwise predict u's mean + Σ (similarity × u's centred rating) / Σ |similarity| over those
   neighbours.

Both predictors are fitted on the training ratings only and scored on the 3,939 held-out ratings. RMSE
is the square root of the mean squared error, in rating points (lower is better).

<!-- BEGIN generated:cf_rmse -->
| Predictor | Test RMSE | Change against (i) |
|---|---|---|
| (i) Global mean: the training mean for every rating | 1.1751 | +0.0% |
| (ii) Item-based collaborative filtering | 1.0055 | -14.4% |
| For comparison, not asked: the user's training mean (global mean if none) | 1.3102 | +11.5% |
<!-- END generated:cf_rmse -->

<!-- BEGIN generated:cf_rules -->
| How the prediction was made | Test ratings | Share |
|---|---|---|
| Global training mean (user has no training rating) | 10 | 0.0025 |
| User's mean (no rated restaurant with positive similarity) | 573 | 0.1455 |
| Weighted neighbours (1 to 10) | 3,356 | 0.8520 |

Neighbours used when there were any: median **2**, maximum **8** (the cap is 10).
<!-- END generated:cf_rules -->

<!-- BEGIN generated:cf_density -->
| Training ratings per | Minimum | Median | Maximum |
|---|---|---|---|
| User (a row of the matrix) | 1 | 5.0 | 15 |
| Restaurant (a column of the matrix) | 168 | 195.5 | 226 |
<!-- END generated:cf_density -->

**Analysis (draft, to rewrite in your own words)** The item-based predictor has the lower error: RMSE
1.0055 against 1.1751 for the global mean, 14.4 percent less. The global mean gives every user the same
guess, 2.94; the item-based rule moves each guess towards the user's own ratings of similar
restaurants. Sparsity decides how far that can go. With 91.8 percent of the matrix empty, a user has a
median of only 5 training ratings, and two restaurants share a median of only 13 raters, so the
similarities are weak (at most 0.10). Even so, 85.2 percent of the test ratings found at least one rated
restaurant with a positive similarity, so most predictions use the user's taste. The rest fall back on
the user's mean, which alone does worse than the global mean (1.3102): five ratings are too few to
judge a user on their own.

### 5.5 Top-5 recommendations for users 1, 2 and 3

For the lists, the user means and the similarities are fitted again on **all** the ratings in
`interactions.csv`, so the held-out ratings now count as known. A restaurant the user rated anywhere in
the file is left out. The rest are ranked by predicted rating, compared after rounding to 6 decimals,
with equal predictions going to the smaller `restaurant_id`. The script checks that no listed
restaurant was already rated, and that the lists match the brief's reference run.

<!-- BEGIN generated:cf_users -->
| User | Ratings in interactions.csv | User's mean | Already rated, excluded (restaurant: rating) | Candidates | Candidates tied with rank 5 | Top 5 |
|---|---|---|---|---|---|---|
| 1 | 7 | 2.1429 | 18: 2, 33: 2, 39: 2, 45: 2, 67: 2, 75: 2, 77: 3 | 73 | 1 | 71, 58, 56, 46, 6 |
| 2 | 6 | 3.0000 | 6: 4, 7: 2, 12: 3, 23: 2, 33: 5, 39: 2 | 74 | 1 | 42, 68, 10, 8, 59 |
| 3 | 3 | 2.6667 | 2: 2, 28: 4, 39: 2 | 77 | 21 | 1, 11, 12, 13, 14 |
<!-- END generated:cf_users -->

<!-- BEGIN generated:cf_top5 -->
| User | Rank | restaurant_id | Predicted rating | Neighbours used |
|---|---|---|---|---|
| 1 | 1 | 71 | 2.469076 | 5 |
| 1 | 2 | 58 | 2.343936 | 5 |
| 1 | 3 | 56 | 2.288605 | 5 |
| 1 | 4 | 46 | 2.282392 | 5 |
| 1 | 5 | 6 | 2.278685 | 5 |
| 2 | 1 | 42 | 4.781524 | 2 |
| 2 | 2 | 68 | 4.723649 | 2 |
| 2 | 3 | 10 | 4.698831 | 2 |
| 2 | 4 | 8 | 4.680101 | 2 |
| 2 | 5 | 59 | 4.644614 | 2 |
| 3 | 1 | 1 | 4.000000 | 1 |
| 3 | 2 | 11 | 4.000000 | 1 |
| 3 | 3 | 12 | 4.000000 | 1 |
| 3 | 4 | 13 | 4.000000 | 1 |
| 3 | 5 | 14 | 4.000000 | 1 |
<!-- END generated:cf_top5 -->

**Analysis (draft, to rewrite in your own words)** All three lists match the brief's reference run and
leave out every restaurant the user has rated. User 2 gets confident recommendations (predicted 4.64 to
4.78), each built from two of their rated restaurants. User 1 rated six of their seven restaurants a 2,
so even the best candidate is predicted only 2.47: a top-5 list always has five entries, even when none
is likely to please. User 3 rated only three restaurants (28 a 4; 2 and 39 a 2). Twenty-one candidates
are positively similar to restaurant 28 alone among those three, so each is predicted 2.667 + (4 −
2.667) = 4.0, a copy of one rating, and the tie-break picks the five smallest ids. The brief's reference
calls 4.0 "the user's mean", but user 3's mean is 2.667 (all three ratings, in the training set and in
the refit); 4.0 is their rating of restaurant 28.
