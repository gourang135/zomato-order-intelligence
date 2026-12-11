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

**Limitation of PCA for these data (draft, to rewrite in your own words; two sentences)** With only four
features, PCA reduces little here: keeping 95 percent of the variance needs three of the four
components, while the two-dimensional map keeps 93.9 percent. The 6.1 percent it drops is mostly PC3,
which sets monthly orders (+0.72) against promo share (−0.68), so the map blurs the difference between
a frequent customer who rarely uses promos and a less frequent one who uses many.
