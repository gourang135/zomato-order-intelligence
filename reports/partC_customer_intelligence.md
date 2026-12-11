# Part C: Customer intelligence

Who the customers are (segmentation), which orders look abnormal (anomaly detection) and what to
recommend (collaborative filtering). Section 1 and 2 are produced by `scripts/partC_segmentation.py`.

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
