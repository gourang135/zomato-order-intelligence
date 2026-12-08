# Part B, Stage 2: Cancellation-risk classifier

How the risk that an order is cancelled is predicted at order time, and when the operations team
should act on it. Everything here is produced by `scripts/partB_cancel_risk.py`.

> Each table is written by the script between hidden `BEGIN generated` and `END generated`
> markers. To change a number, re-run the script rather than editing the table. Everything
> outside the markers is analysis, written by hand.

**Protocol.** The test set never chooses anything. Every choice (the approach, the tree's pruning,
the threshold) is made on the training set. Test-set figures are reported only.

## 1. Framing and imbalance

**Business brief:** "confirm shaky orders before they are cancelled."

| Element | Choice |
|---|---|
| Unit of prediction | One order, at order time: once it is placed and a rider is assigned, before the rider is sent out (decision D8) |
| Target | `cancelled` |
| Positive class | `cancelled = 1`: the order was cancelled. Negative class: `cancelled = 0`, completed |
| Problem type | Supervised binary classification with a rare positive class |
| Headline metric | Precision-recall AUC, computed as average precision (`average_precision_score`) |
| Cost of a false negative (a cancellation not flagged) | INR 120: a wasted rider dispatch |
| Cost of a false positive (a flag on an order that would have been completed) | INR 15: a confirmation call |

### 1.1 Class counts

<!-- BEGIN generated:class_counts -->
| Set | Orders | Cancelled (positive) | Completed (negative) | Positive rate | Completed per cancelled |
|---|---|---|---|---|---|
| Training | 9,568 | 626 | 8,942 | 0.0654 | 14.2843 |
| Test | 2,392 | 157 | 2,235 | 0.0656 | 14.2357 |
<!-- END generated:class_counts -->

### 1.2 Scores without learning anything

"Never cancelled" is a dummy classifier that predicts 0 for every order. The no-skill classifier
gives every order the same probability, so it cannot rank a risky order above a safe one. Its
precision-recall AUC equals the positive rate: that is the score to beat.

<!-- BEGIN generated:no_skill -->
| Figure | Training set | Test set |
|---|---|---|
| "Never cancelled": accuracy | 0.9346 | 0.9344 |
| "Never cancelled": recall (share of cancellations caught) | 0.0000 | 0.0000 |
| No-skill classifier: precision-recall AUC | 0.0654 | 0.0656 |
| No-skill classifier: ROC-AUC | 0.5000 | 0.5000 |
<!-- END generated:no_skill -->

### 1.3 Why accuracy and ROC-AUC mislead here

<!-- BEGIN generated:roc_example -->
Imaginary model on the test set: it catches all 157 cancelled orders and wrongly flags 10% of the 2,235 completed ones. ROC-AUC: at least 0.90. False flags: 224. Precision: 157 / (157 + 224) = 0.41, so 59% of its flags are wrong.
<!-- END generated:roc_example -->

**Analysis (draft, to rewrite in your own words)**

Accuracy rewards ignoring the rare class: a model that never flags an order is right 93.4 percent
of the time, yet it catches none of the 157 cancelled test orders. ROC-AUC measures false flags
against the large group of completed orders, so 224 false flags look like a small 10 percent,
whereas the precision-recall AUC measures them against the cancellations caught, so it drops when
most flags are wrong.

## 2. Leakage audit

A leak is information the model will not have when it makes a real prediction. The question for
every column: is its value known at order time, when the risk is checked (after a rider is
assigned, before the rider is sent out)?

### 2.1 The two leaky columns

<!-- BEGIN generated:leaky_columns -->
| Training orders | Orders | Refund issued | Share refunded | Mean delivery_time_min |
|---|---|---|---|---|
| Completed | 8,942 | 99 | 0.0111 | 53.2988 |
| Cancelled | 626 | 626 | 1.0000 | 62.7420 |
<!-- END generated:leaky_columns -->

Plain logistic regression (default settings, Stage 1 preprocessing with `drop="first"`), fitted on
the training set. The test figures are reported only: the columns are removed because of when
they are known, not because of these scores.

<!-- BEGIN generated:leakage_demo -->
| Logistic regression | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| Leaky: refund_issued and delivery_time_min added | 0.9982 | 0.9663 |
| Only refund_issued added | 0.9981 | 0.9649 |
| Only delivery_time_min added | 0.8147 | 0.3503 |
| Leak-free feature set | 0.8125 | 0.3467 |
<!-- END generated:leakage_demo -->

**Analysis (draft, to rewrite in your own words)**

With both leaky columns the model scores a test ROC-AUC of 0.998, which is too good to be true.
`refund_issued` causes almost all of it: a refund is issued because an order was cancelled, so the
column is close to a copy of the answer. `delivery_time_min` adds very little (0.8147 against 0.8125),
but it is only known once the food has arrived, so it is removed for the same reason. When the risk
is checked neither value exists, so a model trained on them would look excellent in testing and fail
in use. Without them the ROC-AUC is 0.8125: lower, but it is an honest score.

### 2.2 Leakage register

The Stage 1 register, updated for the new target. `refund_issued` and `delivery_time_min` are
excluded as leaks, and every model from here on uses the leak-free feature set.

<!-- BEGIN generated:leakage_register -->
| Column | Source | Status | Reason |
|---|---|---|---|
| order_id | orders.csv | Excluded | Identifier. Its value says nothing about whether an order will be cancelled; a model could only memorise rows. |
| customer_id | orders.csv | Excluded | Identifier of 1,800 customers. As a number it has no meaning, and one dummy per customer would memorise individuals instead of learning patterns. |
| restaurant_id | orders.csv | Transformed | Not used as a raw number. It is the key for joining restaurants.csv and becomes restaurant_freq (number of training orders of the restaurant). |
| order_ts | orders.csv | Transformed | Known at checkout. The raw text is not used; it becomes is_peak_hour, hour_sin and hour_cos. |
| city | orders.csv | Kept | Known at checkout. |
| items | orders.csv | Kept | Known at checkout (the basket). |
| order_value_inr | orders.csv | Kept | Known at checkout (the basket). Capped at the outlier fence (decision D10). |
| distance_km | orders.csv | Kept | Known at checkout (restaurant and delivery address are known). Also gives distance_x_rain and distance_band. |
| prep_time_min | orders.csv | Excluded (D8) | Not known when the risk is checked: the kitchen has not cooked the order yet. avg_prep_min stands in for it. |
| rider_load | orders.csv | Kept (D8) | Known when the risk is checked: after a rider is assigned, before the rider is sent out. Stage 1 excludes it because its estimate is shown before the order is placed. |
| weather | orders.csv | Kept | Known at checkout (current weather). Also gives distance_x_rain. |
| payment_mode | orders.csv | Kept | Known at checkout (chosen while paying). |
| promo_used | orders.csv | Kept | Known at checkout. |
| delivery_time_min | orders.csv | Excluded (leak) | Known only once the food has arrived, long after order time; an order that is really cancelled is never delivered. |
| cancelled | orders.csv | Excluded | The target: the value the model predicts. |
| refund_issued | orders.csv | Excluded (leak) | Recorded after the outcome and because of it: every cancelled training order was refunded (section 2.1). |
| is_value_outlier | added in Part A | Excluded | A flag computed from order_value_inr with training fences: no information beyond order_value_inr, which is kept. |
| cuisine | restaurants.csv | Kept | Property of the restaurant, known before any order. |
| rating | restaurants.csv | Kept | Property of the restaurant, known before any order. |
| avg_prep_min | restaurants.csv | Kept | Property of the restaurant, known before any order. Assumption: it is computed from past orders only; if it included the test orders' own prep times it would leak slightly. |
| price_tier | restaurants.csv | Kept | Property of the restaurant, known before any order. |
<!-- END generated:leakage_register -->

### 2.3 `prep_time_min` and `rider_load` at order time (decision D8)

Stage 1 excludes both columns because its estimate is shown before the order is placed. Stage 2
predicts later, after a rider is assigned, so `rider_load` is kept and `prep_time_min` is still
excluded (decision D8 in `docs/decisions.md`). This assumes that a rider is assigned before being
sent out; the data does not record either time. What each option is worth, with logistic regression
and stratified 5-fold cross-validation on the training set (`shuffle=True, random_state=42`), before
the cap of section 2.4 was added:

<!-- BEGIN generated:availability_options -->
| Option | CV PR-AUC mean | CV PR-AUC std | CV ROC-AUC mean | Times no-skill |
|---|---|---|---|---|
| A: neither column | 0.2043 | 0.0217 | 0.7407 | 3.1218 |
| B (chosen): add rider_load | 0.2607 | 0.0329 | 0.7792 | 3.9844 |
| C: add rider_load and prep_time_min | 0.2587 | 0.0335 | 0.7791 | 3.9539 |

Times no-skill = CV PR-AUC mean / 0.0654, the no-skill PR-AUC of the training set. Mean rider_load in the training set: 2.82 for cancelled orders, 1.93 for completed ones.
<!-- END generated:availability_options -->

### 2.4 Capping giant orders (decision D10)

About 1 percent of the orders are giant baskets, and they are rarely cancelled. Among normal orders
the opposite holds: the more expensive the order, the more often it is cancelled.

<!-- BEGIN generated:value_groups -->
| Training orders | Orders | Mean order value (INR) | Cancellation rate |
|---|---|---|---|
| Up to 6 items, cheapest quarter | 2,374 | 255.3492 | 0.0388 |
| Up to 6 items, second quarter | 2,365 | 553.1844 | 0.0431 |
| Up to 6 items, third quarter | 2,369 | 876.0304 | 0.0692 |
| Up to 6 items, most expensive quarter | 2,366 | 1,359.9476 | 0.1120 |
| Up to 6 items, all | 9,474 | 760.7591 | 0.0658 |
| More than 6 items | 94 | 26,853.6383 | 0.0319 |
<!-- END generated:value_groups -->

Expensive orders usually contain more items, so the number of items could be the real cause. To rule
that out, the next table compares only normal orders with the same number of items, splitting each
group into a cheaper and a more expensive half:

<!-- BEGIN generated:value_same_items -->
| Items in the order | Orders | Cheaper half: cancellation rate | More expensive half: cancellation rate |
|---|---|---|---|
| 1 | 1,561 | 0.0243 | 0.0462 |
| 2 | 1,611 | 0.0384 | 0.0498 |
| 3 | 1,559 | 0.0447 | 0.0503 |
| 4 | 1,544 | 0.0580 | 0.0794 |
| 5 | 1,621 | 0.0678 | 0.1173 |
| 6 | 1,578 | 0.0875 | 0.1242 |

The more expensive half is cancelled more often in 6 of the 6 groups (7.8% against 5.3% overall).
<!-- END generated:value_same_items -->

The giant orders are so extreme that they decide the slope logistic regression learns for order
value, so it came out negative: "the more expensive, the safer", which is wrong for the other 99
percent. So every order value above Part A's upper outlier fence is lowered to that fence before the
preprocessing (`OrderValueCap` in `src/features.py`). The fence is learned when the pipeline is
fitted, so on training data only. Everything in sections 2.1 and 3 to 7 uses the cap.

<!-- BEGIN generated:value_cap -->
| Order value | CV PR-AUC mean | CV PR-AUC std | PR-AUC of each fold | Coefficient of order value |
|---|---|---|---|---|
| As it is | 0.2607 | 0.0329 | 0.298, 0.293, 0.237, 0.263, 0.212 | -0.745 |
| Capped (chosen) | 0.2938 | 0.0347 | 0.336, 0.330, 0.280, 0.281, 0.243 | +0.682 |

The cap learned on the whole training set is INR 2,059, Part A's upper outlier fence.
<!-- END generated:value_cap -->

## 3. Logistic regression

Fitted on the training set with the default settings, then with class weights inversely
proportional to class frequency (`class_weight="balanced"`). Everything below is on the test set,
at the default 0.5 threshold.

### 3.1 Confusion matrices

<!-- BEGIN generated:lr_matrices -->
| Model | Actual | Predicted completed | Predicted cancelled |
|---|---|---|---|
| Default | Completed | 2,226 (TN) | 9 (FP) |
| Default | Cancelled | 139 (FN) | 18 (TP) |
| Class weights | Completed | 1,675 (TN) | 560 (FP) |
| Class weights | Cancelled | 42 (FN) | 115 (TP) |
<!-- END generated:lr_matrices -->

TN: completed and not flagged. FP: completed but flagged (INR 15). FN: cancelled but not flagged
(INR 120). TP: cancelled and flagged.

### 3.2 Scores

<!-- BEGIN generated:lr_scores -->
| Model | Orders flagged | Precision | Recall | F1 | PR-AUC | ROC-AUC | Mean predicted risk |
|---|---|---|---|---|---|---|---|
| Default | 27 | 0.6667 | 0.1146 | 0.1957 | 0.3467 | 0.8125 | 0.0674 |
| Class weights | 675 | 0.1704 | 0.7325 | 0.2764 | 0.3498 | 0.8150 | 0.3715 |

Class weights: 7.642 for a cancelled order and 0.535 for a completed one, so one cancelled order counts as much as 14.3 completed ones.
<!-- END generated:lr_scores -->

### 3.3 Check by hand

<!-- BEGIN generated:lr_hand_check -->
| Model | Metric | Formula | By hand | scikit-learn |
|---|---|---|---|---|
| Default | Precision | TP / (TP + FP) = 18 / (18 + 9) | 0.6667 | 0.6667 |
| Default | Recall | TP / (TP + FN) = 18 / (18 + 139) | 0.1146 | 0.1146 |
| Default | F1 | 2 x precision x recall / (precision + recall) | 0.1957 | 0.1957 |
| Class weights | Precision | TP / (TP + FP) = 115 / (115 + 560) | 0.1704 | 0.1704 |
| Class weights | Recall | TP / (TP + FN) = 115 / (115 + 42) | 0.7325 | 0.7325 |
| Class weights | F1 | 2 x precision x recall / (precision + recall) | 0.2764 | 0.2764 |

All six hand-computed values equal scikit-learn's.
<!-- END generated:lr_hand_check -->

### 3.4 Class predictions vs predicted probabilities

`predict_proba` gives each order a probability of being cancelled. `predict` turns it into a class:
1 if the probability is above 0.5, otherwise 0. Five test orders, placed by their risk under the
default model:

<!-- BEGIN generated:lr_five_orders -->
| order_id | Place in the risk ranking | Actual class | Default: probability | Default: class | Class weights: probability | Class weights: class |
|---|---|---|---|---|---|---|
| 103657 | lowest risk | 0 | 0.0022 | 0 | 0.0327 | 0 |
| 109488 | middle | 0 | 0.0321 | 0 | 0.3229 | 0 |
| 103060 | top 10% | 0 | 0.1609 | 0 | 0.7130 | 1 |
| 103055 | top 1% | 0 | 0.5233 | 1 | 0.9332 | 1 |
| 108498 | highest risk | 1 | 0.8552 | 1 | 0.9904 | 1 |
<!-- END generated:lr_five_orders -->

**Analysis (draft, to rewrite in your own words)**

The default model is very cautious. It flags only 27 of the 2,392 test orders; 18 of those flags are
right (precision 0.67), but it misses 139 of the 157 cancellations (recall 0.11). Its probabilities
are realistic (6.7 percent on average, against a true rate of 6.6 percent), so very few orders ever
pass 0.5. With class weights the model catches 115 cancellations (recall 0.73), but 560 of its 675
flags are wrong (precision 0.17). The PR-AUC hardly changes (0.347 and 0.350), which means both
models rank the orders almost equally well: the weights mostly push every probability up (37.2
percent on average), which has much the same effect as lowering the threshold. The class also hides
how sure the model is: the default model gives orders 103055 and 108498 the same class, 1, with
probabilities of 0.52 and 0.86, and only the second was really cancelled. Section 6 replaces 0.5 with
a threshold based on cost.

## 4. Five approaches compared

Stratified 5-fold cross-validation on the training set (`shuffle=True, random_state=42`), with the
same folds for every approach. The test set is not used.

| Approach | Settings |
|---|---|
| (a) Logistic regression | Default settings |
| (b) Logistic regression, class weights | `class_weight="balanced"` |
| (c) Logistic regression, SMOTE | SMOTE oversampling (`random_state=42`) in an `imblearn` pipeline |
| (d) Random forest, class weights | `class_weight="balanced"`, 200 trees, at least 10 orders per leaf (the brief's example of a forest that stays small on disk) |
| (e) XGBoost, scale_pos_weight | The brief's settings: `scale_pos_weight` = completed / cancelled training orders, everything else at its default |

### 4.1 Results

Means over the five held-out folds. Precision, recall and F1 use the 0.5 threshold. "PR-AUC std" is
the standard deviation across the folds. The last column scores each model on the same orders it
was trained on: a value far above the PR-AUC column means that the model memorised them.

<!-- BEGIN generated:approaches -->
| Approach | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC std | PR-AUC on its own training folds |
|---|---|---|---|---|---|---|---|
| (a) Logistic regression | 0.5576 | 0.0719 | 0.1260 | 0.2938 | 0.7954 | 0.0347 | 0.3013 |
| (b) Logistic regression, class weights | 0.1571 | 0.6917 | 0.2559 | 0.2873 | 0.7934 | 0.0336 | 0.2916 |
| (c) Logistic regression, SMOTE | 0.1575 | 0.6869 | 0.2562 | 0.2843 | 0.7893 | 0.0342 | 0.2883 |
| (d) Random forest, class weights | 0.2010 | 0.5383 | 0.2925 | 0.2545 | 0.7741 | 0.0357 | 0.7733 |
| (e) XGBoost, scale_pos_weight | 0.2436 | 0.1965 | 0.2163 | 0.1767 | 0.7054 | 0.0121 | 0.9999 |

Chosen: **(a) Logistic regression**, with the highest mean CV PR-AUC (0.2938). Second: (b) Logistic regression, class weights (0.2873). The gap of 0.0065 is smaller than one fold standard deviation (0.0347), so this is a near-tie.
<!-- END generated:approaches -->

**Analysis (draft, to rewrite in your own words)**

Plain logistic regression has the highest mean PR-AUC, so it is chosen, as the stated criterion
requires. But it is a near-tie: the three logistic regressions score between 0.284 and 0.294, and the
gaps between them are smaller than the 0.035 by which the score moves from fold to fold, so another
set of folds could change their order. Correcting the imbalance with class weights or SMOTE did not
help. It raises recall at the 0.5 threshold (from 0.07 to about 0.69) by flagging many more orders,
but it does not rank the orders better, and the threshold is set by cost in section 6 anyway. The
random forest is a little behind (0.255). XGBoost is clearly last. With its default settings it scores
1.000 on the orders it was trained on and 0.177 on held-out orders, so it memorises the training
orders instead of learning patterns that hold for new ones. It was not tuned here; a smaller,
slower-learning XGBoost might do better.

### 4.2 SMOTE runs only on the training folds

SMOTE creates artificial cancelled orders, each one placed between two similar real ones, until both
classes are the same size. Doing that before splitting into folds would leak: artificial copies of a
held-out order could end up in the training folds. So SMOTE is a step of the pipeline, after the
preprocessing (`make_smote_pipeline` in `src/cancel_models.py`):

```python
SamplerPipeline([                          # imblearn.pipeline.Pipeline
    ("features", ...),                     # build_features
    ("cap_value", OrderValueCap()),        # decision D10
    ("preprocess", ...),                   # imputation, scaling, one-hot encoding
    ("sampler", SMOTE(random_state=42)),   # runs when fitting, skipped when predicting
    ("model", LogisticRegression()),
])
```

Cross-validation fits the whole pipeline on the training folds only, so the held-out fold keeps
exactly its real orders:

<!-- BEGIN generated:smote_folds -->
| Fold | Training folds: orders | of which cancelled | Artificial cancelled orders added | Held-out fold: orders | Predictions made |
|---|---|---|---|---|---|
| 1 | 7,654 | 501 | 6,652 | 1,914 | 1,914 |
| 2 | 7,654 | 501 | 6,652 | 1,914 | 1,914 |
| 3 | 7,654 | 500 | 6,654 | 1,914 | 1,914 |
| 4 | 7,655 | 501 | 6,653 | 1,913 | 1,913 |
| 5 | 7,655 | 501 | 6,653 | 1,913 | 1,913 |
<!-- END generated:smote_folds -->

## 5. An interpretable tree

### 5.1 How to prune (decision D9)

Two ways to keep a tree from growing too far were cross-validated on the training set, with the
folds of section 4 and 35 settings each. Option A limits the tree while it grows (its depth and the
smallest number of orders allowed in a leaf). Option B grows the full tree, then cuts the branches
that help least (the cost-complexity parameter `ccp_alpha`). The rule, fixed beforehand: the higher
mean PR-AUC wins.

<!-- BEGIN generated:pruning_options -->
| Pruning | Best setting | CV PR-AUC mean | CV PR-AUC std |
|---|---|---|---|
| A: limit depth and leaf size | max_depth = 6, min_samples_leaf = 50 | 0.1892 | 0.0162 |
| B: cost-complexity pruning | ccp_alpha = 0.0004329 | 0.1676 | 0.0262 |
| Used: A with at most 4 levels | max_depth = 4, min_samples_leaf = 50 | 0.1782 | 0.0155 |
<!-- END generated:pruning_options -->

Option A wins. Its best setting is 6 levels deep, but the rules printed below may be at most 4
levels deep, so the tree used is option A's best setting within 4 levels. It still scores higher
than option B.

### 5.2 Unlimited tree vs pruned tree

<!-- BEGIN generated:tree_scores -->
| Tree | Levels | Leaves | Training PR-AUC | Test PR-AUC | Gap (training - test) |
|---|---|---|---|---|---|
| No limit | 21 | 752 | 1.0000 | 0.0806 | 0.9194 |
| Pruned | 4 | 14 | 0.2033 | 0.2071 | -0.0038 |
<!-- END generated:tree_scores -->

**Analysis (draft, to rewrite in your own words)**

With no limit, the tree grows to 752 leaves and scores a perfect 1.000 on the training set, but only
0.081 on the test set, barely above the no-skill score of 0.066: it memorised the training orders.
The pruned tree has 14 leaves and scores 0.203 and 0.207, so the gap between training and test falls
from 0.919 to almost nothing (the test score is even slightly higher, by chance). Giving up the
perfect training score makes the tree 2.6 times better on new orders. It is still well below
logistic regression (0.347 on the test set, section 3.2), so it is used to explain, not to predict.

### 5.3 Gini impurity of the root

<!-- BEGIN generated:root_gini -->
Root Gini impurity by hand: 1 - (0.9346^2 + 0.0654^2) = 0.1222916096. scikit-learn: 0.1222916096. They agree to within 1e-9.
<!-- END generated:root_gini -->

### 5.4 Rules of the pruned tree

Each `if` is a question; `->` is where an order ends up, with the number of training orders there
and the share of them that were cancelled. A missing value was first filled with the training median
or mode.

<!-- BEGIN generated:tree_rules -->
```text
|-- if distance_km <= 8.27
|   |-- if payment_mode is not cod
|   |   |-- if order_value_inr <= 1073.50
|   |   |   |-- if rider_load <= 2.50
|   |   |   |   -> 3,678 orders, 1.7% cancelled
|   |   |   |-- if rider_load > 2.50
|   |   |   |   -> 1,646 orders, 5.0% cancelled
|   |   |-- if order_value_inr > 1073.50
|   |   |   |-- if rider_load <= 3.50
|   |   |   |   -> 1,515 orders, 6.1% cancelled
|   |   |   |-- if rider_load > 3.50
|   |   |   |   -> 264 orders, 16.7% cancelled
|   |-- if payment_mode is cod
|   |   |-- if rider_load <= 4.50
|   |   |   |-- if order_value_inr <= 1150.00
|   |   |   |   -> 1,283 orders, 8.0% cancelled
|   |   |   |-- if order_value_inr > 1150.00
|   |   |   |   -> 296 orders, 21.6% cancelled
|   |   |-- if rider_load > 4.50
|   |   |   -> 92 orders, 40.2% cancelled
|-- if distance_km > 8.27
|   |-- if rider_load <= 2.50
|   |   |-- if payment_mode is not cod
|   |   |   |-- if order_value_inr <= 1013.50
|   |   |   |   -> 307 orders, 7.2% cancelled
|   |   |   |-- if order_value_inr > 1013.50
|   |   |   |   -> 127 orders, 18.1% cancelled
|   |   |-- if payment_mode is cod
|   |   |   -> 99 orders, 24.2% cancelled
|   |-- if rider_load > 2.50
|   |   |-- if order_value_inr <= 580.50
|   |   |   |-- if distance_km <= 10.09
|   |   |   |   -> 50 orders, 12.0% cancelled
|   |   |   |-- if distance_km > 10.09
|   |   |   |   -> 50 orders, 22.0% cancelled
|   |   |-- if order_value_inr > 580.50
|   |   |   |-- if hour_cos <= -0.79
|   |   |   |   -> 53 orders, 24.5% cancelled
|   |   |   |-- if hour_cos > -0.79
|   |   |   |   -> 108 orders, 41.7% cancelled
```
<!-- END generated:tree_rules -->
**Analysis (draft, to rewrite in your own words)**

The tree asks about distance first, then about cash on delivery, the rider's load and the value of
the order; each of them raises the risk. In the safest group (8.27 km or less, not cash on delivery,
up to INR 1,073, a rider with at most 2 orders) 1.7 percent of the orders were cancelled. In the
riskiest (more than 8.27 km, a rider with 3 orders or more, above INR 580, ordered at 15:00 or later)
it was 41.7 percent. That last condition is `hour_cos > -0.79` in the rules: it separates orders
placed from 15:00 onwards from those placed between 10:00 and 14:59. It rests on only 161 orders, so
it may be chance.

## 6. Threshold by business cost

A missed cancellation (FN) costs INR 120 and a wrong flag (FP) costs INR 15. Expected cost per 1,000
orders = (120 x FN + 15 x FP) / orders x 1,000. An order is flagged if its predicted risk is at least
the threshold.

### 6.1 Choosing the threshold (training set)

The chosen model of section 4 gives every training order an out-of-fold probability: the order is
scored by a model fitted on the other four folds, which has never seen it. All 91 thresholds from
0.05 to 0.95 were tried; every fifth one is shown here, and all of them are in
`experiments/cancel_threshold_sweep.csv`.

<!-- BEGIN generated:threshold_sweep -->
| Threshold | TN | FP | FN | TP | Precision | Recall | Cost per 1,000 orders (INR) |
|---|---|---|---|---|---|---|---|
| 0.05 | 5,904 | 3,038 | 142 | 484 | 0.1374 | 0.7732 | 6,543.6873 |
| 0.10 | 7,552 | 1,390 | 268 | 358 | 0.2048 | 0.5719 | 5,540.3428 |
| **0.13 (chosen)** | 7,989 | 953 | 309 | 317 | 0.2496 | 0.5064 | 5,369.4607 |
| 0.15 | 8,186 | 756 | 348 | 278 | 0.2689 | 0.4441 | 5,549.7492 |
| 0.20 | 8,496 | 446 | 421 | 205 | 0.3149 | 0.3275 | 5,979.3060 |
| 0.25 | 8,677 | 265 | 461 | 165 | 0.3837 | 0.2636 | 6,197.2199 |
| 0.30 | 8,782 | 160 | 490 | 136 | 0.4595 | 0.2173 | 6,396.3211 |
| 0.35 | 8,835 | 107 | 521 | 105 | 0.4953 | 0.1677 | 6,702.0276 |
| 0.40 | 8,867 | 75 | 543 | 83 | 0.5253 | 0.1326 | 6,927.7801 |
| 0.45 | 8,888 | 54 | 566 | 60 | 0.5263 | 0.0958 | 7,183.3194 |
| 0.50 | 8,903 | 39 | 581 | 45 | 0.5357 | 0.0719 | 7,347.9306 |
| 0.55 | 8,914 | 28 | 591 | 35 | 0.5556 | 0.0559 | 7,456.1037 |
| 0.60 | 8,925 | 17 | 606 | 20 | 0.5405 | 0.0319 | 7,626.9858 |
| 0.65 | 8,930 | 12 | 612 | 14 | 0.5385 | 0.0224 | 7,694.3980 |
| 0.70 | 8,936 | 6 | 617 | 9 | 0.6000 | 0.0144 | 7,747.7007 |
| 0.75 | 8,937 | 5 | 621 | 5 | 0.5000 | 0.0080 | 7,796.3002 |
| 0.80 | 8,940 | 2 | 623 | 3 | 0.6000 | 0.0048 | 7,816.6806 |
| 0.85 | 8,942 | 0 | 625 | 1 | 1.0000 | 0.0016 | 7,838.6288 |
| 0.90 | 8,942 | 0 | 626 | 0 | 0.0000 | 0.0000 | 7,851.1706 |
| 0.95 | 8,942 | 0 | 626 | 0 | 0.0000 | 0.0000 | 7,851.1706 |

Lowest cost: **INR 5,369 per 1,000 orders at a threshold of 0.13**. Every threshold from 0.12 to 0.13 costs at most 2% more. In theory, flagging pays above 15 / (120 + 15) = 0.111 if the probabilities are accurate; on average they are: mean predicted risk 0.0656, actual cancellation rate 0.0654.
<!-- END generated:threshold_sweep -->

The chosen threshold is saved in `models/cancel_threshold.json`.

### 6.2 The fixed threshold on the test set

<!-- BEGIN generated:threshold_test -->
| Policy | TN | FP | FN | TP | Precision | Recall | Cost per 1,000 orders (INR) |
|---|---|---|---|---|---|---|---|
| Chosen threshold, 0.13 | 2,004 | 231 | 75 | 82 | 0.2620 | 0.5223 | 5,211.1204 |
| Default threshold, 0.50 | 2,226 | 9 | 139 | 18 | 0.6667 | 0.1146 | 7,029.6823 |
| No model: never flag | 2,235 | 0 | 157 | 0 | 0.0000 | 0.0000 | 7,876.2542 |
| No model: flag every order | 0 | 2,235 | 0 | 157 | 0.0656 | 1.0000 | 14,015.4682 |

Per 1,000 test orders, the chosen threshold costs INR 1,819 (25.9%) less than 0.5, and INR 2,665 (33.8%) less than never flagging.
<!-- END generated:threshold_test -->

**Analysis (draft, to rewrite in your own words)**

The best threshold, 0.13, is far below 0.5 because one missed cancellation costs as much as eight
wrong flags, so it pays to flag an order even when a cancellation is unlikely. On the test set the
model then flags 313 of 2,392 orders and catches 82 of the 157 cancellations (recall 0.52, against
0.11 at 0.5). Only about one flag in four is right (precision 0.26), but the cost falls from INR 7,030
to INR 5,211 per 1,000 orders, 25.9 percent less. The exact value is not critical: on the training set,
thresholds of 0.10 and 0.15 cost only about 3 percent more than the best. The saving is probably
overstated, because the cost formula treats a correct flag as free: in practice that order also needs
an INR 15 call, and a call will not always save the INR 120.

## 7. Explanation with SHAP

The chosen model is a logistic regression, so approach (e), XGBoost, is fitted on the training set
for this task and explained on the test set. A SHAP value is how far one feature moves one order's
raw output from the base value. The raw output is in log-odds, not a probability: above 0 means a
risk above 50 percent. A positive SHAP value raises the risk and a negative one lowers it.

### 7.1 The five most important features

<!-- BEGIN generated:shap_top_five -->
| Rank | Feature | Mean absolute SHAP value |
|---|---|---|
| 1 | distance_km | 0.8429 |
| 2 | order_value_inr | 0.7839 |
| 3 | rider_load | 0.6855 |
| 4 | payment_mode = cod | 0.4721 |
| 5 | avg_prep_min | 0.3943 |
<!-- END generated:shap_top_five -->

### 7.2 Three test orders

<!-- BEGIN generated:shap_sums -->
| Order | order_id | Base value | Sum of SHAP values | Base + sum | Raw output (log-odds) | XGBoost risk | Risk by the chosen model | Actual |
|---|---|---|---|---|---|---|---|---|
| Highest risk | 106784 | -0.0310 | 6.2064 | 6.1754 | 6.1754 | 0.9979 | 0.7785 | cancelled |
| Median risk | 108751 | -0.0310 | -3.4666 | -3.4976 | -3.4976 | 0.0294 | 0.0129 | completed |
| Lowest risk | 101125 | -0.0310 | -9.7999 | -9.8310 | -9.8310 | 0.0001 | 0.0206 | completed |

For all three orders, base value + SHAP values = XGBoost's raw output, to within 0.0001.
<!-- END generated:shap_sums -->

The three features that moved each order's risk the most:

<!-- BEGIN generated:shap_top_three -->
| Order | Feature | Value in this order | SHAP value | Effect |
|---|---|---|---|---|
| Highest risk | distance_km | 10.77 | +1.676 | raises the risk |
| Highest risk | payment_mode = cod | cod | +0.877 | raises the risk |
| Highest risk | rider_load | 4.0 | +0.753 | raises the risk |
| Median risk | order_value_inr | 302.0 | -1.145 | lowers the risk |
| Median risk | distance_km | 2.54 | -0.547 | lowers the risk |
| Median risk | hour_sin | hour 19 | -0.404 | lowers the risk |
| Lowest risk | order_value_inr | 118.0 | -3.746 | lowers the risk |
| Lowest risk | distance_km | 1.98 | -1.093 | lowers the risk |
| Lowest risk | payment_mode = cod | upi | -0.845 | lowers the risk |
<!-- END generated:shap_top_three -->

### 7.3 The chosen model (extra)

The tree explainer does not work on a logistic regression, but SHAP's linear explainer does. The same
test orders, explained for the model that is actually used:

<!-- BEGIN generated:shap_chosen -->
| Rank | Feature | Mean absolute SHAP value | A higher value means |
|---|---|---|---|
| 1 | order_value_inr | 0.5518 | higher risk |
| 2 | distance_km | 0.4538 | higher risk |
| 3 | rider_load | 0.4429 | higher risk |
| 4 | payment_mode = cod | 0.4029 | higher risk |
| 5 | promo_used | 0.2940 | lower risk |
<!-- END generated:shap_chosen -->

**Analysis (draft, to rewrite in your own words)**

For the operations manager:

- **Order 106784 (highest risk):** call this customer before the rider leaves, because it is a long
  trip (10.8 km), paid in cash, with a rider who already has four orders, and all three raise the
  risk.
- **Order 108751 (median risk):** no call is needed, because it is a cheap order (INR 302) and a short
  trip (2.5 km), so a cancellation is unlikely.
- **Order 101125 (lowest risk):** send the rider without calling, because it is a very cheap order
  (INR 118), a short trip (2 km) and not paid in cash.

Two cautions. First, this XGBoost memorised much of the training set (section 4), so not every
contribution is a real pattern. Its four most important features are also the top four of the chosen
model (section 7.3), so they can be trusted more than `avg_prep_min`, or than the time-of-day
contribution to order 108751. Second, `scale_pos_weight` inflates XGBoost's probabilities (order 106784
gets 0.998, but 0.779 from the chosen model), so the threshold of 0.13 must be used only with the
chosen model.

## 8. The saved model

> **Security warning.** Never load a model file from a source you do not trust. A `.joblib` file is a
> Python pickle, and loading a pickle can run any code it contains. Load `models/cancel_pipeline.joblib`
> only from this repository, and first check that its SHA-256 matches the value below.

The chosen pipeline, fitted on the whole training set. Its first step is `build_features`, exactly as in
Stage 1, so the training restaurant counts travel inside the file.

<!-- BEGIN generated:saved_model -->
| Item | Value |
|---|---|
| File | models/cancel_pipeline.joblib |
| Steps | features, cap_value, preprocess, model |
| Size | 9,562 bytes (9.3 KB); limit 25 MB |
| SHA-256 | `9a8c7c6ff6e35d37a7069dee1fe75675be5cc9a0a06e11204d37d08a6ae4db90` |
| Saved with | Python 3.12.16, scikit-learn 1.9.1, joblib 1.6.0, NumPy 2.5.5, pandas 3.1.2 |
| Threshold file | models/cancel_threshold.json (threshold 0.13) |
<!-- END generated:saved_model -->

**Using it.** Run from the repository root with `PYTHONPATH=.` and the library versions of
`requirements.txt`. The file refers to the code in `src/` by name and reads `data/restaurants.csv` when it
predicts, so both must be present.

```python
import json
import joblib
import pandas as pd
from src.cancel_models import model_input

pipeline = joblib.load("models/cancel_pipeline.joblib")  # only a file from this repository
threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
risk = pipeline.predict_proba(model_input(pd.read_csv("data/test.csv").head(5)))[:, 1]
flagged = risk >= threshold
```

### 8.1 Reload check: the first 5 rows of `data/test.csv`

<!-- BEGIN generated:reload_check -->
| order_id | Predicted risk | Flagged (risk at least 0.13) | Actual |
|---|---|---|---|
| 100376 | 0.0194 | no | completed |
| 105045 | 0.2777 | yes | completed |
| 105272 | 0.0074 | no | completed |
| 104708 | 0.0037 | no | completed |
| 101619 | 0.4480 | yes | cancelled |

The reloaded file's predictions are identical to those of the model in memory.
<!-- END generated:reload_check -->
