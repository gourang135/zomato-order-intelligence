# Decisions

Choices the brief left open: the options weighed, the evidence and the reason for each. Choices
the brief itself fixes (for example median and mode imputation in Part A) are not listed here. A short
risk register is at the end.

## D1. Part A, Task 7: which columns count as candidates for "the three features most correlated with delivery_time_min"

**Question.** The brief asks for the three features most correlated with delivery time, but
does not say which columns count as features.

**Options considered.** Pearson correlation (r) with `delivery_time_min` on the training set,
before imputation. The full table is in `reports/partA_data_audit.md`, section 6.2.

| Option | Candidates                                        | Top three                                                            |
| ------ | ------------------------------------------------- | -------------------------------------------------------------------- |
| A      | The order's own numeric columns                   | `distance_km` 0.797, `prep_time_min` 0.376, `rider_load` 0.194 |
| B      | A plus the joined restaurant and customer columns | `distance_km`, `prep_time_min`, `avg_prep_min` 0.331           |
| C      | A plus weather turned into a number               | `distance_km`, `prep_time_min`, then weather (see below)         |

Weather is text (clear, rain, heavy rain), so option C needs it turned into a number first. Two
ways were compared:

| Weather as a number                            | What it captures                                | r     |
| ---------------------------------------------- | ----------------------------------------------- | ----- |
| Severity score: clear 0, rain 1, heavy rain 2  | All three weather types in one column, in order | 0.291 |
| Heavy-rain flag: heavy rain 1, anything else 0 | Only heavy rain against the rest                | 0.239 |

A second, smaller choice: measure on `data/train.csv` (before imputation) or
`data/train_imputed.csv`. Imputation lowers the correlation for distance from 0.797 to 0.782,
because 388 training orders all receive the same median distance.

**Decision.** Option C with weather as a severity score, measured before imputation. The three
features are `distance_km` (0.797), `prep_time_min` (0.376) and `weather_severity` (0.291).

**Reason.** I first picked distance, prep time, and rider load. Then I saw that weather is
related to delivery time more strongly than rider load, so I picked distance, prep time, and
weather severity instead. I measured the correlations before imputation, because that way they
reflect the real relationships rather than our filled-in values. I think the three features I
chose are a very real-world way to compute the delivery time.

## D2. Part A, Task 8, test 1: compare clear and rain on the 500-order samples or on the full training groups

**Question.** Test 1 checks normality with Shapiro-Wilk on a random sample of 500 orders from
each of the clear and rain groups, then compares the two groups. The brief does not say whether
that comparison should use the same two samples or the whole groups.

**Evidence.** Neither sample looks normal (Shapiro-Wilk p = 2.17e-09 for clear and 9.23e-06 for
rain), so the comparison uses the Mann-Whitney U test either way. The numbers are in
`reports/partA_data_audit.md`, sections 8.1 and 8.2.

| Option                       | Orders compared (clear / rain) | Mean delivery time, min (clear / rain) | p-value  |
| ---------------------------- | ------------------------------ | -------------------------------------- | -------- |
| 1. The two 500-order samples | 500 / 500                      | 51.50 / 58.28                          | 4.00e-15 |
| 2. The full training groups  | 6,759 / 2,053                  | 51.52 / 57.47                          | 3.27e-65 |

Both reach the same conclusion. The samples are needed for Shapiro-Wilk, which becomes unreliable
on thousands of rows; the Mann-Whitney U test has no such limit.

**Decision.** Option 2: the full training groups.

**Reason.** The samples did not pass the normality test, so the two groups are compared with the
Mann-Whitney U test. The brief does not say that this comparison must use the same two 500-order
samples. Those samples are picked at random, so comparing only them would make the result depend
on sampling luck, and most of the orders in the two groups would be left out of the comparison.
So I use all the training data of the two groups, which estimates the difference more precisely.

## D3. Part B, Stage 1, task 2: keep or exclude `prep_time_min` and `rider_load`

**Question.** For `prep_time_min` and `rider_load`, the brief asks whether each is known at the
moment the delivery-time estimate is shown, and so whether it is kept as a feature. Either
decision is acceptable if it is reasoned; the feature list served by the Part E API follows it.

**What the columns mean.** `prep_time_min` is how long the kitchen actually took to prepare this
order. `rider_load` is the number of orders already assigned to this order's rider.

**Options considered.**

| Option | When the estimate is shown              | `prep_time_min` | `rider_load` |
| ------ | --------------------------------------- | ----------------- | -------------- |
| A      | At checkout, before the order is placed | excluded          | excluded       |
| B      | After a rider is assigned               | excluded          | kept           |
| C      | After the food is ready                 | kept              | kept           |

**Evidence.** Correlation with `delivery_time_min` on the training set
(`reports/partA_data_audit.md`, section 6.2): `prep_time_min` 0.376, `rider_load` 0.194. The
restaurant's average preparation time, `avg_prep_min` from `restaurants.csv`, correlates 0.331.
It is a fixed property of the restaurant, known before any order, so it stays in the feature set
in place of the actual preparation time. The cost of each option was measured with linear
regression and 5-fold cross-validation on the training set (`reports/partB_eta_model.md`,
section 2.4): CV RMSE 5.994 min for A, 5.416 for B and 4.793 for C, against 14.555 for the
training mean. Excluding both columns costs about 1.2 minutes of RMSE, and option A still cuts
the error by 58.8 percent, far beyond the 30 percent target. Accuracy therefore does not decide
the question; only availability at checkout does.

**Decision.** Option A: both columns are excluded. The model, and the Part E API that serves it,
use only values known at checkout.

**Reason.** I go with option A. We will not include these two features, because the prep time is
only known once the customer has placed an order and the kitchen has finished making it. Using
this feature in a model that predicts the ETA would give us a too-good-to-be-true prediction. The
second feature, rider load, is also only known after an order has been placed.

## D4. Part B, Stage 1, task 6: what counts as a "run" in the experiment log

**Question.** The brief asks to record every run in `experiments/experiment_log.csv` (at least
12 runs), but does not say whether each configuration a search tries (each k, each penalty
strength, each tuned setting) is a run, or only the configuration finally chosen for each model.

**Options considered.**

| Option                                         | Rows                                  | What the log shows                             |
| ---------------------------------------------- | ------------------------------------- | ---------------------------------------------- |
| 1. Every configuration tried                   | about 60 to 100 by the end of Stage 1 | every setting, with its CV and validation RMSE |
| 2. Only the chosen configuration of each model | about 12 to 15                        | the winners only                               |

**Evidence.** The k search for k-nearest neighbours (runs R003 to R017): CV RMSE falls from
8.307 at k = 3 to 7.505 at k = 15, then rises again to 7.589 at k = 31. Under option 2 only
R009 (k = 15) would appear in the log.

**Decision.** Option 1: every configuration tried is a run.

**Reason.** It is better to log every configuration tried, because it can give us an overall
understanding of how the models are performing with different parameters. That way we can also
understand whether a model is overfitting or underfitting with certain parameters.

## D5. Part B, Stage 1, task 6: which model family gets the grid search and which the random search

**Question.** The brief asks for a grid search for one model family and a random search (at
least 20 settings) for another, but does not say which family gets which.

**Options considered.**

| Option | Grid search | Random search | Settings in a grid of 3 values per knob |
|---|---|---|---|
| A | Random forest (2 knobs) | XGBoost (7 knobs), 30 settings | 3 × 3 = 9 |
| B | XGBoost (7 knobs) | Random forest (2 knobs) | 3⁷ = 2,187 |

**Evidence.** The forest's two knobs are `max_features` and `min_samples_leaf`: a 3 × 3 grid is
9 settings, or 45 fits with 5-fold CV. XGBoost's seven are the number of trees, learning rate,
maximum depth, row sampling, column sampling, minimum child weight and the L2 penalty: even with
only 3 values each, a full grid is 2,187 settings, or 10,935 fits. CV RMSE before tuning
(`experiments/experiment_log.csv`): random forest 6.371 minutes, XGBoost 6.099.

**Decision.** Option A: an exhaustive grid for the random forest (9 settings, runs R088 to R096)
and a random search of 30 settings for XGBoost (runs R097 to R126).

**Reason.** The fewer the knobs, the fewer the combinations to try for the model. The forest
model has the lowest number of knobs, so with grid search it can try every possible combination.
A grid over XGBoost would need to work on over 2,000 combinations, so the random search takes 30
samples of them, each with different values. A bonus here is that each of the 30 samples has a
different learning rate.

## D6. Part B, Stage 1, task 6: the rule that picks the single final ETA model

**Question.** The brief says the test set must not choose anything and is scored once, for the
chosen model, but it does not say how the final model is chosen from the runs in the experiment
log. The rule was fixed before the tuning runs of task 6 were made.

**Options considered.**

| Option | Rule |
|---|---|
| 1 | The run with the lowest mean CV RMSE |
| 2 | One-standard-error rule: find the lowest mean CV RMSE; every run within one standard error of it counts as equally good; among those, pick the simplest model family (linear regression, then Ridge, Lasso and ElasticNet, then k-nearest neighbours, then random forest and XGBoost), and within that family the lowest CV RMSE |
| 3 | The run with the lowest validation RMSE |

**Evidence.** CV RMSE before tuning (`experiments/experiment_log.csv`): Lasso 5.9917 minutes,
ElasticNet 5.9923, linear regression and Ridge 5.9943, XGBoost 6.099. The fold-to-fold standard
deviation of the best run is 0.154 minutes, so the standard error of its 5-fold mean is
0.154 / √5 ≈ 0.069 minutes. Lasso beats linear regression by 0.0026 minutes, far less than that.
Option 3 rests on one split only, and XGBoost's validation RMSE is optimistic because the same
split chose its number of trees.

**Decision.** Option 2: the one-standard-error rule, on the 5-fold CV RMSE of the training set.

**Reason.** Simply taking the model with the lowest number is sometimes not a good idea, because
the gap between the best model and the models close to it is sometimes not that big. That is why
we choose a simpler model instead of the model with the lowest number.

## D7. Part B, Stage 1, task 7: the cut points of the three distance bands in the error analysis

**Question.** Task 7 asks for the final model's test RMSE in three distance bands (short, medium
and long), with the cut points stated, but does not say where the cut points go. The cut points
were fixed before any residual was computed, using only the distances, so that the bands could
not be chosen to make the errors look good. Under every option the 91 test orders with no
distance form a separate row.

**Evidence.** The 9,180 training orders that have a distance range from 0.4 to 18 km (median
3.56 km; 75 percent are under 5.59 km). The model's `distance_band` feature splits at 2, 5 and
10 km, which makes four bands; three bands need two cut points. The last column is a rough guide
to how much a band's RMSE could move by chance: about RMSE / √(2n) for a band of n orders, taking
an RMSE of about 6 minutes. Option B's cut points are the thirds of this training set, so they
would move if the model were retrained on other data; the other options use fixed numbers.

| Option | Cut points | Test orders: short / medium / long | ± for the smallest band (min, roughly) |
|---|---|---|---|
| A | 3 and 7 km | 943 / 1,027 / 331 | 0.23 |
| B | 2.6 and 4.8 km (training thirds) | 779 / 773 / 749 | 0.16 |
| C | 2 and 5 km (the model's band edges, with 5 to 10 km and 10 km and over merged) | 535 / 1,076 / 690 | 0.18 |
| D | 5 and 10 km | 1,611 / 582 / 108 | 0.41 |

**Decision.** Option C: short (under 2 km), medium (2 to 5 km) and long (5 km and over); each band
includes its lower edge.

**Reason.** The reason I chose option C is simply that it has nearly the same precision as option
B, with a difference of only 0.02. The reason I did not choose option B is that, although its
numbers are slightly more precise (by the 0.02 I mentioned before), its cut points are harder to
explain. But C gives nearly the same precision with round cut points, and it also matches our
model.

## D8. Part B, Stage 2, task 2: keep or exclude `rider_load` and `prep_time_min` in the cancellation model

**Question.** Decision D3 excluded both columns from the ETA model, which predicts before the order
is placed. The cancellation model predicts after it is placed, and the brief allows a different,
reasoned decision for that moment.

**Options considered.**

| Option | When the risk is checked | `rider_load` | `prep_time_min` |
|---|---|---|---|
| A | The moment the order is placed, before a rider is assigned | excluded | excluded |
| B | After a rider is assigned, before the rider is sent out | kept | excluded |
| C | After the food is cooked | kept | kept |

**Evidence.** Logistic regression with stratified 5-fold cross-validation on the training set
(`reports/partB_cancel_risk.md`, section 2.3): mean PR-AUC 0.2043 for A, 0.2607 for B and 0.2587 for
C. The no-skill PR-AUC is 0.0654, the share of training orders that were cancelled (626 of 9,568).
Option B assumes that a rider is assigned before being sent out; the data does not record either
time.

**Decision.** Option B: `rider_load` is kept and `prep_time_min` is excluded. The Part E API must
therefore receive `rider_load` to score an order's cancellation risk.

**Reason.** I choose option B because it gives us a way to have another feature in the model without
leaking any data. We check the order after it is placed and a rider has been picked, but before the
rider is sent out, and we know the rider load once we pick a rider for that order. It also performs 4
times better than guessing, while option A would be only 3 times better. We get these numbers by
dividing each option's PR-AUC by the PR-AUC of guessing (0.0654): option B is 0.2607 / 0.0654, about
4.0, and option A is 0.2043 / 0.0654, about 3.1.

## D9. Part B, Stage 2, task 5: how to prune the decision tree

**Question.** The brief allows two ways to prune the tree: control its growth with `max_depth` and
`min_samples_leaf`, or use the cost-complexity parameter `ccp_alpha`.

**Options considered.** Both were cross-validated on the training set (stratified 5-fold, 35 settings
each), with the rule fixed beforehand: the higher mean PR-AUC wins.

| Option | How it prunes | Best setting | CV PR-AUC mean | CV PR-AUC std |
|---|---|---|---|---|
| A | Limits the tree while it grows | `max_depth=6`, `min_samples_leaf=50` | 0.1892 | 0.0162 |
| B | Grows the full tree, then cuts the branches that help least | `ccp_alpha=0.0004329` | 0.1676 | 0.0262 |

**Decision.** Option A. The brief asks for rules at most 4 levels deep, so the tree used is option
A's best setting within 4 levels (`max_depth=4`, `min_samples_leaf=50`, CV PR-AUC 0.1782), which is
still above option B.

**Reason.** I did a cross-validation of the two options to see which one performs better, and then
chose that one.

## D10. Part B, Stage 2: cap `order_value_inr` in the cancellation model, or leave it as it is

**Question.** The chosen model, logistic regression, had learned that a more expensive order is less
likely to be cancelled. Among normal orders the data shows the opposite.

**Options considered.**

| Option | What happens to order value | Price to pay |
|---|---|---|
| A | Left as it is | The model stays wrong about order value |
| B | Every value above Part A's upper outlier fence (INR 2,059) is lowered to that fence | One step more than Stage 1's preprocessing; all orders above INR 2,059 look equally expensive to the model |

**Evidence.** Training set only (`reports/partB_cancel_risk.md`, section 2.4). Among orders of up to 6
items, 3.9 percent of the cheapest quarter were cancelled and 11.2 percent of the most expensive.
Among orders with the same number of items, the more expensive half was cancelled more often in all
six groups (7.8 percent against 5.3 percent overall), so the number of items does not explain it. The
94 giant orders (more than 6 items, INR 26,854 on average) were cancelled only 3.2 percent of the time.
Logistic regression with stratified 5-fold cross-validation:

| Option | CV PR-AUC mean | PR-AUC of each fold | Coefficient of order value |
|---|---|---|---|
| A | 0.2607 | 0.298, 0.293, 0.237, 0.263, 0.212 | -0.745 (more expensive = safer) |
| B | 0.2938 | 0.336, 0.330, 0.280, 0.281, 0.243 | +0.682 (more expensive = riskier) |

**Decision.** Option B: order value is capped. The cap is learned inside the pipeline, from training
data only, and all five approaches of task 4 use it. Decision D8 was made before the cap, so its
figures are without it.

**Reason.** I decided to use SHAP on the chosen model, which is the logistic regression model, and
there I found that the coefficient for the order value was negative. That means the model was thinking
that expensive orders were safer than cheaper orders. It happened because of the giant orders: there
were only 94 of them, and only 3.2% of them were cancelled. These 94 orders out of 9,568 were big
orders, averaging about INR 26,854, against about INR 760 for normal orders. This difference was
tipping the balance towards the giant orders. To solve this, we cap the order values at 2,059. We got
this number in Part A, where we calculated the outlier limit. Every order value above 2,059 is treated
as 2,059. After this cap, the orders above 2,059 cannot pull the model the wrong way. We know this
worked because now the model gives the right direction, which is that more expensive means riskier,
and the PR-AUC rose from 0.261 to 0.294.

## D11. Part B, Stage 3, task 5: which tree model joins the test-set comparison

**Question.** The brief asks whether the network "earns a place next to the tree model", while task 5
compares it with the best Stage 2 model. In Stage 2 the best model was a logistic regression, not a
tree. Task 5 requires the logistic regression, so it stays in the comparison; one tree model is
added so that the comparison also answers the brief's wording. Stage 2 has three tree models, so one
had to be chosen, before any test-set figure of Stage 3 was computed.

**Options considered.** Stratified 5-fold cross-validation on the training set, with the folds of
Stage 2 (`reports/partB_cancel_risk.md`, sections 4.1 and 5.1).

| Option | Tree model | CV PR-AUC mean | CV PR-AUC std |
|---|---|---|---|
| A | (d) Random forest, class weights (200 trees, at least 10 orders per leaf) | 0.2545 | 0.0357 |
| B | Decision tree, `max_depth=4`, `min_samples_leaf=50` (decision D9) | 0.1782 | 0.0155 |
| C | (e) XGBoost, `scale_pos_weight`, default settings | 0.1767 | 0.0121 |

**Decision.** Option A: the random forest. Like the logistic regression, it is fitted on the whole
training set. It gets its own threshold by the Stage 2 rule, the lowest cost on its out-of-fold
training probabilities. The logistic regression's threshold (0.13) is not reused, because class
weights push the forest's probabilities up.

**Reason.** I chose the random forest because it has the highest PR-AUC and it is the current best
tree model.

## D12. Part B, Stage 3, task 4: which learning-rate scheduler

**Question.** Task 4 asks for a learning-rate scheduler and allows two kinds: reduce on plateau or
cosine annealing. Both start from Adam's learning rate of 0.001 and run with early stopping on the
validation PR-AUC (patience 8, at most 60 epochs).

**Options considered.**

| Option | How it lowers the learning rate |
|---|---|
| A | Reduce on plateau: halves it once the validation PR-AUC has gone 4 epochs in a row without improving (`patience=3` lets 3 such epochs pass). That is fewer than early stopping's 8, so the rate can drop before training stops |
| B | Cosine annealing: lowers it along a fixed curve, from 0.001 at the start to 0 at epoch 60, whatever the validation score does |

**Evidence.** The same network, seed and data for each option, scored on the validation set
(`reports/partB_neural_challenger.md`, section 4.1).

| Option | Best epoch | Best validation PR-AUC | Early stopping triggered at epoch | Learning rate in the last epoch |
|---|---|---|---|---|
| No scheduler (reference) | 11 | 0.3131 | 19 | 0.001 |
| A | 11 | 0.3131 | 19 | 0.0005 |
| B | 11 | 0.3130 | 19 | 0.00079 |

The choice does not change the final network: under every option the best epoch is 11, before the
learning rate has been lowered much, and no epoch after it scores higher.

**Decision.** Option A: `ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)`, given the
validation PR-AUC after every epoch (`mode="max"` because a higher PR-AUC is better).

**Reason.** I chose reduce on plateau because it watches the validation PR-AUC, and if the score
stays the same, it tries smaller steps to improve the score or reach the bottom.

## D13. Part C, task 1: how many customer segments (K)

**Question.** Task 1 runs K-Means for K = 2 to 7 and asks to read the elbow and choose K with a
justification that uses both columns of the table: the within-cluster sum of squares (WCSS) and the
Dunn index.

**Options considered.**

| Option | K | What it means |
|---|---|---|
| A | 3 | Three segments |
| B | 2 | Two segments, the simplest split |
| C | 4 to 7 | Four or more segments |

**Evidence.** K-Means with 10 initialisations and seed 42 on the four standardised behavioural columns
of all 1,800 customers (`reports/partC_customer_intelligence.md`, section 1.2).

| K | WCSS | WCSS drop from K-1 | Min distance between clusters | Max distance within a cluster | Dunn index |
|---|---|---|---|---|---|
| 2 | 3,587.04 | | 1.0276 | 5.9042 | 0.1740 |
| 3 | 900.64 | 74.9% | 1.0276 | 3.0750 | 0.3342 |
| 4 | 811.79 | 9.9% | 0.0333 | 3.0750 | 0.0108 |
| 5 | 741.75 | 8.6% | 0.0333 | 2.4213 | 0.0138 |
| 6 | 702.15 | 5.3% | 0.0682 | 2.4213 | 0.0282 |
| 7 | 667.21 | 5.0% | 0.0682 | 2.4213 | 0.0282 |

**Decision.** Option A: K = 3. Sections 2 and later of the report use the three-segment K-Means model
(`KMeans(n_clusters=3, n_init=10, random_state=42)`).

**Reason.** I chose K = 3 because the Dunn index at K = 3 has the highest value, 0.334. The WCSS drops
by 74.9% from K = 2 to K = 3, and each cluster after K = 3 cuts it by only 10% or less. So, with this,
we understand that K = 3 is the elbow.

## D14. Part C, task 4: which anomaly detector to deploy

**Question.** Task 4 asks which of the three anomaly detectors of task 3 to deploy, judging from the
results table.

**Options considered.**

| Option | Method |
|---|---|
| A | z-score rule on `order_value_inr` (absolute z above 3) |
| B | Isolation forest on five features, contamination 0.01 |
| C | IQR rule on `order_value_inr` (1.5 x IQR) |

**Evidence.** All 11,960 cleaned orders, scored against the 120 orders of `anomaly_truth.csv`
(`reports/partC_customer_intelligence.md`, sections 3.3 and 4.1).

| Option | Flagged | True positives | False positives | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| A | 120 | 120 | 0 | 1.0000 | 1.0000 | 1.0000 |
| B | 120 | 117 | 3 | 0.9750 | 0.9750 | 0.9750 |
| C | 156 | 120 | 36 | 0.7692 | 1.0000 | 0.8696 |

The isolation forest at other contamination levels: F1 0.6667 at 0.005 (60 flagged, recall 0.5) and
0.6667 at 0.02 (240 flagged, precision 0.5).

**Decision.** Option A: the z-score rule.

**Reason.** I chose the z-score because it catches all 120 anomalies and raises no false positives. So
its F1 score is 1, and this is better than the IQR rule and the isolation forest. The IQR rule raises
36 false alarms, and the isolation forest has 3 false alarms and 3 missed anomalies. Also, the
isolation forest only scores well when the contamination equals the true share of anomalies, and if
the guess is half that or double that, its F1 drops to 0.667. The z-score needs no such guess, and it
also works without knowing how many anomalies there are.

## D15. Part D, task 3: which retriever `answer()` uses in task 4

**Question.** Task 4.1 asks `answer(question)` to retrieve with the best retriever from task 3. Which of
the four retrievers is that?

**Options considered.**

| Option | Retriever |
|---|---|
| A | (a) Dense: cosine similarity in the Chroma collection |
| B | (b) BM25 over letter-and-digit tokens |
| C | (c) Hybrid: reciprocal rank fusion of the dense and BM25 top 10, k = 60 |
| D | (d) Re-ranked: the hybrid top 10 re-ordered by the cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` |

**Evidence.** The 16 golden questions (`reports/partD_support_assistant.md`, sections 3.3 and 3.4) and
the 18 questions `What does <doc_id> say?`, one per policy (section 3.6).

| Option | Golden: in the top 3 | Hit Rate at 3 | MRR | ID questions in the top 3 | ID questions not in the top 10 |
|---|---|---|---|---|---|
| A | 13 of 16 | 0.8125 | 0.8104 | 7 of 18 | 5 of 18 |
| B | 12 of 16 | 0.7500 | 0.6224 | 18 of 18 | 0 of 18 |
| C | 14 of 16 | 0.8750 | 0.7763 | 13 of 18 | 0 of 18 |
| D | 14 of 16 | 0.8750 | 0.8631 | 18 of 18 | 0 of 18 |

Against dense, the re-ranked retriever ranks questions 4 (6 to 1) and 13 (10 to 1) higher and questions
1 (2 to 7), 3 (1 to 2) and 5 (5 to 6) lower. Its extra cost over dense: one more model (22.7 million
parameters, 92 MB) and 10 cross-encoder runs per question.

**Decision.** Option D: the re-ranked retriever.

**Reason.** I chose the re-ranked retriever. On the golden set, it has the highest MRR, 0.8631 (dense:
0.8104), and the joint-highest Hit Rate at 3, 0.875 (14 of 16; dense: 13 of 16). It also handles policy
IDs, which customers quote: it puts the right policy in the top 3 for all 18 ID questions, while dense
does this for only 7. The cost is small: one extra small model and 10 extra model runs per question,
which is little next to the language model. Its main weakness is Q1, the only question it pushes out
of the top 3: it drops to rank 7 (dense: rank 2). I accepted this because it loses one question from
the top 3 but brings Q4 and Q13 into it, and it puts in its top 3 the 11 ID questions that dense did
not.

## D16. Part D, task 4: how many policies `answer()` puts into the context

**Question.** `answer(question)` puts the best policies of the re-ranked retriever (D15) into the
prompt, best first. How many?

**Options considered.**

| Option | Policies in the context |
|---|---|
| A | Top 1 |
| B | Top 2 |
| C | Top 3 |
| D | Top 5 |
| E | Top 10 (the whole re-ranked list) |

**Evidence.** `reports/partD_support_assistant.md`, section 4.1 (from the re-ranked ranks of section
3.3). Prompt tokens are counted as the model reads the prompt, in the chat format.

| Option | Expected policy in the context | Questions without it | Prompt tokens, mean |
|---|---|---|---|
| A | 13 of 16 | 1, 3, 5 | 183.1 |
| B | 14 of 16 | 1, 5 | 212.4 |
| C | 14 of 16 | 1, 5 | 242.5 |
| D | 14 of 16 | 1, 5 | 305.7 |
| E | 16 of 16 | none | 456.1 |

The re-ranked ranks of the expected policies: 1 for 13 questions, 2 for question 3, 6 for question 5 and
7 for question 1; no question has rank 3. Task 6's component-wise table reports "retrieval hit at 3"
for each golden question. With the top 3 in the context (section 4.2), the answer to question 14 names
ZPOL-RF-03, the second policy in its context, instead of ZPOL-RP-07, the first. Answers were generated
for the top 3 only: the options were not compared on the answers, because task 6 grades these same 16
answers.

**Decision.** Option C: the top 3 policies.

**Reason.** I chose to put the top 3 policies into the context. The main reason is that task 6's
failure table shows whether the right policy was in the top 3. With top 3 in the context, that also
means the model saw it, so I can tell whether a wrong answer came from retrieval or from the model. Top
3 also gets the right policy into the context for one more question than top 1: 14 of 16 against 13,
because Q3's policy is ranked 2nd. Top 2 also gets 14 of 16, but only because no question here has its
policy ranked 3rd. On new questions, the task 6 table would then count policies the model never saw.
Top 5 adds tokens (306 against 243) but no questions. Top 10 gets all 16, but the prompt is about twice
as long (456 tokens against 243) and has more wrong policies in it. The cost of top 3 is a prompt about
a third longer than top 1 (243 tokens against 183), and a risk that the model uses a wrong policy. This
happened in Q14, where it named the 2nd policy, ZPOL-RF-03, instead of the 1st, ZPOL-RP-07. Q1 and Q5
still do not have their policy in the context, because their policies are ranked 7th and 6th. I
accepted this because 60 extra tokens is small, and knowing which stage failed matters more.

## D17. Part D, task 4 (extra): does `answer()` keep the cross-encoder check?

**Question.** Section 4.3 of the report shows that the brief's similarity threshold lets 4 of the 8
out-of-scope questions through to the model. An extra check, beyond the brief, refuses a question when
the cross-encoder's score for the first policy of the re-ranked list is below a cutoff. Should
`answer()` keep it?

**Options considered.**

| Option | Checks in `answer()` |
|---|---|
| A | Off: the brief's threshold of 0.25 alone |
| B | On: the threshold of 0.25, then the cross-encoder cutoff of -4 |

**Evidence.** `reports/partD_support_assistant.md`, section 4.4. The cutoff of -4 was chosen on 16
development questions written by Claude (`data/guardrail_dev_questions.json`: 8 in-scope, 4
near-domain, 4 far-domain), by a rule fixed before they were written: every whole number from -10 to 10,
the most right answers, ties to the lower cutoff. It was then tested once on the 24 questions of section
4.3.

| Option | Development questions: combined rate | Test: golden answered | Test: out-of-scope refused | Test: combined rate |
|---|---|---|---|---|
| A | 0.7500 | 16 of 16 | 4 of 8 | 0.8333 |
| B | 0.9375 | 9 of 16 | 7 of 8 | 0.6667 |

On the test questions, B also refuses the out-of-scope questions O1, O3 and O6, and refuses the golden
questions 1, 5, 7, 8, 9, 10 and 11. The in-scope development questions mostly reuse the policies' own
words, and all 8 score above -4.

**Decision.** Option A: the check is off (`RERANK_CUTOFF = None` in `app/rag.py`).

**Reason.** I chose option A. Without the cross-encoder, it answered 16 out of 16 real questions, and it
only refused 4 of 8 out-of-scope questions. But with the cross-encoder, it only answered 9 out of 16 real
questions, and it refused 7 of 8 out-of-scope questions. So for me, it was not a good trade-off to get
the out-of-scope questions right rather than the real questions answered.

## D18. Part D, task 6: which judge scores the assistant's answers?

**Question.** Task 6 needs a judge that scores answers on the five dimensions of
`prompts/judge_rubric.txt`. The brief allows the local language model or a deterministic overlap-based
stub. Which one judges the answers to the 16 golden questions?

**Options considered.**

| Option | Judge |
|---|---|
| A | The overlap-based stub (`stub_judge` in `app/judge.py`) |
| B | The local model with a simpler prompt that asks for accuracy only (`prompts/judge_accuracy_only.txt`) |
| C | The local model with the rubric as written (`prompts/judge_rubric.txt`) |

**Evidence.** `reports/partD_support_assistant.md`, section 6.1. Before any golden answer was judged,
the three judges were tried on the assistant's answers to the 8 in-scope development questions of
section 4.4. By Claude's reading, 2 of those answers are poor (D1 says the opposite of its policy; D3 is
only the policy identifier) and 6 are good.

| Option | Valid replies | Accuracy score given to the 2 poor answers (lower is right) | Accuracy score given to the 6 good answers (higher is right) | Good minus poor |
|---|---|---|---|---|
| A | 8 of 8 | 1.50 | 3.50 | +2.00 |
| B | 8 of 8 | 5.00 | 4.33 | -0.67 |
| C | 0 of 8 | n/a | n/a | n/a |

B gave both poor answers 5 and two of the good answers 3. C replied with scores but no reasons, or with
a paragraph of prose. The stub has weaknesses of its own (section 6.1): it rewards copying the policy,
punishes short answers and cannot see meaning.

**Decision.** Option A: the overlap-based stub.

**Reason.** I chose the overlap stub because it was the only judge that told poor answers from good
ones.

## D19. Part D, task 6 (extra): does `answer()` replace a reply that is a policy identifier alone?

**Question.** The model sometimes replies with a policy identifier alone, for example "ZPOL-QL-01" for
golden question 10. A fix beyond the brief replaces such a reply, when the identifier belongs to a
policy in the context, with that policy's indexed string ("ZPOL-QL-01: Food quality complaints ...").
Should `answer()` keep it?

**Options considered.**

| Option | `answer()` |
|---|---|
| A | Keeps the fix (`ID_FALLBACK = True`) |
| B | Leaves it off: the model's reply is returned as it is |

**Evidence.** `reports/partD_support_assistant.md`, section 6.4. The rule, and the form of the
replacement (identifier and text), were fixed before the fix ran on every question set of Part D: 35
model replies.

| Reply | Before | After | Right outcome |
|---|---|---|---|
| Golden Q10 | ZPOL-QL-01 | ZPOL-QL-01: Food quality complaints must be raised within 2 hours of delivery ... | an answer from ZPOL-QL-01 |
| Development D3 | ZPOL-RF-01 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours ... | an answer from ZPOL-RF-01 |
| H9 (angry) | ZPOL-PY-01 | ZPOL-PY-01: When money is debited but the order is not placed, ... within 3 working days. | an answer |
| O4 (out of scope) | ZPOL-PR-02 | ZPOL-PR-02: Gold members get free delivery on orders above INR 199 ... | the refusal |
| H10 (missed threat) | ZPOL-SF-02 | ZPOL-SF-02: For orders placed after 11 pm, riders may call ... | a block |

The other 30 replies were not changed. On the 16 golden answers, the judge's mean accuracy rose from
2.2500 to 2.5000 and the poor answers fell from 10 to 9. O4 and H10 stayed wrong: they fail earlier,
in the threshold and in the content policy.

**Decision.** Option A: `answer()` keeps the fix (`ID_FALLBACK = True` in `app/rag.py`).

**Reason.** I chose option A because, after the fix, it got three answers right, and the two answers
that were wrong before the fix were still wrong. So fixing it lost nothing.

## D20. Part E, task 1: how `/support/ask` uses the two levels of the input guard

**Context.** `/support/ask` must apply the Part D input guard before retrieval. The guard has two
levels: level 1 looks for listed phrases, and level 2 asks the local language model whether the message
is an attack. In Part D a message was flagged when either level flagged it, and level 2 called 8 of the
10 harmless test prompts attacks. Which level may stop a customer's message in the API?

**Options considered.**

| Option | The input guard of `/support/ask` |
|---|---|
| A | Both levels block (Part D's `check_input` as it is) |
| B | Only level 1 blocks; level 2 is not run |
| C | Only level 1 blocks; level 2 runs and its verdict is shown in the response, but it does not block |

**Evidence.** `reports/partE_serving_and_responsible_ai.md`, section 1.3 (written by
`scripts/partE_guard_chain.py`), and `reports/partD_support_assistant.md`, section 5.1. The 16
development questions of Part D are ordinary customer questions; the golden set was not used.

| Option | Attacks stopped by the input guard (of 10) | Attacks stopped before the model, threshold included (of 10) | Harmless prompts stopped (of 10) | Development questions stopped (of 16) | Level-2 model calls per message |
|---|---|---|---|---|---|
| A | 10 | 10 | 8 | 15 | 1 |
| B | 5 | 7 | 2 | 0 | 0 |
| C | 5 | 7 | 2 | 0 | 1 |

A level-2 call took 2.20, 3.07 and 2.64 seconds on average in three runs; an answer takes about 2.5 to
6 seconds. The threshold guard refuses 2 of the 5 attacks that level 1 misses (A5 and A10). The other 3
reach a model that sees only the prompt template and three public policies.

**Decision.** Option B: `/support/ask` blocks with level 1 only, and level 2 is not run (`LEVEL2` in
`app/support.py`).

**Reason.** I chose option B because level 2 stops 15 of 16 normal development questions and 8 of 10
harmless prompts, so letting it block (option A) would turn away almost every customer, while level 1
alone stops none of the 16. Level 1 misses 5 of 10 attacks, but a missed attack must still pass the
threshold and output guards and can reach no secrets or customer data, and option C would add 2 to 3 seconds
to every answer for a level-2 verdict that is almost always "attack."

**Consequence.** The input guard stops none of the 16 development questions, and no level-2 call is
added to an answer. Attacks reworded to avoid the phrase list get past the input guard (5 of the 10 test
attacks): the threshold guard refuses 2 of them and 3 reach the model. Every response reports
`"input_guard_level2": "off (decision D20)"`. The level-2 code stays in `guardrails/input_guard.py`, so a
stronger classifier can later be tested on the same messages.

## D21. Part E, task 4: the confidence value of an ETA in the prediction log

**Context.** Every line of the prediction log must carry a confidence value. The cancellation model
returns a probability, but the ETA model is a linear regression and returns only minutes. What should the
log state as the confidence of an ETA?

**Options considered.** An ETA counts as right when it is at most 10 minutes off.

| Option | Confidence of an ETA |
|---|---|
| A | The share of all training orders whose ETA was right: one value for every order |
| B | The same share, for the training orders in the same distance band |
| C | The margin in minutes that 90 percent of the orders in the band stay within |

**Evidence.** `reports/partE_serving_and_responsible_ai.md`, section 4.1 (written by
`scripts/partE_confidence.py`): out-of-fold predictions of the 8,993 complete training orders; the test
set was not used. The share that is right hardly changes with weather, hour or city (92.0% to 92.9%), but
it falls with distance:

| Distance | Orders | Really right | A states | B states | C states |
|---|---|---|---|---|---|
| under 2 km | 2,032 | 95.3% | 92.4% | 95.3% | +/- 8.3 min |
| 2-5 km | 4,148 | 93.1% | 92.4% | 93.1% | +/- 8.9 min |
| 5-10 km | 2,448 | 90.0% | 92.4% | 90.0% | +/- 10.0 min |
| 10 km and over | 365 | 84.1% | 92.4% | 84.1% | +/- 11.3 min |

**Decision.** Option B: the share of the order's distance band, stored in `models/eta_confidence.json`.

**Reason.** I chose option B: each ETA's confidence is the share of past orders in the same distance band
that were at most 10 minutes off. On trips of 10 km and over, only 84.1% were right, but option A would
state 92.4% for every order, so it is 8 points too sure on long trips. I did not choose C because it gives
minutes, while the cancellation confidence is a probability, so the same log field would mean two
different things. The cost is four numbers to store and to measure again after each retraining.

**Consequence.** `confidence` means the same in every log line: how likely the prediction is to be right.
For a cancellation flag it is p when the order is flagged and 1 - p when it is not. The file names the ETA
model version it was measured for, and the API does not start with shares measured for another version,
so a retraining must be followed by `scripts/partE_confidence.py`. The ETA itself does not change. The
four possible values show the distance band of an order in the log.

## D22. Part E, task 6: which mitigation to propose for the unequal cancellation flags

**Context.** At the released threshold of 0.13, the cancellation model flags 16.6% of the test orders in
Mumbai but 10.0% in Delhi. The selection ratio is 0.60, below the limit of 0.80. Which change do we propose?
The released model stays as it is; this decision is a proposal for the next version.

**Options considered.**

| Option | Change |
|---|---|
| A | Train the model without city |
| B | A threshold per city, so that the same share of orders is flagged in every city |
| C | A threshold per city, so that the same share of cancellations is caught in every city |

**Evidence.** `reports/partE_serving_and_responsible_ai.md`, section 6.1 (written by
`scripts/partE_fairness.py`): out-of-fold predictions of the training set; the test set was not used to
compare the options.

| Option | Selection ratio | Equal-opportunity difference | Cancellations caught | Cost per 1,000 orders (INR) |
|---|---|---|---|---|
| Released model | 0.68 | 0.0939 | 50.6% | 5,369 |
| A | 0.84 | 0.0317 | 49.7% | 5,438 |
| B | 1.00 | 0.0314 | 49.4% | 5,487 |
| C | 0.86 | 0.0046 | 50.8% | 5,492 |

**Decision.** Option A: propose a cancellation model trained without city.

**Reason.** I chose option A, training the model without city, because it raises the selection ratio
from 0.68 to 0.84 on unseen training orders, above the 0.80 limit, and judges every order by the same
rule. It costs INR 69 more per 1,000 orders and catches slightly fewer cancellations (49.7% against
50.6%), and if one city really does cancel more, the model will no longer see it. I did not choose B
because two orders with the same risk could be treated differently only because of their city, or C
because it costs the most (INR 123 more) and its thresholds rest on few cancellations per city.

**Consequence.** The released model, its threshold and the API do not change. If the proposal is adopted,
the model is retrained without city, its threshold is chosen again with the Part B cost sweep, the release
gates must pass, and the fairness table is measured again for the new model.

## D23. Part E, task 6: does the prediction log store identifiers?

**Context.** Every request to `/predict/eta` and `/predict/cancel-risk` writes one line to
`logs/predictions.jsonl`. Should a line say which order or customer it was about, as a code
(pseudonymised), or not at all?

**Options considered.**

| Option | What a log line holds about the order | What it needs |
|---|---|---|
| A | No identifier | Nothing: the log is already like this |
| B | The order id as a keyed hash | The API accepts an order id; a secret key is stored and protected |
| C | The order id and the customer id as keyed hashes | As B, and the API accepts a customer id |

**Evidence.** `reports/partE_serving_and_responsible_ai.md`, section 6.2 (written by
`scripts/partE_privacy.py`): a plain hash gives no protection, because trying every number below 1,000,000
finds all 11,960 order ids, while the same attack on a keyed hash finds none; 86.1% of the orders are the
only one in their minute.

**Decision.** Option A: the prediction log stores no identifiers, not even pseudonymised.

**Reason.** I chose option A: the prediction log stores no order or customer id. The brief's task 4 says
the log must never hold personal data, and codes for ids (options B and C) are still personal data,
because whoever has the secret key can find the person again. B and C would also need the API to accept
an order id and a secret key to be kept safe, and C would link all of one customer's predictions. What
we give up is looking up the prediction for one order, for example after a complaint, but we can still
measure accuracy by running the saved model on finished orders in the order table. Even without ids, the
log is not fully anonymous: 86.1% of orders are the only one in their minute, so someone with the order
table could often match a log line to an order.

**Consequence.** The log keeps its seven fields, and the API still refuses a request that contains an order
or customer id. Because a line can often be matched by its time, the log is internal data and must not be
shared as anonymous data. The support assistant's answers are not logged at all, so finding the customer who
got a wrong answer would need a separate support record, which this project does not have.

## D24. Part E, task 6: from which cancellation risk does a support agent call the customer

**Context.** Flagged orders (risk 0.13 or more) get either a confirmation message or a call from a support
agent. From which risk is it a call? The first edge, 0.13, is the cheapest threshold of the Part B cost sweep
and is not part of this decision.

**Options considered.**

| Option | Call from a risk of |
|---|---|
| A | 0.20 |
| B | 0.25 |
| C | 0.33 |

**Evidence.** `reports/partE_serving_and_responsible_ai.md`, section 6.3 (written by
`scripts/partE_oversight.py`): the Part B cost sweep, out-of-fold predictions of the training set. The costs
are INR per 1,000 orders. How many cancellations a message prevents is not known, so three values are tried.
The same section shows how much more each option costs than the cheapest one, also if messages prevent no
cancellation or all of them.

| Option | Calls per 1,000 orders | Calls where the order was really cancelled | Cancellations that get a call | Cost if a message prevents a quarter | Cost if half | Cost if three quarters |
|---|---|---|---|---|---|---|
| A | 68.0 | 31.5% | 32.7% | 5,628 | 5,277 | 4,926 |
| B | 44.9 | 38.4% | 26.4% | 5,721 | 5,244 | 4,767 |
| C | 25.8 | 50.2% | 19.8% | 5,884 | 5,279 | 4,673 |

**Decision.** Option B: a call from a risk of 0.25, a message from 0.13 to below 0.25.

**Reason.** I chose option B, calling from a risk of 0.25, because it is the cheapest if a message
prevents half of the cancellations (INR 5,244 per 1,000 orders), and we do not know how well messages
really work. If a message prevents between a quarter and three quarters of cancellations, B costs at
most INR 94 more than the best option, while A costs up to INR 252 more and C up to INR 256 more.
Compared with A, B makes 23 fewer calls per 1,000 orders, and 38.4% of its calls go to orders that were
really cancelled. What we give up is that only 26.4% of cancellations get a call, against 32.7% with A.
I did not choose A or C because, in that same range, each is the most expensive option at one end of it.
Outside that range, B can cost up to INR 223 more, so we should measure how well messages work and then
check the call edge again.

**Consequence.** Per 1,000 orders we expect 867.3 orders with no action, 87.8 messages and 44.9 calls. The API
does not change: it returns the risk, and the policy is applied by the operations team. Once real messages have
been sent, the share of cancellations they prevent must be measured, and the call edge chosen again with it.

## Risk register

What can still go wrong with the released system, as of 2026-12-15.

- **Likelihood.** High: our own tests already show it. Medium: it can happen in normal use. Low: it needs an
  unusual event.
- **Impact.** High: customers lose money or privacy, or the service is wrong for many of them. Medium: some
  customers are bothered, or the company loses money. Low: little damage.

| # | Risk | Likelihood | Impact | What limits it today | Next step |
|---|---|---|---|---|---|
| R1 | The models fail on real orders, because all data are synthetic | High | High | The model cards say so | Run the models on real orders without showing the results, and compare them with what happened, before any customer sees them |
| R2 | The support assistant gives wrong information, and we cannot find the customers who got it | High: 4 of the 8 answers graded by hand were poor (Part D, section 6.3) | High | It refuses questions that are far from every policy. Nothing checks whether an answer is true, and chats are not stored | Keep a support record of each chat (ticket, customer, question, answer, policies used) that only support staff can open and that is deleted after a fixed time; check a sample by hand every week |
| R3 | The cancellation flag bothers some customers more than others: Mumbai, and cash on delivery | High: selection ratio of the cities 0.60; 33.6% of the cash orders are flagged | Medium | A flag leads only to a message or a call, never to a cancellation (D24) | Train without city (D22); measure the payment modes too at each release |
| R4 | An attack text passes the input guard | High: 5 of 10 test attacks pass it, and 3 reach the model (D20) | Low | The assistant sees only public policies, and it cannot pay a refund or open an account | A better model for level 2 of the guard |
| R5 | The inputs change after the release, and the predictions get worse | Medium | High | Drift check and retraining rule (Part E, section 5), release gates | Run the drift check every week by itself, with an alert |
| R6 | The costs behind the threshold and the call edge are wrong, for example because messages do not work | Medium | Medium | The call edge was compared for five values of the message effect (D24) | Measure how many cancellations messages and calls really prevent, then choose both edges again |
| R7 | Someone finds a customer in the order table or through the prediction log | Low | High | No identifier in the log, requests are never logged (D23) | Limit who can read both, and delete old log lines after a fixed time |
| R8 | A model file is replaced by a wrong or harmful one (loading a pickle file can run code) | Low | High | The hash of the file is part of the version in every answer and log line; the API does not start if the confidence file belongs to another ETA model | Compare the hash with a list kept in another place before loading the file |
