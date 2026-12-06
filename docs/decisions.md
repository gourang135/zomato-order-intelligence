# Decisions

Choices the brief left open: the options weighed, the evidence and the reason for each. Choices
the brief itself fixes (for example median and mode imputation in Part A) are not listed here.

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
