# Part B, Stage 1: Delivery-time (ETA) model

How the delivery-time estimate shown to customers is built, chosen and checked. Everything here
is produced by `scripts/partB_eta_model.py`.

> Each table is written by the script between hidden `BEGIN generated` and `END generated`
> markers. To change a number, re-run the script rather than editing the table. Everything
> outside the markers is analysis, written by hand.

**Protocol.** The test set never chooses anything. Every choice (features, k, penalty strength,
tuned parameters, the final model) is made with 5-fold cross-validation on the training set or
with the ETA validation split (section 1.2). The test set is scored once, for the chosen model,
after every choice has been made. The baseline's test RMSE below is a reporting figure only.

## 1. Problem framing

**Business brief:** "show customers a delivery time they can trust."

| Element | Choice |
|---|---|
| Unit of prediction | One order, at the moment the estimate is shown to the customer |
| Target | `delivery_time_min`: minutes from placing the order to delivery |
| Problem type | Supervised regression (the target is a continuous number of minutes) |
| Success metric | RMSE (root mean squared error), in minutes; MAE and R-squared are reported beside it for the final model |
| Baseline | Predict the training-set mean for every order, whatever its features |
| Success criterion | The final model's test RMSE is at least 30 percent below the baseline's test RMSE |

### 1.1 Baseline and success target

<!-- BEGIN generated:framing -->
| Quantity | Value |
|---|---|
| Training orders / test orders | 9,568 / 2,392 |
| Baseline prediction: training-set mean of delivery_time_min (min) | 53.92 |
| Baseline RMSE on the test set (min) | 14.750 |
| Success target: final test RMSE at most 70% of the baseline (min) | 10.325 |
<!-- END generated:framing -->

### 1.2 ETA validation split

One 80/20 random split of the training set (`train_test_split(train, test_size=0.2,
random_state=42)`, defined once in `src/features.py`). It gives every `val_rmse` in the
experiment log, the random-forest comparison and the XGBoost early stopping.

<!-- BEGIN generated:validation_split -->
| Part of the training set | Rows | Mean delivery_time_min |
|---|---|---|
| Fit part (80%) | 7,654 | 53.88 |
| ETA validation split (20%) | 1,914 | 54.07 |
<!-- END generated:validation_split -->

**Analysis (draft, to rewrite in your own words)**

A delivery time the customer can trust is one that is rarely far off. RMSE squares each error
before averaging, so one 20-minute miss weighs as much as sixteen 5-minute misses: it punishes
exactly the large misses that break trust, and it is in minutes, so it reads directly. The
baseline knows nothing about the order and always says 53.92 minutes; its test RMSE is almost
the same as the spread (standard deviation) of delivery times, because predicting the mean
leaves all of that spread as error. Any useful model must beat it by a wide margin, so the bar
is set at a 30 percent cut. All training orders are used, including the 626 that were later
cancelled: when the estimate is shown, nobody knows yet which orders will be cancelled.

## 2. Features and leakage register

`build_features(df, freq_counts)` in `src/features.py` turns order rows into model inputs. It
learns nothing from the rows it receives. The one thing it needs from the training set, the
restaurant counts `freq_counts` (`train["restaurant_id"].value_counts().to_dict()`), is computed
once and passed in. In every pipeline the function is the first step,
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so the counts are
stored inside the saved pipeline and are never recomputed from new data. The counts use no
target, so computing them once on the whole training set, rather than inside each
cross-validation fold, is acceptable: they reveal nothing about delivery times.

### 2.1 Engineered features

<!-- BEGIN generated:engineered_features -->
| Feature | Built from | Rule | Training set |
|---|---|---|---|
| is_peak_hour | order_ts | 1 if the order hour is 19, 20 or 21, else 0 | 39.5% of orders; mean delivery 56.9 min at peak vs 52.0 min otherwise |
| hour_sin, hour_cos | order_ts | sin(2 pi hour / 24) and cos(2 pi hour / 24) | orders from 10:00 to 23:59; both values between -1 and 1 |
| restaurant_freq | restaurant_id and freq_counts | number of training orders of the restaurant; 0 if it has none | 240 restaurants, 21 to 63 orders each (median 40); test orders with an unseen restaurant: 0 |
| distance_x_rain | distance_km, weather | distance_km if weather is rain or heavy_rain, else 0 | non-zero for 28.3% of orders (mean 4.21 km) |
| distance_band | distance_km | under 2 km / 2-5 km / 5-10 km / 10 km and over (fixed cut points) | under 2 km 2,075 orders, mean 41.5 min; 2-5 km 4,239 orders, mean 50.6 min; 5-10 km 2,495 orders, mean 65.2 min; 10 km and over 371 orders, mean 86.5 min; missing distance 388 |
<!-- END generated:engineered_features -->

### 2.2 Leakage register

The question for every column: is the value known at the moment the estimate is shown, at
checkout, before the order is placed? Decision D3 (`docs/decisions.md`) settles
`prep_time_min` and `rider_load`: both are excluded, because neither exists at checkout.

<!-- BEGIN generated:leakage_register -->
| Column | Source | Status | Reason |
|---|---|---|---|
| order_id | orders.csv | Excluded | Identifier. Its value says nothing about delivery time; a model could only memorise rows. |
| customer_id | orders.csv | Excluded | Identifier of 1,800 customers. As a number it has no meaning, and one dummy per customer would memorise individuals instead of learning patterns. |
| restaurant_id | orders.csv | Transformed | Not used as a raw number. It is the key for joining restaurants.csv and becomes restaurant_freq (number of training orders of the restaurant). |
| order_ts | orders.csv | Transformed | Known at checkout. The raw text is not used; it becomes is_peak_hour, hour_sin and hour_cos. |
| city | orders.csv | Kept | Known at checkout. |
| items | orders.csv | Kept | Known at checkout (the basket). |
| order_value_inr | orders.csv | Kept | Known at checkout (the basket). |
| distance_km | orders.csv | Kept | Known at checkout (restaurant and delivery address are known). Also gives distance_x_rain and distance_band. |
| prep_time_min | orders.csv | Excluded (D3) | Not known when the estimate is shown: the kitchen's actual preparation time exists only once the order has been placed and cooked. avg_prep_min stands in for it. |
| rider_load | orders.csv | Excluded (D3) | Not known when the estimate is shown: a rider is assigned only after the order is placed. |
| weather | orders.csv | Kept | Known at checkout (current weather). Also gives distance_x_rain. |
| payment_mode | orders.csv | Kept | Known at checkout (chosen while paying). |
| promo_used | orders.csv | Kept | Known at checkout. |
| delivery_time_min | orders.csv | Excluded | The target: the value the model predicts. |
| cancelled | orders.csv | Excluded | Outcome recorded after the order (the Stage 2 target); not known at checkout. |
| refund_issued | orders.csv | Excluded | Recorded after the order outcome; refunded orders were slower on average, so the flag carries information about the answer. |
| is_value_outlier | added in Part A | Excluded | A flag computed from order_value_inr with training fences: no information beyond order_value_inr, which is kept. |
| cuisine | restaurants.csv | Kept | Property of the restaurant, known before any order. |
| rating | restaurants.csv | Kept | Property of the restaurant, known before any order. |
| avg_prep_min | restaurants.csv | Kept | Property of the restaurant, known before any order. Assumption: it is computed from past orders only; if it included the test orders' own prep times it would leak slightly. |
| price_tier | restaurants.csv | Kept | Property of the restaurant, known before any order. |
<!-- END generated:leakage_register -->

<!-- BEGIN generated:serving_columns -->
Serving input columns (the raw fields a request must carry): `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`, `promo_used`.
<!-- END generated:serving_columns -->

### 2.3 Preprocessing and rank check

After `build_features`, a column transformer prepares the model inputs, inside the same
scikit-learn pipeline (`make_eta_pipeline` in `src/features.py`). Numeric columns: gaps filled
with the training median, then scaled to mean 0 and standard deviation 1. Categorical columns:
gaps filled with the training mode, then one-hot encoded, with categories never seen in
training encoded as all zeros (`handle_unknown="ignore"`). Every imputation value, scaling
parameter and category list is learned when the pipeline is fitted, so on training data only:
inside cross-validation, on the training folds only. The models receive only the serving input
columns of section 2.2.

The linear-family models (linear regression, Ridge, Lasso, ElasticNet) use
`OneHotEncoder(drop="first", handle_unknown="ignore")`. With every dummy kept next to an
intercept, the dummies of one variable always sum to 1, which equals the intercept column: the
design matrix is rank-deficient and the individual coefficients are not identifiable. Tree-based
models keep the full one-hot encoding. Rank of the design matrix of the training set, with a
column of ones added for the intercept:

<!-- BEGIN generated:rank_check -->
| Preprocessing | Rows | Columns with intercept (X.shape[1] + 1) | Rank | Full column rank |
|---|---|---|---|---|
| drop="first" (linear family) | 9,568 | 30 | 30 | yes |
| full one-hot (tree models, for contrast) | 9,568 | 35 | 30 | no |
<!-- END generated:rank_check -->

Each dropped category becomes the baseline of its variable: a dummy's coefficient is the
difference from that baseline, not an absolute effect.

<!-- BEGIN generated:baseline_categories -->
| Variable | Baseline (dropped) category |
|---|---|
| city | Bengaluru |
| weather | clear |
| payment_mode | card |
| cuisine | Biryani |
| distance_band | under 2 km |
<!-- END generated:baseline_categories -->

### 2.4 What excluding `prep_time_min` and `rider_load` costs (decision D3)

Linear regression with the pipeline above, 5-fold cross-validation on the training set only.
Options B and C only measure the cost of decision D3; they are not candidate models.

<!-- BEGIN generated:d3_options -->
| Option | CV RMSE mean (min) | CV RMSE std (min) | Cut vs training mean (%) |
|---|---|---|---|
| No features: training mean | 14.555 | 0.291 | 0.000 |
| A (chosen): neither column | 5.994 | 0.155 | 58.817 |
| B: add rider_load | 5.416 | 0.169 | 62.787 |
| C: add rider_load and prep_time_min | 4.793 | 0.146 | 67.071 |
<!-- END generated:d3_options -->

## 3. Linear regression and k-nearest neighbours

Both models use the pipeline of section 2 (features scaled). Linear regression uses
`drop="first"`. k-nearest neighbours keeps the full one-hot encoding: with `drop="first"`, the
baseline category of a variable would sit closer to every other category than those categories
sit to each other, which distorts the distances. Every configuration below is a run in
`experiments/experiment_log.csv`.

### 3.1 Choosing k

5-fold cross-validation on the training set (`KFold(5, shuffle=True, random_state=42)`) over the
odd values of k from 3 to 31; the k with the lowest mean CV RMSE is chosen.

<!-- BEGIN generated:knn_k_table -->
| Run | k | CV RMSE mean | CV RMSE std |
|---|---|---|---|
| R003 | 3 | 8.307 | 0.110 |
| R004 | 5 | 7.874 | 0.157 |
| R005 | 7 | 7.675 | 0.182 |
| R006 | 9 | 7.586 | 0.198 |
| R007 | 11 | 7.526 | 0.209 |
| R008 | 13 | 7.516 | 0.190 |
| R009 | 15 | 7.505 | 0.194 |
| R010 | 17 | 7.505 | 0.187 |
| R011 | 19 | 7.510 | 0.195 |
| R012 | 21 | 7.528 | 0.192 |
| R013 | 23 | 7.545 | 0.194 |
| R014 | 25 | 7.558 | 0.203 |
| R015 | 27 | 7.565 | 0.197 |
| R016 | 29 | 7.574 | 0.211 |
| R017 | 31 | 7.589 | 0.211 |

Chosen k = **15** (lowest mean CV RMSE).
<!-- END generated:knn_k_table -->

### 3.2 Linear regression: the three largest coefficients

Fitted on the whole training set. Numeric features are scaled, so their coefficient is the
change in minutes for one standard deviation more (also converted to the feature's own unit).
A dummy's coefficient is the difference in minutes from its variable's baseline category (section
2.3), not an absolute effect.

<!-- BEGIN generated:linear_top3 -->
| Rank | Feature | Coefficient | Meaning |
|---|---|---|---|
| 1 | weather = heavy_rain | 14.005 | +14.00 min compared with the baseline weather = clear, other features fixed |
| 2 | distance_km | 11.412 | +11.41 min per standard deviation (2.71 km), i.e. +4.21 min per km, other features fixed |
| 3 | weather = rain | 5.910 | +5.91 min compared with the baseline weather = clear, other features fixed |

Intercept: 51.55 min (an order with every numeric feature at its training mean and every categorical variable at its baseline category).
<!-- END generated:linear_top3 -->

### 3.3 Task 3 models compared

CV RMSE: 5-fold cross-validation on the training set. Val RMSE: fitted on the 80 percent fit
part, scored on the ETA validation split.

<!-- BEGIN generated:task3_summary -->
| Run | Model | CV RMSE mean | CV RMSE std | Val RMSE |
|---|---|---|---|---|
| R001 | Baseline (training mean) | 14.555 | 0.291 | 14.309 |
| R002 | LinearRegression | 5.994 | 0.155 | 6.017 |
| R009 | KNeighborsRegressor (k = 15) | 7.505 | 0.194 | 7.391 |
<!-- END generated:task3_summary -->

**Analysis (draft, to rewrite in your own words)**

Linear regression cuts the CV RMSE from 14.56 minutes (the training mean) to 5.99, already far
past the 30 percent target. Its largest coefficients agree with Part A, where distance and
weather were the strongest drivers of delivery time: heavy rain adds about 14
minutes compared with clear weather, rain about 6, and each kilometre about 4.2 minutes, other
features held fixed. k-nearest neighbours does worse (7.51 at k = 15). The CV RMSE falls
quickly from k = 3 (8.31), where a prediction averages only three neighbours and follows their
noise, flattens around k = 13 to 19, then rises slowly as the neighbourhoods get too wide. A
likely reason KNN trails: it treats every scaled column as equally important when it measures
distance, so features with almost no effect (cuisine, city, payment mode) push genuinely similar orders apart, while the
linear model simply gives those features coefficients near zero. The relationship is also close
to a straight line in distance, which is the shape linear regression assumes. The CV and
validation RMSE agree within about 0.25 minutes for every model, so the scores are stable.

## 4. Regularisation: Ridge, Lasso and ElasticNet

All three add a penalty on the size of the coefficients to the linear regression of section 3
(same pipeline, `drop="first"`). The penalty strength `alpha` is chosen by 5-fold
cross-validation on the training set, over a logarithmic grid with two values per power of ten:
13 values from 0.01 to 10,000 for Ridge, 11 values from 0.0001 to 10 for Lasso and ElasticNet.
ElasticNet also mixes the two penalties through `l1_ratio` (0 would be pure Ridge, 1 pure Lasso),
chosen from 0.2, 0.5, 0.8 and 0.95 in the same search. The setting with the lowest mean CV RMSE
is chosen. "Coefficients exactly 0" counts the zero coefficients of each setting refitted on the
whole training set. Every setting is a run in the experiment log.

### 4.1 Ridge

<!-- BEGIN generated:ridge_grid -->
| Run | alpha | CV RMSE mean | CV RMSE std | Coefficients exactly 0 |
|---|---|---|---|---|
| R018 | 0.01 | 5.9943 | 0.1548 | 0 |
| R019 | 0.031623 | 5.9943 | 0.1548 | 0 |
| R020 | 0.1 | 5.9943 | 0.1548 | 0 |
| R021 | 0.316228 | 5.9943 | 0.1548 | 0 |
| R022 | 1 | 5.9943 | 0.1548 | 0 |
| R023 | 3.16228 | 5.9943 | 0.1548 | 0 |
| R024 | 10 | 5.9952 | 0.1548 | 0 |
| R025 | 31.6228 | 6.0030 | 0.1552 | 0 |
| R026 | 100 | 6.0508 | 0.1569 | 0 |
| R027 | 316.228 | 6.2117 | 0.1592 | 0 |
| R028 | 1000 | 6.5374 | 0.1584 | 0 |
| R029 | 3162.28 | 7.3532 | 0.1739 | 0 |
| R030 | 10000 | 9.3652 | 0.2204 | 0 |
<!-- END generated:ridge_grid -->

### 4.2 Lasso

<!-- BEGIN generated:lasso_grid -->
| Run | alpha | CV RMSE mean | CV RMSE std | Coefficients exactly 0 |
|---|---|---|---|---|
| R031 | 0.0001 | 5.9942 | 0.1548 | 0 |
| R032 | 0.000316 | 5.9941 | 0.1547 | 0 |
| R033 | 0.001 | 5.9938 | 0.1547 | 0 |
| R034 | 0.003162 | 5.9930 | 0.1544 | 0 |
| R035 | 0.01 | 5.9917 | 0.1541 | 5 |
| R036 | 0.031623 | 5.9958 | 0.1549 | 14 |
| R037 | 0.1 | 6.0333 | 0.1566 | 22 |
| R038 | 0.316228 | 6.3125 | 0.1605 | 24 |
| R039 | 1 | 6.9083 | 0.1539 | 25 |
| R040 | 3.16228 | 8.6740 | 0.1828 | 26 |
| R041 | 10 | 13.5031 | 0.3130 | 28 |
<!-- END generated:lasso_grid -->

### 4.3 ElasticNet (mean CV RMSE)

<!-- BEGIN generated:elasticnet_grid -->
| alpha | CV RMSE, l1_ratio = 0.2 | CV RMSE, l1_ratio = 0.5 | CV RMSE, l1_ratio = 0.8 | CV RMSE, l1_ratio = 0.95 |
|---|---|---|---|---|
| 0.0001 | 5.9943 | 5.9943 | 5.9942 | 5.9942 |
| 0.000316 | 5.9942 | 5.9942 | 5.9942 | 5.9941 |
| 0.001 | 5.9945 | 5.9941 | 5.9939 | 5.9938 |
| 0.003162 | 5.9976 | 5.9951 | 5.9936 | 5.9931 |
| 0.01 | 6.0215 | 6.0065 | 5.9955 | 5.9923 |
| 0.031623 | 6.1290 | 6.0764 | 6.0230 | 6.0010 |
| 0.1 | 6.3849 | 6.2911 | 6.1610 | 6.0679 |
| 0.316228 | 6.9326 | 6.7188 | 6.4987 | 6.3683 |
| 1 | 8.4922 | 7.9678 | 7.3254 | 6.9959 |
| 3.16228 | 11.2073 | 10.7872 | 9.8817 | 9.0133 |
| 10 | 13.4239 | 13.6479 | 13.6920 | 13.5973 |
<!-- END generated:elasticnet_grid -->

### 4.4 Chosen settings

<!-- BEGIN generated:regularisation_summary -->
| Run | Model | Chosen setting | CV RMSE mean | CV RMSE std | Val RMSE | Coefficients exactly 0 |
|---|---|---|---|---|---|---|
| R002 | LinearRegression (no penalty) |  | 5.9943 | 0.1548 | 6.0167 | 0 |
| R022 | Ridge | alpha = 1 | 5.9943 | 0.1548 | 6.0163 | 0 |
| R035 | Lasso | alpha = 0.01 | 5.9917 | 0.1541 | 6.0138 | 5 |
| R061 | ElasticNet | alpha = 0.01, l1_ratio = 0.95 | 5.9923 | 0.1542 | 6.0126 | 5 |
<!-- END generated:regularisation_summary -->

### 4.5 The coefficients Lasso sets to zero

<!-- BEGIN generated:lasso_zeros -->
Lasso sets **5 of 29** coefficients exactly to zero.

| Feature | Linear regression | Ridge | Lasso | Meaning of the zero |
|---|---|---|---|---|
| city = Mumbai | -0.083 | -0.083 | 0.000 | no different from the baseline city = Bengaluru, other features fixed |
| city = Pune | -0.115 | -0.115 | 0.000 | no different from the baseline city = Bengaluru, other features fixed |
| payment_mode = cod | -0.122 | -0.121 | 0.000 | no different from the baseline payment_mode = card, other features fixed |
| payment_mode = wallet | -0.164 | -0.163 | 0.000 | no different from the baseline payment_mode = card, other features fixed |
| distance_band = 10 km and over | -0.453 | -0.413 | 0.000 | no different from the baseline distance_band = under 2 km, other features fixed |
<!-- END generated:lasso_zeros -->

**Analysis (draft, to rewrite in your own words)**

Regularisation barely changes the error here. Ridge's CV RMSE is flat at 5.994 minutes for every
alpha from 0.01 to 3.16, the same as plain linear regression, and only gets worse as the penalty
grows (9.37 at alpha = 10,000). Lasso's best setting (alpha = 0.01) is 5.992, better than linear
regression by 0.003 minutes, far less than the 0.15-minute spread between folds. ElasticNet's best
mix is its most Lasso-like one (l1_ratio = 0.95; a ratio of 1 would be Lasso itself, already
searched). The reason is the size of the data: 9,568 orders to estimate 29 coefficients leaves
little noise for a penalty to remove, so linear regression is not overfitting and a penalty can
only add bias.

Lasso's value here is what it removes. At its chosen strength it sets 5 of the 29 coefficients
exactly to zero: Mumbai and Pune are no different from Bengaluru, cash on delivery and wallet are
no different from card, and the "10 km and over" band is no different from "under 2 km" once
`distance_km` is in the model (the straight line in distance already covers long trips). As alpha
grows, more coefficients go to zero: 14 at 0.03, 22 at 0.1, 28 of 29 at 10. Ridge never sets a
coefficient to exactly zero, at any of its 13 strengths.

Why Lasso can and Ridge cannot: Lasso's penalty is alpha × |coefficient|, which pulls a
coefficient towards zero with the same force however small it already is. If a feature improves
the fit by less than that constant pull, the best value is exactly zero. Ridge's penalty is
alpha × coefficient², whose pull is proportional to the coefficient itself: it fades as the
coefficient approaches zero, so keeping a tiny non-zero value always costs almost nothing, and
Ridge shrinks coefficients without ever reaching zero.

One side effect: Lasso raises the coefficient of `distance_x_rain` from 0.02 to 0.11 while
shrinking the two rain dummies slightly (heavy rain from 14.00 to 13.68). The interaction is
non-zero only on rainy orders, so it can carry part of the rain effect. The penalty treats every
coefficient alike, but the numeric features are scaled while the dummies stay 0/1, which is a
likely reason the shift goes that way.

## 5. Tree ensembles: random forest and XGBoost

Both use the pipeline of section 2 with the full one-hot encoding (trees have no intercept, so
the rank problem of section 2.3 does not arise). Both are fitted on the 80 percent fit part of
the ETA validation split (section 1.2) and checked on its 20 percent: the same rows as every
`val_rmse` in the experiment log. Starting settings only; tuning follows in section 6.

### 5.1 Random forest: out-of-bag vs validation

300 trees, other settings at their defaults, `oob_score=True`. Each tree is grown on a bootstrap
sample of the fit part, so about a third of the orders are left out of each tree ("out of bag").
Scoring every order with only the trees that never saw it gives an R-squared without a separate
validation set.

<!-- BEGIN generated:forest_oob -->
| Measure | Value |
|---|---|
| Out-of-bag R-squared (fit part) | 0.8083 |
| R-squared on the ETA validation split | 0.8037 |
| RMSE on the ETA validation split (min) | 6.3393 |
| 5-fold CV RMSE, training set (min) | 6.3713 |
| R-squared on the test set (reporting figure only) | 0.8053 |
<!-- END generated:forest_oob -->

### 5.2 XGBoost with early stopping

Up to 2,000 trees (learning rate 0.05, depth 4, 80 percent row and column sampling), with early
stopping evaluated on the ETA validation split: training stops when the validation RMSE has not
improved for 50 trees, and the best iteration is kept. Early stopping is used only in this fit.
Cross-validation cannot use it (its folds have no validation set, and XGBoost raises an error),
so the CV run fixes the number of trees at the best iteration + 1. Because the validation split
chose the number of trees, the validation RMSE below is slightly optimistic; the CV RMSE is not.

<!-- BEGIN generated:xgb_early_stopping -->
| Measure | Value |
|---|---|
| Best iteration (0-based; trees kept = best iteration + 1) | 137 |
| RMSE on the ETA validation split at the best iteration (min) | 6.090 |
| 5-fold CV RMSE, training set, 138 trees (min) | 6.099 |
<!-- END generated:xgb_early_stopping -->

### 5.3 Random forest: the five most important features

Both methods score the same columns (after one-hot encoding). Impurity-based importance is the
share of the total squared-error reduction that the forest's splits on a column achieve, measured
on the training data while the trees are grown. Permutation importance shuffles one column of the
ETA validation split at a time (10 repeats) and measures how much the RMSE rises, in minutes.

<!-- BEGIN generated:importances -->
| Rank | Impurity-based (training data) | Share of impurity decrease | Permutation (ETA validation split) | RMSE increase when shuffled (min) |
|---|---|---|---|---|
| 1 | distance_km | 0.6334 | distance_km | 9.6254 |
| 2 | avg_prep_min | 0.1294 | avg_prep_min | 2.6978 |
| 3 | distance_x_rain | 0.0558 | distance_x_rain | 1.3393 |
| 4 | is_peak_hour | 0.0235 | is_peak_hour | 0.7341 |
| 5 | order_value_inr | 0.0229 | weather = clear | 0.3499 |

Features in only one top five, ranked by both methods (34 columns in all):

| Feature | Impurity rank | Share of impurity decrease | Permutation rank | RMSE increase when shuffled (min) |
|---|---|---|---|---|
| order_value_inr | 5 | 0.0229 | 28 | -0.0043 |
| weather = clear | 7 | 0.0159 | 5 | 0.3499 |
<!-- END generated:importances -->

**Analysis (draft, to rewrite in your own words)**

The forest's out-of-bag R-squared (0.808) is within 0.005 of its R-squared on the ETA validation
split (0.804): the out-of-bag orders behave like genuinely unseen orders, so the forest's
built-in estimate can be trusted. Neither ensemble beats linear regression yet. The forest's
CV RMSE is 6.37 minutes and XGBoost's 6.10 (138 trees, the best iteration found by early
stopping), against 5.99 for linear regression. Delivery time grows almost in a straight line with
distance, which a linear model captures exactly and a tree can only approximate with steps;
fully grown trees also fit some noise. Tuning in section 6 tests whether that gap closes.

Both importance methods agree on the top four: distance dominates (63 percent of the impurity
decrease; shuffling it raises the validation RMSE by 9.6 minutes), then the restaurant's average
preparation time, `distance_x_rain` and the peak-hour flag. `distance_x_rain` ranks third for the
forest although its linear coefficient was almost zero: it is 0 in clear weather and positive in
rain, so a tree can use it as a rain signal, while the linear model already had the weather
dummies for that. They disagree at rank five. `order_value_inr` is fifth by impurity but 28th of
34 by permutation, and shuffling it does not hurt at all (−0.004 minutes). Impurity importance is
measured on the training data while the trees are grown, and a continuous column with many
distinct values (1,841) offers many split points that deep trees use to fit noise; permutation
importance is measured on held-out orders, so it gives no credit for that.

## 6. Tuning, experiment log and the final model

### 6.1 Protocol

- **Choosing** uses the training set only: 5-fold cross-validation (`KFold(5, shuffle=True,
  random_state=42)`) for every setting, plus the ETA validation split (section 1.2) for each
  run's `val_rmse`.
- **Reporting** uses the test set once, at the end, for the single chosen model.
- **Tuning (decision D5):** an exhaustive grid search for the random forest (200 trees;
  `max_features` 0.33, 0.66 or 1.0 × `min_samples_leaf` 3, 10 or 30: 9 settings) and a random
  search of 30 sampled settings for XGBoost (number of trees 100 to 800, learning rate 0.01 to
  0.3 on a log scale, depth 2 to 8, row sampling 0.6 to 1.0, column sampling 0.5 to 1.0,
  `min_child_weight` 1 to 10, L2 penalty 0.1 to 10 on a log scale). Neither search uses early
  stopping; XGBoost raises an error if `early_stopping_rounds` is set inside cross-validation.
- **Choosing the final model (decision D6):** the one-standard-error rule on the mean CV RMSE,
  over every logged run except the baseline.
- **Experiment log:** every run is a row of `experiments/experiment_log.csv` (decision D4), with
  `data_version` set to the SHA-256 hash of `data/train.csv`. The `test_*` columns are empty in
  every row except the single `FINAL` row.

### 6.2 Random forest: grid search

<!-- BEGIN generated:forest_grid -->
| Run | max_features | min_samples_leaf | CV RMSE mean | CV RMSE std | Val RMSE |
|---|---|---|---|---|---|
| R092 | 0.6600 | 10 | 6.2405 | 0.1406 | 6.2068 |
| R095 | 1.0000 | 10 | 6.2683 | 0.1332 | 6.2395 |
| R088 | 0.3300 | 3 | 6.2768 | 0.1642 | 6.2387 |
| R091 | 0.6600 | 3 | 6.2872 | 0.1507 | 6.2504 |
| R089 | 0.3300 | 10 | 6.3090 | 0.1573 | 6.2610 |
| R094 | 1.0000 | 3 | 6.3277 | 0.1427 | 6.3041 |
| R093 | 0.6600 | 30 | 6.3694 | 0.1538 | 6.3312 |
| R096 | 1.0000 | 30 | 6.3946 | 0.1372 | 6.3689 |
| R090 | 0.3300 | 30 | 6.5349 | 0.1731 | 6.4476 |
<!-- END generated:forest_grid -->

### 6.3 XGBoost: random search

<!-- BEGIN generated:xgb_random_search -->
| Run | colsample_bytree | learning_rate | max_depth | min_child_weight | n_estimators | reg_lambda | subsample | CV RMSE mean | CV RMSE std | Val RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| R124 | 0.8992 | 0.0167 | 4 | 6 | 563 | 0.1207 | 0.8364 | 6.0918 | 0.1485 | 6.0874 |
| R121 | 0.5184 | 0.0795 | 3 | 6 | 324 | 1.8565 | 0.8723 | 6.1076 | 0.1610 | 6.1130 |
| R116 | 0.6478 | 0.0143 | 5 | 4 | 430 | 0.4453 | 0.6488 | 6.1131 | 0.1498 | 6.0916 |
| R100 | 0.7160 | 0.0269 | 4 | 10 | 575 | 8.8616 | 0.6931 | 6.1137 | 0.1549 | 6.1005 |
| R126 | 0.8455 | 0.0373 | 3 | 8 | 740 | 2.2458 | 0.8941 | 6.1193 | 0.1643 | 6.1006 |
| R118 | 0.9304 | 0.0102 | 4 | 9 | 417 | 0.2781 | 0.6479 | 6.1292 | 0.1597 | 6.1152 |
| R123 | 0.8641 | 0.0349 | 5 | 2 | 297 | 0.6276 | 0.9266 | 6.1314 | 0.1446 | 6.1589 |
| R117 | 0.6781 | 0.2185 | 2 | 9 | 382 | 0.7149 | 0.9272 | 6.1402 | 0.1475 | 6.1456 |
| R107 | 0.6943 | 0.0252 | 6 | 8 | 316 | 0.3646 | 0.8171 | 6.1489 | 0.1487 | 6.1396 |
| R108 | 0.5705 | 0.1531 | 2 | 9 | 620 | 3.5034 | 0.6795 | 6.1542 | 0.1639 | 6.1437 |
| R109 | 0.5028 | 0.1602 | 2 | 8 | 774 | 3.8050 | 0.8424 | 6.1729 | 0.1594 | 6.1718 |
| R104 | 0.7476 | 0.0112 | 7 | 1 | 661 | 2.1137 | 0.7247 | 6.1878 | 0.1399 | 6.2035 |
| R102 | 0.8038 | 0.0179 | 8 | 2 | 487 | 7.6631 | 0.8253 | 6.2308 | 0.1368 | 6.2094 |
| R115 | 0.8778 | 0.0218 | 8 | 3 | 185 | 5.7668 | 0.8497 | 6.2328 | 0.1422 | 6.2273 |
| R111 | 0.5318 | 0.0288 | 6 | 3 | 783 | 1.8841 | 0.9549 | 6.2438 | 0.1422 | 6.2713 |
| R101 | 0.5453 | 0.0819 | 5 | 7 | 343 | 1.5305 | 0.6186 | 6.2539 | 0.1426 | 6.2575 |
| R120 | 0.6270 | 0.0232 | 8 | 2 | 486 | 0.3997 | 0.7139 | 6.2949 | 0.1347 | 6.2722 |
| R110 | 0.9632 | 0.0916 | 5 | 7 | 300 | 1.7644 | 0.7324 | 6.2973 | 0.1510 | 6.3173 |
| R099 | 0.8610 | 0.2434 | 3 | 5 | 260 | 0.4060 | 0.8099 | 6.3047 | 0.1588 | 6.2730 |
| R122 | 0.7655 | 0.0459 | 7 | 7 | 538 | 3.3361 | 0.6951 | 6.3709 | 0.1147 | 6.3996 |
| R098 | 0.5500 | 0.0477 | 6 | 4 | 763 | 2.0034 | 0.6226 | 6.3837 | 0.1249 | 6.3923 |
| R114 | 0.9479 | 0.0504 | 6 | 4 | 584 | 0.3152 | 0.7642 | 6.3901 | 0.1381 | 6.4139 |
| R105 | 0.7600 | 0.0642 | 7 | 2 | 655 | 7.5683 | 0.9579 | 6.4617 | 0.1097 | 6.4704 |
| R125 | 0.8388 | 0.0106 | 4 | 3 | 247 | 1.9514 | 0.6697 | 6.5192 | 0.1858 | 6.4667 |
| R113 | 0.7469 | 0.0592 | 8 | 10 | 653 | 0.7563 | 0.6807 | 6.5484 | 0.1183 | 6.6665 |
| R097 | 0.6873 | 0.2537 | 4 | 8 | 800 | 1.5621 | 0.7783 | 6.8786 | 0.1390 | 6.8908 |
| R106 | 0.7989 | 0.2300 | 7 | 7 | 351 | 0.1232 | 0.7301 | 6.9819 | 0.0718 | 7.0867 |
| R112 | 0.7361 | 0.0150 | 7 | 3 | 104 | 1.3260 | 0.9084 | 7.0826 | 0.2020 | 7.0321 |
| R119 | 0.6688 | 0.2471 | 7 | 8 | 332 | 0.6422 | 0.6260 | 7.0892 | 0.1198 | 7.1320 |
| R103 | 0.6927 | 0.0106 | 3 | 4 | 191 | 0.7591 | 0.6488 | 7.4550 | 0.2011 | 7.3817 |
<!-- END generated:xgb_random_search -->

### 6.4 Choosing the final model (decision D6)

<!-- BEGIN generated:selection_rule -->
| Step | Value |
|---|---|
| Candidate runs (all logged runs except the baseline) | 125 |
| Lowest mean CV RMSE | 5.9917 min (R035, Lasso) |
| Its fold standard deviation / sqrt(5) = one standard error | 0.1541 / 2.236 = 0.0689 min |
| Threshold: lowest + one standard error | 6.0606 min |
| Chosen: simplest family within the threshold, then lowest CV RMSE | R002: LinearRegression {} (CV RMSE 5.9943 min) |

| Model family | Runs within one standard error | Its best run | Its CV RMSE mean |
|---|---|---|---|
| LinearRegression | 1 | R002 | 5.9943 |
| Lasso | 7 | R035 | 5.9917 |
| ElasticNet | 22 | R061 | 5.9923 |
| Ridge | 9 | R022 | 5.9943 |
<!-- END generated:selection_rule -->

### 6.5 The final model on the test set

The chosen configuration, refitted on the whole training set, scored once on the test set. The
figures are those of the `FINAL` row of the experiment log.

<!-- BEGIN generated:final_result -->
| Measure | Value |
|---|---|
| Model (run) | LinearRegression (R002) |
| CV RMSE mean / std (training set, min) | 5.994 / 0.155 |
| Val RMSE (fit on the 80% part, min) | 6.017 |
| Test RMSE (min) | 6.118 |
| Test MAE (min) | 4.654 |
| Test R-squared | 0.828 |
| Baseline test RMSE (min) | 14.750 |
| Reduction vs baseline | 58.5% |
| Target: test RMSE at most (min) | 10.325 |
| Target met | yes |
<!-- END generated:final_result -->

**Analysis (draft, to rewrite in your own words)**

Tuning helped the tree models but did not change the ranking. The random forest improved from
6.37 minutes (default settings) to 6.24 with leaves of at least 10 orders and 66 percent of the
features tried at each split: both settings stop the trees from following noise, while leaves of
30 orders were too coarse (6.37 to 6.53). XGBoost's best random setting (6.09: shallow trees of
depth 4, a low learning rate of 0.017 and 563 trees) matched the early-stopped model of section 5
(6.10). Deep trees with high learning rates did worst, and so did too few trees with a very low
learning rate (7.46 for 191 trees at 0.011), which stops learning too early.

The one-standard-error rule settled the choice. The lowest CV RMSE of all 125 candidate runs is
Lasso's 5.9917 minutes; one standard error is 0.069, so every run up to 6.061 counts as equally
good. Only linear-family runs (39 of them) fall under that line; the best tree model, at 6.09, is
outside it. The simplest family under the line is plain linear regression (5.9943), which is
therefore the final model: 0.003 minutes behind Lasso, with no penalty to tune and a coefficient
in minutes for every feature.

Refitted on the whole training set and scored once on the test set, it reaches an RMSE of 6.12
minutes, an MAE of 4.65 and an R-squared of 0.83. That is 58.5 percent below the baseline's 14.75
minutes, so the 30 percent target (at most 10.33 minutes) is met by a wide margin. The test RMSE
is close to the CV (5.99) and validation (6.02) figures, so the model generalises as expected.

## 7. Errors of the final model on the test set

The final model of section 6.5, on the 2,392 test orders. Nothing here chooses anything: the
model was fixed before these figures were computed. A **residual** is the actual delivery time
minus the estimate, so a positive residual means the order arrived later than the estimate
shown to the customer.

### 7.1 Residuals overall

<!-- BEGIN generated:residual_summary -->
| Measure | Value |
|---|---|
| Test orders | 2,392 |
| Mean residual (min) | 0.015 |
| Residual std (min) | 6.119 |
| RMSE (min) | 6.118 |
| MAE (min) | 4.654 |
| Orders within 5 minutes of the estimate | 62.8% |
| Orders more than 10 minutes later than the estimate | 4.5% |
| Orders more than 10 minutes earlier than the estimate | 4.0% |
<!-- END generated:residual_summary -->

### 7.2 Errors by city

<!-- BEGIN generated:errors_by_city -->
| Segment | Orders | Mean actual (min) | Mean residual (min) | Residual std (min) | RMSE (min) | RMSE as % of mean actual |
|---|---|---|---|---|---|---|
| Pune | 473 | 54.455 | -0.372 | 6.701 | 6.705 | 12.312 |
| Mumbai | 525 | 54.198 | 0.092 | 6.112 | 6.107 | 11.267 |
| Delhi | 450 | 53.214 | 0.249 | 5.981 | 5.980 | 11.238 |
| Hyderabad | 426 | 53.117 | 0.075 | 5.895 | 5.888 | 11.085 |
| Bengaluru | 518 | 53.808 | 0.037 | 5.871 | 5.865 | 10.900 |
<!-- END generated:errors_by_city -->

### 7.3 Errors by distance (decision D7)

Cut points 2 and 5 km, fixed before any residual was computed: short (under 2 km), medium (2 to
5 km) and long (5 km and over); a band includes its lower edge. The 91 test orders with no
distance form their own row.

<!-- BEGIN generated:errors_by_distance -->
| Segment | Orders | Mean actual (min) | Mean residual (min) | Residual std (min) | RMSE (min) | RMSE as % of mean actual |
|---|---|---|---|---|---|---|
| short: under 2 km | 535 | 41.839 | 0.384 | 5.013 | 5.023 | 12.006 |
| medium: 2 to 5 km | 1,076 | 50.503 | -0.181 | 5.371 | 5.371 | 10.635 |
| long: 5 km and over | 690 | 68.334 | -0.131 | 6.186 | 6.183 | 9.049 |
| distance missing | 91 | 52.556 | 1.274 | 14.319 | 14.297 | 27.204 |

The pipeline fills a missing distance with the training median, 3.56 km.
<!-- END generated:errors_by_distance -->

### 7.4 Does the error spread widen with distance?

<!-- BEGIN generated:spread_test -->
| Measure | Value |
|---|---|
| Residual std: short / medium / long (min) | 5.013 / 5.371 / 6.186 |
| Std rises from each band to the next | yes |
| Brown-Forsythe test of equal spread across the 3 bands: statistic | 10.716 |
| Brown-Forsythe p-value | 2.33e-05 |
<!-- END generated:spread_test -->

**Analysis (draft, to rewrite in your own words)**

Overall the estimate is unbiased: the mean residual is 0.02 minutes, so the model is neither
late nor early on average, and its whole RMSE (6.12 minutes) is spread around the right centre.
In customer terms, a typical estimate is off by 4.7 minutes (MAE); 62.8 percent of orders arrive
within 5 minutes of the time shown; 4.5 percent, about 1 in 22, arrive more than 10 minutes
later than promised, and 4.0 percent more than 10 minutes earlier. A window of 10 minutes either
side of the estimate would contain 91.5 percent of orders.

Four cities sit close together, between 5.87 and 6.11 minutes. Pune is worse at 6.71, with a
wider spread (6.70) and a slight early bias: its orders arrive 0.37 minutes sooner than estimated
on average. With about 470 orders per city a city's RMSE moves by roughly 0.2 minutes by chance,
so Pune's gap is probably real, but nothing in this table explains it; it is worth checking
before the estimate is trusted there.

The error spread widens with distance: the residual standard deviation rises from 5.01 minutes
for short trips to 5.37 for medium and 6.19 for long ones, and the Brown-Forsythe test rejects
equal spread across the three bands (p = 2.3e-05). Relative to the trip, though, the error
shrinks, from 12.0 percent of the mean delivery time on short trips to 9.0 percent on long ones.
The weak spot is the 91 orders with no distance (3.8 percent of the test set): their RMSE is 14.30
minutes, almost the baseline's 14.75, because the pipeline fills their distance with the training
median (3.56 km) and the model loses its strongest feature. For those customers the estimate is
little better than showing everyone the average. The business translation: make sure the
distance is always available at checkout (it follows from the restaurant and delivery addresses),
show a wider window or no precise time when it is missing, and let the window widen with
distance rather than using one fixed margin for every order.

**Limitations.** These figures come from one random test split drawn from the same period and
cities as the training data, so they do not show how the model holds up when restaurants,
seasons or traffic change after deployment. The model also cannot see kitchen delays or how busy
the rider is (decision D3 leaves out `prep_time_min` and `rider_load`), which is part of the
remaining 6-minute error, and a single error figure understates the uncertainty of long trips,
whose spread is larger.

## 8. The saved model

> **Security warning.** Never load a model file from a source you do not trust. A `.joblib`
> file is a Python pickle, and loading a pickle can run any code it contains. Load
> `models/eta_pipeline.joblib` only from this repository, and first check that its SHA-256
> matches the value below (`Get-FileHash models/eta_pipeline.joblib -Algorithm SHA256` in
> PowerShell, or `sha256sum models/eta_pipeline.joblib` in Bash).

The final model of section 6.5 is saved as one file: the whole fitted pipeline, so the API of
Part E needs no separate feature code or preprocessing.

<!-- BEGIN generated:saved_model -->
| Item | Value |
|---|---|
| File | models/eta_pipeline.joblib |
| Contents | the whole fitted pipeline: build_features (carrying the training restaurant counts), preprocessing and LinearRegression |
| Size | 9,370 bytes (9.2 KB); limit 25 MB |
| Compression | none (the file is already under the limit) |
| SHA-256 | `4592113fcc25685b190eb301718948d93ebd023b62caa762ba6a559549c09ed4` |
| Saved with | Python 3.12.16, scikit-learn 1.9.1, joblib 1.6.0, NumPy 2.5.5, pandas 3.1.2 |
<!-- END generated:saved_model -->

**Loading it.** Run from the repository root with `PYTHONPATH=.` and the library versions of
`requirements.txt`. The file refers to `src.features.build_features` by name instead of
containing its code, and `build_features` reads `data/restaurants.csv` each time it predicts,
so both must be present. A pickle written by one scikit-learn version may not load, or may not
predict the same, in another.

```python
import joblib
import pandas as pd
from src.eta_models import model_input

pipeline = joblib.load("models/eta_pipeline.joblib")  # only a file from this repository
pipeline.predict(model_input(pd.read_csv("data/test.csv").head(5)))
```

### 8.1 Reload check: the first 5 rows of `data/test.csv`

<!-- BEGIN generated:reload_check -->
| order_id | city | distance_km | weather | Actual (min) | Predicted by the reloaded file (min) |
|---|---|---|---|---|---|
| 100,376 | Hyderabad | 3.63 | rain | 44.00 | 52.12 |
| 105,045 | Bengaluru | 0.85 | heavy_rain | 60.50 | 49.89 |
| 105,272 | Pune | 4.46 | clear | 57.00 | 59.20 |
| 104,708 | Pune | 1.20 | clear | 38.60 | 40.52 |
| 101,619 | Delhi | 1.74 | clear | 58.00 | 48.90 |

The reloaded file's predictions are identical to those of the fitted model in memory.
<!-- END generated:reload_check -->
