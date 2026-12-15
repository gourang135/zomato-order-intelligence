# Model card: delivery-time (ETA) model

> The tables between hidden `BEGIN generated` and `END generated` markers are written by
> `scripts/partE_model_cards.py`. The other text is written by hand.

## 1. Model details

<!-- BEGIN generated:card_details -->
| Item | Value |
|---|---|
| Version | `eta_pipeline@4592113fcc25` (file name and the start of its SHA-256 hash) |
| File | `models/eta_pipeline.joblib`, the whole pipeline: features, preprocessing and model |
| Type | linear regression |
| Output | delivery time in minutes, from order to delivery |
| Inputs | `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`, `promo_used` |
| Columns after encoding | 29 |
<!-- END generated:card_details -->

The model was built in Part B, Stage 1 (`reports/partB_eta_model.md`, decision D6). The API serves it at
`POST /predict/eta`.

## 2. Intended use

**Use it to** show a customer the expected delivery time before the order is placed.

**Do not use it to:**

- set a deadline for riders or restaurants, or to judge or punish them (section 7);
- estimate orders without a distance (section 6);
- estimate orders in other cities or from restaurants that are not in `data/restaurants.csv`. The API refuses
  both.

## 3. Training data

<!-- BEGIN generated:card_data -->
| Set | Orders | First and last day | Restaurants | Orders without a distance | Mean delivery time (min) |
|---|---|---|---|---|---|
| training | 9,568 | 2026-01-01 to 2026-04-30 | 240 | 388 | 53.9 |
| test | 2,392 | 2026-01-01 to 2026-04-30 | 240 | 91 | 53.8 |
<!-- END generated:card_data -->

The data are **synthetic**: `data/generate_data.py` creates them, and Part A cleans them. They were split at
random into 80% training and 20% test orders, so both sets cover the same days.

Two columns that affect the delivery time are left out on purpose, because they are not known when the
estimate is shown: `prep_time_min` and `rider_load` (decision D3). `order_id` and `customer_id` are not used
either.

## 4. Metrics on the test set

<!-- BEGIN generated:card_metrics -->
| Estimate | RMSE (min) | MAE (min) | Mean error (min) | At most 10 min off | R-squared |
|---|---|---|---|---|---|
| this model | 6.12 | 4.65 | +0.01 | 91.5% | 0.828 |
| the training mean for every order | 14.75 | 11.36 | -0.13 | 54.1% |  |
<!-- END generated:card_metrics -->

A positive mean error means that orders arrive later than estimated.

## 5. Metrics by segment

<!-- BEGIN generated:card_segments -->
| Split by | Segment | Orders | RMSE (min) | MAE (min) | Mean error (min) | At most 10 min off |
|---|---|---|---|---|---|---|
| City | Bengaluru | 518 | 5.87 | 4.64 | +0.04 | 92.5% |
| City | Delhi | 450 | 5.98 | 4.56 | +0.25 | 92.4% |
| City | Hyderabad | 426 | 5.89 | 4.25 | +0.08 | 93.2% |
| City | Mumbai | 525 | 6.11 | 4.69 | +0.09 | 90.3% |
| City | Pune | 473 | 6.70 | 5.08 | -0.37 | 89.4% |
| Weather | clear | 1,670 | 6.19 | 4.66 | +0.07 | 91.4% |
| Weather | heavy_rain | 184 | 5.71 | 4.63 | -0.54 | 91.3% |
| Weather | missing | 46 | 6.76 | 5.01 | +1.94 | 84.8% |
| Weather | rain | 492 | 5.94 | 4.61 | -0.13 | 92.5% |
| Distance | under 2 km | 535 | 5.02 | 4.09 | +0.38 | 95.7% |
| Distance | 2-5 km | 1,076 | 5.37 | 4.28 | -0.18 | 93.7% |
| Distance | 5-10 km | 582 | 5.90 | 4.73 | -0.42 | 90.9% |
| Distance | 10 km and over | 108 | 7.51 | 5.86 | +1.41 | 78.7% |
| Distance | missing | 91 | 14.30 | 10.44 | +1.27 | 60.4% |
<!-- END generated:card_segments -->

- **Distance matters most.** The error grows with the distance. From 10 km, only 78.7% of the orders arrive at
  most 10 minutes earlier or later than estimated.
- **Without a distance the model is almost useless.** Its RMSE is 14.30 minutes, close to the 14.75 of showing
  everyone the training mean.
- **The cities are close together.** The RMSE goes from 5.87 to 6.70 minutes. Pune has the highest.

## 6. Limitations

- **Synthetic data.** The results do not show how the model would do on real orders.
- **One period.** The data cover January to April 2026. Other seasons are not tested.
- **Some causes of delay are not seen.** The model does not know how busy the kitchen or the rider is.
- **A missing distance is filled with the training median.** The API therefore requires a distance, but the
  saved file alone does not.
- **One number, no range.** 8.5% of the test orders were more than 10 minutes off. The share of orders at most 10
  minutes off is known per distance band (`models/eta_confidence.json`, decision D21), but the customer
  does not see it.

## 7. Ethical considerations

- **Riders.** If an estimate becomes a deadline, riders may ride too fast to meet it. The model cannot see traffic
  or a slow kitchen, so a late order is not proof of a slow rider.
- **Customers.** The mean error is close to zero, so the estimates do not promise shorter times than the real
  ones on average. From 10 km, orders arrive 1.41 minutes later than estimated on average.
- **Fairness.** The generator gives the cities no effect of their own on the delivery time, so the gaps between
  the cities are not a real difference between them. With real data this must be checked again.
- **Privacy.** The inputs hold no customer or order id, but the restaurant and the time of an order can point to
  one person (`reports/partE_serving_and_responsible_ai.md`, section 6.2). The request is therefore never
  logged, and the prediction log holds no identifier (decision D23).

## 8. Monitoring and updates

- `mlops/pipeline_gates.py` blocks a release if the data, the test RMSE or the outputs fail a check.
- `mlops/drift.py` compares new orders with the training data. Section 5.4 of
  `reports/partE_serving_and_responsible_ai.md` says when to retrain.
- After each retraining, run `scripts/partE_confidence.py` and `scripts/partE_model_cards.py` again.
