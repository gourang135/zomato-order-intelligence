# Model card: cancellation-risk model

> The tables between hidden `BEGIN generated` and `END generated` markers are written by
> `scripts/partE_model_cards.py`. The other text is written by hand.

## 1. Model details

<!-- BEGIN generated:card_details -->
| Item | Value |
|---|---|
| Version | `cancel_pipeline@9a8c7c6ff6e3` (file name and the start of its SHA-256 hash) |
| File | `models/cancel_pipeline.joblib`, the whole pipeline: features, preprocessing and model |
| Type | logistic regression |
| Output | probability of cancellation, and a flag from 0.13 |
| Inputs | `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`, `promo_used`, `rider_load` |
| Columns after encoding | 30 |
<!-- END generated:card_details -->

The model was built in Part B, Stage 2 (`reports/partB_cancel_risk.md`). The API serves it at
`POST /predict/cancel-risk`.

## 2. Intended use

**Use it to** choose the placed orders that get a confirmation, once a rider is assigned. The policy is in
section 6.3 of `reports/partE_serving_and_responsible_ai.md` (decision D24): no action below 0.13, a message
from 0.13, and a call from a support agent from 0.25.

**Do not use it to:**

- cancel or refuse an order automatically;
- block cash on delivery, or raise a price for some customers;
- judge a customer: the model sees one order, not the person;
- run another model with the threshold of 0.13, which belongs to this model only.

## 3. Training data

<!-- BEGIN generated:card_data -->
| Set | Orders | First and last day | Restaurants | Orders without a distance | Cancelled |
|---|---|---|---|---|---|
| training | 9,568 | 2026-01-01 to 2026-04-30 | 240 | 388 | 6.5% |
| test | 2,392 | 2026-01-01 to 2026-04-30 | 240 | 91 | 6.6% |
<!-- END generated:card_data -->

The data are **synthetic**: `data/generate_data.py` creates them, and Part A cleans them. They were split at
random into 80% training and 20% test orders, with the same share of cancellations in both.

`refund_issued` and `delivery_time_min` are left out because they are known only after the order ends (leakage),
and `prep_time_min` because it is not known yet when the model runs (decision D8). `order_id` and
`customer_id` are not used either. Order values above INR 2,059 are lowered to that value (decision D10).

## 4. Metrics on the test set

At the released threshold of 0.13, the cheapest one on the training set. A missed cancellation costs INR 120
and a wrong flag INR 15.

<!-- BEGIN generated:card_metrics -->
| Measure | Value | Meaning |
|---|---|---|
| PR-AUC | 0.3467 | a model without skill gets 0.0656, the share of cancelled orders |
| Recall | 52.2% | cancellations that are flagged: 82 of 157 |
| Precision | 26.2% | flags that were right: 82 of 313 |
| Cost per 1,000 orders (INR) | 5,211 | never flagging any order costs 7,876 |
<!-- END generated:card_metrics -->

## 5. Metrics by segment

<!-- BEGIN generated:card_segments -->
| Split by | Segment | Orders | Flagged | Cancelled | Cancellations flagged | Completed orders flagged | Flags that were right |
|---|---|---|---|---|---|---|---|
| City | Bengaluru | 518 | 12.7% | 6.4% | 14 of 33 | 10.7% | 21.2% |
| City | Delhi | 450 | 10.0% | 5.6% | 12 of 25 | 7.8% | 26.7% |
| City | Hyderabad | 426 | 14.1% | 6.8% | 18 of 29 | 10.6% | 30.0% |
| City | Mumbai | 525 | 16.6% | 5.5% | 18 of 29 | 13.9% | 20.7% |
| City | Pune | 473 | 11.6% | 8.7% | 20 of 41 | 8.1% | 36.4% |
| Payment mode | card | 466 | 10.7% | 4.9% | 11 of 23 | 8.8% | 22.0% |
| Payment mode | cod | 482 | 33.6% | 13.1% | 47 of 63 | 27.4% | 29.0% |
| Payment mode | upi | 1,227 | 7.5% | 5.1% | 22 of 62 | 6.0% | 23.9% |
| Payment mode | wallet | 217 | 4.1% | 4.1% | 2 of 9 | 3.4% | 22.2% |
| Weather | clear | 1,670 | 11.9% | 6.1% | 50 of 102 | 9.4% | 25.3% |
| Weather | heavy_rain | 184 | 35.3% | 15.2% | 21 of 28 | 28.2% | 32.3% |
| Weather | missing | 46 | 10.9% | 4.3% | 1 of 2 | 9.1% | 20.0% |
| Weather | rain | 492 | 9.1% | 5.1% | 10 of 25 | 7.5% | 22.2% |
| Distance | under 2 km | 535 | 6.2% | 3.6% | 6 of 19 | 5.2% | 18.2% |
| Distance | 2-5 km | 1,076 | 7.2% | 4.3% | 16 of 46 | 5.9% | 20.8% |
| Distance | 5-10 km | 582 | 23.2% | 10.8% | 40 of 63 | 18.3% | 29.6% |
| Distance | 10 km and over | 108 | 57.4% | 21.3% | 19 of 23 | 50.6% | 30.6% |
| Distance | missing | 91 | 6.6% | 6.6% | 1 of 6 | 5.9% | 16.7% |
<!-- END generated:card_segments -->

- **Cash on delivery (`cod`).** 33.6% of these orders are flagged, against 7.5% for `upi`. They are cancelled more
  often (13.1% against 5.1%), but 27.4% of the completed ones are flagged without need.
- **Long trips.** From 10 km, more than half of the orders are flagged, and 50.6% of the completed ones.
- **City.** Mumbai is flagged most (16.6%) and Delhi least (10.0%).
- **Small numbers.** All segments but one have fewer than 70 cancellations, so their shares are uncertain.

## 6. Limitations

- **Synthetic data.** The results do not show how the model would do on real orders.
- **It misses almost half of the cancellations** (75 of 157 on the test set), and about three of four flags are
  wrong.
- **The costs are simple.** They assume that a flag always prevents the cancellation and that a right flag costs
  nothing. The real saving is smaller.
- **It needs the rider's load.** The API refuses an order without `rider_load`, so the model cannot run before a
  rider is assigned. The data do not say when that happens (decision D8).

## 7. Ethical considerations

- **City.** The selection ratio between the cities is 0.60, below the limit of 0.80
  (`reports/partE_serving_and_responsible_ai.md`, section 6.1). The generator draws cancellations without using
  the city, so the differences that the model learned are chance. Decision D22 proposes to train the next
  version without city.
- **Cash on delivery.** Customers without a card or a bank account may have no other way to pay. A flag must
  therefore only lead to a friendly question, never to a refusal.
- **Human oversight.** The model never decides alone: the customer confirms or cancels, and an agent makes the
  calls in the high band (decision D24).
- **Privacy.** The inputs hold no customer or order id. The request is never logged, and the prediction log holds
  no identifier (decision D23).

## 8. Monitoring and updates

- `mlops/pipeline_gates.py` blocks a release if the data, the test PR-AUC or the outputs fail a check.
- `mlops/drift.py` compares new orders with the training data. Section 5.4 of
  `reports/partE_serving_and_responsible_ai.md` says when to retrain.
- `mlops/monitoring.py` shows the share of the last 100 predictions that were flagged.
- After each retraining, choose the threshold again (`scripts/partB_cancel_risk.py`), then run
  `scripts/partE_fairness.py`, `scripts/partE_oversight.py` and `scripts/partE_model_cards.py` again.
