# Decisions

Choices the brief left open: the options weighed, the evidence and the reason for each. Choices
the brief itself fixes (for example median and mode imputation in Part A) are not listed here.

## D1. Part A, Task 7: which columns count as candidates for "the three features most correlated with delivery_time_min"

**Question.** The brief asks for the three features most correlated with delivery time, but
does not say which columns count as features.

**Options considered.** Pearson correlation (r) with `delivery_time_min` on the training set,
before imputation. The full table is in `reports/partA_data_audit.md`, section 6.2.

| Option | Candidates | Top three |
|---|---|---|
| A | The order's own numeric columns | `distance_km` 0.797, `prep_time_min` 0.376, `rider_load` 0.194 |
| B | A plus the joined restaurant and customer columns | `distance_km`, `prep_time_min`, `avg_prep_min` 0.331 |
| C | A plus weather turned into a number | `distance_km`, `prep_time_min`, then weather (see below) |

Weather is text (clear, rain, heavy rain), so option C needs it turned into a number first. Two
ways were compared:

| Weather as a number | What it captures | r |
|---|---|---|
| Severity score: clear 0, rain 1, heavy rain 2 | All three weather types in one column, in order | 0.291 |
| Heavy-rain flag: heavy rain 1, anything else 0 | Only heavy rain against the rest | 0.239 |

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

| Option | Orders compared (clear / rain) | Mean delivery time, min (clear / rain) | p-value |
|---|---|---|---|
| 1. The two 500-order samples | 500 / 500 | 51.50 / 58.28 | 4.00e-15 |
| 2. The full training groups | 6,759 / 2,053 | 51.52 / 57.47 | 3.27e-65 |

Both reach the same conclusion. The samples are needed for Shapiro-Wilk, which becomes unreliable
on thousands of rows; the Mann-Whitney U test has no such limit.

**Decision.** Option 2: the full training groups.

**Reason.** The samples did not pass the normality test, so the two groups are compared with the
Mann-Whitney U test. The brief does not say that this comparison must use the same two 500-order
samples. Those samples are picked at random, so comparing only them would make the result depend
on sampling luck, and most of the orders in the two groups would be left out of the comparison.
So I use all the training data of the two groups, which estimates the difference more precisely.
