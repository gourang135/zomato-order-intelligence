# Verification log

Commands run and their output, pasted exactly as printed. Commands run from the repository root in
Git Bash on Windows 11, inside the conda environment `zomato` (Python 3.12.16).

## 2026-12-02: Data generation

```text
$ python --version
Python 3.12.16

$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

Result: matches the published dataset facts exactly (12,400 rows, 12,000 unique orders, 400 exact
duplicates, cancellation rate 0.0653, 19,694 interactions, sparsity about 0.918).

### Remaining dataset facts

The generator's self-report doesn't cover these published facts, so this snippet checks them.

```text
$ python - <<'EOF'
import json, pandas as pd
o = pd.read_csv("data/orders.csv").drop_duplicates()
i = pd.read_csv("data/interactions.csv"); t = pd.read_csv("data/tickets.csv")
h = json.load(open("data/help_center.json")); a = pd.read_csv("data/anomaly_truth.csv")
print("interactions users / restaurants:", i.user_id.nunique(), "/", i.restaurant_id.nunique())
print("tickets per category min-max:", t.category.value_counts().min(), "-", t.category.value_counts().max())
print("longest policy text:", max(len(d["text"]) for d in h), "| longest '<doc_id>: <text>':", max(len(d["doc_id"] + ": " + d["text"]) for d in h))
print("after dropping exact duplicates:", len(o), "rows | items == 0:", int((o["items"] == 0).sum()), "| distance_km < 0:", int((o.distance_km < 0).sum()), "| anomaly ids:", a.order_id.nunique())
EOF
interactions users / restaurants: 2996 / 80
tickets per category min-max: 94 - 109
longest policy text: 130 | longest '<doc_id>: <text>': 142
after dropping exact duplicates: 12000 rows | items == 0: 25 | distance_km < 0: 15 | anomaly ids: 120
```

### Determinism check

Hash the eight output files, run the generator a second time and compare the hashes.

```text
$ md5sum data/*.csv data/*.json > /tmp/run1.md5 && python data/generate_data.py > /dev/null && md5sum data/*.csv data/*.json | diff -q /tmp/run1.md5 - && echo "second run is byte-identical (8 files)"
second run is byte-identical (8 files)
```

## 2026-12-03: Part A from a clean checkout

A fresh clone of the pushed commit `7e12412` from GitHub into an empty temporary folder, followed by
steps 0 and 1 of the README. Commands run from the clone's root in Git Bash, inside the conda
environment `zomato`.

```text
$ git clone -q https://github.com/gourang135/zomato-order-intelligence.git clean-check && cd clean-check

$ git log -1 --format='%h %s'
7e12412 Part A phase 8: draft analysis, README row, weather shares

$ python --version
Python 3.12.16

$ python -c "import numpy, pandas, scipy, sklearn; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__, '| scikit-learn', sklearn.__version__)"
numpy 2.5.5 | pandas 3.1.2 | scipy 1.18.1 | scikit-learn 1.9.1

$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partA_clean_and_audit.py; echo "exit code: $?"
Types after step 3: order_value_inr is float64, order_ts is datetime64[us]
All checks after cleaning passed.
Cleaned row count: 11,960

Train/test split (stratified on cancelled)
     Set  Rows  Share of cleaned orders  Cancellation rate
Training  9568                      0.8           0.065426
    Test  2392                      0.2           0.065635

IQR fences for order_value_inr (training set)
Statistic (training set, INR)  Value
                           Q1  404.0
                           Q3 1066.0
                          IQR  662.0
                  Lower fence -589.0
                  Upper fence 2059.0
Outliers flagged: training 124, test 30 (all rows kept)

Imputation values (training set only)
       Column     Filled with Value  Cells filled (training)  Cells filled (test)
  distance_km training median  3.56                      388                   91
prep_time_min training median  18.2                      286                   74
   rider_load training median   2.0                      281                   78
      weather   training mode clear                      193                   46
Weather among training orders with a known value: clear 70.0%, rain 21.9%, heavy_rain 8.1%.
Missing values after imputation: training 0, test 0
Saved data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv

Merge check (left joins on the imputed training set)
        Indicator  both (matched)  left_only (unmatched)
_merge_restaurant            9568                      0
  _merge_customer            9568                      0
Merged table: 9,568 rows, 27 columns; order city matches customer city in every row

Mean delivery time, orders and cancellation rate by city and weather (pandas)
     city    weather  mean_delivery_min  orders  cancellation_rate
Bengaluru      clear          51.683033    1332           0.059309
Bengaluru       rain          57.987857     420           0.052381
Bengaluru heavy_rain          65.616429     140           0.164286
    Delhi      clear          51.387730    1304           0.052147
    Delhi       rain          57.213203     409           0.046455
    Delhi heavy_rain          64.714094     149           0.134228
Hyderabad      clear          51.418014    1249           0.056845
Hyderabad       rain          56.650411     365           0.063014
Hyderabad heavy_rain          65.838655     119           0.117647
   Mumbai      clear          51.495473    1502           0.073236
   Mumbai       rain          58.149884     431           0.074246
   Mumbai heavy_rain          64.611290     186           0.134409
     Pune      clear          51.621429    1372           0.051020
     Pune       rain          57.215187     428           0.056075
     Pune heavy_rain          67.693827     162           0.160494

Share of orders with delivery_time_min above 60 (pandas)
     City  Orders  Late (> 60 min), %
Bengaluru    1892           30.285412
    Delhi    1862           30.719656
Hyderabad    1733           29.197923
   Mumbai    2119           30.108542
     Pune    1962           30.020387

5 x 3 matrix of mean delivery time, city by weather (NumPy)
     City  clear  rain  heavy_rain
Bengaluru  51.68 57.99       65.62
    Delhi  51.39 57.21       64.71
Hyderabad  51.42 56.65       65.84
   Mumbai  51.50 58.15       64.61
     Pune  51.62 57.22       67.69
NumPy vs pandas, maximum absolute difference: late share 3.55e-15, mean-delivery matrix 1.07e-13 (both within 1e-6)

Skewness (training set)
           Column  Skewness  Skewness after log(1 + x)
delivery_time_min  0.717260                  -0.073006
  order_value_inr 10.577801                   0.674052

Top 3 features most correlated with delivery_time_min (decision D1: order columns plus weather severity, before imputation)
 Rank        Candidate  r (before imputation)
    1      distance_km               0.797466
    2    prep_time_min               0.375893
    3 weather_severity               0.291452

All candidates
          Candidate                                   Group  r (before imputation)  r (imputed, for comparison)
        distance_km               A: the order's own column                  0.797                        0.782
      prep_time_min               A: the order's own column                  0.376                        0.370
       avg_prep_min B: joined restaurant or customer column                  0.331                        0.331
   weather_severity            C: encoded or derived column                  0.291                        0.288
      is_heavy_rain            C: encoded or derived column                  0.239                        0.237
         rider_load               A: the order's own column                  0.194                        0.191
      is_peak_19_21            C: encoded or derived column                  0.164                        0.164
            is_rain            C: encoded or derived column                  0.129                        0.128
               hour            C: encoded or derived column                  0.080                        0.080
    order_value_inr               A: the order's own column                  0.021                        0.021
         price_tier B: joined restaurant or customer column                  0.018                        0.018
              items               A: the order's own column                  0.015                        0.015
   late_night_share B: joined restaurant or customer column                  0.011                        0.011
             rating B: joined restaurant or customer column                  0.011                        0.011
        promo_share B: joined restaurant or customer column                 -0.011                       -0.011
         promo_used               A: the order's own column                 -0.010                       -0.010
avg_order_value_inr B: joined restaurant or customer column                  0.006                        0.006
     monthly_orders B: joined restaurant or customer column                 -0.001                       -0.001

Data-quality dimensions
   Dimension                                                    Rows affected
    Accuracy               400 duplicates; 25 zero-item; 15 negative distance
Completeness         1,165 rows (1,200 blank cells); 240 rows with weather NA
 Consistency 2,400 day-first dates; 1,438 city variants; 1,200 values as text
  Timeliness                                               none found, 0 rows

Normality check: Shapiro-Wilk on 500 random orders per weather group
Weather group  Sample size Shapiro-Wilk W  p-value Looks normal (p >= 0.05)?
        clear          500         0.9658 2.17e-09                        no
         rain          500         0.9823 9.23e-06                        no

Test 1: clear vs rain
                                      Field                                                                                                                                       Value
                                         H0                             Delivery times in clear and in rain weather come from the same distribution (neither group tends to be slower).
                                         H1                                                                    Delivery times in one weather group tend to be longer than in the other.
                                  Test used                                                                                                             Mann-Whitney U test (two-sided)
                              Why this test At least one Shapiro-Wilk sample is not normal (p < 0.05), so the t-test's assumption fails and the rank-based Mann-Whitney U test is used.
             Orders compared (clear / rain)                                                                                                        6,759 / 2,053 (full training groups)
     Mean delivery time, min (clear / rain)                                                                                                                               51.52 / 57.47
   Median delivery time, min (clear / rain)                                                                                                                               49.70 / 55.50
Difference in means, min (rain minus clear)                                                                                                                                        5.95
                         Test statistic (U)                                                                                                                                5,216,525.00
                                    p-value                                                                                                                                    3.27e-65
                         Significance level                                                                                                                                        0.05
                                     Result                                                                                                                                   Reject H0

Test 2: five cities
                          Field                                                                         Value
                             H0                 Delivery times have the same distribution in all five cities.
                             H1           Delivery times in at least one city tend to differ from the others.
                      Test used                                                         Kruskal-Wallis H test
                  Why this test The normality check in test 1 argues against ANOVA's normal-shape assumption.
Mean delivery time by city, min       Bengaluru 54.11; Delhi 53.73; Hyderabad 53.51; Mumbai 54.00; Pune 54.17
             Test statistic (H)                                                                        2.9936
                        p-value                                                                        0.5589
             Significance level                                                                          0.05
                         Result                                                              Do not reject H0

Test 3: payment mode vs cancelled
                      Field                                                                                                     Value
                         H0 Payment mode and cancellation are independent (the cancellation rate is the same for every payment mode).
                         H1                                                             Payment mode and cancellation are associated.
                  Test used                                                                           Chi-square test of independence
    Smallest expected count                                                                   59.7 (at least 5, so the test is valid)
         Degrees of freedom                                                                                                         3
Test statistic (chi-square)                                                                                                    182.22
                    p-value                                                                                                  2.92e-39
         Significance level                                                                                                      0.05
                     Result                                                                                                 Reject H0

Test 4: 95% confidence interval of mean delivery_time_min
                           Field              Value
                      n (orders)              9,568
          Sample mean x-bar, min            53.9166
Sample standard deviation s, min            14.5575
 Standard error s / sqrt(n), min             0.1488
  Margin 1.96 * s / sqrt(n), min             0.2917
    95% confidence interval, min 53.6249 to 54.2083

Alternative considered in decision D2: on the two 500-order samples only, mean delivery time is 51.50 (clear) vs 58.28 (rain) min, Mann-Whitney U = 89,128, p = 4.00e-15: Reject H0, the same conclusion.

Test 3 observed counts
Payment mode  Not cancelled (0)  Cancelled (1)  Cancellation rate
        card               1841             96           0.049561
         cod               1574            247           0.135640
         upi               4653            245           0.050020
      wallet                874             38           0.041667
Test 3 expected counts if independent
Payment mode  Not cancelled (0)  Cancelled (1)
        card            1810.27         126.73
         cod            1701.86         119.14
         upi            4577.54         320.46
      wallet             852.33          59.67

Cleaning log
                                                 Step  Rows  Missing cells
                                          0. Raw file 12400           1245
                       1. Remove exact duplicate rows 12000           1200
                               2. Standardise strings 12000           1440
                                     3. Correct types 12000           1440
                          4. Remove impossible values 11960           1437
                            Split 80/20: training set  9568           1148
                                Split 80/20: test set  2392            289
Flag value outliers: training set (124 flagged, kept)  9568           1148
     Flag value outliers: test set (30 flagged, kept)  2392            289
  Impute with training medians and mode: training set  9568              0
      Impute with training medians and mode: test set  2392              0
exit code: 0

$ git status --porcelain | wc -l
0

$ git config core.autocrlf
true

$ for f in $(git ls-files data reports); do [ "$(tr -d '\r' <$f | git hash-object --no-filters --stdin)" = "$(git rev-parse HEAD:$f)" ] && echo "same  $f" || echo "DIFFERENT  $f"; done
same  data/anomaly_truth.csv
same  data/customers.csv
same  data/generate_data.py
same  data/golden_set.json
same  data/help_center.json
same  data/interactions.csv
same  data/orders.csv
same  data/restaurants.csv
same  data/test.csv
same  data/test_imputed.csv
same  data/tickets.csv
same  data/train.csv
same  data/train_imputed.csv
same  reports/partA_data_audit.md
```

Result:

- The library versions match `requirements.txt` exactly.
- Every check after cleaning passed, and the script finished with exit code 0.
- `git status` counts 0 changed or new files after each step. Every data file, the four split
  files and the generated tables of `reports/partA_data_audit.md` came out identical to the
  committed versions.
- Line endings: on this machine Git stores files with LF line endings and writes them out with
  Windows CRLF endings (`core.autocrlf` is `true`). The scripts also write CRLF. The last command
  therefore removes the CR characters and compares each file with the copy stored in the commit:
  all 14 are the same.

So the whole of Part A runs from a clean checkout and reproduces the committed results exactly.

## 2026-12-11: Part B from a clean checkout

A fresh clone of the pushed commit `c7d743d` (branch `part-b`) from GitHub into an empty folder,
followed by steps 0 to 4 of the README. Commands run from the clone's root in Git Bash, inside the
conda environment `zomato`. Each script's full output was saved outside the clone; only the line the
README quotes is shown here.

```text
$ git clone -q --branch part-b https://github.com/gourang135/zomato-order-intelligence.git clean-check && cd clean-check

$ git log -1 --format='%h %s'
c7d743d Part B stage 3: neural-network challenger (D11-D12)

$ python --version
Python 3.12.16

$ python -c "import numpy, pandas, scipy, sklearn, xgboost, joblib, imblearn, shap, torch; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__, '| scikit-learn', sklearn.__version__); print('xgboost', xgboost.__version__, '| joblib', joblib.__version__, '| imbalanced-learn', imblearn.__version__, '| shap', shap.__version__, '| torch', torch.__version__)"
numpy 2.5.5 | pandas 3.1.2 | scipy 1.18.1 | scikit-learn 1.9.1
xgboost 3.4.1 | joblib 1.6.0 | imbalanced-learn 0.14.2 | shap 0.54.1 | torch 2.15.0+cpu

$ grep -v "^#" requirements.txt | grep .
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
scikit-learn==1.9.1
xgboost==3.4.1
joblib==1.6.0
imbalanced-learn==0.14.2
shap==0.54.1
torch==2.15.0

$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partA_clean_and_audit.py > ../partA_output.txt; echo "exit code: $?"; grep "Cleaned row count" ../partA_output.txt
exit code: 0
Cleaned row count: 11,960

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partB_eta_model.py > ../partB_eta_output.txt; echo "exit code: $?"; tail -1 ../partB_eta_output.txt
exit code: 0
FINAL: LinearRegression, test RMSE 6.118 min (58.5% below the baseline); saved to models/eta_pipeline.joblib (9,370 bytes)

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partB_cancel_risk.py > ../partB_cancel_output.txt; echo "exit code: $?"; tail -1 ../partB_cancel_output.txt
exit code: 0
FINAL: (a) Logistic regression, test PR-AUC 0.347 (no skill 0.066); threshold 0.13, test cost INR 5,211 per 1,000 orders; saved to models/cancel_pipeline.joblib (9,562 bytes)

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partB_neural_challenger.py > ../partB_neural_output.txt; echo "exit code: $?"; tail -1 ../partB_neural_output.txt
exit code: 0
FINAL: neural network, test PR-AUC 0.329 (logistic regression 0.347); threshold 0.70, test cost INR 5,656 per 1,000 orders (logistic regression 5,211); weights saved to models/cancel_mlp.pt (23,797 bytes)

$ git status --porcelain | wc -l
1

$ git status --porcelain
 M reports/partB_neural_challenger.md

$ for f in $(git ls-files data reports experiments models/*.json); do [ "$(tr -d '\r' <$f | git hash-object --no-filters --stdin)" = "$(git rev-parse HEAD:$f)" ] && echo "same  $f" || echo "DIFFERENT  $f"; done
same  data/anomaly_truth.csv
same  data/customers.csv
same  data/generate_data.py
same  data/golden_set.json
same  data/help_center.json
same  data/interactions.csv
same  data/orders.csv
same  data/restaurants.csv
same  data/test.csv
same  data/test_imputed.csv
same  data/tickets.csv
same  data/train.csv
same  data/train_imputed.csv
same  experiments/cancel_threshold_sweep.csv
same  experiments/experiment_log.csv
same  models/cancel_threshold.json
same  reports/partA_data_audit.md
same  reports/partB_cancel_risk.md
same  reports/partB_eta_model.md
DIFFERENT  reports/partB_neural_challenger.md

$ for f in $(git ls-files models/*.joblib models/*.pt); do [ "$(git hash-object --no-filters $f)" = "$(git rev-parse HEAD:$f)" ] && echo "same  $f" || echo "DIFFERENT  $f"; done
same  models/cancel_mlp.pt
same  models/cancel_pipeline.joblib
same  models/eta_pipeline.joblib

$ python -c "
import subprocess
old = subprocess.run([\"git\", \"show\", \"HEAD:reports/partB_neural_challenger.md\"], capture_output=True, encoding=\"utf-8\").stdout
new = open(\"reports/partB_neural_challenger.md\", encoding=\"utf-8\").read()
cells = lambda t: [[c.strip() for c in l.strip(\" |\").split(\"|\")] for l in t.splitlines() if l.startswith(\"|\") and not set(l) <= set(\"|-: \")]
prose = lambda t: [l.rstrip() for l in t.splitlines() if l.strip() and not l.startswith(\"|\")]
print(\"table rows:\", len(cells(old)), \"committed /\", len(cells(new)), \"regenerated; every cell identical:\", cells(old) == cells(new))
print(\"lines outside tables:\", len(prose(old)), \"committed /\", len(prose(new)), \"regenerated; identical:\", prose(old) == prose(new))
"
table rows: 76 committed / 76 regenerated; every cell identical: True
lines outside tables: 138 committed / 138 regenerated; identical: True

$ sha256sum models/*.joblib models/*.pt
9a8c7c6ff6e35d37a7069dee1fe75675be5cc9a0a06e11204d37d08a6ae4db90 *models/cancel_pipeline.joblib
4592113fcc25685b190eb301718948d93ebd023b62caa762ba6a559549c09ed4 *models/eta_pipeline.joblib
893bd2d19508cabb3b3dbf9e541d6d2e10e3263a659e36e89fc4ebda7f49afb5 *models/cancel_mlp.pt
```

Result:

- The library versions match `requirements.txt` exactly.
- All five scripts finished with exit code 0 and printed the lines quoted in the README.
- 22 of the 23 output files came out identical to the committed versions. That includes all 13 data
  files, both experiment files, three of the four reports and all four model files. The SHA-256 of
  each model file matches the one recorded in its report.
- One file differed: `reports/partB_neural_challenger.md`. Its numbers and text are the same: every
  table cell and every line outside the tables is identical. Only the layout of the tables differs.
  The committed copy had been saved through a Markdown editor in VS Code (the Office Viewer
  extension), which redrew every table with padded columns and blank lines around it. The script
  writes compact tables, so running it restored them.
- The fix: the script was re-run in the working repository, and the regenerated report was
  committed together with this entry. It is identical to the clean clone's output, so a clean
  checkout of that commit reproduces it.

So the whole of Part B runs from a clean checkout and reproduces the committed numbers and model
files exactly.

## 2026-12-12: Part C from a clean checkout

A fresh clone of the pushed commit `7db9c80` (branch `part-c`; `main` points to the same commit) from
GitHub into an empty folder, followed by steps 0, 1, 5, 6 and 7 of the README. Steps 2 to 4 (Part B)
were left out: Part C reads only the data files and Part A's outputs, and the `git diff` below shows
that Part C changed no file of Part A or Part B except the shared `README.md` and `docs/decisions.md`,
so the Part B test of 2026-12-11 still holds. Commands run from the clone's root in Git Bash, with the
conda environment `zomato` first on the path. Each script's full output was saved outside the clone;
only the line the README quotes is shown here.

```text
$ git clone -q --branch part-c https://github.com/gourang135/zomato-order-intelligence.git clean-check && cd clean-check

$ git log -1 --format='%h %s'
7db9c80 Part C task 5: item-based collaborative filtering

$ git diff --name-only faa72fc HEAD
README.md
docs/decisions.md
reports/partC_customer_intelligence.md
scripts/partC_anomalies.py
scripts/partC_recommender.py
scripts/partC_segmentation.py
src/anomalies.py
src/recommender.py
src/segmentation.py

$ python --version
Python 3.12.16

$ python -c "import numpy, pandas, scipy, sklearn; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__, '| scikit-learn', sklearn.__version__)"
numpy 2.5.5 | pandas 3.1.2 | scipy 1.18.1 | scikit-learn 1.9.1

$ grep -E '^(numpy|pandas|scipy|scikit-learn)==' requirements.txt
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
scikit-learn==1.9.1

$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partA_clean_and_audit.py > ../partA_output.txt; echo "exit code: $?"; grep "Cleaned row count" ../partA_output.txt
exit code: 0
Cleaned row count: 11,960

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partC_segmentation.py > ../partC_segmentation_output.txt; echo "exit code: $?"; tail -1 ../partC_segmentation_output.txt
exit code: 0
FINAL: K = 3 (decision D13), WCSS 900.64 (74.9% below K = 2), Dunn index 0.3342; segment sizes 842, 620, 338; PCA needs 3 components for 95% of the variance (2 keep 93.9%)

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partC_anomalies.py > ../partC_anomalies_output.txt; echo "exit code: $?"; tail -1 ../partC_anomalies_output.txt
exit code: 0
FINAL: anomaly detection on 11,960 orders, 120 known anomalies; (a) F1 1.000 (120 flagged); (b) F1 0.870 (156 flagged); (c) F1 0.975 (120 flagged); forest F1 at contamination 0.005: 0.667, 0.01: 0.975, 0.02: 0.667; deployed: z-score (decision D14)

$ git status --porcelain | wc -l
0

$ PYTHONPATH=. python scripts/partC_recommender.py > ../partC_recommender_output.txt; echo "exit code: $?"; tail -1 ../partC_recommender_output.txt
exit code: 0
FINAL: sparsity 0.9178; test RMSE global mean 1.1751, item-based 1.0055; top 5: user 1 71, 58, 56, 46, 6; user 2 42, 68, 10, 8, 59; user 3 1, 11, 12, 13, 14

$ git status --porcelain | wc -l
0

$ for f in $(git ls-files data reports/partA_data_audit.md reports/partC_customer_intelligence.md); do [ "$(tr -d '\r' <$f | git hash-object --no-filters --stdin)" = "$(git rev-parse HEAD:$f)" ] && echo "same  $f" || echo "DIFFERENT  $f"; done
same  data/anomaly_truth.csv
same  data/customers.csv
same  data/generate_data.py
same  data/golden_set.json
same  data/help_center.json
same  data/interactions.csv
same  data/orders.csv
same  data/restaurants.csv
same  data/test.csv
same  data/test_imputed.csv
same  data/tickets.csv
same  data/train.csv
same  data/train_imputed.csv
same  reports/partA_data_audit.md
same  reports/partC_customer_intelligence.md
```

Result:

- The versions of the four libraries Part C uses match `requirements.txt` exactly.
- All five scripts finished with exit code 0 and printed the lines quoted in the README.
- After every step, `git status` showed no change: each file a script rewrote came out exactly as
  committed. The last command confirms it without the CR characters: all 13 data files, Part A's
  report and the Part C report are identical to the committed versions.
- The checks inside the Part C scripts all passed (a failed check stops a script with a non-zero exit
  code). Among them: WCSS by hand against scikit-learn, the D13 and segment-name checks, the PCA ratios
  summing to 1, the forest's scores being the same at every contamination level, precision, recall,
  F1 and cosine similarity by hand against scikit-learn, and the three top-5 lists against the brief's
  reference run.

So the whole of Part C runs from a clean checkout and reproduces the committed results exactly.
