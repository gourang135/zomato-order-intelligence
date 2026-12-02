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
