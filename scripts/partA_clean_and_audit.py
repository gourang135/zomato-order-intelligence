"""Part A: clean, check and split the orders, then run the statistical audit.

Run from the repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Reads data/orders.csv. Writes the generated tables of reports/partA_data_audit.md (and, once
later phases are added, the train/test files in data/). After the split, every statistic is
learned from the training set only.
"""
import numpy as np
import pandas as pd

from src import cleaning, reporting

SEED = 42
REPORT = "reports/partA_data_audit.md"

np.random.seed(SEED)


def main() -> None:
    # ---------- Task 2: clean the raw orders, logging every step ----------
    raw = cleaning.load_raw_orders()
    log = []
    orders = cleaning.clean_orders(raw, log)

    log_table = pd.DataFrame(log)
    print("Cleaning log")
    print(log_table.to_string(index=False))
    reporting.write_section(REPORT, "cleaning_log", reporting.to_markdown(log_table))
    print(f"Types after step 3: order_value_inr is {orders['order_value_inr'].dtype}, "
          f"order_ts is {orders['order_ts'].dtype}")

    # ---------- Task 3: checks after cleaning (an AssertionError stops the script) ----------
    cleaning.check_clean_orders(orders)
    print("All checks after cleaning passed.")
    print(f"Cleaned row count: {len(orders):,}")
    reporting.write_section(
        REPORT, "checks_after_cleaning",
        f"Result: every check passed. Cleaned row count: **{len(orders):,}**.")


if __name__ == "__main__":
    main()
