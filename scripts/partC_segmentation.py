"""Part C, tasks 1 and 2: customer segmentation.

Run from the repository root:
    PYTHONPATH=. python scripts/partC_segmentation.py

Reads data/customers.csv (1,800 customers) and writes the generated tables of sections 1 and 2 of
reports/partC_customer_intelligence.md.

There is no training and test split here: segmentation has no target to predict, so every customer
is used to find the segments.
"""
import numpy as np
import pandas as pd

from src import reporting, segmentation
from src.segmentation import BEHAVIOUR

SEED = 42
REPORT = "reports/partC_customer_intelligence.md"
CUSTOMERS_PATH = "data/customers.csv"
K_VALUES = range(2, 8)  # the brief: K from 2 to 7
CHOSEN_K = 3            # decision D13: the elbow of WCSS and the highest Dunn index

np.random.seed(SEED)


def main() -> None:
    customers = pd.read_csv(CUSTOMERS_PATH)
    assert customers[BEHAVIOUR].notna().all().all(), "a behavioural column has missing values"
    print(f"Customers: {len(customers):,}")

    # --- Task 1: standardise, then K-Means for K = 2 to 7 ---
    X, scaler = segmentation.standardise(customers)
    scaling = pd.DataFrame({"Feature": BEHAVIOUR, "Mean": scaler.mean_, "Standard deviation": scaler.scale_,
                            "Mean after scaling": X.mean(axis=0), "SD after scaling": X.std(axis=0)})
    scaling[["Mean after scaling", "SD after scaling"]] = scaling[["Mean after scaling", "SD after scaling"]].round(6) + 0.0
    print("\nStandardisation (z = (value - mean) / standard deviation):")
    print(scaling.to_string(index=False))
    reporting.write_section(REPORT, "scaling", reporting.to_markdown(scaling, decimals=3))

    sweep, models = segmentation.kmeans_sweep(X, K_VALUES, SEED)
    print("\nK-Means, K = 2 to 7 (10 initialisations, seed 42):")
    print(sweep.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    reporting.write_section(REPORT, "k_sweep", reporting.to_markdown(sweep, decimals=4))

    chosen = sweep.set_index("K").loc[CHOSEN_K]
    # D13 rests on these two facts; if the data changed and they stopped holding, the choice would
    # have to be made again.
    assert sweep.loc[sweep["Dunn index"].idxmax(), "K"] == CHOSEN_K, "the chosen K no longer has the highest Dunn index"
    assert sweep.loc[sweep["WCSS drop from K-1"].idxmax(), "K"] == CHOSEN_K, "the largest WCSS drop is no longer at the chosen K"
    print(f"\nFINAL: K = {CHOSEN_K} (decision D13), WCSS {chosen['WCSS']:,.2f} "
          f"({chosen['Drop (% of WCSS at K-1)']:.1f}% below K = {CHOSEN_K - 1}), Dunn index {chosen['Dunn index']:.4f}")


if __name__ == "__main__":
    main()
