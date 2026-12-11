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
from sklearn.decomposition import PCA

from src import reporting, segmentation
from src.segmentation import BEHAVIOUR

SEED = 42
REPORT = "reports/partC_customer_intelligence.md"
CUSTOMERS_PATH = "data/customers.csv"
K_VALUES = range(2, 8)  # the brief: K from 2 to 7
CHOSEN_K = 3            # decision D13: the elbow of WCSS and the highest Dunn index
VARIANCE_TO_KEEP = 0.95  # task 2: how many PCA components keep 95 percent of the variance
# Task 2: a business name and one action per segment (numbered from the largest to the smallest).
# Each name rests on the profile table; check_names() stops the script if the numbers stop backing it.
SEGMENTS = {
    1: ("Occasional budget diners",
        "Marketing: a free-delivery voucher for a second order within 7 days, to lift ordering above "
        "about 3 times a month"),
    2: ("Promo-driven regulars",
        "Marketing: offer a paid monthly membership (free delivery, a small fixed discount) in place of "
        "one-off coupons, to keep their frequency while cutting promo spend"),
    3: ("Late-night premium spenders",
        "Operations: put extra riders on the late-night shift and feature premium restaurants that stay "
        "open late; no discounts, as they rarely use promos"),
}

np.random.seed(SEED)


def check_names(profile: pd.DataFrame) -> None:
    """Stop if a segment no longer has the profile its business name describes."""
    p = profile.set_index("Segment")
    assert p["monthly_orders"].idxmin() == 1 and p["avg_order_value_inr"].idxmin() == 1, \
        "segment 1 is no longer the least frequent, lowest-value segment"
    assert p["monthly_orders"].idxmax() == 2 and p["promo_share"].idxmax() == 2, \
        "segment 2 is no longer the most frequent, most promo-driven segment"
    assert p["avg_order_value_inr"].idxmax() == 3 and p["late_night_share"].idxmax() == 3, \
        "segment 3 is no longer the highest-value, most late-night segment"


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

    # --- Task 2: profile of each segment, on the original (unscaled) columns ---
    segments = segmentation.number_by_size(models[CHOSEN_K].labels_)
    profile = segmentation.segment_profiles(customers, segments)
    check_names(profile)
    profile.insert(1, "Business name", profile["Segment"].map(lambda s: SEGMENTS[s][0]))
    print(f"\nSegment profiles, K = {CHOSEN_K} (means of the original, unscaled columns):")
    print(profile.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    profile["Action"] = profile["Segment"].map(lambda s: SEGMENTS[s][1])
    reporting.write_section(REPORT, "profiles", reporting.to_markdown(profile, decimals=3))

    # --- Task 2: PCA on the four standardised columns, all four components kept ---
    pca = PCA().fit(X)
    variance = segmentation.pca_variance_table(pca)
    total = pca.explained_variance_ratio_.sum()
    assert abs(total - 1) < 1e-6, f"explained-variance ratios sum to {total}, not 1"
    needed = segmentation.components_needed(pca, VARIANCE_TO_KEEP)
    print("\nPCA on the standardised columns:")
    print(variance.to_string(index=False, float_format=lambda v: f"{v:.6f}", na_rep=""))
    print(f"Sum of the ratios: {total:.10f}; components needed for {VARIANCE_TO_KEEP:.0%} of the variance: {needed}")
    reporting.write_section(REPORT, "pca_variance", reporting.to_markdown(variance, decimals=4)
                            + f"\n\nComponents needed to keep {VARIANCE_TO_KEEP:.0%} of the variance: **{needed}**.")

    loadings = pd.DataFrame(pca.components_.T, columns=variance["Component"].iloc[:-1])
    loadings.insert(0, "Feature", BEHAVIOUR)
    print("\nLoadings (weight of each standardised feature in each component):")
    print(loadings.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    reporting.write_section(REPORT, "pca_loadings", reporting.to_markdown(loadings, decimals=3))

    model = models[CHOSEN_K]
    centres = segmentation.segment_centres(model, segments)
    for s, centre in enumerate(centres, start=1):  # a K-Means centre is the mean of its customers
        assert np.allclose(centre, X[segments == s].mean(axis=0), atol=1e-6), f"segment {s}: centre is not the mean"
    coordinates = pca.transform(centres)[:, :2]
    # By hand: a point's PCA coordinates are (point - mean) multiplied by the loadings.
    assert np.allclose(coordinates, (centres - pca.mean_) @ pca.components_[:2].T)
    centroid_table = profile[["Segment", "Business name", "Customers"]].assign(PC1=coordinates[:, 0],
                                                                              PC2=coordinates[:, 1])
    print("\nSegment centres on the first two components:")
    print(centroid_table.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    reporting.write_section(REPORT, "pca_centroids", reporting.to_markdown(centroid_table, decimals=4))

    chosen = sweep.set_index("K").loc[CHOSEN_K]
    # D13 rests on these two facts; if the data changed and they stopped holding, the choice would
    # have to be made again.
    assert sweep.loc[sweep["Dunn index"].idxmax(), "K"] == CHOSEN_K, "the chosen K no longer has the highest Dunn index"
    assert sweep.loc[sweep["WCSS drop from K-1"].idxmax(), "K"] == CHOSEN_K, "the largest WCSS drop is no longer at the chosen K"
    print(f"\nFINAL: K = {CHOSEN_K} (decision D13), WCSS {chosen['WCSS']:,.2f} "
          f"({chosen['Drop (% of WCSS at K-1)']:.1f}% below K = {CHOSEN_K - 1}), Dunn index {chosen['Dunn index']:.4f}; "
          f"segment sizes {', '.join(f'{n:,}' for n in profile['Customers'])}; PCA needs {needed} components "
          f"for {VARIANCE_TO_KEEP:.0%} of the variance (2 keep {variance['Cumulative'].iloc[1]:.1%})")


if __name__ == "__main__":
    main()
