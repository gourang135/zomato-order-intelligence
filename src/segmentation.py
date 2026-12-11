"""Part C, tasks 1 and 2: customer segmentation with K-Means.

The four behavioural columns of customers.csv are put on one scale (standardised), then K-Means is
run for several values of K. Each K is judged by two numbers:
- WCSS, the within-cluster sum of squares: how tightly each cluster sits around its centre. It
  always falls as K grows, so the question is where it stops falling much (the elbow).
- The Dunn index: the smallest gap between two clusters divided by the widest cluster. Higher is
  better: clusters that are far apart and compact.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
N_INIT = 10  # the brief: 10 initialisations; K-Means keeps the one with the lowest WCSS


def standardise(customers: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Return the four behavioural columns rescaled to mean 0 and standard deviation 1.

    Without this, avg_order_value_inr (hundreds of rupees) would dominate every distance and the
    two shares (between 0 and 1) would hardly count.
    """
    scaler = StandardScaler()
    return scaler.fit_transform(customers[BEHAVIOUR]), scaler


def dunn_parts(X: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return the two distances of the Dunn index, computed from its definition.

    - Smallest distance between two points that are in different clusters.
    - Largest distance between two points that are in the same cluster.
    Both use every pair of points (Euclidean distance on the standardised features).
    """
    distances = squareform(pdist(X))                 # n x n: distance from point i to point j
    same_cluster = labels[:, None] == labels[None, :]  # n x n: True when i and j share a cluster
    # The diagonal (a point with itself, distance 0) counts as "same cluster", which cannot
    # change the largest distance.
    return distances[~same_cluster].min(), distances[same_cluster].max()


def kmeans_sweep(X: np.ndarray, ks: range, seed: int) -> tuple[pd.DataFrame, dict]:
    """Fit K-Means for every K in ks; return one row of figures per K, and the fitted models."""
    rows, models = [], {}
    for k in ks:
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(X)
        labels = model.labels_
        # WCSS by hand: squared distance of every point to its own cluster's centre, summed.
        wcss = ((X - model.cluster_centers_[labels]) ** 2).sum()
        assert np.isclose(wcss, model.inertia_), "WCSS by hand differs from scikit-learn's inertia_"
        min_between, max_within = dunn_parts(X, labels)
        rows.append({"K": k, "WCSS": wcss,
                     "Smallest cluster": int(np.bincount(labels).min()),
                     "Min distance between clusters": min_between,
                     "Max distance within a cluster": max_within,
                     "Dunn index": min_between / max_within})
        models[k] = model

    table = pd.DataFrame(rows)
    # Reading the elbow: how much WCSS each extra cluster removes.
    table.insert(2, "WCSS drop from K-1", -table["WCSS"].diff())
    table.insert(3, "Drop (% of WCSS at K-1)", 100 * table["WCSS drop from K-1"] / table["WCSS"].shift())
    return table, models
